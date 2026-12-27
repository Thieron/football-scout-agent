"""The agent on the Ollama backend, against a fake Ollama server on localhost.

The fake server speaks the same JSON as Ollama's /api/chat, so these tests cover
the real HTTP path (urllib, request bodies, response parsing) with no Ollama
install, no model download and no network.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scout_agent.agent import NUDGE, ScoutAgent
from scout_agent.backends import ollama_tools
from scout_agent.config import Settings
from scout_agent.tools import TOOLS


class FakeOllama:
    """Replies to POST /api/chat with canned responses and records each request body."""

    def __init__(self, replies, status=200):
        self.replies = list(replies)
        self.status = status
        self.requests: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 (http.server naming)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, **body})
                if fake.status != 200:
                    payload = {"error": f"model '{body.get('model')}' not found"}
                    status = fake.status
                elif self.path == "/api/show":
                    payload, status = {"details": {}}, 200
                else:
                    payload, status = fake.replies.pop(0), 200
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def chat(content="", tool_calls=None, thinking=None, done_reason="stop", prompt=100, out=20):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]
    if thinking:
        msg["thinking"] = thinking
    return {"model": "qwen3:8b", "message": msg, "done": True, "done_reason": done_reason,
            "prompt_eval_count": prompt, "eval_count": out}


ANSWER = {"answer": "Alfa Striker scored 2.", "answerable": True, "entities": ["Alfa Striker"], "value": 2}


@pytest.fixture
def ollama():
    servers = []

    def start(replies, status=200):
        fake = FakeOllama(replies, status)
        servers.append(fake)
        return fake

    yield start
    for s in servers:
        s.close()


def make_agent(db, fake, **settings):
    s = Settings(provider="ollama", ollama_url=fake.url, **settings)
    return ScoutAgent(db, settings=s)


def test_defaults():
    s = Settings()
    assert s.provider == "ollama" and s.model == "qwen3:8b"
    assert s.ollama_num_ctx >= 16384
    assert Settings(provider="anthropic").model == "claude-opus-5-5"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("SCOUT_PROVIDER", "anthropic")
    monkeypatch.delenv("SCOUT_MODEL", raising=False)
    assert Settings.from_env().model == "claude-opus-5-5"
    monkeypatch.setenv("SCOUT_PROVIDER", "ollama")
    monkeypatch.setenv("SCOUT_MODEL", "llama3.1:8b")
    monkeypatch.setenv("SCOUT_OLLAMA_THINK", "0")
    s = Settings.from_env()
    assert (s.provider, s.model, s.ollama_think) == ("ollama", "llama3.1:8b", False)


def test_tools_convert_to_function_format():
    converted = ollama_tools(TOOLS)
    assert [t["function"]["name"] for t in converted] == ["search_players", "run_sql", "submit_answer"]
    assert all(t["type"] == "function" for t in converted)
    assert converted[1]["function"]["parameters"]["required"] == ["query", "purpose"]


def test_tool_round_trip(db, ollama):
    fake = ollama([
        chat(tool_calls=[("run_sql", {"query": "SELECT display_name, goals FROM player_season "
                                               "ORDER BY goals DESC LIMIT 1", "purpose": "top scorer"})],
             thinking="Find the top scorer."),
        chat(tool_calls=[("submit_answer", ANSWER)]),
    ])
    result = make_agent(db, fake).run("Who scored the most?")

    assert result.error is None
    assert result.answer == "Alfa Striker scored 2." and result.entities == ["Alfa Striker"] and result.value == 2.0
    assert result.provider == "ollama" and result.model == "qwen3:8b"
    assert result.usage == {"input_tokens": 200, "output_tokens": 40}
    assert result.cost_usd == 0.0
    assert [s.kind for s in result.steps] == ["thinking", "tool_call", "answer"]

    first, second = fake.requests
    assert first["path"] == "/api/chat" and first["stream"] is False
    assert first["options"]["num_ctx"] == 16384 and first["options"]["temperature"] == 0.0
    assert "think" not in first  # left at the model's default unless SCOUT_OLLAMA_THINK is set
    assert first["messages"][0]["role"] == "system" and "player_season" in first["messages"][0]["content"]
    assert first["tools"][0]["type"] == "function"

    assistant, tool_msg = second["messages"][2], second["messages"][3]
    assert assistant["role"] == "assistant" and assistant["tool_calls"][0]["function"]["name"] == "run_sql"
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "run_sql"
    assert "Alfa Striker | 2" in tool_msg["content"]


def test_malformed_answer_is_sent_back_for_correction(db, ollama):
    fake = ollama([
        chat(tool_calls=[("submit_answer", {"answer": "Alfa Striker.", "answerable": "yes",
                                            "entities": ["Alfa Striker"]})]),
        chat(tool_calls=[("submit_answer", ANSWER)]),
    ])
    result = make_agent(db, fake).run("q")

    assert result.error is None and result.answer == "Alfa Striker scored 2."
    bad = result.steps[0]
    assert bad.kind == "tool_call" and bad.is_error
    assert "missing field 'value'" in bad.output and "'answerable' must be boolean" in bad.output
    tool_msg = fake.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "submit_answer"
    assert tool_msg["content"].startswith("Error: invalid submit_answer input")


def test_bad_run_sql_input_gets_an_error(db, ollama):
    fake = ollama([
        chat(tool_calls=[("run_sql", {"sql": "SELECT 1"})]),
        chat(tool_calls=[("submit_answer", ANSWER)]),
    ])
    result = make_agent(db, fake).run("q")
    assert result.steps[0].is_error and "missing field 'query'" in result.steps[0].output
    assert result.error is None


def test_arguments_as_json_string_are_parsed(db, ollama):
    fake = ollama([chat(tool_calls=[("submit_answer", json.dumps(ANSWER))])])
    assert make_agent(db, fake).run("q").entities == ["Alfa Striker"]


def test_prose_answer_gets_one_nudge(db, ollama):
    fake = ollama([chat(content="It was Alfa Striker."), chat(tool_calls=[("submit_answer", ANSWER)])])
    result = make_agent(db, fake).run("q")
    assert fake.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    assert result.entities == ["Alfa Striker"]


def test_step_limit(db, ollama):
    loop = [chat(tool_calls=[("run_sql", {"query": "SELECT 1", "purpose": "x"})]) for _ in range(3)]
    result = make_agent(db, ollama(loop), max_steps=3).run("q")
    assert result.error and "3 steps" in result.error


def test_output_cut_off_is_an_error(db, ollama):
    result = make_agent(db, ollama([chat(content="Let me thi", done_reason="length")])).run("q")
    assert result.error and "token limit" in result.error


def test_think_setting_is_sent(db, ollama):
    fake = ollama([chat(tool_calls=[("submit_answer", ANSWER)])])
    make_agent(db, fake, ollama_think=False).run("q")
    assert fake.requests[0]["think"] is False


def test_missing_model_says_how_to_pull_it(db, ollama):
    result = make_agent(db, ollama([], status=404)).run("q")
    assert result.error and "ollama pull qwen3:8b" in result.error


def test_server_not_running_is_a_clear_error(db):
    with socket.socket() as sock:  # find a port with nothing listening on it
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    agent = ScoutAgent(db, settings=Settings(provider="ollama", ollama_url=f"http://127.0.0.1:{port}"))
    result = agent.run("q")
    assert result.error and "Could not reach Ollama" in result.error and "ollama serve" in result.error


def test_unknown_provider_is_a_clear_error(db):
    result = ScoutAgent(db, settings=Settings(provider="gpt")).run("q")
    assert result.error and "SCOUT_PROVIDER" in result.error
