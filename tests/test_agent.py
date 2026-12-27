"""Agent loop tests on the Claude backend with a scripted fake client (no network, no API key).

The Ollama backend has its own tests in test_ollama.py."""

from types import SimpleNamespace as NS

import pytest

from scout_agent.agent import NUDGE, ScoutAgent
from scout_agent.config import Settings


def usage(i=100, o=20):
    return NS(input_tokens=i, output_tokens=o, cache_creation_input_tokens=0, cache_read_input_tokens=0)


def tool_use(id_, tool_name, **inp):
    return NS(type="tool_use", id=id_, name=tool_name, input=inp)


def text(t):
    return NS(type="text", text=t)


def thinking(t):
    return NS(type="thinking", thinking=t, signature="sig")


def response(*content, stop="tool_use"):
    return NS(content=list(content), stop_reason=stop, usage=usage())


class FakeClient:
    """Plays back canned responses and records every request it receives."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # Snapshot the message list: the agent keeps appending to the same list.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


def make_agent(db, responses, **settings):
    client = FakeClient(responses)
    settings = Settings(**{"provider": "anthropic", "model": "claude-opus-5-5", **settings})
    agent = ScoutAgent(db, client=client, settings=settings)
    return agent, client


def test_happy_path_runs_sql_then_submits(db):
    agent, client = make_agent(db, [
        response(thinking("Find top scorer"),
                 tool_use("t1", "run_sql",
                          query="SELECT display_name, goals FROM player_season ORDER BY goals DESC LIMIT 1",
                          purpose="top scorer")),
        response(tool_use("t2", "submit_answer", answer="Alfa Striker scored 2.", answerable=True,
                          entities=["Alfa Striker"], value=2)),
    ])
    result = agent.run("Who scored the most?")

    assert result.error is None
    assert result.answer == "Alfa Striker scored 2."
    assert result.entities == ["Alfa Striker"] and result.value == 2.0
    assert result.tool_calls == 1 and result.api_calls == 2
    assert result.sql_queries[0].startswith("SELECT display_name")
    assert result.usage["input_tokens"] == 200
    assert result.cost_usd == pytest.approx((200 * 4 + 40 * 20) / 1e6)

    # Second request carries the assistant turn verbatim, then one tool_result for t1.
    msgs = client.requests[1]["messages"]
    assert msgs[1]["role"] == "assistant" and msgs[1]["content"][0].type == "thinking"
    tool_result = msgs[2]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and tool_result["is_error"] is False
    assert "Alfa Striker | 2" in tool_result["content"]


def test_request_shape(db):
    agent, client = make_agent(db, [response(tool_use("t", "submit_answer", answer="x", answerable=True,
                                                      entities=[], value=None))])
    agent.run("q")
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"] == {"effort": "medium"}
    assert req["thinking"]["type"] == "adaptive"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["fallbacks"] == "default" and req["betas"]
    assert "tool_choice" not in req  # forced tool choice is not allowed on this model
    assert "player_season" in req["system"][0]["text"]


def test_fallbacks_can_be_turned_off(db):
    agent, client = make_agent(db, [response(tool_use("t", "submit_answer", answer="x", answerable=True,
                                                      entities=[], value=None))], use_fallbacks=False)
    agent.run("q")
    assert "fallbacks" not in client.requests[0] and "betas" not in client.requests[0]


def test_parallel_tool_calls_return_in_one_message(db):
    agent, client = make_agent(db, [
        response(tool_use("a", "search_players", name="striker"),
                 tool_use("b", "run_sql", query="SELECT 1", purpose="x")),
        response(tool_use("c", "submit_answer", answer="ok", answerable=True, entities=[], value=None)),
    ])
    agent.run("q")
    results = client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


def test_sql_errors_go_back_to_the_model(db):
    agent, client = make_agent(db, [
        response(tool_use("a", "run_sql", query="DROP TABLE players", purpose="x")),
        response(tool_use("b", "submit_answer", answer="ok", answerable=True, entities=[], value=None)),
    ])
    result = agent.run("q")
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert result.steps[0].is_error and result.error is None


def test_prose_answer_gets_one_nudge(db):
    agent, client = make_agent(db, [
        response(text("It was Alfa Striker."), stop="end_turn"),
        response(tool_use("t", "submit_answer", answer="Alfa Striker", answerable=True,
                          entities=["Alfa Striker"], value=None)),
    ])
    result = agent.run("q")
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    assert result.entities == ["Alfa Striker"]


def test_prose_answer_is_kept_if_nudge_fails(db):
    agent, _ = make_agent(db, [
        response(text("First."), stop="end_turn"),
        response(text("Still prose."), stop="end_turn"),
    ])
    result = agent.run("q")
    assert result.answer == "Still prose." and result.error is None


def test_refusal_is_reported(db):
    agent, _ = make_agent(db, [response(stop="refusal")])
    result = agent.run("q")
    assert result.error and "declined" in result.error


def test_step_limit(db):
    loop = [response(tool_use(f"t{i}", "run_sql", query="SELECT 1", purpose="x")) for i in range(3)]
    agent, _ = make_agent(db, loop, max_steps=3)
    result = agent.run("q")
    assert result.error and "3 steps" in result.error


def test_unanswerable_flag(db):
    agent, _ = make_agent(db, [response(tool_use("t", "submit_answer", answer="Not in the data.",
                                                 answerable=False, entities=[], value=None))])
    assert agent.run("Who won in 2018?").answerable is False
