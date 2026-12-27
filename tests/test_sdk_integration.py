"""Runs the agent through the real Anthropic SDK with a mocked HTTP transport.

This checks that request bodies serialize correctly (including passing the
SDK's own response objects back as conversation history) and that real
response JSON parses into the shapes the agent reads. No network or key needed.
"""

import json

import anthropic
import httpx2 as httpx  # the Anthropic SDK 2.x ships its own httpx fork

from scout_agent.agent import ScoutAgent
from scout_agent.config import Settings


def _message(content, stop_reason):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 10, "cache_creation_input_tokens": 0,
                  "cache_read_input_tokens": 40},
    }


def test_agent_round_trip_through_sdk(db):
    replies = [
        _message([
            {"type": "thinking", "thinking": "Query the view.", "signature": "c2ln"},
            {"type": "tool_use", "id": "toolu_1", "name": "run_sql",
             "input": {"query": "SELECT display_name FROM player_season ORDER BY goals DESC LIMIT 1",
                       "purpose": "top scorer"}},
        ], "tool_use"),
        _message([
            {"type": "tool_use", "id": "toolu_2", "name": "submit_answer",
             "input": {"answer": "Alfa Striker.", "answerable": True, "entities": ["Alfa Striker"], "value": None}},
        ], "tool_use"),
    ]
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(bodies) - 1])

    client = anthropic.Anthropic(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    agent = ScoutAgent(db, client=client, settings=Settings(provider="anthropic"))
    result = agent.run("Who scored most?")

    assert result.error is None and result.entities == ["Alfa Striker"]
    assert result.usage["cache_read_input_tokens"] == 80
    second = bodies[1]
    assistant_turn = second["messages"][1]
    assert assistant_turn["role"] == "assistant"
    assert assistant_turn["content"][0] == {"type": "thinking", "thinking": "Query the view.", "signature": "c2ln"}
    assert second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"
    assert second["fallbacks"] == "default"
    assert all(t["strict"] for t in second["tools"])


def test_missing_credentials_is_a_clear_error(db, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")  # no `ant auth login` profile either
    client = anthropic.Anthropic(api_key=None)
    result = ScoutAgent(db, client=client, settings=Settings(provider="anthropic")).run("q")
    assert result.error and "credentials" in result.error
