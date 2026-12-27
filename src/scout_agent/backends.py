"""Model backends for the agent loop.

The loop in agent.py only talks to a ``Backend``: it hands over the conversation
and gets back a normalized ``Turn`` (text, thinking, tool calls, token counts,
stop reason). Each backend owns its provider's message format, so the loop
never has to know whether it is talking to a local Ollama model or the Claude API.

- ``OllamaBackend`` (default): a local open model through Ollama's /api/chat
  endpoint. Uses only the standard library, so it needs no extra dependency
  and costs nothing to run.
- ``AnthropicBackend`` (optional): the Claude API, with prompt caching, adaptive
  thinking and server-side refusal fallbacks. Needs ``pip install -e ".[claude]"``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class BackendError(Exception):
    """A failure the user can act on (no server, missing model, bad credentials...).
    The message is shown as the run's error."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Turn:
    """One model response, in a provider-neutral shape."""

    texts: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    # "end_turn" | "tool_use" | "max_tokens" | "refusal" | "pause_turn"
    stop_reason: str = "end_turn"
    # The provider's own assistant message, passed back verbatim on the next call.
    raw: Any = None


class Backend(Protocol):
    provider: str
    model: str

    def start(self, question: str) -> list[dict]:
        """The opening conversation for a question."""

    def complete(self, messages: list[dict]) -> Turn:
        """Send the conversation and return the model's next turn."""

    def assistant_messages(self, turn: Turn) -> list[dict]:
        """Messages that record the model's turn in the conversation."""

    def tool_result_messages(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict]:
        """Messages that return (call, content, is_error) results to the model."""

    def user_message(self, text: str) -> dict:
        """A plain user message (used for the nudge to call submit_answer)."""


# --------------------------------------------------------------------------- Ollama


def ollama_tools(tools: list[dict]) -> list[dict]:
    """Convert Anthropic-style tool definitions to Ollama's function format."""
    return [
        {
            "type": "function",
            "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
        }
        for t in tools
    ]


class OllamaBackend:
    """A local model served by Ollama (https://ollama.com), called over HTTP with urllib."""

    provider = "ollama"

    def __init__(self, settings: Settings, system: str, tools: list[dict]):
        self.settings = settings
        self.model = settings.model
        self.url = settings.ollama_url.rstrip("/")
        self.system = system
        self.tools = ollama_tools(tools)
        self._ids = 0

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.settings.ollama_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except (ValueError, AttributeError):
                pass
            if err.code == 404 and "not found" in str(detail).lower():
                raise BackendError(
                    f"Ollama has no model {self.model!r}. Run `ollama pull {self.model}` first."
                ) from err
            raise BackendError(f"Ollama error {err.code}: {detail}") from err
        except (urllib.error.URLError, ConnectionError, TimeoutError) as err:
            raise BackendError(
                f"Could not reach Ollama at {self.url}. Is it running (`ollama serve`)? ({err})"
            ) from err

    def check(self) -> None:
        """Fail fast if the server is down or the model isn't pulled."""
        self._post("/api/show", {"model": self.model})

    def start(self, question: str) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": question}]

    def complete(self, messages: list[dict]) -> Turn:
        options: dict[str, Any] = {
            # Ollama's default context window is small enough that the ~2k-token system
            # prompt plus a few SQL results would be cut off silently.
            "num_ctx": self.settings.ollama_num_ctx,
            "temperature": self.settings.temperature,
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": self.tools,
            "stream": False,
            "options": options,
        }
        if self.settings.ollama_think is not None:
            body["think"] = self.settings.ollama_think
        data = self._post("/api/chat", body)
        msg = data.get("message") or {}

        turn = Turn(
            usage={"input_tokens": int(data.get("prompt_eval_count") or 0),
                   "output_tokens": int(data.get("eval_count") or 0)},
            raw=msg,
        )
        if (msg.get("thinking") or "").strip():
            turn.thinking.append(msg["thinking"])
        if (msg.get("content") or "").strip():
            turn.texts.append(msg["content"])
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):  # some models return the arguments as a JSON string
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_unparsed": args}
            if not isinstance(args, dict):
                args = {"_unparsed": args}
            self._ids += 1
            turn.tool_calls.append(ToolCall(id=call.get("id") or f"call_{self._ids}", name=fn.get("name", ""),
                                            input=args))
        if turn.tool_calls:
            turn.stop_reason = "tool_use"
        elif data.get("done_reason") == "length":
            turn.stop_reason = "max_tokens"
        return turn

    def assistant_messages(self, turn: Turn) -> list[dict]:
        msg = {"role": "assistant", "content": (turn.raw or {}).get("content", "")}
        if turn.tool_calls:
            msg["tool_calls"] = [{"function": {"name": c.name, "arguments": c.input}} for c in turn.tool_calls]
        return [msg]

    def tool_result_messages(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict]:
        # One tool-role message per call, in call order.
        return [{"role": "tool", "tool_name": call.name, "content": content} for call, content, _ in results]

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}


# --------------------------------------------------------------------------- Anthropic


class AnthropicBackend:
    """The Claude API. Keeps prompt caching, adaptive thinking, the effort setting and
    server-side refusal fallbacks."""

    provider = "anthropic"

    def __init__(self, settings: Settings, system: str, tools: list[dict], client: Any = None):
        try:
            import anthropic
        except ImportError as err:  # pragma: no cover - depends on the install
            raise BackendError(
                'The Claude backend needs the anthropic package: pip install -e ".[claude]"'
            ) from err
        self._anthropic = anthropic
        self.settings = settings
        self.model = settings.model
        self.client = client or anthropic.Anthropic()
        self.tools = tools
        self.system = [
            {
                "type": "text",
                "text": system,
                # Caches the tool definitions + system prompt, which are identical for every request.
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def check(self) -> None:
        anthropic = self._anthropic
        try:
            self.client.models.retrieve(self.model)  # free call
        except TypeError as err:
            raise BackendError("No Claude API credentials found: run `ant auth login` or set ANTHROPIC_API_KEY.") from err
        except anthropic.AuthenticationError as err:
            raise BackendError("The Claude API rejected the credentials.") from err
        except anthropic.NotFoundError as err:
            raise BackendError(f"Model {self.model!r} not found.") from err

    def start(self, question: str) -> list[dict]:
        return [{"role": "user", "content": question}]

    def request_kwargs(self, messages: list[dict]) -> dict[str, Any]:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.settings.effort},
            # Auto-caches the growing conversation, so each loop step only pays for new tokens.
            cache_control={"type": "ephemeral"},
        )
        if self.settings.use_fallbacks:
            # If the model declines on a safety-classifier false positive, the API
            # retries on a fallback model inside the same call.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        return kwargs

    def complete(self, messages: list[dict]) -> Turn:
        anthropic = self._anthropic
        try:
            response = self.client.beta.messages.create(**self.request_kwargs(messages))
        except anthropic.AuthenticationError as err:
            raise BackendError("Authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY.") from err
        except TypeError as err:
            # The SDK raises TypeError before sending anything when no credentials are configured.
            if "authentication method" not in str(err):
                raise
            raise BackendError("No Claude API credentials found: run `ant auth login` or set ANTHROPIC_API_KEY.") from err
        except anthropic.RateLimitError as err:
            raise BackendError("Rate limited by the API after retries; try again shortly.") from err
        except anthropic.APIStatusError as err:
            raise BackendError(f"API error {err.status_code}: {err.message}") from err
        except anthropic.APIConnectionError as err:
            raise BackendError("Could not reach the Claude API (network error).") from err

        usage = {
            key: getattr(response.usage, key, 0) or 0
            for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        }
        turn = Turn(usage=usage, stop_reason=response.stop_reason or "end_turn", raw=response.content)
        for block in response.content:
            if block.type == "thinking" and block.thinking:
                turn.thinking.append(block.thinking)
            elif block.type == "text" and block.text.strip():
                turn.texts.append(block.text)
            elif block.type == "tool_use":
                turn.tool_calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))
        return turn

    def assistant_messages(self, turn: Turn) -> list[dict]:
        # Keep the assistant turn verbatim (thinking blocks included): the API
        # requires earlier turns to be passed back unchanged.
        return [{"role": "assistant", "content": turn.raw}]

    def tool_result_messages(self, results: list[tuple[ToolCall, str, bool]]) -> list[dict]:
        # All results for one assistant turn go back in a single user message.
        return [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error}
                for call, content, is_error in results
            ],
        }]

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}


def make_backend(settings: Settings, system: str, tools: list[dict], client: Any = None) -> Backend:
    if settings.provider == "anthropic":
        return AnthropicBackend(settings, system, tools, client=client)
    if settings.provider == "ollama":
        return OllamaBackend(settings, system, tools)
    raise BackendError(f"Unknown SCOUT_PROVIDER {settings.provider!r}: use 'ollama' or 'anthropic'.")
