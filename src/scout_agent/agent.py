"""The agent loop: Claude plans, calls tools, reads results, and submits an answer.

This is a hand-written loop (rather than the SDK's tool runner) because the
eval harness and the demo need a full trace of every step: which SQL ran,
what came back, how long it took and how many tokens it cost.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import anthropic

from .config import Settings, estimate_cost
from .db import ScoutDB
from .prompts import build_system_prompt
from .tools import TERMINAL_TOOL, TOOLS, ToolExecutor

FALLBACK_BETA = "server-side-fallback-2026-07-01"
NUDGE = (
    "Please call submit_answer now with your final answer "
    "(answer, answerable, entities, value)."
)


class MessagesClient(Protocol):
    """The part of anthropic.Anthropic the agent uses. Tests pass a fake."""

    @property
    def beta(self) -> Any: ...


@dataclass
class Step:
    kind: str  # "thinking" | "text" | "tool_call" | "answer" | "error"
    name: str | None = None
    input: dict | None = None
    output: str | None = None
    is_error: bool = False
    elapsed_ms: float = 0.0


@dataclass
class AgentResult:
    question: str
    answer: str = ""
    answerable: bool = True
    entities: list[str] = field(default_factory=list)
    value: float | None = None
    steps: list[Step] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    latency_s: float = 0.0
    api_calls: int = 0
    error: str | None = None

    @property
    def tool_calls(self) -> int:
        return sum(1 for s in self.steps if s.kind == "tool_call")

    @property
    def sql_queries(self) -> list[str]:
        return [s.input["query"] for s in self.steps if s.kind == "tool_call" and s.name == "run_sql" and s.input]

    @property
    def cost_usd(self) -> float | None:
        return estimate_cost(self.model, self.usage)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(tool_calls=self.tool_calls, cost_usd=self.cost_usd)
        return d


def _add_usage(total: dict[str, int], usage: Any) -> None:
    for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        total[key] = total.get(key, 0) + (getattr(usage, key, 0) or 0)


class ScoutAgent:
    def __init__(
        self,
        db: ScoutDB,
        client: MessagesClient | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or Settings.from_env()
        self.db = db
        self.client = client or anthropic.Anthropic()
        self.executor = ToolExecutor(db)
        self.system = [
            {
                "type": "text",
                "text": build_system_prompt(db.schema_text()),
                # Caches the tool definitions + system prompt, which are identical for every request.
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def _request_kwargs(self, messages: list[dict]) -> dict[str, Any]:
        kwargs: dict[str, Any] = dict(
            model=self.settings.model,
            max_tokens=16000,
            system=self.system,
            tools=TOOLS,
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

    def run(self, question: str) -> AgentResult:
        result = AgentResult(question=question, model=self.settings.model)
        messages: list[dict] = [{"role": "user", "content": question}]
        nudged = False
        started = time.perf_counter()

        try:
            for _ in range(self.settings.max_steps):
                response = self.client.beta.messages.create(**self._request_kwargs(messages))
                result.api_calls += 1
                _add_usage(result.usage, response.usage)

                if response.stop_reason == "refusal":
                    result.error = "The model declined to answer this request."
                    break
                if response.stop_reason == "max_tokens":
                    result.error = "The response hit the max_tokens limit."
                    break

                tool_uses = []
                texts = []
                for block in response.content:
                    if block.type == "thinking" and block.thinking:
                        result.steps.append(Step(kind="thinking", output=block.thinking))
                    elif block.type == "text" and block.text.strip():
                        texts.append(block.text)
                        result.steps.append(Step(kind="text", output=block.text))
                    elif block.type == "tool_use":
                        tool_uses.append(block)

                # Keep the assistant turn verbatim (thinking blocks included): the API
                # requires earlier turns to be passed back unchanged.
                messages.append({"role": "assistant", "content": response.content})

                if response.stop_reason == "pause_turn":
                    continue

                final = next((t for t in tool_uses if t.name == TERMINAL_TOOL), None)
                if final is not None:
                    self._finish(result, final.input)
                    break

                if not tool_uses:
                    if not nudged:  # the model answered in prose; ask once for the structured answer
                        nudged = True
                        messages.append({"role": "user", "content": NUDGE})
                        continue
                    result.answer = "\n".join(texts).strip()
                    break

                tool_results = []
                for call in tool_uses:
                    t0 = time.perf_counter()
                    content, is_error = self.executor.execute(call.name, dict(call.input))
                    result.steps.append(
                        Step(
                            kind="tool_call",
                            name=call.name,
                            input=dict(call.input),
                            output=content,
                            is_error=is_error,
                            elapsed_ms=(time.perf_counter() - t0) * 1000,
                        )
                    )
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error}
                    )
                # All results for one assistant turn go back in a single user message.
                messages.append({"role": "user", "content": tool_results})
            else:
                result.error = f"Stopped after {self.settings.max_steps} steps without an answer."
        except anthropic.AuthenticationError:
            result.error = "Authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY."
        except TypeError as err:
            # The SDK raises TypeError before sending anything when no credentials are configured.
            if "authentication method" not in str(err):
                raise
            result.error = "No Claude API credentials found: run `ant auth login` or set ANTHROPIC_API_KEY."
        except anthropic.RateLimitError:
            result.error = "Rate limited by the API after retries; try again shortly."
        except anthropic.APIStatusError as err:
            result.error = f"API error {err.status_code}: {err.message}"
        except anthropic.APIConnectionError:
            result.error = "Could not reach the Claude API (network error)."

        if result.error:
            result.steps.append(Step(kind="error", output=result.error, is_error=True))
        result.latency_s = round(time.perf_counter() - started, 2)
        return result

    @staticmethod
    def _finish(result: AgentResult, payload: Any) -> None:
        payload = dict(payload)
        result.answer = str(payload.get("answer", "")).strip()
        result.answerable = bool(payload.get("answerable", True))
        result.entities = [str(e) for e in payload.get("entities") or []]
        value = payload.get("value")
        result.value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        result.steps.append(Step(kind="answer", name=TERMINAL_TOOL, input=payload))
