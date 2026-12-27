"""The agent loop: the model plans, calls tools, reads results, and submits an answer.

This is a hand-written loop (rather than an SDK's tool runner) because the
eval harness and the demo need a full trace of every step: which SQL ran,
what came back, how long it took and how many tokens it used. The model call
itself sits behind a ``Backend`` (see backends.py), so the same loop runs on a
local Ollama model or on the Claude API.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .backends import Backend, BackendError, ToolCall, make_backend
from .config import Settings, estimate_cost
from .db import ScoutDB
from .prompts import build_system_prompt
from .tools import TERMINAL_TOOL, TOOLS, ToolExecutor, validate_input

NUDGE = (
    "Please call submit_answer now with your final answer "
    "(answer, answerable, entities, value)."
)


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
    provider: str = ""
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
        return estimate_cost(self.model, self.usage, self.provider or "anthropic")

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(tool_calls=self.tool_calls, cost_usd=self.cost_usd)
        return d


def _add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for key, value in usage.items():
        total[key] = total.get(key, 0) + (value or 0)


class ScoutAgent:
    def __init__(
        self,
        db: ScoutDB,
        client: Any = None,
        settings: Settings | None = None,
        backend: Backend | None = None,
    ):
        """``backend`` overrides the provider in ``settings``. ``client`` is an
        ``anthropic.Anthropic`` instance for the Claude backend (tests pass a fake)."""
        self.settings = settings or Settings.from_env()
        self.db = db
        self.executor = ToolExecutor(db)
        self.system_text = build_system_prompt(db.schema_text())
        self._backend = backend
        self._client = client

    @property
    def backend(self) -> Backend:
        # Built on first use so a missing SDK or bad provider becomes a run error, not a crash.
        if self._backend is None:
            self._backend = make_backend(self.settings, self.system_text, TOOLS, client=self._client)
        return self._backend

    def run(self, question: str) -> AgentResult:
        result = AgentResult(question=question, model=self.settings.model, provider=self.settings.provider)
        nudged = False
        started = time.perf_counter()

        try:
            backend = self.backend
            result.model, result.provider = backend.model, backend.provider
            messages = backend.start(question)
            for _ in range(self.settings.max_steps):
                turn = backend.complete(messages)
                result.api_calls += 1
                _add_usage(result.usage, turn.usage)

                if turn.stop_reason == "refusal":
                    result.error = "The model declined to answer this request."
                    break
                if turn.stop_reason == "max_tokens":
                    result.error = "The response hit the output token limit."
                    break

                result.steps += [Step(kind="thinking", output=t) for t in turn.thinking]
                result.steps += [Step(kind="text", output=t) for t in turn.texts]
                messages += backend.assistant_messages(turn)

                if turn.stop_reason == "pause_turn":
                    continue

                final = next((c for c in turn.tool_calls if c.name == TERMINAL_TOOL), None)
                if final is not None:
                    payload, problem = validate_input(TERMINAL_TOOL, final.input)
                    if problem is None:
                        self._finish(result, payload)
                        break
                    # A malformed answer (local models have no strict mode): say what's wrong and
                    # let the model try again. Other calls in the same turn still get results.

                if not turn.tool_calls:
                    if not nudged:  # the model answered in prose; ask once for the structured answer
                        nudged = True
                        messages.append(backend.user_message(NUDGE))
                        continue
                    result.answer = "\n".join(turn.texts).strip()
                    break

                results: list[tuple[ToolCall, str, bool]] = []
                for call in turn.tool_calls:
                    t0 = time.perf_counter()
                    if call.name == TERMINAL_TOOL:  # only reached when its input was invalid
                        _, problem = validate_input(call.name, call.input)
                        content, is_error = problem or "Error: call submit_answer once, on its own.", True
                    else:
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
                    results.append((call, content, is_error))
                messages += backend.tool_result_messages(results)
            else:
                result.error = f"Stopped after {self.settings.max_steps} steps without an answer."
        except BackendError as err:
            result.error = str(err)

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
