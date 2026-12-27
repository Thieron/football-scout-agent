"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader so the project has no extra dependency for it.
    Existing environment variables always win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


PROVIDERS = ("ollama", "anthropic")
DEFAULT_MODELS = {
    # A widely used open model with tool calling that fits in about 6 GB of memory.
    # Try others with SCOUT_MODEL (e.g. qwen3:4b on smaller machines, llama3.1:8b).
    "ollama": "qwen3:8b",
    "anthropic": "claude-opus-5-5",
}


def _flag(value: str | None) -> bool | None:
    if value is None or value.strip() == "":
        return None
    return value.strip().lower() not in ("0", "false", "no", "off")


@dataclass(frozen=True)
class Settings:
    provider: str = "ollama"
    # Empty means the provider's default from DEFAULT_MODELS.
    model: str = ""
    effort: str = "medium"  # Claude only
    db_path: Path = Path("data/scout.db")
    max_steps: int = 12
    use_fallbacks: bool = True  # Claude only
    temperature: float = 0.0  # Ollama only; 0 keeps eval runs repeatable
    ollama_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 16384
    ollama_timeout: float = 600.0
    ollama_think: bool | None = None  # None leaves thinking at the model's default

    def __post_init__(self) -> None:
        if not self.model:
            object.__setattr__(self, "model", DEFAULT_MODELS.get(self.provider, ""))

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        env = os.environ
        return cls(
            provider=env.get("SCOUT_PROVIDER", cls.provider).strip().lower(),
            model=env.get("SCOUT_MODEL", ""),
            effort=env.get("SCOUT_EFFORT", cls.effort),
            db_path=Path(env.get("SCOUT_DB", str(cls.db_path))),
            max_steps=int(env.get("SCOUT_MAX_STEPS", cls.max_steps)),
            use_fallbacks=_flag(env.get("SCOUT_FALLBACKS")) is not False,
            temperature=float(env.get("SCOUT_TEMPERATURE", cls.temperature)),
            ollama_url=env.get("SCOUT_OLLAMA_URL", cls.ollama_url),
            ollama_num_ctx=int(env.get("SCOUT_OLLAMA_NUM_CTX", cls.ollama_num_ctx)),
            ollama_timeout=float(env.get("SCOUT_OLLAMA_TIMEOUT", cls.ollama_timeout)),
            ollama_think=_flag(env.get("SCOUT_OLLAMA_THINK")),
        )


# USD per million tokens: (input, output, cache write (5 min), cache read).
# Used only for the cost estimate in eval reports. Check current prices at
# https://platform.claude.com/docs/en/about-claude/pricing before relying on them.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


def estimate_cost(model: str, usage: dict[str, int], provider: str = "anthropic") -> float | None:
    if provider == "ollama":
        return 0.0  # local models cost nothing per token
    price = PRICES.get(model)
    if price is None:
        return None
    p_in, p_out, p_write, p_read = price
    return (
        usage.get("input_tokens", 0) * p_in
        + usage.get("output_tokens", 0) * p_out
        + usage.get("cache_creation_input_tokens", 0) * p_write
        + usage.get("cache_read_input_tokens", 0) * p_read
    ) / 1_000_000
