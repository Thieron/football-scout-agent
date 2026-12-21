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


@dataclass(frozen=True)
class Settings:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    db_path: Path = Path("data/scout.db")
    max_steps: int = 12
    use_fallbacks: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        return cls(
            model=os.environ.get("SCOUT_MODEL", cls.model),
            effort=os.environ.get("SCOUT_EFFORT", cls.effort),
            db_path=Path(os.environ.get("SCOUT_DB", str(cls.db_path))),
            max_steps=int(os.environ.get("SCOUT_MAX_STEPS", cls.max_steps)),
            use_fallbacks=os.environ.get("SCOUT_FALLBACKS", "1") not in ("0", "false", "no"),
        )


# USD per million tokens: (input, output, cache write (5 min), cache read).
# Used only for the cost estimate in eval reports. Check current prices at
# https://platform.claude.com/docs/en/about-claude/pricing before relying on them.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


def estimate_cost(model: str, usage: dict[str, int]) -> float | None:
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
