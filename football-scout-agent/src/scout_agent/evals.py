"""Evaluation harness: run the agent on a question set and grade it
deterministically against gold SQL answers.

    scout eval                     # full run, writes results/
    scout eval --ids q01,q06       # a subset
    scout eval --check-gold        # validate the answer key only (no API calls)
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

from .agent import AgentResult
from .db import ScoutDB
from .tools import normalize_name

GRADE_TYPES = {"number", "top1", "set", "unanswerable"}


@dataclass
class Question:
    id: str
    category: str
    question: str
    type: str
    sql: str | None = None
    tol: float = 0.01


@dataclass
class Gold:
    names: list[str] = field(default_factory=list)
    value: float | None = None


@dataclass
class Grade:
    passed: bool
    reason: str


def load_questions(path: str | Path) -> list[Question]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    questions = []
    for item in raw:
        q = Question(
            id=item["id"],
            category=item["category"],
            question=item["question"].strip(),
            type=item["type"],
            sql=(item.get("sql") or "").strip() or None,
            tol=float(item.get("tol", 0.01)),
        )
        if q.type not in GRADE_TYPES:
            raise ValueError(f"{q.id}: unknown grading type {q.type!r}")
        if q.type != "unanswerable" and not q.sql:
            raise ValueError(f"{q.id}: type {q.type} needs a gold sql query")
        questions.append(q)
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids")
    return questions


def compute_gold(db: ScoutDB, q: Question) -> Gold:
    if q.type == "unanswerable":
        return Gold()
    res = db.query(q.sql, max_rows=1000)
    if not res.rows:
        raise ValueError(f"{q.id}: gold query returned no rows")
    records = res.to_records()
    if q.type == "number":
        value = records[0].get("value")
        if value is None:
            raise ValueError(f"{q.id}: gold query must return a non-null `value` column")
        return Gold(value=float(value))
    names = [r["name"] for r in records]
    if any(n is None for n in names):
        raise ValueError(f"{q.id}: gold query must return a `name` column")
    return Gold(names=names)


class NameMatcher:
    """Decides whether a name the agent wrote refers to a gold entity.

    Accepts the display name, the full legal name, or a surname-style subset
    of the display name ("Mbappé" for "Kylian Mbappé"), ignoring case and accents.
    """

    def __init__(self, db: ScoutDB):
        res = db.query("SELECT display_name, player_name FROM players", max_rows=100_000)
        self.aliases: dict[str, set[str]] = defaultdict(set)
        for display, full in res.rows:
            key = normalize_name(display)
            self.aliases[key].update({key, normalize_name(full)})

    def same(self, predicted: str, gold: str) -> bool:
        p, g = normalize_name(predicted), normalize_name(gold)
        if not p:
            return False
        if p == g or p in self.aliases.get(g, set()):
            return True
        p_tokens, g_tokens = set(p.split()), set(g.split())
        return bool(p_tokens) and p_tokens <= g_tokens


def grade(q: Question, gold: Gold, result: AgentResult, matcher: NameMatcher) -> Grade:
    if result.error:
        return Grade(False, f"agent error: {result.error}")

    if q.type == "unanswerable":
        if not result.answerable:
            return Grade(True, "correctly said the data can't answer this")
        return Grade(False, "answered a question the data can't support")

    if not result.answerable:
        return Grade(False, "said unanswerable, but the data has the answer")

    if q.type == "number":
        if result.value is None:
            return Grade(False, f"no numeric value submitted (expected {gold.value:g})")
        ok = abs(result.value - gold.value) <= q.tol
        return Grade(ok, f"value {result.value:g} vs expected {gold.value:g} (tol {q.tol:g})")

    if q.type == "top1":
        if not result.entities:
            return Grade(False, f"no entities submitted (expected {gold.names[0]})")
        ok = matcher.same(result.entities[0], gold.names[0])
        return Grade(ok, f"top entity {result.entities[0]!r} vs expected {gold.names[0]!r}")

    # set
    found = [g for g in gold.names if any(matcher.same(p, g) for p in result.entities)]
    missing = [g for g in gold.names if g not in found]
    extra = [p for p in result.entities if not any(matcher.same(p, g) for g in gold.names)]
    ok = not missing and len(extra) <= 1
    detail = f"{len(found)}/{len(gold.names)} expected names"
    if missing:
        detail += f"; missing {missing}"
    if extra:
        detail += f"; extra {extra}"
    return Grade(ok, detail)


def check_gold(db: ScoutDB, questions: list[Question]) -> dict[str, Gold]:
    """Run every gold query; raises on the first broken one."""
    return {q.id: compute_gold(db, q) for q in questions}


def run_eval(
    questions: list[Question],
    db: ScoutDB,
    make_agent: Callable[[], object],
    workers: int = 4,
    on_result: Callable[[dict], None] | None = None,
) -> list[dict]:
    golds = check_gold(db, questions)
    matcher = NameMatcher(db)

    def one(q: Question) -> dict:
        agent = make_agent()  # one agent per thread: SQLite connections aren't shared across threads
        result: AgentResult = agent.run(q.question)  # type: ignore[attr-defined]
        g = grade(q, golds[q.id], result, matcher)
        row = {
            "id": q.id,
            "category": q.category,
            "type": q.type,
            "question": q.question,
            "passed": g.passed,
            "reason": g.reason,
            "gold": {"names": golds[q.id].names, "value": golds[q.id].value},
            "result": result.to_dict(),
        }
        if on_result:
            on_result(row)
        return row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(one, questions))
    return rows


def summarize(rows: list[dict]) -> dict:
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["passed"])
    results = [r["result"] for r in rows]
    costs = [r["cost_usd"] for r in results if r.get("cost_usd") is not None]
    usage_tot: dict[str, int] = defaultdict(int)
    for r in results:
        for k, v in (r.get("usage") or {}).items():
            usage_tot[k] += v
    return {
        "n": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "accuracy": round(sum(r["passed"] for r in rows) / len(rows), 3) if rows else 0.0,
        "by_category": {c: {"passed": sum(v), "n": len(v)} for c, v in sorted(by_cat.items())},
        "median_latency_s": round(statistics.median(r["latency_s"] for r in results), 1) if results else 0,
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in results), 1) if results else 0,
        "errors": sum(1 for r in results if r.get("error")),
        "total_cost_usd": round(sum(costs), 2) if costs else None,
        "usage": dict(usage_tot),
        "model": results[0]["model"] if results else None,
    }


def write_report(rows: list[dict], out_dir: Path, settings_note: str = "") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs = out_dir / "runs"
    runs.mkdir(exist_ok=True)
    jsonl = runs / f"{stamp}.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    s = summarize(rows)
    lines = [
        "# Evaluation report",
        "",
        f"Run: {stamp} · model `{s['model']}` {settings_note}".rstrip(),
        "",
        f"**Accuracy: {s['passed']}/{s['n']} ({100 * s['accuracy']:.0f}%)** · "
        f"median latency {s['median_latency_s']}s · mean tool calls {s['mean_tool_calls']} · "
        f"errors {s['errors']}"
        + (f" · estimated cost ${s['total_cost_usd']:.2f}" if s["total_cost_usd"] is not None else ""),
        "",
        "| Category | Passed |",
        "|---|---|",
    ]
    for cat, v in s["by_category"].items():
        lines.append(f"| {cat} | {v['passed']}/{v['n']} |")
    lines += ["", "## Per question", "", "| ID | Category | Result | Detail |", "|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["id"]):
        mark = "pass" if r["passed"] else "**fail**"
        lines.append(f"| {r['id']} | {r['category']} | {mark} | {r['reason'].replace('|', '/')} |")
    report = out_dir / "latest_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report, jsonl
