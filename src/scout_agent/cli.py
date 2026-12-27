"""Command-line entry point.

    scout build-db                      # download StatsBomb data and build data/scout.db
    scout ask "Who pressed the most per 90 at Euro 2024?" [--trace]
    scout eval [--ids q01,q02] [--limit 5] [--workers N] [--check-gold]
    scout --provider anthropic ask "..."   # use the Claude API instead of the local model
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import threading
from dataclasses import replace
from pathlib import Path

from .config import DEFAULT_MODELS, PROVIDERS, Settings


def _print_trace(result) -> None:
    for step in result.steps:
        if step.kind == "thinking":
            print(textwrap.indent(f"[thinking] {step.output.strip()}", "  "), file=sys.stderr)
        elif step.kind == "tool_call":
            shown = step.input.get("query") if step.name == "run_sql" else json.dumps(step.input)
            flag = " (error)" if step.is_error else ""
            print(f"  -> {step.name}{flag}: {shown}", file=sys.stderr)
            out = step.output if len(step.output) < 1200 else step.output[:1200] + "\n  ..."
            print(textwrap.indent(out, "     "), file=sys.stderr)
        elif step.kind == "error":
            print(f"  !! {step.output}", file=sys.stderr)


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    from .agent import ScoutAgent
    from .db import ScoutDB

    agent = ScoutAgent(ScoutDB(settings.db_path), settings=settings)
    result = agent.run(args.question)
    if args.trace:
        _print_trace(result)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))
        return 0 if not result.error else 1
    if result.error:
        print(f"Error: {result.error}", file=sys.stderr)
        return 1
    print(result.answer)
    if result.provider == "ollama":
        cost = ", local model, $0"
    else:
        cost = f", ~${result.cost_usd:.3f}" if result.cost_usd is not None else ""
    print(f"\n({result.tool_calls} tool calls, {result.latency_s}s{cost})", file=sys.stderr)
    return 0


def eval_settings_note(settings: Settings) -> str:
    """The settings line in the eval report header, so every run says how it was configured."""
    if settings.provider == "anthropic":
        return f"· effort `{settings.effort}`"
    think = {True: "on", False: "off", None: "model default"}[settings.ollama_think]
    return (
        f"· {settings.provider} · temperature {settings.temperature} · num_ctx {settings.ollama_num_ctx}"
        f" · thinking {think}"
    )


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from .db import ScoutDB
    from .evals import check_gold, load_questions, run_eval, summarize, write_report

    questions = load_questions(args.questions)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]
    db = ScoutDB(settings.db_path)

    if args.check_gold:
        golds = check_gold(db, questions)
        for q in questions:
            g = golds[q.id]
            expected = g.value if q.type == "number" else (g.names or "(unanswerable)")
            print(f"{q.id:4} {q.type:12} {expected}")
        print(f"\nAll {len(questions)} gold answers computed.")
        return 0

    from .agent import ScoutAgent
    from .backends import BackendError, make_backend
    from .prompts import build_system_prompt
    from .tools import TOOLS

    system = build_system_prompt(db.schema_text())
    try:
        # Fail fast on a stopped Ollama server, an unpulled model, missing Claude
        # credentials or a mistyped model name, instead of failing every question.
        # Free in both cases (no tokens are generated).
        backend = make_backend(settings, system, TOOLS)
        backend.check()
    except BackendError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    client = getattr(backend, "client", None)  # one shared Claude client across workers

    lock = threading.Lock()

    def make_agent():
        return ScoutAgent(ScoutDB(settings.db_path), client=client, settings=settings)

    def progress(row: dict) -> None:
        with lock:
            mark = "PASS" if row["passed"] else "FAIL"
            print(f"{mark} {row['id']} [{row['category']}] {row['reason']}", file=sys.stderr)

    note = eval_settings_note(settings)
    print(f"Running {len(questions)} questions on {settings.provider}:{settings.model} ({note[2:]})...", file=sys.stderr)
    workers = args.workers or (4 if settings.provider == "anthropic" else 1)
    rows = run_eval(questions, db, make_agent, workers=workers, on_result=progress)
    report, jsonl = write_report(rows, Path(args.out), settings_note=note)
    s = summarize(rows)
    print(f"\nAccuracy {s['passed']}/{s['n']} ({100 * s['accuracy']:.0f}%). Report: {report}  Traces: {jsonl}")
    return 0


def cmd_build_db(args: argparse.Namespace, settings: Settings) -> int:
    from .etl import main as etl_main

    argv = ["--out", str(settings.db_path)]
    if args.competitions:
        argv += ["--competitions", args.competitions]
    return etl_main(argv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Football scouting agent over StatsBomb open data.")
    parser.add_argument("--provider", choices=list(PROVIDERS), help="Override SCOUT_PROVIDER (default ollama)")
    parser.add_argument("--model", help="Override SCOUT_MODEL (default depends on the provider)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                        help="Override SCOUT_EFFORT (Claude only)")
    parser.add_argument("--db", help="Override SCOUT_DB")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--trace", action="store_true", help="Show tool calls and reasoning summaries")
    p_ask.add_argument("--json", action="store_true", help="Print the full result as JSON")

    p_eval = sub.add_parser("eval", help="Run the evaluation set")
    p_eval.add_argument("--questions", default="evals/questions.yaml")
    p_eval.add_argument("--ids", help="Comma-separated question ids")
    p_eval.add_argument("--limit", type=int)
    p_eval.add_argument("--workers", type=int,
                        help="Questions run at once (default 1 for a local model, 4 for Claude)")
    p_eval.add_argument("--out", default="results")
    p_eval.add_argument("--check-gold", action="store_true", help="Only validate the answer key (no model calls)")

    p_db = sub.add_parser("build-db", help="Download StatsBomb data and build the database")
    p_db.add_argument("--competitions", help="e.g. wc2022,euro2024")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    overrides = {k: v for k, v in {"model": args.model, "effort": args.effort}.items() if v}
    if args.provider and args.provider != settings.provider:
        overrides["provider"] = args.provider
        overrides.setdefault("model", DEFAULT_MODELS[args.provider])  # the old model belongs to the other provider
    if args.db:
        overrides["db_path"] = Path(args.db)
    settings = replace(settings, **overrides)

    handlers = {"ask": cmd_ask, "eval": cmd_eval, "build-db": cmd_build_db}
    try:
        return handlers[args.command](args, settings)
    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
