"""Command-line entry point.

    scout build-db                      # download StatsBomb data and build data/scout.db
    scout ask "Who pressed the most per 90 at Euro 2024?" [--trace]
    scout eval [--ids q01,q02] [--limit 5] [--workers 4] [--check-gold]
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import threading
from dataclasses import replace
from pathlib import Path

from .config import Settings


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
    cost = f", ~${result.cost_usd:.3f}" if result.cost_usd is not None else ""
    print(f"\n({result.tool_calls} tool calls, {result.latency_s}s{cost})", file=sys.stderr)
    return 0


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

    import anthropic

    from .agent import ScoutAgent

    client = anthropic.Anthropic()
    # Free pre-flight call: fail fast on missing credentials or a mistyped model name
    # instead of failing every question.
    try:
        client.models.retrieve(settings.model)
    except TypeError:
        print("Error: no Claude API credentials found: run `ant auth login` or set ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1
    except anthropic.AuthenticationError:
        print("Error: the Claude API rejected the credentials.", file=sys.stderr)
        return 1
    except anthropic.NotFoundError:
        print(f"Error: model {settings.model!r} not found.", file=sys.stderr)
        return 1
    lock = threading.Lock()

    def make_agent():
        return ScoutAgent(ScoutDB(settings.db_path), client=client, settings=settings)

    def progress(row: dict) -> None:
        with lock:
            mark = "PASS" if row["passed"] else "FAIL"
            print(f"{mark} {row['id']} [{row['category']}] {row['reason']}", file=sys.stderr)

    print(f"Running {len(questions)} questions on {settings.model} (effort {settings.effort})...", file=sys.stderr)
    rows = run_eval(questions, db, make_agent, workers=args.workers, on_result=progress)
    report, jsonl = write_report(rows, Path(args.out), settings_note=f"· effort `{settings.effort}`")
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
    parser.add_argument("--model", help="Override SCOUT_MODEL")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="Override SCOUT_EFFORT")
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
    p_eval.add_argument("--workers", type=int, default=4)
    p_eval.add_argument("--out", default="results")
    p_eval.add_argument("--check-gold", action="store_true", help="Only validate the answer key (no API calls)")

    p_db = sub.add_parser("build-db", help="Download StatsBomb data and build the database")
    p_db.add_argument("--competitions", help="e.g. wc2022,euro2024")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    overrides = {k: v for k, v in {"model": args.model, "effort": args.effort}.items() if v}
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
