from pathlib import Path

import pytest
import yaml

from scout_agent.agent import AgentResult
from scout_agent.evals import (
    Gold,
    NameMatcher,
    Question,
    compute_gold,
    grade,
    load_questions,
    run_eval,
    summarize,
    write_report,
)

QUESTIONS_FILE = Path(__file__).resolve().parents[1] / "evals" / "questions.yaml"


def q(type_, sql=None, tol=0.01):
    return Question(id="x", category="c", question="?", type=type_, sql=sql, tol=tol)


def res(**kw):
    return AgentResult(question="?", model="claude-opus-5-5", **kw)


def test_shipped_question_file_is_valid():
    questions = load_questions(QUESTIONS_FILE)
    assert len(questions) >= 30
    assert {x.category for x in questions} >= {"lookup", "ranking", "per90", "team", "unanswerable"}


def test_loader_rejects_bad_files(tmp_path):
    bad = tmp_path / "q.yaml"
    bad.write_text(yaml.safe_dump([{"id": "a", "category": "c", "question": "?", "type": "number"}]))
    with pytest.raises(ValueError, match="gold sql"):
        load_questions(bad)


def test_compute_gold(db):
    assert compute_gold(db, q("number", "SELECT goals AS value FROM player_season WHERE player_id = 10")).value == 2
    gold = compute_gold(db, q("top1", "SELECT display_name AS name FROM player_season ORDER BY goals DESC"))
    assert gold.names[0] == "Alfa Striker"
    with pytest.raises(ValueError):
        compute_gold(db, q("number", "SELECT 1 AS value WHERE 0"))


def test_name_matching(db):
    m = NameMatcher(db)
    assert m.same("alfa striker", "Alfa Striker")
    assert m.same("Alfa Striker Fullname", "Alfa Striker")  # legal name
    assert m.same("Striker", "Alfa Striker")  # surname only
    assert m.same("Dario Defenseur", "Dario Défenseur")  # accents
    assert not m.same("Bruno Mid", "Alfa Striker")
    assert not m.same("", "Alfa Striker")


def test_grading_rules(db):
    m = NameMatcher(db)
    assert grade(q("number", tol=0.5), Gold(value=2), res(value=2.4), m).passed
    assert not grade(q("number"), Gold(value=2), res(value=3), m).passed
    assert not grade(q("number"), Gold(value=2), res(value=None), m).passed
    assert grade(q("top1"), Gold(names=["Alfa Striker"]), res(entities=["Striker", "Bruno Mid"]), m).passed
    assert not grade(q("top1"), Gold(names=["Alfa Striker"]), res(entities=["Bruno Mid", "Striker"]), m).passed
    gold_set = Gold(names=["Alfa Striker", "Bruno Mid"])
    assert grade(q("set"), gold_set, res(entities=["Bruno Mid", "Alfa Striker"]), m).passed
    assert grade(q("set"), gold_set, res(entities=["Bruno Mid", "Alfa Striker", "Carlos Sub"]), m).passed
    assert not grade(q("set"), gold_set, res(entities=["Bruno Mid"]), m).passed
    assert grade(q("unanswerable"), Gold(), res(answerable=False), m).passed
    assert not grade(q("unanswerable"), Gold(), res(answerable=True), m).passed
    assert not grade(q("top1"), Gold(names=["Alfa Striker"]), res(answerable=False), m).passed
    assert not grade(q("top1"), Gold(names=["Alfa Striker"]), res(error="boom"), m).passed


class StubAgent:
    def run(self, question):
        return res(entities=["Alfa Striker"], value=2.0, answer="Alfa Striker, 2 goals",
                   usage={"input_tokens": 1000, "output_tokens": 100})


def test_run_eval_and_report(db, tmp_path):
    questions = [
        Question("a", "lookup", "Goals?", "number", "SELECT goals AS value FROM player_season WHERE player_id = 10"),
        Question("b", "ranking", "Top?", "top1", "SELECT display_name AS name FROM player_season ORDER BY goals DESC"),
        Question("c", "unanswerable", "2018?", "unanswerable"),
    ]
    rows = run_eval(questions, db, StubAgent, workers=2)
    assert [r["passed"] for r in rows] == [True, True, False]
    s = summarize(rows)
    assert s["passed"] == 2 and s["by_category"]["unanswerable"] == {"passed": 0, "n": 1}
    assert s["total_cost_usd"] == pytest.approx(round(3 * (1000 * 4 + 100 * 20) / 1e6, 2))
    report, jsonl = write_report(rows, tmp_path)
    assert "Accuracy: 2/3" in report.read_text()
    assert len(jsonl.read_text().splitlines()) == 3
