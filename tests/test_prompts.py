"""Checks on the system prompt and the eval report's settings line.

The first local eval (qwen3:8b) failed every team question and most tie questions;
these tests pin the prompt notes added for those failures so they don't quietly drift.
"""

from __future__ import annotations

import re

from scout_agent.cli import eval_settings_note
from scout_agent.config import Settings
from scout_agent.prompts import DOMAIN_NOTES, build_system_prompt
from scout_agent.tools import SUBMIT_ANSWER

STAGES = ["Group Stage", "Round of 16", "Quarter-finals", "Semi-finals", "3rd Place Final", "Final"]


def test_prompt_explains_how_to_filter_team_stats_by_tournament(db):
    prompt = build_system_prompt(db.schema_text())
    assert "team_matches" in prompt and "JOIN matches USING (match_id)" in prompt
    # team_matches really has no competition column, which is why the note is needed.
    table = re.search(r"CREATE TABLE team_matches \((.*?)\);", db.schema_text(), re.S)
    assert table and "competition" not in table.group(1)


def test_prompt_team_example_query_runs(db):
    match = re.search(r"`(SELECT team, SUM\(xg\).*?)`\.", DOMAIN_NOTES, re.S)
    assert match, "team example query not found in DOMAIN_NOTES"
    query = " ".join(match.group(1).split())
    res = db.query(query)
    assert res.columns[0] == "team"


def test_prompt_lists_every_stage_name():
    for stage in STAGES:
        assert f"'{stage}'" in DOMAIN_NOTES
    assert "stage <> 'Group Stage'" in DOMAIN_NOTES


def test_prompt_asks_for_ties_entities_and_value():
    notes = DOMAIN_NOTES.lower()
    assert "tie" in notes and "entities" in notes and "`value`" in notes
    assert "tied for the top" in SUBMIT_ANSWER["input_schema"]["properties"]["entities"]["description"]


def test_eval_report_records_thinking_setting():
    assert eval_settings_note(Settings(provider="ollama", ollama_think=False)).endswith("thinking off")
    assert eval_settings_note(Settings(provider="ollama", ollama_think=True)).endswith("thinking on")
    assert eval_settings_note(Settings(provider="ollama")).endswith("thinking model default")
    assert "effort" in eval_settings_note(Settings(provider="anthropic"))
