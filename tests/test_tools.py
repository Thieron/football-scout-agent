import json

from scout_agent.tools import TOOLS, ToolExecutor, normalize_name, validate_input


def test_normalize_name():
    assert normalize_name("  Kylian MBAPPÉ ") == "kylian mbappe"


def test_search_ignores_accents_and_checks_full_names(db):
    ex = ToolExecutor(db)
    content, is_error = ex.execute("search_players", {"name": "defenseur"})
    assert not is_error
    assert json.loads(content)[0]["display_name"] == "Dario Défenseur"
    content, _ = ex.execute("search_players", {"name": "striker fullname"})
    assert json.loads(content)[0]["player_id"] == 10


def test_search_no_match(db):
    content, is_error = ToolExecutor(db).execute("search_players", {"name": "zzzz"})
    assert not is_error and "No players match" in content


def test_run_sql_returns_table(db):
    content, is_error = ToolExecutor(db).execute(
        "run_sql", {"query": "SELECT display_name, goals FROM player_season ORDER BY goals DESC LIMIT 1", "purpose": ""}
    )
    assert not is_error
    assert content.splitlines()[1] == "Alfa Striker | 2"


def test_errors_are_returned_not_raised(db):
    ex = ToolExecutor(db)
    assert ex.execute("run_sql", {"query": "DELETE FROM players", "purpose": ""})[1] is True
    assert ex.execute("run_sql", {})[1] is True
    assert ex.execute("nope", {})[1] is True


def test_tool_schemas_are_strict():
    for tool in TOOLS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_validate_input_accepts_good_answers_and_drops_extra_fields():
    good = {"answer": "x", "answerable": True, "entities": ["A"], "value": None, "confidence": 0.9}
    clean, problem = validate_input("submit_answer", good)
    assert problem is None and "confidence" not in clean


def test_validate_input_reports_every_problem():
    _, problem = validate_input("submit_answer", {"answer": "x", "answerable": 1, "entities": "A", "value": True})
    assert "'answerable' must be boolean" in problem
    assert "'entities' must be array of string" in problem
    assert "'value' must be number or null" in problem  # a bool is not a number
    _, problem = validate_input("run_sql", {"query": 42})
    assert "'query' must be string" in problem and "purpose" not in problem  # purpose has a default
    assert validate_input("run_sql", {"query": "SELECT 1"}) == ({"query": "SELECT 1", "purpose": ""}, None)
    assert validate_input("nope", {})[1].startswith("Unknown tool")
