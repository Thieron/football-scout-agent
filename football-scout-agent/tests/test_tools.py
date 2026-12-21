import json

from scout_agent.tools import TOOLS, ToolExecutor, normalize_name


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
