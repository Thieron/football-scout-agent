import sqlite3

import pytest

from scout_agent import db as dbmod
from scout_agent.db import QueryError, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM players",
        "DROP TABLE players",
        "SELECT 1; DROP TABLE players",
        "PRAGMA table_info(players)",
        "ATTACH DATABASE 'x.db' AS x",
        "",
        "   ",
    ],
)
def test_validate_rejects_non_selects(sql):
    with pytest.raises(QueryError):
        validate_sql(sql)


def test_validate_strips_comments_and_trailing_semicolon():
    assert validate_sql("-- top scorers\nSELECT 1;") == "SELECT 1"
    with pytest.raises(QueryError):
        validate_sql("SELECT 1 /* ; */ ; DELETE FROM players")


def test_authorizer_blocks_writes_hidden_in_cte(db):
    with pytest.raises(QueryError, match="Blocked"):
        db.query("WITH x AS (SELECT 1) DELETE FROM players")
    assert db.query("SELECT COUNT(*) FROM players").rows[0][0] == 5


def test_connection_is_read_only_even_without_the_authorizer(db):
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        db._conn.execute("INSERT INTO players VALUES (99, 'x', NULL, 'x', NULL)")
    db._conn.set_authorizer(None)  # remove one layer: the read-only file and query_only still hold
    with pytest.raises(sqlite3.OperationalError, match="readonly|query_only"):
        db._conn.execute("INSERT INTO players VALUES (99, 'x', NULL, 'x', NULL)")


def test_rows_are_capped(db):
    res = db.query("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 500) SELECT i FROM n")
    assert len(res.rows) == dbmod.MAX_ROWS and res.truncated
    assert "truncated" in res.to_text()


def test_slow_queries_are_stopped(db, monkeypatch):
    monkeypatch.setattr(dbmod, "QUERY_TIMEOUT_S", 0.2)
    with pytest.raises(QueryError, match="longer than"):
        db.query("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n")


def test_sql_errors_become_query_errors(db):
    with pytest.raises(QueryError, match="no such table"):
        db.query("SELECT * FROM nope")


def test_schema_text_lists_tables_and_view(db):
    schema = db.schema_text()
    for name in ("matches", "players", "player_matches", "team_matches", "player_season"):
        assert name in schema


def test_missing_database_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="scout_agent.etl"):
        dbmod.ScoutDB(tmp_path / "missing.db")
