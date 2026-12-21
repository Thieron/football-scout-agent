"""Read-only, sandboxed SQL access for the agent.

The model writes SQL, so the database layer has to assume that SQL can be
wrong or hostile. Four layers of defence:

1. The file is opened read-only (``mode=ro``) and with ``PRAGMA query_only``.
2. Only a single ``SELECT``/``WITH`` statement is accepted.
3. An SQLite authorizer rejects anything that is not a read (writes, ATTACH,
   PRAGMA, loading extensions, ...), even if it slipped past step 2.
4. A progress handler aborts queries that run too long, and results are
   capped so a ``SELECT *`` cannot flood the model's context.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

MAX_ROWS = 50
QUERY_TIMEOUT_S = 5.0

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_LEADING = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


class QueryError(Exception):
    """Raised for SQL the agent is not allowed to run, or that fails."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_ms: float

    def to_text(self) -> str:
        """Render as a compact pipe table the model can read cheaply."""
        if not self.rows:
            return "(0 rows)"
        lines = [" | ".join(self.columns)]
        for row in self.rows:
            lines.append(" | ".join(_fmt(v) for v in row))
        footer = f"({len(self.rows)} rows"
        footer += f", truncated to the first {MAX_ROWS}; add ORDER BY/LIMIT)" if self.truncated else ")"
        lines.append(footer)
        return "\n".join(lines)

    def to_records(self) -> list[dict]:
        return [dict(zip(self.columns, r, strict=True)) for r in self.rows]


def _fmt(v: object) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)


def validate_sql(sql: str) -> str:
    """Return the cleaned statement or raise QueryError."""
    cleaned = _strip_comments(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise QueryError("Empty query.")
    if ";" in cleaned:
        raise QueryError("Only one statement is allowed per call.")
    if not _LEADING.match(cleaned):
        raise QueryError("Only SELECT (or WITH ... SELECT) queries are allowed.")
    return cleaned


class ScoutDB:
    """Thin wrapper around a read-only SQLite connection."""

    def __init__(self, path: str | Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Database not found at {path}. Build it with: python -m scout_agent.etl --out {path}"
            )
        self.path = path
        self._conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, check_same_thread=False)
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.set_authorizer(self._authorize)

    @staticmethod
    def _authorize(action: int, *_args: object) -> int:
        return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY

    def query(self, sql: str, max_rows: int = MAX_ROWS) -> QueryResult:
        statement = validate_sql(sql)
        deadline = time.monotonic() + QUERY_TIMEOUT_S

        def check_deadline() -> int:
            return 1 if time.monotonic() > deadline else 0  # non-zero aborts the query

        self._conn.set_progress_handler(check_deadline, 10_000)
        t0 = time.perf_counter()
        try:
            cur = self._conn.execute(statement)
            rows = cur.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as err:
            if "interrupted" in str(err):
                raise QueryError(f"Query took longer than {QUERY_TIMEOUT_S:.0f}s and was stopped.") from err
            if "not authorized" in str(err):
                raise QueryError("Blocked: only read-only SELECT queries on the scouting tables are allowed.") from err
            raise QueryError(str(err)) from err
        except sqlite3.DatabaseError as err:
            if "not authorized" in str(err):
                raise QueryError("Blocked: only read-only SELECT queries on the scouting tables are allowed.") from err
            raise QueryError(str(err)) from err
        finally:
            self._conn.set_progress_handler(None, 0)
        columns = [d[0] for d in cur.description or []]
        truncated = len(rows) > max_rows
        return QueryResult(
            columns=columns,
            rows=rows[:max_rows],
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

    def schema_text(self) -> str:
        """CREATE statements for every table and view, for the system prompt."""
        self._conn.set_authorizer(None)
        try:
            rows = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type IN ('table','view') AND sql IS NOT NULL ORDER BY type, name"
            ).fetchall()
        finally:
            self._conn.set_authorizer(self._authorize)
        return "\n\n".join(r[0].strip() + ";" for r in rows)

    def close(self) -> None:
        self._conn.close()
