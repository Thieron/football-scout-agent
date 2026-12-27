"""Tools the agent can call, with strict JSON schemas and their implementations."""

from __future__ import annotations

import json
import unicodedata
from typing import Any

from .db import QueryError, ScoutDB


def normalize_name(name: str) -> str:
    """Casefold and strip accents so 'Mbappe' matches 'Mbappé'."""
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold().strip()


SEARCH_PLAYERS = {
    "name": "search_players",
    "description": (
        "Find players by (part of) their name. Matching ignores case and accents and checks both the "
        "common name (e.g. 'Rodri') and the full legal name (e.g. 'Rodrigo Hernández Cascante'). "
        "Returns player_id, display_name, team and minutes per competition. Use this before filtering "
        "by a player in SQL, and filter by player_id rather than by name."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Name or part of a name, e.g. 'messi' or 'de bruyne'."}
        },
        "required": ["name"],
        "additionalProperties": False,
    },
}

RUN_SQL = {
    "name": "run_sql",
    "description": (
        "Run one read-only SQLite SELECT query against the scouting database and get the rows back "
        "as a table. At most 50 rows are returned, so aggregate, ORDER BY and LIMIT in SQL. "
        "Errors are returned as text: read them, fix the query and try again."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "A single SELECT or WITH ... SELECT statement."},
            "purpose": {"type": "string", "description": "One short sentence: what this query is for."},
        },
        "required": ["query", "purpose"],
        "additionalProperties": False,
    },
}

SUBMIT_ANSWER = {
    "name": "submit_answer",
    "description": (
        "Submit the final answer to the user's question. Call this exactly once, as your last action."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The answer for the user in 1-4 sentences, with the key numbers and any "
                "assumption you made (such as a minimum-minutes filter).",
            },
            "answerable": {
                "type": "boolean",
                "description": "false if the database cannot answer the question (other seasons, "
                "transfers, wages, injuries, ...). Then explain why in `answer`.",
            },
            "entities": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Players or teams the answer names, ranked as in the answer, spelled exactly "
                "as display_name / team appear in the database. Include every player or team tied for "
                "the top. Empty only if the answer names nobody.",
            },
            "value": {
                "type": ["number", "null"],
                "description": "The single headline number if the question asks for one (a count, total "
                "or rate), else null.",
            },
        },
        "required": ["answer", "answerable", "entities", "value"],
        "additionalProperties": False,
    },
}

TOOLS: list[dict[str, Any]] = [SEARCH_PLAYERS, RUN_SQL, SUBMIT_ANSWER]
TERMINAL_TOOL = SUBMIT_ANSWER["name"]
_SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}
# Fields that only describe the call. A local model that leaves one out gets a default
# rather than an error, so it doesn't spend a whole step on a retry.
_DEFAULTS = {"run_sql": {"purpose": ""}}


def _type_ok(value: Any, spec: dict) -> bool:
    types = spec.get("type")
    types = types if isinstance(types, list) else [types]
    for t in types:
        if t == "string" and isinstance(value, str):
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "null" and value is None:
            return True
        if t == "array" and isinstance(value, list):
            items = spec.get("items")
            return items is None or all(_type_ok(v, items) for v in value)
        if t == "object" and isinstance(value, dict):
            return True
    return False


def _type_name(spec: dict) -> str:
    types = spec.get("type")
    types = types if isinstance(types, list) else [types]
    names = []
    for t in types:
        if t == "array" and spec.get("items"):
            names.append(f"array of {_type_name(spec['items'])}")
        else:
            names.append(str(t))
    return " or ".join(names)


def validate_input(name: str, tool_input: Any) -> tuple[dict, str | None]:
    """Check a tool call against its schema.

    Claude enforces the schemas itself (``strict: true``), but local models have no
    strict mode and sometimes send a missing field or a string where a boolean
    belongs. Returns (cleaned input, error message for the model or None). Unknown
    extra fields are dropped rather than rejected.
    """
    schema = _SCHEMAS.get(name)
    if schema is None:
        return {}, f"Unknown tool: {name}. Available tools: {', '.join(_SCHEMAS)}."
    if not isinstance(tool_input, dict):
        return {}, f"Error: {name} input must be a JSON object."
    props = schema["properties"]
    tool_input = {**_DEFAULTS.get(name, {}), **tool_input}
    problems = [f"missing field '{f}'" for f in schema.get("required", []) if f not in tool_input]
    for key, value in tool_input.items():
        if key in props and not _type_ok(value, props[key]):
            problems.append(f"'{key}' must be {_type_name(props[key])}, got {json.dumps(value, ensure_ascii=False)[:60]}")
    clean = {k: v for k, v in tool_input.items() if k in props}
    if problems:
        return clean, f"Error: invalid {name} input: {'; '.join(problems)}. Call {name} again with corrected input."
    return clean, None


class ToolExecutor:
    """Runs tool calls against the database. Never raises: errors become text
    for the model, flagged with ``is_error`` so it can correct itself."""

    def __init__(self, db: ScoutDB):
        self.db = db
        self._players: list[dict] | None = None

    def _player_index(self) -> list[dict]:
        if self._players is None:
            res = self.db.query(
                "SELECT p.player_id, p.display_name, p.player_name, p.country, "
                "group_concat(ps.competition || ' ' || ps.season || ': ' || ps.team || ', ' "
                "|| CAST(ROUND(ps.minutes) AS INT) || ' min', ' / ') AS appearances "
                "FROM players p LEFT JOIN player_season ps USING (player_id) GROUP BY p.player_id",
                max_rows=100_000,
            )
            self._players = [
                {**rec, "_keys": (normalize_name(rec["display_name"]), normalize_name(rec["player_name"]))}
                for rec in res.to_records()
            ]
        return self._players

    def search_players(self, name: str, limit: int = 10) -> str:
        needle = normalize_name(name)
        if len(needle) < 2:
            raise QueryError("Search needs at least two characters.")
        tokens = needle.split()
        hits = [
            p for p in self._player_index()
            if any(all(t in key for t in tokens) for key in p["_keys"])
        ]
        hits.sort(key=lambda p: (p["_keys"][0] != needle, p["display_name"]))
        if not hits:
            return f"No players match '{name}'. Try a shorter or different spelling."
        out = [{k: v for k, v in p.items() if not k.startswith("_")} for p in hits[:limit]]
        more = f"\n({len(hits) - limit} more matches not shown)" if len(hits) > limit else ""
        return json.dumps(out, ensure_ascii=False, indent=1) + more

    def run_sql(self, query: str, purpose: str = "") -> str:
        return self.db.query(query).to_text()

    def execute(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Return (content, is_error)."""
        tool_input, problem = validate_input(name, tool_input)
        if problem:
            return problem, True
        try:
            if name == "search_players":
                return self.search_players(tool_input["name"]), False
            if name == "run_sql":
                return self.run_sql(tool_input["query"], tool_input.get("purpose", "")), False
            return f"Unknown tool: {name}", True
        except QueryError as err:
            return f"Error: {err}", True
        except (KeyError, TypeError) as err:
            return f"Error: bad tool input ({err}).", True
