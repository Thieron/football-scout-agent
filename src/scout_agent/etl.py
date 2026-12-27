"""Build a compact SQLite scouting database from StatsBomb open data.

StatsBomb publishes free event data (every pass, shot, pressure, ...) on GitHub.
This module downloads the competitions you ask for and aggregates the raw
events into per-player and per-team match rows, which are small enough to
query in milliseconds and simple enough for an LLM to write SQL against.

Usage:
    python -m scout_agent.etl --out data/scout.db            # World Cup 2022 + Euro 2024
    python -m scout_agent.etl --competitions wc2022 --out data/scout.db
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# Friendly keys -> (competition_id, season_id)
COMPETITIONS: dict[str, tuple[int, int]] = {
    "wc2022": (43, 106),
    "euro2024": (55, 282),
    "wc2018": (43, 3),
    "euro2020": (55, 43),
}
DEFAULT_COMPETITIONS = ("wc2022", "euro2024")

# Period start on StatsBomb's running match clock, in minutes.
PERIOD_START = {1: 0.0, 2: 45.0, 3: 90.0, 4: 105.0}
SHOOTOUT_PERIOD = 5

# StatsBomb pitch is 120 x 80; the attacking goal is at x=120, y=40.
GOAL = (120.0, 40.0)
BOX = (102.0, 18.0, 62.0)  # x_min, y_min, y_max of the penalty area

ON_TARGET = {"Goal", "Saved", "Saved To Post"}
TACKLE_WON = {"Won", "Success In Play", "Success Out"}
SAVE_TYPES = {"Shot Saved", "Shot Saved To Post", "Shot Saved Off Target"}


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def _fetch_json(url: str, cache_path: Path, retries: int = 6) -> Any:
    """Fetch a JSON file, caching it on disk so reruns are offline and fast."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "scout-agent-etl"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            data = json.loads(raw)
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(cache_path)
            return data
        except Exception as err:  # network hiccups: back off and retry
            last_err = err
            if attempt + 1 < retries:
                # GitHub's raw file host answers 503 "Backend.max_conn reached" when too
                # many downloads hit it at once, so wait longer each time, with jitter
                # so the worker threads don't all retry at the same moment.
                time.sleep(min(30.0, 1.5 * 2**attempt) + random.uniform(0, 1))
    raise RuntimeError(f"Could not download {url}: {last_err}")


def download_competition(key: str, raw_dir: Path, workers: int = 4) -> list[dict]:
    """Download matches, events and lineups for one competition.

    Returns a list of dicts: {"match": ..., "events": [...], "lineups": [...]}
    """
    comp_id, season_id = COMPETITIONS[key]
    matches = _fetch_json(
        f"{BASE_URL}/matches/{comp_id}/{season_id}.json",
        raw_dir / "matches" / f"{comp_id}_{season_id}.json",
    )

    def load(match: dict) -> dict:
        mid = match["match_id"]
        events = _fetch_json(f"{BASE_URL}/events/{mid}.json", raw_dir / "events" / f"{mid}.json")
        lineups = _fetch_json(f"{BASE_URL}/lineups/{mid}.json", raw_dir / "lineups" / f"{mid}.json")
        return {"match": match, "events": events, "lineups": lineups}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(load, matches))


# --------------------------------------------------------------------------
# Aggregation helpers
# --------------------------------------------------------------------------

def _clock(mmss: str | None) -> float | None:
    if not mmss:
        return None
    m, s = mmss.split(":")
    return int(m) + int(s) / 60.0


def position_group(position: str | None) -> str | None:
    """Collapse StatsBomb's 25 positions into GK / DEF / MID / FWD."""
    if not position:
        return None
    if position == "Goalkeeper":
        return "GK"
    if "Back" in position:  # includes wing-backs
        return "DEF"
    if "Midfield" in position:
        return "MID"
    if "Wing" in position or "Forward" in position or "Striker" in position:
        return "FWD"
    return None


def _dist_to_goal(x: float, y: float) -> float:
    return math.hypot(GOAL[0] - x, GOAL[1] - y)


def is_progressive(start: list[float] | None, end: list[float] | None) -> bool:
    """A move is progressive if it brings the ball at least 25% closer to goal
    and travels at least 5 metres-ish (5 StatsBomb units) toward it."""
    if not start or not end:
        return False
    d0, d1 = _dist_to_goal(*start[:2]), _dist_to_goal(*end[:2])
    return d1 <= 0.75 * d0 and (d0 - d1) >= 5.0


def in_box(loc: list[float] | None) -> bool:
    if not loc:
        return False
    x, y = loc[0], loc[1]
    return x >= BOX[0] and BOX[1] <= y <= BOX[2]


def period_ends(events: Iterable[dict]) -> dict[int, float]:
    """Latest clock time (minutes) seen in each period, i.e. when it ended."""
    ends: dict[int, float] = {}
    for ev in events:
        p = ev.get("period")
        if p is None or p == SHOOTOUT_PERIOD:
            continue
        t = ev.get("minute", 0) + ev.get("second", 0) / 60.0
        ends[p] = max(ends.get(p, 0.0), t)
    return ends


def _elapsed(clock: float | None, period: int | None, ends: dict[int, float]) -> float | None:
    """Convert StatsBomb's (running clock, period) into minutes of play elapsed.

    StatsBomb clocks run continuously (period 2 starts at 45:00) while
    stoppage time overlaps the next period's clock, so we add up the real
    length of each earlier period instead of trusting the clock directly.
    """
    if clock is None or period not in ends:
        return None
    elapsed = sum(ends[p] - PERIOD_START[p] for p in ends if p < period)
    within = min(max(clock, PERIOD_START[period]), ends[period]) - PERIOD_START[period]
    return elapsed + within


def match_length(ends: dict[int, float]) -> float:
    return sum(ends[p] - PERIOD_START[p] for p in ends)


def _is_on(reason: str | None) -> bool:
    return bool(reason) and (reason == "Starting XI" or reason.startswith("Substitution - On"))


def _is_off(reason: str | None) -> bool:
    if not reason:
        return False
    return reason.startswith("Substitution - Off") or "Red Card" in reason or "Second Yellow" in reason


def minutes_played(positions: list[dict], ends: dict[int, float]) -> float:
    """Minutes on the pitch, from when a player started or came on until they
    were substituted, sent off, or the match ended. Short "Player Off/On"
    breaks (treatment for injuries) are ignored, as in official minute counts."""
    if not ends or not positions:
        return 0.0
    start = None
    for spell in positions:
        if _is_on(spell.get("start_reason")):
            start = _elapsed(_clock(spell.get("from")) or 0.0, spell.get("from_period") or 1, ends)
            break
    if start is None:  # a few substitutes are logged with "Tactical Shift" as their first spell
        first = positions[0]
        start = _elapsed(_clock(first.get("from")) or 0.0, first.get("from_period") or 1, ends)
    if start is None:
        return 0.0
    finish = match_length(ends)
    for spell in positions:
        if _is_off(spell.get("end_reason")):
            off = _elapsed(_clock(spell.get("to")), spell.get("to_period"), ends)
            if off is not None and off >= start:
                finish = off
                break
    return round(max(0.0, finish - start), 1)


def spell_minutes(spell: dict, ends: dict[int, float]) -> float:
    """Length of one position spell, used only to pick a player's main position."""
    t0 = _elapsed(_clock(spell.get("from")) or 0.0, spell.get("from_period") or 1, ends)
    t1 = _elapsed(_clock(spell.get("to")), spell.get("to_period"), ends) if spell.get("to") else match_length(ends)
    if t0 is None or t1 is None:
        return 0.0
    return max(0.0, t1 - t0)


@dataclass
class PlayerMatch:
    match_id: int
    player_id: int
    team: str
    position: str | None = None
    position_group: str | None = None
    started: int = 0
    minutes: float = 0.0
    passes: int = 0
    passes_completed: int = 0
    progressive_passes: int = 0
    passes_into_box: int = 0
    key_passes: int = 0
    assists: int = 0
    shots: int = 0
    shots_on_target: int = 0
    goals: int = 0
    penalty_goals: int = 0
    xg: float = 0.0
    npxg: float = 0.0
    carries: int = 0
    progressive_carries: int = 0
    dribbles: int = 0
    dribbles_completed: int = 0
    pressures: int = 0
    counterpressures: int = 0
    tackles: int = 0
    tackles_won: int = 0
    interceptions: int = 0
    ball_recoveries: int = 0
    clearances: int = 0
    blocks: int = 0
    fouls_committed: int = 0
    fouls_won: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    saves: int = 0
    _position_minutes: dict = field(default_factory=dict, repr=False)


PLAYER_MATCH_COLUMNS = [f.name for f in fields(PlayerMatch) if not f.name.startswith("_")]


def aggregate_match(bundle: dict) -> tuple[dict, list[dict], list[PlayerMatch], list[dict]]:
    """Turn one match's raw JSON into rows for the matches, players,
    player_matches and team_matches tables."""
    match, events, lineups = bundle["match"], bundle["events"], bundle["lineups"]
    mid = match["match_id"]
    home = match["home_team"]["home_team_name"]
    away = match["away_team"]["away_team_name"]

    match_row = {
        "match_id": mid,
        "competition": match["competition"]["competition_name"],
        "season": match["season"]["season_name"],
        "match_date": match["match_date"],
        "stage": match.get("competition_stage", {}).get("name"),
        "home_team": home,
        "away_team": away,
        "home_score": match.get("home_score"),
        "away_score": match.get("away_score"),
    }

    ends = period_ends(events)
    players: list[dict] = []
    pm: dict[int, PlayerMatch] = {}

    for team_block in lineups:
        team = team_block["team_name"]
        for p in team_block["lineup"]:
            positions = p.get("positions") or []
            if not positions:
                continue  # unused substitute
            row = PlayerMatch(match_id=mid, player_id=p["player_id"], team=team)
            row.started = int(any(s.get("start_reason") == "Starting XI" for s in positions))
            row.minutes = minutes_played(positions, ends)
            for spell in positions:  # primary position = most minutes
                mins = spell_minutes(spell, ends)
                row._position_minutes[spell["position"]] = row._position_minutes.get(spell["position"], 0) + mins
            if row._position_minutes:
                row.position = max(row._position_minutes, key=row._position_minutes.get)
                row.position_group = position_group(row.position)
            for card in p.get("cards") or []:
                if card.get("card_type") == "Yellow Card":
                    row.yellow_cards += 1
                elif card.get("card_type") in ("Red Card", "Second Yellow"):
                    row.red_cards += 1
            pm[p["player_id"]] = row
            players.append(
                {
                    "player_id": p["player_id"],
                    "player_name": p["player_name"],
                    "nickname": p.get("player_nickname"),
                    "country": (p.get("country") or {}).get("name"),
                }
            )

    team_stats: dict[str, dict] = {
        t: defaultdict(float) for t in (home, away)
    }
    possession_time: dict[str, float] = defaultdict(float)

    for ev in events:
        etype = ev["type"]["name"]
        period = ev.get("period")
        team = ev.get("team", {}).get("name")
        pteam = ev.get("possession_team", {}).get("name")
        if pteam and period != SHOOTOUT_PERIOD:
            possession_time[pteam] += ev.get("duration") or 0.0
        if period == SHOOTOUT_PERIOD:
            continue
        pid = (ev.get("player") or {}).get("id")
        row = pm.get(pid)
        ts = team_stats.get(team)

        if etype == "Pass":
            pas = ev.get("pass", {})
            complete = "outcome" not in pas
            if row:
                row.passes += 1
                row.passes_completed += int(complete)
                if complete and is_progressive(ev.get("location"), pas.get("end_location")):
                    row.progressive_passes += 1
                if complete and in_box(pas.get("end_location")) and not in_box(ev.get("location")):
                    row.passes_into_box += 1
                if pas.get("shot_assist") or pas.get("goal_assist"):
                    row.key_passes += 1
                if pas.get("goal_assist"):
                    row.assists += 1
            if ts is not None:
                ts["passes"] += 1
                ts["passes_completed"] += int(complete)
        elif etype == "Shot":
            shot = ev.get("shot", {})
            outcome = shot.get("outcome", {}).get("name")
            xg = float(shot.get("statsbomb_xg") or 0.0)
            penalty = shot.get("type", {}).get("name") == "Penalty"
            if row:
                row.shots += 1
                row.shots_on_target += int(outcome in ON_TARGET)
                row.xg += xg
                if not penalty:
                    row.npxg += xg
                if outcome == "Goal":
                    row.goals += 1
                    row.penalty_goals += int(penalty)
            if ts is not None:
                ts["shots"] += 1
                ts["xg"] += xg
        elif etype == "Carry":
            if row:
                row.carries += 1
                if is_progressive(ev.get("location"), ev.get("carry", {}).get("end_location")):
                    row.progressive_carries += 1
        elif etype == "Dribble":
            if row:
                row.dribbles += 1
                row.dribbles_completed += int(ev.get("dribble", {}).get("outcome", {}).get("name") == "Complete")
        elif etype == "Pressure":
            if row:
                row.pressures += 1
                row.counterpressures += int(bool(ev.get("counterpress")))
            if ts is not None:
                ts["pressures"] += 1
        elif etype == "Duel":
            duel = ev.get("duel", {})
            if duel.get("type", {}).get("name") == "Tackle" and row:
                row.tackles += 1
                row.tackles_won += int(duel.get("outcome", {}).get("name") in TACKLE_WON)
        elif etype == "Interception" and row:
            row.interceptions += 1
        elif etype == "Ball Recovery" and row:
            row.ball_recoveries += 1
        elif etype == "Clearance" and row:
            row.clearances += 1
        elif etype == "Block" and row:
            row.blocks += 1
        elif etype == "Foul Committed" and row:
            row.fouls_committed += 1
        elif etype == "Foul Won" and row:
            row.fouls_won += 1
        elif etype == "Goal Keeper" and row:
            if ev.get("goalkeeper", {}).get("type", {}).get("name") in SAVE_TYPES:
                row.saves += 1

    # Goals for team rows come from the official score (includes own goals).
    score = {home: match.get("home_score") or 0, away: match.get("away_score") or 0}
    total_poss = sum(possession_time[t] for t in (home, away)) or 1.0
    team_rows = []
    for team, opp in ((home, away), (away, home)):
        ts, os_ = team_stats[team], team_stats[opp]
        team_rows.append(
            {
                "match_id": mid,
                "team": team,
                "opponent": opp,
                "is_home": int(team == home),
                "goals": score[team],
                "goals_conceded": score[opp],
                "xg": round(ts["xg"], 3),
                "xg_conceded": round(os_["xg"], 3),
                "shots": int(ts["shots"]),
                "shots_conceded": int(os_["shots"]),
                "passes": int(ts["passes"]),
                "pass_completion_pct": round(100 * ts["passes_completed"] / ts["passes"], 1) if ts["passes"] else None,
                "pressures": int(ts["pressures"]),
                "possession_pct": round(100 * possession_time[team] / total_poss, 1),
            }
        )

    for row in pm.values():
        row.xg = round(row.xg, 3)
        row.npxg = round(row.npxg, 3)

    return match_row, players, list(pm.values()), team_rows


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE matches (
    match_id INTEGER PRIMARY KEY,
    competition TEXT NOT NULL,
    season TEXT NOT NULL,
    match_date TEXT,
    stage TEXT,
    home_team TEXT,
    away_team TEXT,
    home_score INTEGER,
    away_score INTEGER
);
CREATE TABLE players (
    player_id INTEGER PRIMARY KEY,
    player_name TEXT NOT NULL,
    nickname TEXT,
    display_name TEXT NOT NULL,
    country TEXT
);
CREATE TABLE player_matches (
    match_id INTEGER REFERENCES matches(match_id),
    player_id INTEGER REFERENCES players(player_id),
    team TEXT,
    position TEXT,
    position_group TEXT,
    started INTEGER,
    minutes REAL,
    passes INTEGER, passes_completed INTEGER, progressive_passes INTEGER,
    passes_into_box INTEGER, key_passes INTEGER, assists INTEGER,
    shots INTEGER, shots_on_target INTEGER, goals INTEGER, penalty_goals INTEGER,
    xg REAL, npxg REAL,
    carries INTEGER, progressive_carries INTEGER, dribbles INTEGER, dribbles_completed INTEGER,
    pressures INTEGER, counterpressures INTEGER,
    tackles INTEGER, tackles_won INTEGER, interceptions INTEGER, ball_recoveries INTEGER,
    clearances INTEGER, blocks INTEGER,
    fouls_committed INTEGER, fouls_won INTEGER, yellow_cards INTEGER, red_cards INTEGER,
    saves INTEGER,
    PRIMARY KEY (match_id, player_id)
);
CREATE TABLE team_matches (
    match_id INTEGER REFERENCES matches(match_id),
    team TEXT,
    opponent TEXT,
    is_home INTEGER,
    goals INTEGER, goals_conceded INTEGER,
    xg REAL, xg_conceded REAL,
    shots INTEGER, shots_conceded INTEGER,
    passes INTEGER, pass_completion_pct REAL,
    pressures INTEGER, possession_pct REAL,
    PRIMARY KEY (match_id, team)
);
CREATE INDEX idx_pm_player ON player_matches(player_id);
CREATE INDEX idx_tm_team ON team_matches(team);

-- One row per player per competition, with per-90 rates for common metrics.
CREATE VIEW player_season AS
SELECT
    m.competition,
    m.season,
    p.player_id,
    p.display_name,
    p.player_name,
    pm.team,
    (SELECT pm2.position_group FROM player_matches pm2 JOIN matches m2 USING (match_id)
       WHERE pm2.player_id = p.player_id AND m2.competition = m.competition AND m2.season = m.season
       GROUP BY pm2.position_group ORDER BY SUM(pm2.minutes) DESC LIMIT 1) AS position_group,
    COUNT(*) AS matches,
    SUM(pm.started) AS starts,
    ROUND(SUM(pm.minutes), 1) AS minutes,
    SUM(pm.goals) AS goals,
    SUM(pm.penalty_goals) AS penalty_goals,
    SUM(pm.assists) AS assists,
    SUM(pm.shots) AS shots,
    SUM(pm.shots_on_target) AS shots_on_target,
    ROUND(SUM(pm.xg), 2) AS xg,
    ROUND(SUM(pm.npxg), 2) AS npxg,
    SUM(pm.key_passes) AS key_passes,
    SUM(pm.passes) AS passes,
    SUM(pm.passes_completed) AS passes_completed,
    SUM(pm.progressive_passes) AS progressive_passes,
    SUM(pm.passes_into_box) AS passes_into_box,
    SUM(pm.progressive_carries) AS progressive_carries,
    SUM(pm.dribbles) AS dribbles,
    SUM(pm.dribbles_completed) AS dribbles_completed,
    SUM(pm.pressures) AS pressures,
    SUM(pm.counterpressures) AS counterpressures,
    SUM(pm.tackles) AS tackles,
    SUM(pm.tackles_won) AS tackles_won,
    SUM(pm.interceptions) AS interceptions,
    SUM(pm.ball_recoveries) AS ball_recoveries,
    SUM(pm.clearances) AS clearances,
    SUM(pm.blocks) AS blocks,
    SUM(pm.saves) AS saves,
    SUM(pm.yellow_cards) AS yellow_cards,
    SUM(pm.red_cards) AS red_cards,
    ROUND(90.0 * SUM(pm.goals) / NULLIF(SUM(pm.minutes), 0), 2) AS goals_p90,
    ROUND(90.0 * SUM(pm.npxg) / NULLIF(SUM(pm.minutes), 0), 2) AS npxg_p90,
    ROUND(90.0 * SUM(pm.key_passes) / NULLIF(SUM(pm.minutes), 0), 2) AS key_passes_p90,
    ROUND(90.0 * SUM(pm.progressive_passes) / NULLIF(SUM(pm.minutes), 0), 2) AS progressive_passes_p90,
    ROUND(90.0 * SUM(pm.pressures) / NULLIF(SUM(pm.minutes), 0), 2) AS pressures_p90,
    ROUND(90.0 * (SUM(pm.tackles) + SUM(pm.interceptions)) / NULLIF(SUM(pm.minutes), 0), 2) AS tackles_interceptions_p90,
    ROUND(100.0 * SUM(pm.passes_completed) / NULLIF(SUM(pm.passes), 0), 1) AS pass_completion_pct
FROM player_matches pm
JOIN players p USING (player_id)
JOIN matches m USING (match_id)
GROUP BY m.competition, m.season, p.player_id;
"""


def build_database(bundles: list[dict], out_path: Path) -> dict[str, int]:
    """Aggregate match bundles and write a fresh SQLite database."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    conn = sqlite3.connect(tmp)
    conn.executescript(SCHEMA_SQL)

    players: dict[int, dict] = {}
    n_matches = n_pm = 0
    for bundle in bundles:
        match_row, player_rows, pm_rows, team_rows = aggregate_match(bundle)
        conn.execute(
            "INSERT INTO matches VALUES (:match_id,:competition,:season,:match_date,:stage,"
            ":home_team,:away_team,:home_score,:away_score)",
            match_row,
        )
        for p in player_rows:
            players.setdefault(p["player_id"], p)
        cols = ",".join(PLAYER_MATCH_COLUMNS)
        marks = ",".join("?" for _ in PLAYER_MATCH_COLUMNS)
        conn.executemany(
            f"INSERT INTO player_matches ({cols}) VALUES ({marks})",
            [tuple(getattr(r, c) for c in PLAYER_MATCH_COLUMNS) for r in pm_rows],
        )
        conn.executemany(
            "INSERT INTO team_matches VALUES (:match_id,:team,:opponent,:is_home,:goals,:goals_conceded,"
            ":xg,:xg_conceded,:shots,:shots_conceded,:passes,:pass_completion_pct,:pressures,:possession_pct)",
            team_rows,
        )
        n_matches += 1
        n_pm += len(pm_rows)

    conn.executemany(
        "INSERT INTO players VALUES (?,?,?,?,?)",
        [
            (p["player_id"], p["player_name"], p["nickname"], p["nickname"] or p["player_name"], p["country"])
            for p in players.values()
        ],
    )
    conn.commit()
    conn.close()
    tmp.replace(out_path)
    return {"matches": n_matches, "players": len(players), "player_matches": n_pm}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--competitions", default=",".join(DEFAULT_COMPETITIONS),
                        help=f"Comma-separated keys from: {', '.join(COMPETITIONS)}")
    parser.add_argument("--raw-dir", default="data/raw", type=Path, help="Download cache")
    parser.add_argument("--out", default="data/scout.db", type=Path)
    args = parser.parse_args(argv)

    keys = [k.strip() for k in args.competitions.split(",") if k.strip()]
    unknown = [k for k in keys if k not in COMPETITIONS]
    if unknown:
        parser.error(f"Unknown competition(s): {unknown}")

    bundles: list[dict] = []
    for key in keys:
        t0 = time.time()
        got = download_competition(key, args.raw_dir)
        print(f"{key}: {len(got)} matches ready ({time.time() - t0:.0f}s)", file=sys.stderr)
        bundles.extend(got)

    counts = build_database(bundles, args.out)
    print(f"Wrote {args.out}: {counts}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
