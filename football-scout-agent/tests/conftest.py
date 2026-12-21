"""Shared fixtures: a tiny synthetic match in StatsBomb's JSON format, built
into a real SQLite database, so tests run offline in well under a second."""

from __future__ import annotations

import itertools

import pytest

from scout_agent.db import ScoutDB
from scout_agent.etl import build_database

_ids = itertools.count(1)


def ev(etype, team, player=None, period=1, minute=10, second=0, **extra):
    e = {
        "id": f"e{next(_ids)}",
        "type": {"name": etype},
        "team": {"name": team},
        "possession_team": {"name": team},
        "period": period,
        "minute": minute,
        "second": second,
        "duration": 1.0,
    }
    if player:
        e["player"] = {"id": player}
    e.update(extra)
    return e


def spell(position, start, end, p_from, p_to, start_reason, end_reason):
    return {
        "position": position,
        "from": start,
        "to": end,
        "from_period": p_from,
        "to_period": p_to,
        "start_reason": start_reason,
        "end_reason": end_reason,
    }


def make_bundle(match_id=1, home="Alpha", away="Beta"):
    """Alpha 2-1 Beta. Player 10 (Alpha striker) scores a penalty and an open-play goal;
    player 20 is subbed off at 60' for player 21; player 30 (Beta) is sent off at 80'."""
    match = {
        "match_id": match_id,
        "match_date": "2024-06-14",
        "competition": {"competition_name": "Test Cup"},
        "season": {"season_name": "2024"},
        "competition_stage": {"name": "Group Stage"},
        "home_team": {"home_team_name": home},
        "away_team": {"away_team_name": away},
        "home_score": 2,
        "away_score": 1,
    }
    lineups = [
        {
            "team_name": home,
            "lineup": [
                {"player_id": 10, "player_name": "Alfa Striker Fullname", "player_nickname": "Alfa Striker",
                 "country": {"name": "Alphaland"}, "cards": [],
                 "positions": [spell("Center Forward", "00:00", None, 1, None, "Starting XI", "Final Whistle")]},
                {"player_id": 20, "player_name": "Bruno Mid", "player_nickname": None,
                 "country": {"name": "Alphaland"}, "cards": [{"card_type": "Yellow Card"}],
                 "positions": [spell("Center Midfield", "00:00", "60:00", 1, 2, "Starting XI",
                                     "Substitution - Off (Tactical)")]},
                {"player_id": 21, "player_name": "Carlos Sub", "player_nickname": None,
                 "country": {"name": "Alphaland"}, "cards": [],
                 "positions": [spell("Center Midfield", "60:00", None, 2, None,
                                     "Substitution - On (Tactical)", "Final Whistle")]},
                {"player_id": 22, "player_name": "Unused Bench", "player_nickname": None,
                 "country": {"name": "Alphaland"}, "cards": [], "positions": []},
            ],
        },
        {
            "team_name": away,
            "lineup": [
                {"player_id": 30, "player_name": "Dario Défenseur", "player_nickname": None,
                 "country": {"name": "Betaland"}, "cards": [{"card_type": "Red Card"}],
                 "positions": [spell("Left Center Back", "00:00", "80:00", 1, 2, "Starting XI",
                                     "Foul Committed (Red Card)")]},
                {"player_id": 31, "player_name": "Eli Keeper", "player_nickname": None,
                 "country": {"name": "Betaland"}, "cards": [],
                 "positions": [spell("Goalkeeper", "00:00", None, 1, None, "Starting XI", "Final Whistle")]},
            ],
        },
    ]
    events = [
        ev("Half Start", home, period=1, minute=0),
        ev("Pass", home, 20, location=[50, 40], pass_={}),
        ev("Pass", home, 20, pass_={"outcome": {"name": "Incomplete"}}, location=[50, 40]),
        ev("Pass", home, 20, location=[60, 40], **{"pass": {"end_location": [105, 40], "shot_assist": True}}),
        ev("Shot", home, 10, **{"shot": {"statsbomb_xg": 0.76, "type": {"name": "Penalty"},
                                         "outcome": {"name": "Goal"}}}),
        ev("Pressure", home, 10, counterpress=True),
        ev("Pressure", home, 10),
        ev("Duel", away, 30, duel={"type": {"name": "Tackle"}, "outcome": {"name": "Won"}}),
        ev("Interception", away, 30),
        ev("Carry", home, 10, location=[40, 40], carry={"end_location": [80, 40]}),
        ev("Dribble", home, 10, dribble={"outcome": {"name": "Complete"}}),
        ev("Half End", home, period=1, minute=46),
        ev("Pass", home, 21, period=2, minute=70, location=[70, 30],
           **{"pass": {"end_location": [110, 38], "goal_assist": True, "shot_assist": True}}),
        ev("Shot", home, 10, period=2, minute=70, **{"shot": {"statsbomb_xg": 0.2, "type": {"name": "Open Play"},
                                                               "outcome": {"name": "Goal"}}}),
        ev("Shot", away, 30, period=2, minute=75, **{"shot": {"statsbomb_xg": 0.1, "type": {"name": "Open Play"},
                                                               "outcome": {"name": "Saved"}}}),
        ev("Goal Keeper", away, 31, period=2, minute=78, goalkeeper={"type": {"name": "Shot Saved"}}),
        ev("Foul Committed", away, 30, period=2, minute=80),
        ev("Half End", home, period=2, minute=95),
    ]
    # The synthetic "pass_" key above is just an empty pass; normalise it.
    for e in events:
        if "pass_" in e:
            e["pass"] = e.pop("pass_")
    return {"match": match, "events": events, "lineups": lineups}


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "test.db"
    build_database([make_bundle()], path)
    return path


@pytest.fixture()
def db(db_path):
    d = ScoutDB(db_path)
    yield d
    d.close()
