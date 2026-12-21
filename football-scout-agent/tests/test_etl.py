import pytest

from scout_agent.etl import (
    aggregate_match,
    is_progressive,
    minutes_played,
    period_ends,
    position_group,
)
from tests.conftest import make_bundle, spell


@pytest.fixture()
def rows():
    match, players, pm, teams = aggregate_match(make_bundle())
    return match, {p["player_id"]: p for p in players}, {r.player_id: r for r in pm}, {t["team"]: t for t in teams}


def test_minutes_for_starters_subs_and_red_cards(rows):
    _, _, pm, _ = rows
    assert pm[10].minutes == pytest.approx(96.0)  # 46' first half + 50' second half
    assert pm[20].minutes == pytest.approx(61.0)  # off at 60:00 = 46 + 15 minutes of half two
    assert pm[21].minutes == pytest.approx(35.0)  # on at 60:00 until 95:00
    assert pm[30].minutes == pytest.approx(81.0)  # sent off at 80:00
    assert 22 not in pm  # unused substitutes are dropped


def test_extra_time_minutes():
    ends = {1: 47.0, 2: 94.0, 3: 106.0, 4: 122.0}
    full = [spell("Goalkeeper", "00:00", None, 1, None, "Starting XI", "Final Whistle")]
    assert minutes_played(full, ends) == pytest.approx(47 + 49 + 16 + 17)


def test_sub_logged_as_tactical_shift_still_counts():
    ends = {1: 46.0, 2: 95.0}
    quirky = [spell("Left Back", "68:54", None, 2, None, "Tactical Shift", "Final Whistle")]
    assert minutes_played(quirky, ends) == pytest.approx(95 - 68.9, abs=0.1)


def test_temporary_player_off_is_ignored():
    ends = {1: 46.0, 2: 95.0}
    spells = [
        spell("Right Wing", "00:00", "30:00", 1, 1, "Starting XI", "Player Off"),
        spell("Right Wing", "31:00", None, 1, None, "Player On", "Final Whistle"),
    ]
    assert minutes_played(spells, ends) == pytest.approx(96.0)


def test_attacking_stats(rows):
    _, _, pm, _ = rows
    striker = pm[10]
    assert (striker.shots, striker.goals, striker.penalty_goals) == (2, 2, 1)
    assert striker.xg == pytest.approx(0.96)
    assert striker.npxg == pytest.approx(0.2)
    assert (striker.pressures, striker.counterpressures) == (2, 1)
    assert striker.progressive_carries == 1
    assert (striker.dribbles, striker.dribbles_completed) == (1, 1)


def test_passing_stats(rows):
    _, _, pm, _ = rows
    mid, sub = pm[20], pm[21]
    assert (mid.passes, mid.passes_completed) == (3, 2)
    assert (mid.key_passes, mid.progressive_passes, mid.passes_into_box) == (1, 1, 1)
    assert (sub.assists, sub.key_passes, sub.passes_into_box) == (1, 1, 1)


def test_defending_cards_and_keeping(rows):
    _, _, pm, _ = rows
    assert (pm[30].tackles, pm[30].tackles_won, pm[30].interceptions) == (1, 1, 1)
    assert (pm[30].red_cards, pm[30].fouls_committed, pm[30].shots_on_target) == (1, 1, 1)
    assert pm[20].yellow_cards == 1
    assert pm[31].saves == 1


def test_positions_and_names(rows):
    _, players, pm, _ = rows
    assert pm[10].position_group == "FWD"
    assert pm[30].position_group == "DEF"
    assert pm[31].position_group == "GK"
    assert players[10]["nickname"] == "Alfa Striker"


def test_team_rows(rows):
    _, _, _, teams = rows
    assert teams["Alpha"]["goals"] == 2 and teams["Alpha"]["goals_conceded"] == 1
    assert teams["Alpha"]["xg"] == pytest.approx(0.96)
    assert teams["Beta"]["xg_conceded"] == pytest.approx(0.96)
    assert teams["Alpha"]["possession_pct"] + teams["Beta"]["possession_pct"] == pytest.approx(100, abs=0.2)


@pytest.mark.parametrize(
    "position, group",
    [("Goalkeeper", "GK"), ("Right Wing Back", "DEF"), ("Left Center Back", "DEF"),
     ("Defensive Midfield", "MID"), ("Left Wing", "FWD"), ("Center Forward", "FWD"), (None, None)],
)
def test_position_group(position, group):
    assert position_group(position) == group


def test_is_progressive():
    assert is_progressive([60, 40], [100, 40])
    assert not is_progressive([60, 40], [62, 40])   # barely moved
    assert not is_progressive([60, 40], [40, 40])   # backwards
    assert not is_progressive(None, [100, 40])


def test_period_ends_ignores_shootout():
    events = [{"period": 1, "minute": 47, "second": 30}, {"period": 5, "minute": 130, "second": 0}]
    assert period_ends(events) == {1: pytest.approx(47.5)}


def test_player_season_view(db):
    res = db.query("SELECT display_name, minutes, goals, goals_p90 FROM player_season WHERE player_id = 10")
    name, minutes, goals, p90 = res.rows[0]
    assert name == "Alfa Striker"  # nickname preferred as display name
    assert goals == 2 and minutes == pytest.approx(96.0)
    assert p90 == pytest.approx(round(90 * 2 / 96, 2))
