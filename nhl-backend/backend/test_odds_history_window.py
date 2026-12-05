"""The price-history refresh must look back from NOW (2026-11-18).

The 2026-11-17 NHL run enumerated its window from the cursor, which sits at
the furthest scheduled round (94 = Dec 31), so the walk began in December and
every November round was skipped: 3 price requests, +3 new, 0 moved, and the
11 games dated that night kept an 11:09Z morning capture.
"""
from __future__ import annotations

import warnings

import pandas as pd

import odds_history as oh


def _m(mid, date):
    return {"SIMatchID": mid,
            "MatchData": {"Date": date, "HomeTeam": {"Abv": "H"},
                          "AwayTeam": {"Abv": "A"}}}


def test_the_lookback_trails_now_not_the_furthest_scheduled_round(monkeypatch):
    rounds = {
        10: [_m("oct", "2026-10-10T00:00:00Z")],
        50: [_m("nov", "2026-11-10T00:00:00Z")],
        94: [_m("dec", "2026-12-31T23:00:00Z")],
    }
    monkeypatch.setattr(oh, "matches_for",
                        lambda season, rnd: rounds.get(rnd, []))
    monkeypatch.setattr(oh, "_now",
                        lambda: pd.Timestamp("2026-11-18T00:00:00Z"))
    monkeypatch.setattr(oh, "EMPTY_LIMIT", 200)
    games, last = oh.enumerate_recent(2026, 94, 30)
    ids = {g["match_id"] for g in games}
    assert "nov" in ids          # inside the 30-day lookback
    assert "dec" in ids          # still scheduled
    assert "oct" not in ids      # outside it
    assert last == 94


def test_missing_unstamped_and_pre_game_rows_all_get_requested():
    now = pd.Timestamp("2026-11-18T00:00:00Z")
    base = pd.DataFrame({
        "match_id": ["known_today", "closing", "unstamped"],
        "fetched_utc": ["2026-11-17T12:00:00Z", "2026-11-10T23:00:00Z", None]})
    games = [
        {"match_id": "known_today", "date": "2026-11-18T23:00:00Z"},
        {"match_id": "closing", "date": "2026-11-10T00:00:00Z"},
        {"match_id": "unstamped", "date": "2026-11-10T00:00:00Z"},
        {"match_id": "missing", "date": "2026-11-10T00:00:00Z"},
    ]
    got = {g["match_id"] for g in oh.plan_fetch(games, base, now, 3)}
    # A row with no capture stamp is not a proven closing line, even when it
    # is older than the re-price window; the stamped closing row is left.
    assert got == {"known_today", "unstamped", "missing"}


def test_a_stale_cursor_season_rolls_forward(monkeypatch, tmp_path):
    """SI numbers a season by the year it starts; a 2025 cursor must not
    freeze a 2026 refresh on last season (NHL lacked this guard)."""
    seen = {}
    monkeypatch.setattr(oh, "_read_cursor", lambda: (2025, 80))
    monkeypatch.setattr(oh, "_now",
                        lambda: pd.Timestamp("2026-10-05T00:00:00Z"))
    monkeypatch.setattr(oh, "OUT", tmp_path / "history.csv")
    pd.DataFrame({"match_id": ["old"],
                  "fetched_utc": ["2026-10-01T00:00:00Z"]}).to_csv(
        oh.OUT, index=False)
    monkeypatch.setattr(oh, "LOCK", tmp_path / "no-such.lock")
    monkeypatch.setattr(oh, "_locked", lambda: None)
    monkeypatch.setattr(oh, "_save_cursor", lambda season, rnd: None)

    def fake_enumerate(season, cursor, rounds):
        seen["call"] = (season, cursor)
        return [{"match_id": "x", "season": season, "round": 41,
                 "date": "2026-10-04T00:00:00Z"}], 41

    monkeypatch.setattr(oh, "enumerate_recent", fake_enumerate)
    monkeypatch.setattr(oh, "plan_fetch",
                        lambda games, base, now, days: [])
    out = oh.refresh()
    assert out["ok"] is True
    assert seen["call"] == (2026, 0)


def _stored(mid, prob, stamp):
    return {"match_id": mid, "date": "2026-12-01", "market_p_home": prob,
            "fetched_utc": stamp}


def test_a_refresh_that_replaces_every_row_keeps_the_schema_and_warns_nothing():
    """A routine full refresh touches every stored row (2026-12-04 NBA log:
    5597 rows, 27 moved), which left the merge concatting an empty frame and
    emitting a pandas FutureWarning on every run."""
    base = pd.DataFrame([_stored("1", 0.50, "2026-12-04T00:00:00Z"),
                         _stored("2", 0.60, "2026-12-04T00:00:00Z")])
    new = pd.DataFrame([_stored("1", 0.55, "2026-12-04T01:00:00Z"),
                        _stored("2", 0.62, "2026-12-04T01:00:00Z")])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        merged, added, updated = oh.merge_keep_newest(base, new)
    assert (added, updated) == (0, 2)
    assert merged["market_p_home"].tolist() == [0.55, 0.62]
    assert list(merged.columns) == list(base.columns)


def test_a_pull_that_is_entirely_stale_leaves_the_stored_rows_alone():
    base = pd.DataFrame([_stored("1", 0.50, "2026-12-04T02:00:00Z"),
                         _stored("2", 0.60, "2026-12-04T02:00:00Z")])
    new = pd.DataFrame([_stored("1", 0.99, "2026-12-04T01:00:00Z"),
                        _stored("2", 0.99, "2026-12-04T01:00:00Z")])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        merged, added, updated = oh.merge_keep_newest(base, new)
    assert (added, updated) == (0, 0)
    assert merged["market_p_home"].tolist() == [0.50, 0.60]


def test_a_sparse_refresh_row_keeps_the_stored_ids_and_dtypes():
    """The 2026-12-04 NBA run logged pandas' concat deprecation from this
    merge: a refresh row leaves a column empty (object dtype) against a
    float column in the file. pandas 2 warns and lets the dtype slip, which
    rewrote an integer id column as 2022.0 in the master CSV."""
    base = pd.DataFrame({"match_id": ["1", "2"], "season": [2026, 2026],
                         "round": [5, 6], "home_odds": [1.9, 2.0],
                         "close_odds": [1.85, 1.95],
                         "fetched_utc": ["2026-12-04T00:00:00Z"] * 2})
    new = pd.DataFrame([{"match_id": "3", "season": None, "round": None,
                         "home_odds": 1.87, "close_odds": None,
                         "fetched_utc": "2026-12-04T01:00:00Z"}])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        merged, added, updated = oh.merge_keep_newest(base, new)
    assert (added, updated) == (1, 0)
    assert merged["season"].dropna().tolist() == [2026, 2026]
    assert merged["round"].dropna().tolist() == [5, 6]
    # The refresh row carries no ids, so the master must not turn them into
    # floats and write "2026.0" back for the next reader.
    assert "2026.0" not in merged[["season"]].to_csv(index=False)
    assert str(merged["close_odds"].dtype) == "float64"
    assert merged.loc[merged["match_id"] == "3", "home_odds"].iloc[0] == 1.87


def test_a_partial_pull_still_adds_and_overrides():
    base = pd.DataFrame([_stored("1", 0.50, "2026-12-04T00:00:00Z"),
                         _stored("2", 0.60, "2026-12-04T00:00:00Z")])
    new = pd.DataFrame([_stored("1", 0.55, "2026-12-04T01:00:00Z"),
                        _stored("3", 0.65, "2026-12-04T01:00:00Z")])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        merged, added, updated = oh.merge_keep_newest(base, new)
    assert (added, updated) == (1, 1)
    assert merged.set_index("match_id")["market_p_home"].to_dict() == {
        "1": 0.55, "2": 0.60, "3": 0.65}
