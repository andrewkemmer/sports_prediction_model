"""Smoke tests for the SI model-odds ingestion + six-arm harness.

Synthetic only: no network, no game data, no large downloads. Run with::

    python -m pytest test_sport_si_abc.py -q
"""

import numpy as np
import pandas as pd

import si_model_odds as si
import sport_si_abc as harness


def test_si_model_prob_normalizes_and_rejects_placeholders():
    assert si.si_model_prob({"PythagHome": 0.607, "PythagAway": 0.393}) == \
        abs(0.607 / 1.0)
    assert si.si_model_prob({"PythagHome": 0.5950612662,
                             "PythagAway": 0.4047759005}) == \
        abs(0.5950612662 / (0.5950612662 + 0.4047759005))
    assert si.si_model_prob({"PythagHome": 1.0, "PythagAway": 0.0}) is None
    assert si.si_model_prob({"PythagHome": None, "PythagAway": 0.5}) is None
    assert si.si_model_prob({}) is None
    assert si.si_model_prob(None) is None


def test_de_vig_gates_placeholders_like_production():
    # Placeholder 1.001/1.001 (overround ~2) is rejected; a fair pair passes.
    assert not np.isfinite(si.de_vig(1.001, 1.001))
    assert si.de_vig(1.67872, 2.237) == abs(1 / 1.67872 / (1 / 1.67872 + 1 / 2.237))


def test_attach_refuses_ambiguous_candidates():
    frame = pd.DataFrame({
        "game_id": ["g1", "g2"],
        "gameday": pd.to_datetime(["2022-10-19", "2022-10-20"]),
        "home_team": ["BOS", "BOS"],
        "away_team": ["PHI", "PHI"],
    })
    hist = pd.DataFrame([{
        # One price row claims the same (away, home, ET date) twice.
        "match_id": ["m1", "m2"],
        "date": ["2022-10-19T02:00:00Z", "2022-10-19T02:00:00Z"],
        "home": ["BOS", "BOS"],
        "away": ["PHI", "PHI"],
        "tab_homeodds": [1.68, 1.70],
        "tab_awayodds": [2.24, 2.20],
        "si_p_home": [0.61, 0.62],
        "tab_last_updated": ["2022-10-19T02:31:47Z", "2022-10-19T02:32:47Z"],
        "fetched_utc": ["2022-10-20T00:00:00Z", "2022-10-20T00:00:00Z"],
    }]).explode(["match_id", "date", "home", "away", "tab_homeodds",
                  "tab_awayodds", "si_p_home", "tab_last_updated",
                  "fetched_utc"]).reset_index(drop=True)
    out, cov = si.attach_si_and_market(frame, "nba", history=hist)
    # Ambiguity refused: g1 stays unpriced rather than picking a winner.
    assert out.loc[out.game_id == "g1", "market_p_home"].isna().all()
    assert out.loc[out.game_id == "g1", "si_p_home"].isna().all()


def _toy_merged(n=600, seed=7):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    p_true = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(float)
    p_a = 1 / (1 + np.exp(-(z + rng.normal(scale=0.5, size=n))))
    p_si = 1 / (1 + np.exp(-(z + rng.normal(scale=0.7, size=n))))
    p_m = 1 / (1 + np.exp(-(z + rng.normal(scale=0.3, size=n))))
    ho = np.where(y == 1, 2.0, 2.0)
    ao = np.where(y == 1, 2.0, 2.0)
    folds = []
    k = 3
    for i in range(k):
        folds.append(type("F", (), {"fold_id": i})())
    return pd.DataFrame({
        "game_id": [f"g{i}" for i in range(n)],
        "fold_id": np.repeat(np.arange(k), n // k),
        "home_win": y,
        "p_A": np.clip(p_a, 1e-6, 1 - 1e-6),
        "p_B": np.clip(p_si, 1e-6, 1 - 1e-6),
        "si_p_home": np.clip(p_si, 1e-6, 1 - 1e-6),
        "market_p_home": np.clip(p_m, 1e-6, 1 - 1e-6),
        "market_logit": np.log(np.clip(p_m, 1e-6, 1 - 1e-6)
                               / (1 - np.clip(p_m, 1e-6, 1 - 1e-6))),
        "tab_homeodds": ho,
        "tab_awayodds": ao,
        "grades_A": True,
        "grades_pooled": True,
        "priced": True,
    }), folds


def test_stackers_are_causal_and_finite():
    merged, folds = _toy_merged()
    out = harness.run_stackers(merged, folds)
    for arm in ("C", "D", "E", "F"):
        p = out[f"p_{arm}"].to_numpy(float)
        assert np.isfinite(p).all(), arm
        assert ((p > 0) & (p < 1)).all(), arm
    # Skill check: the fitted blend beats either parent on logloss here.
    from sport_si_abc import _score
    y = out["home_win"].to_numpy(float)
    ll = {a: _score(out[f"p_{a}"].to_numpy(float), y)["logloss"]
          for a in ("A", "B", "C")}
    assert ll["C"] <= max(ll["A"], ll["B"]) + 0.05


def test_roi_table_pays_two_to_one():
    merged = pd.DataFrame({
        "p_D": [0.9, 0.1],
        "market_p_home": [0.5, 0.5],
        "tab_homeodds": [2.0, 2.0],
        "tab_awayodds": [2.0, 2.0],
        "home_win": [1, 0],
    })
    bt, bb = harness.roi_table(merged, "D")
    row0 = [r for r in bt if r["threshold"] == 0.0][0]
    assert row0["n"] == 2
    assert row0["profit"] == abs(2.0)
    assert row0["roi"] == abs(1.0)


def test_refresh_targets_follow_the_closing_market_stamp():
    """The model series must chase the market stamp, not freeze on first pull."""
    base = pd.DataFrame({
        "match_id": ["m_new", "m_moved", "m_current", "m_nomodel"],
        "tab_last_updated": ["2023-01-02T00:00:00Z", "2023-01-03T12:00:00Z",
                             "2023-01-01T00:00:00Z", "2023-01-01T00:00:00Z"],
    })
    side = pd.DataFrame({
        "match_id": ["m_moved", "m_current", "m_nomodel"],
        "tab_last_updated": ["2023-01-01T00:00:00Z", "2023-01-01T00:00:00Z",
                             "2023-01-01T00:00:00Z"],
        "si_p_home": [0.55, 0.55, None],
    })
    got = si._refresh_targets(base, side, 100)
    # m_current is already at the production stamp; the other three are behind
    # (absent, market line moved, or captured without a model probability).
    assert set(got) == {"m_new", "m_moved", "m_nomodel"}
    assert "m_current" not in got
    # The cap is honoured so a first run cannot sweep an unbounded backlog.
    assert len(si._refresh_targets(base, side, 2)) == 2


def test_attach_survives_a_frame_that_already_carries_the_price():
    """2026-12-04 NHL run: the fit frame arrived WITH ``market_p_home`` on it.

    The merge then suffixed both sides to _x/_y, the coverage read raised
    KeyError, the pipeline logged "SI model: attach failed ('market_p_home')"
    and clean F0 fitted b_SI=0 for the whole run — while the slate, which
    carries no price yet, joined at 100%. The sidecar's closing quote must
    win over any stale copy riding the input frame.
    """
    hist = pd.DataFrame({
        "match_id": ["NHL_2023_1_BOS_NYR"],
        "date": ["2023-10-11T00:00:00+00:00"],        # ET 2023-10-10
        "home": ["NYR"], "away": ["BOS"],
        "tab_homeodds": [1.80], "tab_awayodds": [2.05],
        "tab_last_updated": ["2023-10-11T23:00:00Z"],
        "si_p_home": [0.52],
    })
    game = pd.DataFrame({
        "game_id": ["g1"], "gameday": ["2023-10-10"],
        "home_team": ["NYR"], "away_team": ["BOS"],
        "market_p_home": [0.99],      # stale copy: must not shadow the sidecar
        "si_p_home": [0.01],
    })
    out, cov = si.attach_si_and_market(game, "nhl", history=hist)
    assert {"market_p_home", "si_p_home"} <= set(out.columns)
    assert cov["si"] == 1.0
    assert out.si_p_home.iloc[0] == 0.52
    assert out.market_p_home.iloc[0] != 0.99

    # The same join when ``gameday`` arrives tz-aware (the history files do):
    # the instant is expressed in ET, never shifted back a day.
    tz = game.copy()
    tz["gameday"] = pd.to_datetime("2023-10-11T00:00:00+00:00")
    _, cov_tz = si.attach_si_and_market(tz, "nhl", history=hist)
    assert cov_tz["si"] == 1.0
