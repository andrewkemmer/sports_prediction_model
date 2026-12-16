"""Offline run-engine contract tests.

Run with: python mlb-backend/backend/test_run_engine_contract.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from datetime import date

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import distributions as re
import data_ingestion as ingestion
from data_ingestion import build_upcoming_slate
from results import _attach_slate_lineup_keys, _count_evening_games


def _market_row(**overrides):
    row = {
        "game_pk": [101], "game_date": ["2026-09-18"],
        "home_expected_runs": [4.0], "away_expected_runs": [4.2],
    }
    row.update({k: [v] for k, v in overrides.items()})
    return pd.DataFrame(row)


def _espn_event(event_id: str, timestamp: str, home: str = "NYY",
                away: str = "BOS") -> dict:
    """Minimal ESPN event shape for ET/UTC schedule boundary tests."""
    return {
        "id": event_id,
        "date": timestamp,
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": home}, "score": "0"},
                {"homeAway": "away", "team": {"abbreviation": away}, "score": "0"},
            ],
            "status": {"type": {"state": "pre", "detail": "Scheduled"}},
            "venue": {"fullName": "Test Park"},
        }],
    }


def test_contract_rejects_lambda_mismatch():
    oof = _market_row()
    markets = _market_row(home_expected_runs=4.1)
    result = re.build_artifact_contract(oof, markets)
    assert result["alignment_status"] == "misaligned"
    assert result["max_abs_home_expected_runs_diff"] == 0.1


def test_contract_rejects_date_mismatch():
    oof = _market_row()
    markets = _market_row(game_date="2026-09-19")
    result = re.build_artifact_contract(oof, markets)
    assert result["alignment_status"] == "misaligned"
    assert result["date_mismatch_rows"] == 1


def test_contract_accepts_post_edge_state():
    oof = _market_row()
    markets = _market_row(kind="oof")
    result = re.build_artifact_contract(oof, markets)
    assert result["alignment_status"] == "aligned"
    assert result["oof_rows"] == result["market_oof_rows"] == 1


def test_contract_rejects_duplicate_keys():
    oof = pd.concat([_market_row(), _market_row()], ignore_index=True)
    markets = _market_row(kind="oof")
    result = re.build_artifact_contract(oof, markets)
    assert result["alignment_status"] == "misaligned"
    assert result["duplicate_oof_keys"] == 1


def test_team_identity_is_persisted_in_oof_market_frame():
    # The market constructor's OOF frame must retain the same identity fields
    # used by the history dashboard; this prevents — @ — when the feature
    # snapshot lags the market artifact.
    assert "game_id" in re.MARKET_COLUMNS_V3
    assert "home_team" in re.MARKET_COLUMNS_V3
    assert "away_team" in re.MARKET_COLUMNS_V3


def test_upcoming_slate_carries_adopted_exp2_sources_pit_safely():
    """The adopted exp2 features must not disappear on the upcoming slate."""
    row = {
        "game_date": "2026-09-20", "start_time_utc": "2026-09-20T18:00:00",
        "game_id": "20260920_AWAY@HOME", "home_team": "HOME", "away_team": "AWAY",
        "home_win": 1.0, "home_score": 5, "away_score": 3,
        "home_starter_id": 101, "away_starter_id": 202,
        "sp_k9_home": 8.0, "sp_k9_away": 7.0,
        "team_k_rate_30g_home": 0.22, "team_k_rate_30g_away": 0.25,
        "opp_lefty_share_home": 0.40, "opp_lefty_share_away": 0.60,
        "sp_k_pct_fb_vs_l_home": 0.22, "sp_k_pct_fb_vs_l_away": 0.21,
        "sp_k_pct_fb_vs_r_home": 0.24, "sp_k_pct_fb_vs_r_away": 0.23,
        "team_k_pct_fb_vs_l_home": 0.19, "team_k_pct_fb_vs_l_away": 0.20,
        "team_k_pct_fb_vs_r_home": 0.21, "team_k_pct_fb_vs_r_away": 0.22,
        "league_k_pct": 0.23, "league_k_pct_fb_vs_l": 0.20,
        "league_k_pct_fb_vs_r": 0.21,
    }
    for cat, offset in (("fastball", 0.00), ("breaking", 0.02), ("offspeed", 0.04)):
        row[f"sp_k_pct_cat_{cat}_home"] = 0.22 + offset
        row[f"sp_k_pct_cat_{cat}_away"] = 0.21 + offset
        row[f"sp_xwoba_cat_{cat}_home"] = 0.31 + offset
        row[f"sp_xwoba_cat_{cat}_away"] = 0.30 + offset
        row[f"sp_usage_cat_{cat}_home"] = 0.50
        row[f"sp_usage_cat_{cat}_away"] = 0.50
        row[f"team_k_pct_cat_{cat}_home"] = 0.28 + offset
        row[f"team_k_pct_cat_{cat}_away"] = 0.26 + offset
        row[f"team_xwoba_cat_{cat}_home"] = 0.32 + offset
        row[f"team_xwoba_cat_{cat}_away"] = 0.30 + offset
        row[f"league_k_pct_cat_{cat}"] = 0.23 + offset / 2
        row[f"league_xwoba_cat_{cat}"] = 0.31 + offset / 2

    history = pd.DataFrame([row])
    history["game_date"] = pd.to_datetime(history["game_date"])
    history["start_time_utc"] = pd.to_datetime(history["start_time_utc"])
    schedule = pd.DataFrame([{
        "game_id": "20260921_AWAY@HOME", "game_date": "2026-09-21",
        "start_time_utc": "2026-09-21T18:00:00", "home_team": "HOME",
        "away_team": "AWAY", "venue": "Test Park", "sp_id_home": 101,
        "sp_id_away": 202, "sp_name_home": "Home Starter",
        "sp_name_away": "Away Starter",
    }])
    schedule["game_date"] = pd.to_datetime(schedule["game_date"])
    schedule["start_time_utc"] = pd.to_datetime(schedule["start_time_utc"])
    slate = build_upcoming_slate(history, date(2026, 9, 21), schedule_df=schedule)

    assert len(slate) == 1
    # Sources are carried from the prior game and are not lost because the
    # target-date row has no completed-game data.
    assert slate.loc[0, "league_k_pct"] == 0.23
    assert pd.notna(slate.loc[0, "team_k_pct_cat_fastball_home"])
    assert pd.notna(slate.loc[0, "sp_k_pct_cat_fastball_home"])

    from features import add_exp2_features, EXP2_CANDIDATE_COLS
    enriched = add_exp2_features(slate)
    assert enriched[EXP2_CANDIDATE_COLS].notna().any(axis=1).all()


def test_upcoming_slate_tbd_away_pitcher_ships_nan_not_zero():
    """An unannounced away probable (TBD) must leave the away-side SP and
    exp2 features NaN — never fabricated 0, never a crash, and the home
    side still resolves (the 2026-09-29 shape: 2 home starters announced,
    all 4 away TBD). Silence here is how that run hid inside a green log;
    build_upcoming_slate now also WARNs per unresolved slot."""
    row = {
        "game_date": "2026-09-20", "start_time_utc": "2026-09-20T18:00:00",
        "game_id": "20260920_AWAY@HOME", "home_team": "HOME", "away_team": "AWAY",
        "home_win": 1.0, "home_score": 5, "away_score": 3,
        "home_starter_id": 101, "away_starter_id": 202,
        "sp_k9_home": 8.0, "sp_k9_away": 7.0,
        "team_k_rate_30g_home": 0.22, "team_k_rate_30g_away": 0.25,
        "league_k_pct": 0.23,
    }
    for cat in ("fastball", "breaking", "offspeed"):
        row[f"sp_k_pct_cat_{cat}_home"] = 0.22
        row[f"sp_k_pct_cat_{cat}_away"] = 0.21
        row[f"sp_usage_cat_{cat}_home"] = 0.50
        row[f"sp_usage_cat_{cat}_away"] = 0.50
        row[f"league_k_pct_cat_{cat}"] = 0.23
    history = pd.DataFrame([row])
    history["game_date"] = pd.to_datetime(history["game_date"])
    history["start_time_utc"] = pd.to_datetime(history["start_time_utc"])
    schedule = pd.DataFrame([{
        "game_id": "20260921_AWAY@HOME", "game_date": "2026-09-21",
        "start_time_utc": "2026-09-21T18:00:00", "home_team": "HOME",
        "away_team": "AWAY", "venue": "Test Park",
        "sp_id_home": 101, "sp_name_home": "Home Starter",
        # Away starter never announced: no id, placeholder name.
        "sp_id_away": np.nan, "sp_name_away": "TBD",
    }])
    schedule["game_date"] = pd.to_datetime(schedule["game_date"])
    schedule["start_time_utc"] = pd.to_datetime(schedule["start_time_utc"])

    slate = build_upcoming_slate(history, date(2026, 9, 21), schedule_df=schedule)
    assert len(slate) == 1
    assert slate.loc[0, "sp_name_away"] == "TBD"
    # Away side carries NO pitcher state; home side carries its own.
    assert pd.isna(slate.loc[0, "sp_k9_away"])
    assert slate.loc[0, "sp_k9_home"] == 8.0

    from features import add_exp2_features
    enriched = add_exp2_features(slate)
    # Home-side half computes; away-side half and the diff propagate NaN.
    assert pd.notna(enriched.loc[0, "exp2_centered_k_home"])
    assert pd.isna(enriched.loc[0, "exp2_centered_k_away"])
    assert pd.isna(enriched.loc[0, "exp2_centered_k_diff"])


def test_slate_lineup_keys_are_carried_before_feature_join():
    """StatsAPI lineup identities must reach the slate feature join."""
    slate = pd.DataFrame({"game_id": ["g1", "g2"],
                          "home_team": ["HOME", "HOME2"]})
    lineup_rows = pd.DataFrame({"game_pk": [101, pd.NA],
                                "home_order": [[], None],
                                "away_order": [[], None]})
    out = _attach_slate_lineup_keys(slate, lineup_rows)
    assert list(out["game_pk"].astype("Int64")) == [101, pd.NA]
    assert "game_pk" not in slate.columns


def test_posted_lineup_smoke_populates_all_six_deltas():
    """A posted lineup with a resolved game_pk must enrich every delta."""
    import features
    from features import LINEUP_DELTA_COLS, add_lineup_delta_features

    day = pd.Timestamp("2026-09-21")
    features._lineup_cache.clear()
    features._lineup_cache.update({
        "lineups": pd.DataFrame(),
        "batter": pd.DataFrame({
            "season": [2026] * 4,
            "game_date": [day] * 4,
            "batter": [1, 2, 3, 4],
            "sd_woba": [0.34, 0.35, 0.36, 0.37],
            "prior_pa": [100] * 4,
        }),
        "team": pd.DataFrame({
            "season": [2026] * 2,
            "game_date": [day] * 2,
            "team": ["HOME", "AWAY"],
            "sd_woba": [0.32, 0.33],
            "top3_woba": [0.35, 0.36],
            "top5_ids": ["[1, 2, 3]", "[2, 3, 4]"],
        }),
    })
    try:
        slate = pd.DataFrame({
            "game_pk": pd.Series([101], dtype="Int64"),
            "game_date": [day],
            "home_team": ["HOME"],
            "away_team": ["AWAY"],
        })
        lineups = pd.DataFrame({
            "game_pk": [101],
            "home_order": [[1, 2]],
            "away_order": [[3, 4]],
        })
        out = add_lineup_delta_features(slate, lineups_override=lineups)
        assert out[LINEUP_DELTA_COLS].notna().all().all()
    finally:
        features._lineup_cache.clear()


def test_lineup_override_with_unresolved_pk_joins_without_crash():
    """Regression (2026-09-22): a lineup override keyed by a MIXED int/NA
    game_pk lands as object dtype, and pandas refuses the object-vs-Int64
    key merge with a hard ValueError — killing the entire slate build so
    zero dated artifacts shipped for the day. The enrichment must coerce
    the key and join cleanly: resolved games enrich, unresolved games ship
    NaN instead of crashing."""
    import features
    from features import LINEUP_DELTA_COLS, add_lineup_delta_features

    day = pd.Timestamp("2026-09-22")
    features._lineup_cache.clear()
    features._lineup_cache.update({
        "lineups": pd.DataFrame(),
        "batter": pd.DataFrame({
            "season": [2026] * 4,
            "game_date": [day] * 4,
            "batter": [1, 2, 3, 4],
            "sd_woba": [0.34, 0.35, 0.36, 0.37],
            "prior_pa": [100] * 4,
        }),
        "team": pd.DataFrame({
            "season": [2026] * 2,
            "game_date": [day] * 2,
            "team": ["HOME", "AWAY"],
            "sd_woba": [0.32, 0.33],
            "top3_woba": [0.35, 0.36],
            "top5_ids": ["[1, 2, 3]", "[2, 3, 4]"],
        }),
    })
    try:
        slate = pd.DataFrame({
            "game_pk": pd.Series([101, 102], dtype="Int64"),
            "game_date": [day, day],
            "home_team": ["HOME", "AWAY"],
            "away_team": ["AWAY", "HOME"],
        })
        # The exact production shape from _fetch_slate_lineups: one resolved
        # int mixed with one pd.NA — a bare DataFrame of this is object dtype.
        lineups = pd.DataFrame([
            {"game_pk": 101, "home_order": [1, 2], "away_order": [3, 4]},
            {"game_pk": pd.NA, "home_order": None, "away_order": None},
        ])
        assert lineups["game_pk"].dtype == object
        out = add_lineup_delta_features(slate, lineups_override=lineups)
        # Resolved game fully enriched from the posted order (team sd-wOBA
        # 0.32/0.33, batters 0.34/0.35 and 0.36/0.37). Unresolved game falls
        # to the team-baseline fallback and is NULLed downstream by the
        # slate's posted-lineup mask — the contract here is only: NO CRASH
        # on the mixed int/NA object-dtype key.
        assert abs(out.loc[0, "lineup_actual_woba_delta_home"] - 0.025) < 1e-9
        assert abs(out.loc[0, "lineup_actual_woba_delta_away"] - 0.035) < 1e-9
        assert len(out) == 2
    finally:
        features._lineup_cache.clear()


def test_et_schedule_probe_includes_next_utc_rollover():
    """An ET slate includes its 00:00Z game but not the next ET day."""
    target = date(2026, 9, 29)
    calls: list[date] = []

    def fake_scoreboard(query_date):
        calls.append(query_date)
        if query_date == target:
            return [_espn_event("target", "2026-09-29T23:00:00Z", "NYY", "BOS")]
        if query_date == date(2026, 9, 30):
            return [
                _espn_event("rollover", "2026-09-30T00:00:00Z", "TOR", "BOS"),
                _espn_event("next-et", "2026-09-30T04:00:00Z", "SEA", "TOR"),
            ]
        return []

    with patch.object(ingestion, "_fetch_espn_scoreboard", side_effect=fake_scoreboard), \
         patch.object(ingestion, "_fetch_statsapi_pitchers", return_value={}):
        schedule = ingestion.load_espn_schedule(target)

    assert calls == [target, date(2026, 9, 30)]
    assert set(schedule["game_id"]) == {
        "20260929_BOS@NYY", "20260929_BOS@TOR",
    }
    rollover = schedule[schedule["game_id"] == "20260929_BOS@TOR"].iloc[0]
    assert pd.Timestamp(rollover["start_time_utc"]).tz_convert(
        "America/New_York").strftime("%Y-%m-%d %H:%M") == "2026-09-29 20:00"
    assert _count_evening_games(schedule) == 2
    assert "20260930_TOR@SEA" not in set(schedule["game_id"])


def test_run_line_opposite_tail_is_not_home_dog_tail():
    # A deterministic draw matrix is unnecessary here: the two output arrays
    # have separate contracts and are populated independently by the MC path.
    assert "p_rl_1_5_away_favorite" == re.rl_col(1.5, "away_favorite")
    assert "p_rl_1_5_home_dog" == re.rl_col(1.5, "home_dog")
    assert "p_rl_1_5_away_favorite" in re.MARKET_COLUMNS_V3



class _LogRecorder:
    """Zero-dep logger stand-in so the contract runner can assert warnings."""
    def __init__(self):
        self.messages = []

    def warning(self, msg, *args, **kwargs):
        self.messages.append(msg % args if args else str(msg))

    def info(self, msg, *args, **kwargs):
        pass


def _invariant_board():
    return pd.DataFrame({
        "game_id": ["20260928_NYY@BOS", "20260928_LAD@SF",
                    "20260925_CHC@BOS_2", "20260926_TB@PHI", "20260927_SEA@TOR"],
        "game_date": ["2026-09-28", "2026-09-28", "2026-09-25",
                      "2026-09-26", "garbage"],
        "home_team": ["BOS", "SF", "BOS", "PHI", "TOR"],
        "away_team": ["NYY", "LAD", "CHC", "TB", "SEA"],
    })


def test_board_date_invariant_drops_foreign_and_unparseable_rows():
    """The 2026-09-28 regression contract: a board is EXACTLY its date.

    Rows dated otherwise (the recycled finals from 0925/0926 that shipped
    under a September 28 header) and rows whose game_date cannot be parsed
    must all be dropped, with a loud warning; same-date rows survive.
    """
    board = _invariant_board()
    rec = _LogRecorder()
    with patch.object(ingestion, "logger", rec):
        out = ingestion.enforce_board_date_invariant(board, date(2026, 9, 28))
    assert list(out["game_id"]) == ["20260928_NYY@BOS", "20260928_LAD@SF"]
    assert out is not board  # filtered result is a defensive copy
    assert len(rec.messages) == 1
    assert "2026-09-25" in rec.messages[0]
    assert "2026-09-26" in rec.messages[0]


def test_board_date_invariant_keeps_clean_board_and_empty_boards():
    """A fully same-date board passes through unfiltered; empty frames and
    frames without a game_date column are returned unchanged (an empty
    frame in, honest empty board out)."""
    board = _invariant_board()
    same_date = board.iloc[[0, 1]].reset_index(drop=True)
    rec = _LogRecorder()
    with patch.object(ingestion, "logger", rec):
        out = ingestion.enforce_board_date_invariant(same_date, date(2026, 9, 28))
    assert len(out) == 2
    assert rec.messages == []

    empty = pd.DataFrame(columns=["game_id", "game_date"])
    assert ingestion.enforce_board_date_invariant(empty, date(2026, 9, 28)).empty
    no_date_col = pd.DataFrame({"game_id": ["x"]})
    assert list(ingestion.enforce_board_date_invariant(
        no_date_col, date(2026, 9, 28))["game_id"]) == ["x"]


def _slate_history_row():
    row = {
        "game_date": "2026-09-20", "start_time_utc": "2026-09-20T18:00:00",
        "game_id": "20260920_AWAY@HOME", "home_team": "HOME", "away_team": "AWAY",
        "home_win": 1.0, "home_score": 5, "away_score": 3,
        "home_starter_id": 101, "away_starter_id": 202,
        "sp_k9_home": 8.0, "sp_k9_away": 7.0,
        "team_k_rate_30g_home": 0.22, "team_k_rate_30g_away": 0.25,
        "league_k_pct": 0.23,
    }
    for cat in ("fastball", "breaking", "offspeed"):
        row[f"sp_k_pct_cat_{cat}_home"] = 0.22
        row[f"sp_k_pct_cat_{cat}_away"] = 0.21
        row[f"sp_usage_cat_{cat}_home"] = 0.50
        row[f"sp_usage_cat_{cat}_away"] = 0.50
        row[f"league_k_pct_cat_{cat}"] = 0.23
    history = pd.DataFrame([row])
    history["game_date"] = pd.to_datetime(history["game_date"])
    history["start_time_utc"] = pd.to_datetime(history["start_time_utc"])
    return history


def test_upcoming_slate_rejects_foreign_date_schedule_rows():
    """Defense in depth for the 2026-09-28 regression: a schedule source
    that walks back to earlier dates must not let decided games masquerade
    as the target-date slate. Only target-date rows survive into features."""
    history = _slate_history_row()
    schedule = pd.DataFrame([
        {"game_id": "20260927_BOS@NYY", "game_date": "2026-09-27",
         "start_time_utc": "2026-09-27T23:00:00", "home_team": "NYY",
         "away_team": "BOS", "venue": "Test Park",
         "sp_id_home": 101, "sp_name_home": "Home Starter",
         "sp_id_away": np.nan, "sp_name_away": "TBD"},
        {"game_id": "20260925_CHC@BOS_2", "game_date": "2026-09-25",
         "start_time_utc": "2026-09-25T17:00:00", "home_team": "BOS",
         "away_team": "CHC", "venue": "Fenway Park",
         "sp_id_home": 303, "sp_name_home": "Decided Starter",
         "sp_id_away": 404, "sp_name_away": "Other Starter"},
    ])
    schedule["game_date"] = pd.to_datetime(schedule["game_date"])
    schedule["start_time_utc"] = pd.to_datetime(schedule["start_time_utc"])

    rec = _LogRecorder()
    with patch.object(ingestion, "logger", rec):
        slate = build_upcoming_slate(history, date(2026, 9, 27),
                                     schedule_df=schedule)
    assert len(slate) == 1
    assert slate.iloc[0]["game_id"] == "20260927_BOS@NYY"
    assert "20260925_CHC@BOS_2" not in set(slate["game_id"])
    assert any("board-date invariant" in m for m in rec.messages)


def test_upcoming_slate_all_foreign_dates_ships_honest_empty_slate():
    """The off-day shape that produced the polluted board: when nothing is
    scheduled (or the schedule source only offers other dates), the slate
    is EMPTY -- never yesterday's finals re-dated as today."""
    history = _slate_history_row()
    schedule = pd.DataFrame([
        {"game_id": "20260925_CHC@BOS_2", "game_date": "2026-09-25",
         "start_time_utc": "2026-09-25T17:00:00", "home_team": "BOS",
         "away_team": "CHC", "venue": "Fenway Park",
         "sp_id_home": 303, "sp_name_home": "A", "sp_id_away": 404,
         "sp_name_away": "B"},
    ])
    schedule["game_date"] = pd.to_datetime(schedule["game_date"])
    schedule["start_time_utc"] = pd.to_datetime(schedule["start_time_utc"])

    slate = build_upcoming_slate(history, date(2026, 9, 28),
                                 schedule_df=schedule)
    assert slate.empty



def test_xgboost_params_pin_scenario_b_and_causal_priors():
    """Pin the 2026-12-14 scenario-B adoption: the tree members ship the
    full R-sides retune block (30 Optuna trials on folds[:-4] x seeds
    42/43/44, tree count included) on the sides-only tree view, replacing
    the depth-2 / lr 0.055 block and the 364-tree d4/15-leaf LGBM block.
    The causal round machinery is unchanged: the walk's shipped model is
    still the prior-fold transfer FLOORED at the static budget, and the
    tuned XGB n_estimators 1492 is the PROBE CEILING, not a fixed budget.
    A silent retune that flips any tuned axis or the round priors must
    fail here and re-run the paired tune plus the sealed window."""
    import config
    assert config.XGBOOST_PARAMS["grow_policy"] == "depthwise"
    assert config.XGBOOST_PARAMS["max_depth"] == 3
    assert config.XGBOOST_PARAMS["min_child_weight"] == 3.990478826621512
    assert config.XGBOOST_PARAMS["subsample"] == 0.6533399488748322
    assert config.XGBOOST_PARAMS["gamma"] == 4.2829180003681
    assert config.XGBOOST_PARAMS["learning_rate"] == 0.018067658547163648
    assert config.XGBOOST_PARAMS["colsample_bytree"] == 0.3836809755877187
    assert config.XGBOOST_PARAMS["colsample_bylevel"] == 0.30841295729689144
    assert config.XGBOOST_PARAMS["colsample_bynode"] == 0.8082049497985843
    assert config.XGBOOST_PARAMS["max_bin"] == 192
    assert config.XGBOOST_PARAMS["reg_lambda"] == 0.040883495540527955
    assert config.XGBOOST_PARAMS["reg_alpha"] == 0.0020656477615240564
    assert "n_estimators" not in config.XGBOOST_PARAMS
    assert config.LIGHTGBM_PARAMS["n_estimators"] == 233
    assert config.LIGHTGBM_PARAMS["max_depth"] == 5
    assert config.LIGHTGBM_PARAMS["num_leaves"] == 100
    assert config.LIGHTGBM_PARAMS["min_child_samples"] == 115
    assert config.LIGHTGBM_PARAMS["feature_fraction_bynode"] == 0.6380544589012792
    assert config.LIGHTGBM_PARAMS["reg_lambda"] == 0.20141270477343562
    assert config.LIGHTGBM_PARAMS["reg_alpha"] == 7.755932594826125e-05
    assert config.XGBOOST_FOLD0_ROUNDS == 150
    assert config.XGBOOST_REFIT_ROUNDS == 150
    assert config.XGBOOST_FOLD_ROUNDS == 1492
    assert config.XGBOOST_EARLY_STOP == 20


def test_moneyline_tree_route_xgb_sides_lgb_full():
    """Scenarios B/E contract: XGBoost drops every ``*_diff`` whose ``_home``
    and ``_away`` halves are both in the active contract, while LightGBM
    keeps the full active numeric view. The elastic net keeps its diff-only
    positional slice (built from the active width and never passing the
    tree filter)."""
    import config
    import training

    assert config.MONEYLINE_TREE_SIDES_ONLY is True
    assert config.MONEYLINE_LGB_FULL_TREE is True
    active = training.active_moneyline_feature_cols()
    tree = training._tree_feature_cols("xgboost")
    lgb = training._tree_feature_cols("lightgbm")
    a = set(active)
    expected_drop = {c for c in active
                     if c.endswith("_diff")
                     and f"{c[:-5]}_home" in a
                     and f"{c[:-5]}_away" in a}
    assert set(active) - set(tree) == expected_drop
    # Fixture pin for the 2026-12-14 contract: 33 twin diffs drop, and the
    # four diffs with no side twin stay in the XGBoost tree view.
    assert len(expected_drop) == 33
    assert [c for c in tree if c.endswith("_diff")] == [
        "net_rating_diff", "sp_fbvelo_diff", "travel_fatigue_diff",
        "closer_availability_diff"]
    # Every raw per-side level the dropped diffs replace is still there.
    for twin in ("off_rating_diff", "sp_k9_diff", "woba_30g_diff"):
        if twin in expected_drop:
            assert f"{twin[:-5]}_home" in tree
            assert f"{twin[:-5]}_away" in tree
    # Scenario E (2026-12-16): LightGBM keeps every active numeric column.
    assert lgb == active
    assert expected_drop <= set(lgb)
    assert training._tree_column_indices("lightgbm") == list(range(len(active)))
    # Elastic net routing is untouched: a real subset of the active width.
    en_cols = training._logistic_feature_cols()
    assert set(en_cols) <= set(active)
    assert len(en_cols) == len(active) - len(set(active) & set(training.RAW_PER_SIDE_COLS))


def test_determinism_blueprint_params_pinned():
    """2026-10-08 full-tune blueprint: full multi-threaded training that
    is bit-reproducible run-to-run — never n_jobs=1/num_threads=1.
    Pins both member blocks and the intentional ABSENCE of
    deterministic_histogram (removed upstream in xgboost 3.x; carrying
    it only emits a 'not used' warning on every production fit)."""
    import config

    # XGBoost: explicit hist, all cores, fixed seed, no dead keys.
    assert config.XGBOOST_PARAMS["tree_method"] == "hist"
    assert config.XGBOOST_PARAMS["n_jobs"] == -1
    assert config.XGBOOST_PARAMS["random_state"] == config.RANDOM_SEED
    assert "deterministic_histogram" not in config.XGBOOST_PARAMS

    # LightGBM: deterministic builder, explicit col-wise arm (many
    # features), all threads, fixed seed, no row-wise flip-flop.
    assert config.LIGHTGBM_PARAMS["deterministic"] is True
    assert config.LIGHTGBM_PARAMS["force_col_wise"] is True
    assert "force_row_wise" not in config.LIGHTGBM_PARAMS
    assert config.LIGHTGBM_PARAMS["num_threads"] == -1
    assert config.LIGHTGBM_PARAMS["random_state"] == config.RANDOM_SEED


def test_members_fit_bit_identically_across_repeated_runs():
    """The blueprint's actual acceptance test: two consecutive fits of
    BOTH tree members at full thread count return byte-identical
    probabilities (synthetic frame, ~1s). If a future param change
    (threads, builder, seed handling) breaks reproducibility, this fails
    before a production walk does."""
    import config
    import numpy as np
    import pandas as pd
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(800, 12)),
                     columns=[f"f{i}" for i in range(12)])
    X[X < -1.5] = np.nan  # NaN routing must stay deterministic too
    y = (rng.random(800) > 0.5).astype(int)

    def _xgb():
        return XGBClassifier(**config.XGBOOST_PARAMS,
                             n_estimators=30).fit(X, y).predict_proba(X)[:, 1]

    def _lgb():
        p = {k: v for k, v in config.LIGHTGBM_PARAMS.items()
             if k != "n_estimators"}
        return LGBMClassifier(**p, n_estimators=30).fit(
            X, y).predict_proba(X)[:, 1]

    assert np.array_equal(_xgb(), _xgb()), "XGBoost run-to-run mismatch"
    assert np.array_equal(_lgb(), _lgb()), "LightGBM run-to-run mismatch"


def test_causal_xgb_rounds_prior_median_rule():
    """2026-09-30 PIT remediation: a fold's SHIPPED XGBoost round count is
    the median of PRIOR folds' measured best iterations — never the fold's
    own val-window early-stop result."""
    from training import _causal_xgb_rounds
    # no measurements -> fold-0 static prior
    assert _causal_xgb_rounds([]) == 150
    # odd count -> middle element
    assert _causal_xgb_rounds([30, 50, 90]) == 50
    # even count -> midpoint of the two central elements
    assert _causal_xgb_rounds([30, 50, 70, 90]) == 60
    # degenerate entries (0/None-ish) are ignored, not allowed to skew
    assert _causal_xgb_rounds([0, 40, 60]) == 50
    # all-degenerate falls back to the refit prior
    assert _causal_xgb_rounds([0]) == 150
    # the measurement list must exist and be clearable (walk-start reset)
    import training
    assert hasattr(training, "_LAST_XGB_BEST_ROUNDS")
    training._LAST_XGB_BEST_ROUNDS.clear()


def test_causal_xgb_rounds_fold_semantics():
    """Fold k consumes measurements strictly BEFORE k (the [:-1] slice at
    the trainer's call site); a refit consumes all of them."""
    from training import _causal_xgb_rounds
    meas = [44, 46, 52, 58]
    # fold 0 ships the prior, fold 1 sees [44], fold 3 sees [44,46,52]...
    assert _causal_xgb_rounds(meas[:0]) == 150
    assert _causal_xgb_rounds(meas[:1]) == 44
    assert _causal_xgb_rounds(meas[:2]) == 45
    assert _causal_xgb_rounds(meas[:3]) == 46
    # the deployed refit ships at the all-measurement median
    assert _causal_xgb_rounds(meas) == 49


# The 2026-10-05 production walk's measured XGBoost probe best iterations
# (fold order, 83 folds). Under the incumbent UNFLOORED transfer these
# shipped folds at 4/6/9/11/13/23... rounds and the refit at the
# 30-round all-median — the underfit behind the member's 0.0% earned
# blend weight (model_version_history 2026-10-05).
_PROD_XGB_PROBE_BESTS_20261005 = [
    4, 9, 13, 34, 45, 36, 131, 29, 1, 2, 4, 74, 52, 61, 27, 26, 67, 58,
    13, 41, 106, 13, 24, 43, 74, 37, 30, 3, 76, 36, 59, 180, 14, 15, 100,
    40, 4, 31, 39, 3, 71, 3, 1, 11, 134, 1, 77, 16, 15, 80, 64, 47, 11, 3,
    70, 21, 4, 1, 38, 24, 19, 65, 3, 10, 78, 33, 1, 4, 2, 66, 102, 42, 60,
    36, 27, 14, 79, 17, 44, 23, 152, 23, 8,
]


def test_shipped_xgb_rounds_floor_at_static_budget():
    """2026-10-05 run-log remediation: SHIPPED round counts go through
    training._shipped_xgb_rounds — the causal transfer FLOORED at the
    static no-evidence budget. The transfer itself (_causal_xgb_rounds)
    stays pure and pinned above; this pins the floor rule: below-budget
    transfers lift, above-budget transfers pass through (a floor, never a
    cap), and degenerate priors still land on the static."""
    import config
    from training import _shipped_xgb_rounds
    # no / tiny measurements -> static budget
    assert _shipped_xgb_rounds([], config.XGBOOST_FOLD0_ROUNDS) == 150
    assert _shipped_xgb_rounds([4, 8, 13], config.XGBOOST_FOLD0_ROUNDS) == 150
    # the floor is not a cap: a transfer above budget ships as measured
    assert _shipped_xgb_rounds([200, 260], config.XGBOOST_FOLD0_ROUNDS) == 230
    assert _shipped_xgb_rounds([200], config.XGBOOST_REFIT_ROUNDS) == 200
    # degenerate measurements fall back to the static prior (floored anyway)
    assert _shipped_xgb_rounds([0], config.XGBOOST_REFIT_ROUNDS) == 150


def test_every_production_fold_ships_at_the_static_budget():
    """Production pin: with the 2026-10-05 walk's 83 real probe bests the
    incumbent unfloored rule shipped early folds at 4/6/9/11/13/23 rounds
    (fold 0's noisy probe best became fold 1's whole prior) and the refit
    at the 30-round all-median. Under the floor every fold AND the
    deployed refit train at exactly the static budget — the exact
    operating point the remediation walk measured (member AUC 0.5569 ->
    0.5638, 13.65% earned weight). Since 2026-10-10 that budget is 150
    (budget-starvation review: member OOF AUC 0.5731 -> 0.5825 at the
    raised floor; all 83 real probe transfers still land <= 36, so the
    floor binds on every fold)."""
    import config
    from training import _causal_xgb_rounds, _shipped_xgb_rounds
    bests = _PROD_XGB_PROBE_BESTS_20261005
    assert len(bests) == 83
    # what the incumbent rule would have shipped for the first folds
    assert [_causal_xgb_rounds(bests[:k]) for k in range(1, 7)] == \
        [4, 6, 9, 11, 13, 23]
    # every fold (fold 0 uses no priors) floors to the static budget
    assert all(
        _shipped_xgb_rounds(bests[:k], config.XGBOOST_FOLD0_ROUNDS) == 150
        for k in range(len(bests) + 1))
    # the deployed refit: all-measurement transfer is 30 -> floors to 150
    assert _causal_xgb_rounds(bests) == 30
    assert _shipped_xgb_rounds(bests, config.XGBOOST_REFIT_ROUNDS) == 150


def test_fold_path_ships_xgb_at_floored_rounds_end_to_end():
    """Wiring pin: train_moneyline_ensemble's fold path must BUILD the
    XGBoost member at _shipped_xgb_rounds. Seeded probe priors of 4/8
    (which the incumbent rule ships at 4-6 rounds) must still produce a
    50-round fold model — a regression that drops the floor at the call
    site goes red here."""
    import config
    import training
    rng = np.random.default_rng(7)

    def _frame(n: int) -> pd.DataFrame:
        idx = np.arange(n)
        return pd.DataFrame({
            "game_date": pd.Timestamp("2024-03-01")
            + pd.to_timedelta(idx % 90, unit="D"),
            "home_win": (idx % 2).astype(float),
            "home_team": np.where(idx % 2 == 0, "NYY", "BOS"),
            "away_team": np.where(idx % 2 == 0, "BOS", "NYY"),
            "elo_diff": rng.normal(0.0, 100.0, n),
        })

    saved = list(training._LAST_XGB_BEST_ROUNDS)
    training._LAST_XGB_BEST_ROUNDS.clear()
    training._LAST_XGB_BEST_ROUNDS.extend([4, 8])  # incumbent -> ship 4/6
    try:
        models, _metrics = training.train_moneyline_ensemble(_frame(120),
                                                             _frame(60))
        assert {"xgboost", "lightgbm", "elasticnet"} <= set(models)
        assert models["xgboost"].get_params()["n_estimators"] == \
            config.XGBOOST_FOLD0_ROUNDS
    finally:
        training._LAST_XGB_BEST_ROUNDS.clear()
        training._LAST_XGB_BEST_ROUNDS.extend(saved)


def test_upcoming_slate_ships_total_runs_for_carried_finals():
    """2026-10-03 defect: every Final row in todays_games_*.csv shipped
    an empty total_runs because the row builder hard-coded NaN even when
    ESPN scores were carried. Finals must ship the derived total; an
    undecided row must still ship NaN (honest preview, never a guess)."""
    history = _slate_history_row()
    schedule = pd.DataFrame([
        {"game_id": "20261003_CHW@CLE", "game_date": "2026-10-03",
         "start_time_utc": "2026-10-03T23:10:00", "home_team": "CLE",
         "away_team": "CHW", "venue": "Test Park",
         "game_state": "post", "game_status_detail": "Final",
         "home_score": 3, "away_score": 0, "home_win": 0.0,
         "sp_id_home": 101, "sp_name_home": "Home Starter",
         "sp_id_away": 202, "sp_name_away": "Away Starter"},
        {"game_id": "20261003_NYY@TB", "game_date": "2026-10-03",
         "start_time_utc": "2026-10-03T22:10:00", "home_team": "TB",
         "away_team": "NYY", "venue": "Test Park 2",
         "game_state": "pre", "game_status_detail": "Scheduled",
         "sp_id_home": 303, "sp_name_home": "A",
         "sp_id_away": 404, "sp_name_away": "B"},
    ])
    schedule["game_date"] = pd.to_datetime(schedule["game_date"])
    schedule["start_time_utc"] = pd.to_datetime(schedule["start_time_utc"])

    slate = build_upcoming_slate(history, date(2026, 10, 3),
                                 schedule_df=schedule)
    assert len(slate) == 2
    final = slate.loc[slate["game_id"] == "20261003_CHW@CLE"].iloc[0]
    preview = slate.loc[slate["game_id"] == "20261003_NYY@TB"].iloc[0]
    assert final["total_runs"] == 3.0
    assert final["home_score"] == 3 and final["away_score"] == 0
    assert np.isnan(preview["total_runs"])
    assert preview["home_score"] is None or np.isnan(preview["home_score"])


def test_apply_official_results_matches_pkless_slate_by_date_and_teams():
    """Slate rows carry no StatsAPI game_pk; the overlay's documented
    fallback key (game_date, canonical home/away) must match a hydrated
    results frame — including the board's CHW vs StatsAPI CWS alias — and
    stamp authoritative scores, total_runs and game_state="post"."""
    from results import apply_official_results

    slate = pd.DataFrame([{
        "game_id": "20261003_CHW@CLE",
        "game_date": pd.Timestamp("2026-10-03"),
        "home_team": "CLE", "away_team": "CHW",
        "game_state": "final",
        "home_win": 0.0, "home_score": 3, "away_score": 0,
        "total_runs": np.nan,
    }])
    res = pd.DataFrame([{
        "game_pk": None, "game_date": "2026-10-03",
        "home_score": 3.0, "away_score": 0.0, "home_win": 0.0,
        "is_final": True,
        "home_team": "CLE", "away_team": "CWS",
    }])

    out = apply_official_results(slate, res)
    assert out.loc[0, "home_score"] == 3.0
    assert out.loc[0, "away_score"] == 0.0
    assert out.loc[0, "total_runs"] == 3.0
    assert out.loc[0, "game_state"] == "post"


def test_fetch_mlb_results_hydrates_and_ships_team_columns():
    """The schedule endpoint returns team objects WITHOUT abbreviations
    unless hydrated — which made the slate fallback key unbuildable.
    fetch_mlb_results must request team(abbreviation) AND venue (the
    official park name that fills venue='Unknown' holes — 2026-10-08
    review) and canonicalize the codes it gets (CHW→CWS via _canon_team)."""
    import results as results_mod
    from results import fetch_mlb_results

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"dates": [{"date": "2026-10-03", "games": [{
                "gamePk": 777,
                "status": {"abstractGameState": "Final"},
                "venue": {"name": "Progressive Field"},
                "teams": {
                    "home": {"score": 3, "team": {"abbreviation": "CLE"}},
                    "away": {"score": 0, "team": {"abbreviation": "CHW"}},
                },
            }]}]}

    captured: dict = {}

    def _get(url, params=None, timeout=None):
        captured["params"] = params
        return _Resp()

    with patch.object(results_mod.requests, "get", side_effect=_get):
        df = fetch_mlb_results(date(2026, 10, 3), date(2026, 10, 3))

    assert captured["params"]["hydrate"] == "team(abbreviation),venue"
    assert "home_team" in df.columns and "away_team" in df.columns
    assert df.loc[0, "home_team"] == "CLE"
    assert df.loc[0, "away_team"] == "CWS"  # alias canonicalized
    assert df.loc[0, "home_score"] == 3.0 and df.loc[0, "is_final"]
    assert "venue" in df.columns
    assert df.loc[0, "venue"] == "Progressive Field"


def test_apply_official_results_fills_unknown_venue_only():
    """2026-10-08 feature-accuracy review: 486 AZ/ATH rows shipped
    venue='Unknown' because the static team→park map had no Statcast-code
    arm. The official schedule hydrates the park, so the overlay fills
    MISSING/'Unknown' venues from it — but NEVER renames a known venue
    (static names are canonical for venue_id/category stability)."""
    from results import apply_official_results

    games = pd.DataFrame([
        # Unknown venue → filled from the official source (final or not).
        {"game_pk": 1, "game_date": "2026-09-01", "home_team": "AZ",
         "away_team": "LAD", "home_win": 1.0, "venue": "Unknown"},
        # Known venue → untouched even though the source says something else.
        {"game_pk": 2, "game_date": "2026-09-01", "home_team": "NYY",
         "away_team": "BOS", "home_win": np.nan, "venue": "Yankee Stadium"},
        # NaN venue → filled too.
        {"game_pk": 3, "game_date": "2026-09-02", "home_team": "ATH",
         "away_team": "SEA", "home_win": np.nan, "venue": np.nan},
    ])
    res = pd.DataFrame([
        {"game_pk": 1, "game_date": "2026-09-01", "home_team": "AZ",
         "away_team": "LAD", "home_score": 5, "away_score": 2,
         "home_win": 1.0, "is_final": True, "venue": "Chase Field"},
        # Non-final (venue still known at schedule time).
        {"game_pk": 2, "game_date": "2026-09-01", "home_team": "NYY",
         "away_team": "BOS", "home_score": None, "away_score": None,
         "home_win": None, "is_final": False, "venue": "New Park Name"},
        {"game_pk": 3, "game_date": "2026-09-02", "home_team": "ATH",
         "away_team": "SEA", "home_score": None, "away_score": None,
         "home_win": None, "is_final": False, "venue": "Sutter Health Park"},
    ])

    out = apply_official_results(games, res)
    assert out.loc[0, "venue"] == "Chase Field"        # Unknown → official
    assert out.loc[1, "venue"] == "Yankee Stadium"     # known → never renamed
    assert out.loc[2, "venue"] == "Sutter Health Park" # NaN → official
    # A results frame WITHOUT the venue column must not crash the overlay.
    out2 = apply_official_results(games, res.drop(columns=["venue"]))
    assert out2.loc[0, "venue"] == "Unknown"


def test_official_results_never_alias_doubleheader_legs():
    from results import apply_official_results
    games = pd.DataFrame([
        {"game_pk": np.nan, "game_date": "2026-09-01", "home_team": "NYY",
         "away_team": "BOS", "home_win": np.nan},
        {"game_pk": 999, "game_date": "2026-09-01", "home_team": "NYY",
         "away_team": "BOS", "home_win": np.nan}])
    results = pd.DataFrame([
        {"game_pk": 1, "game_date": "2026-09-01", "home_team": "NYY",
         "away_team": "BOS", "home_score": 2, "away_score": 1,
         "home_win": 1.0, "is_final": True},
        {"game_pk": 2, "game_date": "2026-09-01", "home_team": "NYY",
         "away_team": "BOS", "home_score": 1, "away_score": 2,
         "home_win": 0.0, "is_final": True}])
    out = apply_official_results(games, results)
    assert out.home_win.isna().all()
    keyed = games.copy()
    keyed["game_pk"] = [1, 2]
    out = apply_official_results(keyed, results)
    assert out.home_win.tolist() == [1.0, 0.0]


def test_slate_carries_bullpen_three_game_family_and_unknown_opener_rate():
    from features import add_diff_features
    history = pd.DataFrame([{
        "game_date": pd.Timestamp("2025-10-01"), "home_team": "NYY",
        "away_team": "BOS", "home_win": 1.0, "home_score": 3, "away_score": 1,
        "bullpen_kbb_3g_home": 1.1, "bullpen_kbb_3g_away": 1.4}])
    schedule = pd.DataFrame([{
        "game_date": pd.Timestamp("2026-03-25"), "home_team": "NYY",
        "away_team": "BOS", "start_time_utc": pd.Timestamp("2026-03-25T19:00:00")}])
    slate = build_upcoming_slate(history, date(2026, 3, 25), schedule_df=schedule)
    assert slate.home_win_pct.isna().all() and slate.away_win_pct.isna().all()
    assert slate.home_record.tolist() == ["0-0"]
    out = add_diff_features(slate)
    np.testing.assert_allclose(out.bullpen_kbb_3g_diff, -0.3)


def test_slate_handedness_uses_opposing_probable_starter():
    from features import add_diff_features
    history = pd.DataFrame([{
        "game_date": pd.Timestamp("2026-09-01"), "home_team": "NYY",
        "away_team": "BOS", "home_win": 1.0, "home_score": 3, "away_score": 1,
        "home_starter_id": 101, "away_starter_id": 202,
        "home_starter_hand": "R", "away_starter_hand": "L",
        "lineup_ops_vs_l_home": 0.8, "lineup_ops_vs_r_home": 0.7,
        "lineup_ops_vs_l_away": 0.6, "lineup_ops_vs_r_away": 0.5}])
    schedule = pd.DataFrame([{
        "game_date": pd.Timestamp("2026-09-02"), "home_team": "NYY",
        "away_team": "BOS", "start_time_utc": pd.Timestamp("2026-09-02T19:00:00"),
        "sp_id_home": 101, "sp_id_away": 202}])
    slate = build_upcoming_slate(history, date(2026, 9, 2), schedule_df=schedule)
    np.testing.assert_allclose(add_diff_features(slate).lineup_handedness_matchup_advantage_diff, 0.3)
    # Fresh probable-hand evidence takes priority over older observed starts.
    schedule["sp_hand_home"], schedule["sp_hand_away"] = "L", "R"
    slate = build_upcoming_slate(history, date(2026, 9, 2), schedule_df=schedule)
    np.testing.assert_allclose(add_diff_features(slate).lineup_handedness_matchup_advantage_diff, 0.1)


def test_prior_filter_handles_nullable_strings_and_utc_boundaries():
    frame = pd.DataFrame({"start_time_utc": pd.Series(
        ["2026-09-01T18:59:59Z", "2026-09-01T19:00:00Z", None], dtype="string")})
    out = ingestion.filter_prior(frame, pd.Timestamp("2026-09-01T19:00:00Z"))
    assert out.index.tolist() == [0]


def test_probable_starter_categories_match_historical_identity():
    import training
    base = pd.DataFrame({"home_team": ["NYY"], "away_team": ["BOS"],
                         "home_starter_id": [101], "away_starter_id": [202]})
    historical = training._add_team_ids(base)
    slate = training._add_team_ids(base.rename(columns={
        "home_starter_id": "sp_id_home", "away_starter_id": "sp_id_away"}))
    for c in ("home_starter_cat_id", "away_starter_cat_id"):
        np.testing.assert_array_equal(historical[c], slate[c])
        assert int(slate[c].iloc[0]) != training.UNK_STARTER_ID


def test_legacy_pitch_cache_requires_observed_schema_rebuild(monkeypatch, tmp_path):
    import ingestion as source
    cache = tmp_path / "pitches.parquet"
    pd.DataFrame({"game_pk": [1], "game_date": ["2026-09-01"],
                  "at_bat_number": [1], "pitch_number": [1]}).to_parquet(cache, index=False)
    fresh = pd.DataFrame({"game_pk": [2], "game_date": ["2026-09-01"],
                          "at_bat_number": [1], "pitch_number": [1], "game_type": ["R"],
                          "post_home_score": [1], "post_away_score": [0], "launch_speed_angle": [6]})
    seen = []
    def chunks(start, end, chunk_days, pause):
        seen.append((start, end))
        return [fresh]
    monkeypatch.setattr(source, "_chunked_statcast", chunks)
    source.pull_statcast("2026-08-01", "2026-09-01", out_path=cache)
    assert seen == [(date(2026, 8, 1), date(2026, 9, 1))]
    assert pd.read_parquet(cache).game_pk.tolist() == [2]


def test_statcast_source_sql_uses_post_scores_and_observed_barrels(tmp_path):
    """Execute actual production stage SQL against discriminating events."""
    import ast
    import features
    source = (BACKEND / "features.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.FunctionDef) and n.name == "_build_game_level")
    rows = pd.DataFrame([
        {"game_pk": 1, "game_date": "2026-09-01", "game_type": "R", "home_team": "NYY",
         "away_team": "BOS", "inning": 1, "inning_topbot": "Top", "at_bat_number": 1,
         "pitch_number": 1, "pitcher": 101, "batter": 201, "events": "home_run",
         "description": "hit_into_play", "home_score": 0, "away_score": 0,
         "post_home_score": 0, "post_away_score": 1, "launch_speed": 110,
         "launch_angle": 35, "launch_speed_angle": 6, "bb_type": "fly_ball"},
        {"game_pk": 1, "game_date": "2026-09-01", "game_type": "R", "home_team": "NYY",
         "away_team": "BOS", "inning": 1, "inning_topbot": "Bot", "at_bat_number": 2,
         "pitch_number": 1, "pitcher": 102, "batter": 202, "events": "home_run",
         "description": "hit_into_play", "home_score": 0, "away_score": 1,
         "post_home_score": 2, "post_away_score": 1, "launch_speed": 100,
         "launch_angle": 28, "launch_speed_angle": np.nan,
         "bb_type": "fly_ball"}])
    unknown_baseline = rows.iloc[[0]].copy()
    unknown_baseline["game_pk"], unknown_baseline["pitcher"] = 2, 103
    unknown_baseline[["home_score", "away_score"]] = np.nan
    rows = pd.concat([rows, unknown_baseline], ignore_index=True)
    path = tmp_path / "pitches.parquet"
    rows.to_parquet(path, index=False)
    con = features._connect(path)
    env = {"PA_END_EVENTS": features.PA_END_EVENTS, "_pa_events": features.PA_END_EVENTS,
           "_outs_fix_whens": "", "_batters_ok": False,
           "_batter_excl": features._batter_excl}
    try:
        for node in fn.body:
            if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                continue
            call = node.value
            if not isinstance(call.func, ast.Attribute) or call.func.attr != "execute":
                continue
            arg_source = ast.get_source_segment(source, call.args[0]) or ""
            if any(f"CREATE TABLE {table} AS" in arg_source for table in
                   ("game_winners", "pa_boundary", "team_contact_raw")):
                sql = eval(compile(ast.Expression(call.args[0]), "production_sql", "eval"), env)
                con.execute(sql)
        win = con.execute("SELECT home_score, away_score, home_win, total_runs FROM game_winners WHERE game_pk = 1").fetchone()
        assert win == (2, 1, 1.0, 3)
        pa = con.execute("SELECT pitcher, runs_on_pa, barrel_flag FROM pa_boundary ORDER BY pitcher").fetchall()
        assert pa == [(101, 1, 1.0), (102, 2, None), (103, None, 1.0)]
        contact = con.execute("SELECT batting_team, barrel_rate FROM team_contact_raw WHERE game_pk = 1 ORDER BY batting_team").fetchall()
        assert contact == [("BOS", 1.0), ("NYY", None)]
    finally:
        con.close()


def test_ingestion_retains_event_semantics_and_unique_aliases():
    from ingestion import _normalize_columns, UNUSED_COLS
    raw = pd.DataFrame({"game_type": ["R"], "game_date": ["2026-09-01"],
                        "launch_speed": [100.0], "exit_velocity": [99.0],
                        "launch_speed_angle": [6], "post_home_score": [4],
                        "post_away_score": [3]})
    out = _normalize_columns(raw)
    assert out.columns.is_unique and out.launch_speed.iloc[0] == 100.0
    assert not {"launch_speed_angle", "post_home_score", "post_away_score"} & set(UNUSED_COLS)
    # Multiple aliases when the canonical is absent must still yield one
    # column, with the first observation taking precedence and holes filled.
    aliases = _normalize_columns(pd.DataFrame({
        "exit_velocity": [100.0, np.nan], "exit_velo": [99.0, 101.0]}))
    assert aliases.columns.is_unique
    assert aliases.launch_speed.tolist() == [100.0, 101.0]


def test_master_full_universe_coverage_gate():
    """Run the exact master gate without executing notebook setup/push."""
    import ast
    import pytest
    import training
    tree = ast.parse((BACKEND / "master_pipeline.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "run_daily_pipeline")
    nodes = list(ast.walk(fn))
    assignments = [n for n in nodes if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id in {"_absent", "_starved"}
                           for t in n.targets)]
    gate = next(n for n in nodes if isinstance(n, ast.If)
                and isinstance(n.test, ast.BoolOp)
                and {x.id for x in n.test.values if isinstance(x, ast.Name)}
                == {"_absent", "_starved"})
    code = compile(ast.Module(body=assignments + [gate], type_ignores=[]), "master_gate", "exec")
    cols = training.MONEYLINE_FEATURE_COLS
    complete = pd.DataFrame({c: [np.nan, 1.0] for c in cols})
    def run(frame):
        exec(code, {"pd": pd, "MONEYLINE_FEATURE_COLS": cols, "_decided_snapshot": frame})
    run(complete)  # Row-level warm NULLs are allowed; universe starvation is not.
    with pytest.raises(ValueError, match="missing="):
        run(complete.drop(columns=[cols[-1]]))
    starved = complete.copy()
    starved[cols[-1]] = np.nan
    with pytest.raises(ValueError, match="entirely_unobserved="):
        run(starved)


def test_source_schema_guard_rejects_legacy_engineering(tmp_path):
    import pytest
    import features
    path = tmp_path / "legacy.parquet"
    pd.DataFrame({"game_pk": [1]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Statcast source schema missing observed fields"):
        features.build_features(path, tmp_path / "features")


def test_load_features_preserves_false_start_provenance(tmp_path):
    path = tmp_path / "features.csv"
    pd.DataFrame({"game_date": ["2026-09-01"], "home_team": ["NYY"],
                  "away_team": ["BOS"], "home_win": [1.0],
                  "start_time_utc": ["2026-09-01T19:00:00Z"],
                  "start_time_observed": [False]}).to_csv(path, index=False)
    loaded = ingestion.load_game_features(path)
    assert not loaded.start_time_observed.any()
    assert str(loaded.start_time_utc.dtype) == "datetime64[us, UTC]" or \
        str(loaded.start_time_utc.dtype) == "datetime64[ns, UTC]"


def test_refresh_start_times_fills_fabricated_rows_only(monkeypatch):
    """StatsAPI refresh repairs the 19:00-UTC fallback, never overwrites an
    observed timestamp, never marks an unmatched row observed, and is
    idempotent (no schedule query once everything is observed)."""
    import results as results_mod
    from results import refresh_start_times
    calls = []
    def fake(start, end):
        calls.append((start, end))
        return {101: "2026-04-01T23:10:00Z", 103: "2026-04-02T01:10:00Z"}
    monkeypatch.setattr(results_mod, "fetch_game_start_times", fake)
    frame = pd.DataFrame({
        "game_pk": [101, 102, 103, np.nan],
        "game_date": ["2026-04-01", "2026-04-01", "2026-04-02", "2026-04-02"],
        "start_time_utc": pd.to_datetime(
            ["2026-04-01 19:00", "2026-04-01 23:00", "2026-04-02 19:00",
             "2026-04-02 19:00"], utc=True),
        "start_time_observed": [False, True, False, False],
    })
    out = refresh_start_times(frame)
    utc = lambda s: pd.Timestamp(s, tz="UTC")
    assert out.loc[0, "start_time_utc"] == utc("2026-04-01 23:10")  # filled
    assert out.loc[0, "start_time_observed"]
    assert out.loc[1, "start_time_utc"] == utc("2026-04-01 23:00")  # untouched
    assert out.loc[1, "start_time_observed"]
    assert out.loc[2, "start_time_utc"] == utc("2026-04-02 01:10")  # next day
    assert out.loc[3, "start_time_utc"] == utc("2026-04-02 19:00")  # no pk match
    assert not out.loc[3, "start_time_observed"]
    # 2 freshly filled + 1 already observed; unmatched row stays unobserved.
    assert int(out.start_time_observed.sum()) == 3
    assert len(calls) == 1
    again = refresh_start_times(out)
    assert len(calls) == 1, "fully-observed frames must not re-query the schedule"
    assert again.start_time_utc.equals(out.start_time_utc)
    # Failure is best-effort: frame unchanged, no exception.
    monkeypatch.setattr(results_mod, "fetch_game_start_times",
                        lambda s, e: (_ for _ in ()).throw(RuntimeError("offline")))
    kept = refresh_start_times(out.iloc[:1].assign(start_time_observed=False))
    assert int(kept.start_time_observed.sum()) == 0


def test_master_wires_start_time_refresh():
    """The daily orchestrator must call the refresh before weather/diffs,
    not leave the fabricated-19:00 repair as dead code."""
    import ast
    src = (BACKEND / "master_pipeline.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
              and n.name == "run_daily_pipeline")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "refresh_start_times"]
    assert calls, "run_daily_pipeline must wire results.refresh_start_times"


def test_winner_card_scores_single_class_holdout_without_crash():
    """A holdout where every favored pick won (all-ones y) must score, not
    raise ValueError from log_loss — the production winner-card path."""
    n = 20
    y = np.ones(n)
    p = np.linspace(0.55, 0.90, n)
    folds = np.repeat([0, 1, 2], [7, 7, 6])
    hold = np.zeros(n, dtype=bool)
    hold[14:] = True
    row = re._winner_card_stats(p, y, folds, hold)
    assert np.isfinite(row["logloss"]) and np.isfinite(row["logloss_calibrated"])
    assert np.isfinite(row["holdout"]["logloss"])
    assert np.isfinite(row["holdout"]["baseline_logloss"])
    assert row["holdout"]["n"] == 6 and row["n"] == n


def test_derive_markets_single_class_window_scores():
    """An all-over window (single-class y_over/y_win) must produce the
    market summary, not crash score_market — same labels contract as
    training.compute_metrics."""
    n = 12
    oof = pd.DataFrame({
        "game_pk": np.arange(1001, 1001 + n),
        "game_date": pd.date_range("2026-06-01", periods=n, freq="D"),
        "home_expected_runs": np.full(n, 4.6),
        "away_expected_runs": np.full(n, 4.3),
        "home_score": [0, 2, 11, 3, 9, 1, 12, 4, 10, 2, 8, 5],
        "away_score": [10, 9, 1, 7, 2, 9, 0, 6, 1, 8, 3, 5],
        "fold_idx": np.zeros(n, dtype=int),
    })
    assert ((oof.home_score + oof.away_score) >= 9).all()  # y_over all 1.0
    summary = re.derive_markets_v3(oof, n_draws=100)["summary"]
    m = summary["market_over_8_5"]
    assert np.isfinite(m["engine_logloss"]) and np.isfinite(m["baseline_logloss"])
    assert np.isfinite(summary["market_derived_moneyline"]["engine_logloss"])


def test_merge_result_cache_nan_is_final_loses_to_verified_final():
    """A fresh row with scores but unverifiable finality (NaN) must never
    displace a verified final: astype(bool) alone mapped NaN -> True."""
    from results import merge_result_cache
    cached = pd.DataFrame([{
        "game_pk": 7, "game_date": "2026-09-01", "home_team": "NYY",
        "away_team": "BOS", "home_score": 3, "away_score": 1,
        "home_win": 1.0, "is_final": True}])
    fresh = pd.DataFrame([{
        "game_pk": 7, "game_date": "2026-09-01", "home_team": "NYY",
        "away_team": "BOS", "home_score": 2, "away_score": 1,
        "home_win": np.nan, "is_final": np.nan}])
    out = merge_result_cache(cached, fresh)
    assert len(out) == 1
    assert bool(out.loc[0, "is_final"]) is True
    assert out.loc[0, "home_score"] == 3  # verified final, not the partial
    assert out.loc[0, "home_win"] == 1.0
    # Newest non-final copy still wins when no verified final exists.
    out2 = merge_result_cache(cached.assign(is_final=False), fresh)
    assert out2.loc[0, "home_score"] == 2


if __name__ == "__main__":
    # Run through pytest so production contract cases receive isolated
    # tmp_path/monkeypatch fixtures in the documented direct CLI too.
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


# CRPS whole-CDF production contract (2026-10-11). These tests exercise the
# same public interfaces the pipelines call, including outcome poisoning.
def _crps_test_frame():
    import numpy as np
    import pandas as pd
    import distributions as dist
    rng = np.random.default_rng(817)
    n = 360
    h = rng.uniform(100., 120., n) if dist.DISTRIBUTION_SPORT == "nba" else rng.uniform(2., 5., n)
    a = rng.uniform(100., 120., n) if dist.DISTRIBUTION_SPORT == "nba" else rng.uniform(2., 5., n)
    hs, aws = rng.poisson(h), rng.poisson(a)
    if dist.DISTRIBUTION_SPORT != "nfl": hs = hs + (hs == aws)
    frame = pd.DataFrame({"home_score": hs, "away_score": aws, "game_id": [f"g{i}" for i in range(n)], "game_pk": [f"g{i}" for i in range(n)]})
    if dist.DISTRIBUTION_SPORT == "mlb":
        frame["home_expected_runs"], frame["away_expected_runs"] = h, a
        frame["game_date"] = pd.date_range("2025-01-01", periods=n)
        frame["fold_idx"] = np.arange(n) // 60
    else:
        frame["mu_h"], frame["mu_a"] = h, a
        frame["gameday"] = pd.date_range("2025-01-01", periods=n)
        frame["fold_id"] = np.arange(n) // 60
    return frame


def test_crps_point_mass_matches_absolute_error_and_correct_cdf_orientation():
    import distributions as dist
    import numpy as np
    support = np.arange(-3, 4)
    cdf = (support[None, :] >= np.array([0., 1., -1.])[:, None]).astype(float)
    np.testing.assert_allclose(dist.lattice_crps(cdf, support, [2., 1., -2.]), [2., 0., 1.])
    # Reversing I(y <= k) would incorrectly score a perfect point mass.
    np.testing.assert_allclose(dist.lattice_crps(cdf, support, [0., 1., -1.]), 0.)


def test_crps_full_pipeline_future_poisoning_and_row_order_invariance():
    import distributions as dist
    import numpy as np
    frame = _crps_test_frame()
    priced, bundle = dist.causal_distribution_frame(frame)
    poisoned = frame.copy()
    poisoned.loc[poisoned.index >= 300, "home_score"] += 20
    changed, _ = dist.causal_distribution_frame(poisoned)
    cols = [c for c in priced if c.startswith("p_")]
    np.testing.assert_allclose(priced.loc[:299, cols], changed.loc[:299, cols], atol=0., rtol=0.)
    shuffled = frame.sample(frac=1., random_state=81)
    reordered, _ = dist.causal_distribution_frame(shuffled)
    np.testing.assert_allclose(priced[cols], reordered.reindex(frame.index)[cols], atol=1e-10)
    assert bundle["method"] == "causal_split_skew_crps_mc"
    assert bundle["scope"] == "whole_cdf"
    assert bundle["origins"][0]["n_prior"] == 0
    assert all(o["n_prior"] < len(frame) for o in bundle["origins"])


def test_crps_cdf_pushes_moneyline_fair_half_and_slate_agree():
    import distributions as dist
    import numpy as np
    frame = _crps_test_frame()
    priced, bundle = dist.causal_distribution_frame(frame)
    np.testing.assert_allclose(priced.p_home_win_derived + priced.p_away_win_derived + priced.p_tie, 1., atol=1e-12)
    if dist.DISTRIBUTION_SPORT != "nfl": np.testing.assert_allclose(priced.p_tie, 0.)
    assert np.all(np.mod(priced.fair_total, 1.) == .5)
    assert np.all(np.mod(priced.fair_spread, 1.) == .5)
    last = bundle["origins"][-1]
    forecast = dist._distribution_price(frame.iloc[300:].drop(columns=["home_score", "away_score"]), last["maps"])
    cols = [c for c in forecast if c.startswith("p_")]
    np.testing.assert_allclose(priced.iloc[300:][cols], forecast[cols], atol=1e-12)
    for kind, (support, cdf) in dist._distribution_cdfs(frame, bundle["maps"]).items():
        assert np.all(np.diff(cdf, axis=1) >= -1e-12)
        assert np.all((cdf >= 0.) & (cdf <= 1.))
        assert np.all(cdf[:, -1] >= 1 - 1e-8)
    if dist.DISTRIBUTION_SPORT != "mlb":
        # Fair aliases must refer to their recalibrated CDF, not stale integers.
        for row in priced.itertuples():
            assert abs(getattr(row, dist._grid_key("p_over", row.fair_total)) - row.p_over_fair) < 1e-12
            assert abs(getattr(row, dist._grid_key("p_home_cover", row.fair_spread)) - row.p_cover_fair) < 1e-12
        z = dist._grid_key("p_home_cover", 0)
        np.testing.assert_allclose(priced[z], priced.p_home_win_derived, atol=1e-12)


def test_crps_refuses_overlapping_origins_missing_dates_and_invalid_scores():
    import distributions as dist
    import pytest
    frame = _crps_test_frame()
    date = "game_date" if dist.DISTRIBUTION_SPORT == "mlb" else "gameday"
    bad = frame.copy(); bad.loc[60, date] = bad.loc[10, date]
    with pytest.raises(ValueError, match="overlap"):
        dist.causal_distribution_frame(bad)
    bad = frame.copy(); bad.loc[0, date] = None
    with pytest.raises(ValueError, match="dates"):
        dist.causal_distribution_frame(bad)
    bad = frame.copy()
    key = "home_expected_runs" if dist.DISTRIBUTION_SPORT == "mlb" else "mu_h"
    bad.loc[0, key] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        dist.causal_distribution_frame(bad)


def test_distribution_cli_defines_crps_helpers_before_calling_main():
    """Execute the real script entrypoint without ingestion or artifact writes."""
    import runpy
    import pytest

    class EntrypointVerified(Exception):
        pass

    source = (BACKEND / "distributions.py").resolve()
    oof = _crps_test_frame()
    oof["game_pk"] = np.arange(len(oof)) + 1

    def check_entrypoint(frame, event, arg):
        if (event == "call" and frame.f_code.co_name == "main"
                and Path(frame.f_code.co_filename).resolve() == source):
            # These globals must exist at the instant the CLI calls main,
            # not just when the module is imported under a different name.
            namespace = frame.f_globals
            assert callable(namespace["causal_distribution_frame"])
            result = namespace["derive_markets_v3"](oof)
            assert result["summary"]["calibration"]["method"] == "causal_split_skew_crps_mc"
            assert len(result["markets"]) == len(oof)
            raise EntrypointVerified
        return check_entrypoint

    previous_trace = sys.gettrace()
    try:
        sys.settrace(check_entrypoint)
        with pytest.raises(EntrypointVerified):
            runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.settrace(previous_trace)


def _frozen_slate_row(game_id, shown, pick):
    return {"game_id": game_id, "game_date": "2026-09-18",
            "home_team": "NYY", "away_team": "BOS",
            "home_win_prob_model": shown,
            "away_win_prob_model": 1.0 - shown,
            "model_pick": pick, "edge_home": 0.05, "edge_away": -0.05}


def test_evening_rerun_keeps_first_published_probs(tmp_path):
    """NFL parity (2026-10-31): a same-day re-run must not re-price an
    already-published game mid-game. Published ids keep their locked
    pre-game numbers; never-published ids price fresh; a first run with no
    prior file is a strict no-op."""
    from results import freeze_published_probs
    prior = pd.DataFrame([
        _frozen_slate_row("20260918_NYY@BOS", 0.62, "NYY"),
    ])
    prior.to_csv(tmp_path / "todays_games_20260918.csv", index=False)
    slate = pd.DataFrame([
        _frozen_slate_row("20260918_NYY@BOS", 0.99, "BOS"),
        _frozen_slate_row("20260918_TB@NYY", 0.55, "TB"),
    ])
    out = freeze_published_probs(slate, "20260918", tmp_path)
    row = out.loc[out["game_id"] == "20260918_NYY@BOS"].iloc[0]
    assert row["home_win_prob_model"] == 0.62
    assert row["model_pick"] == "NYY"
    fresh = out.loc[out["game_id"] == "20260918_TB@NYY"].iloc[0]
    assert fresh["home_win_prob_model"] == 0.55


def test_first_run_with_no_prior_file_prices_fresh(tmp_path):
    from results import freeze_published_probs
    slate = pd.DataFrame([_frozen_slate_row("20260918_NYY@BOS", 0.62, "NYY")])
    out = freeze_published_probs(slate, "20260918", tmp_path)
    assert out.loc[0, "home_win_prob_model"] == 0.62


def _frozen_market_frame(rows):
    import distributions as re
    frame = pd.DataFrame(rows)
    for c in re.MARKET_COLUMNS_V3:
        if c not in frame.columns:
            frame[c] = 0.5
    for c in ("game_id", "home_team", "away_team"):
        if c not in frame.columns:
            frame[c] = "x"
    return frame


def test_markets_rerun_keeps_first_published_legs(tmp_path):
    """NFL parity (2026-10-31): a same-day re-run must not re-price an
    already-published slate game's legs. First publication wins per game_pk;
    never-published games price fresh; identifiers and scores always come
    from the fresh row."""
    import distributions as re
    base = {"game_date": "2026-09-18", "kind": "slate",
            "home_team": "NYY", "away_team": "BOS",
            "home_score": float("nan"), "away_score": float("nan"),
            "total_runs": float("nan"), "home_expected_runs": 4.0,
            "away_expected_runs": 4.2}
    row1 = dict(base, game_pk=101, p_over_7_5=0.51, fair_total=8.5)
    re.persist_markets(_frozen_market_frame([row1]), "20260918", {},
                        out_dir=tmp_path)
    row1b = dict(base, game_pk=101, p_over_7_5=0.99, fair_total=99.0)
    row2 = dict(base, game_pk=102, p_over_7_5=0.52, fair_total=9.5)
    re.persist_markets(_frozen_market_frame([row1b, row2]), "20260918", {},
                        out_dir=tmp_path)
    out = pd.read_csv(tmp_path / "run_engine_markets_20260918.csv")
    live = out[out["game_pk"].astype(str) == "101"].iloc[0]
    assert live["p_over_7_5"] == 0.51
    assert live["fair_total"] == 8.5
    fresh = out[out["game_pk"].astype(str) == "102"].iloc[0]
    assert fresh["p_over_7_5"] == 0.52
