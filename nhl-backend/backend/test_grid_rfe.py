"""Offline NHL backend unit tests (no model training, no network, no data).

Mirrors ``mlb-backend/backend/test_grid_rfe.py`` structurally:

  * folds.make_folds   — the MLB-style 30-day warm-up gate (the FIRST
                         validation window cannot start before first core
                         date + WARMUP_DAYS), expanding trains, strict
                         train<val ordering, MIN_VAL_FOLD_GAMES disclosure,
                         full observed-window retention, final-partial-window
                         retention;
  * folds.canonical_sort — the ONE row order the fold labels are valid for
                         (fold indices are POSITIONS): a total order whose
                         result is independent of arrival order, whose fold
                         membership survives a shuffle, and which every OOF
                         consumer applies before generating fold labels;
  * feature views      — linear/tree routing over the ONE master list (the
                         raw per-side block is tree-only; the categorical
                         team-ID pair is tree-only; linear_view is a pure
                         diff+anchor projection);
  * blend weights      — the rolling SLSQP re-earn contract (logit space,
                         simplex, exact 1.0 total, mismatched members
                         skipped, best-single-member takeover);
  * config pins        — MLB-tuned member params copied exactly, 1-sigma
                         RFE bar, grid/geometry constants, the 32-team ID
                         map and goalie serving contract;
  * manifest parity    — FEATURE_MANIFEST / CANDIDATE_MANIFEST match the
                         served contract name-for-name;
  * retention          — the blanket 10-day window with NHL's SHAP
                         filename aging (game ids embed YYYYMMDD).

Run:  python nhl-backend/backend/test_grid_rfe.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

import config                                        # noqa: E402
import folds as folds_mod                            # noqa: E402
import features as feat_mod                          # noqa: E402
import distributions as dist_mod                     # noqa: E402
import moneyline as ml_mod                           # noqa: E402
import manifest                                      # noqa: E402

# ---------------------------------------------------------------------------
# Offline player-ratings stub. The MoneyPuck skater game-log archives are a
# 366 MB download and this suite is documented as offline/no-data. The stub
# returns the empty frame, which is the documented degradation path: every
# pl_* pool column falls back to its position prior.
feat_mod.ingestion.load_moneypuck_player_games = (
    lambda *args, **kwargs: pd.DataFrame())


# ── helpers ────────────────────────────────────────────────────────────────

TEAMS = ["ANA", "BOS", "BUF", "CAR", "CBJ", "CGY",
         "CHI", "COL", "DAL", "DET", "EDM", "FLA"]


def _synth_games(n_days: int = 60, games_per_day: int = 6, seed: int = 7,
                 start: str = "2025-10-01") -> pd.DataFrame:
    """One game per pair of disjoint teams per day (each team plays at most
    once daily — the ladder's strictly-increasing gameday gate)."""
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp(start)
    pk = 2025010000
    for d in range(n_days):
        day = (base + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for i in range(games_per_day):
            home, away = TEAMS[i], TEAMS[i + games_per_day]
            pk += 1
            hs = int(rng.poisson(3.1))
            as_ = int(rng.poisson(2.7))
            rows.append({
                "game_id": f"{day.replace('-', '')}_{away}@{home}",
                "season": 2025,
                "gameday": day,
                "home_team": home, "away_team": away,
                "home_score": hs, "away_score": as_,
            })
    return pd.DataFrame(rows)


def _feature_frame(n: int = 5, seed: int = 11) -> pd.DataFrame:
    """A frame carrying every served contract column + team abbreviations."""
    cols = config.MONEYLINE_FEATURE_COLS
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    df["home_team"] = ["TOR", "BOS", "NYR", "EDM", "VGK"]
    df["away_team"] = ["MTL", "SEA", "TBL", "CGY", "FLA"]
    return df


# ── folds: the 30-day warm-up gate ─────────────────────────────────────────

def test_warmup_first_window_starts_warmup_days_after_first_core_date():
    df = _synth_games(n_days=60, games_per_day=6)
    folds = folds_mod.make_folds(df, date_col="gameday")
    assert folds, "expected folds on a dense 60-day slate"
    first_core = pd.Timestamp("2025-10-01")
    assert folds[0].val_start == first_core + pd.Timedelta(days=config.WARMUP_DAYS), (
        f"first validation window started {folds[0].val_start.date()} — "
        f"the 30-day warm-up gate leaked early games into validation")
    # No validation row predates the warm-up boundary.
    for f in folds:
        assert pd.to_datetime(df.loc[f.val_idx, "gameday"]).min() >= f.val_start


def test_folds_are_expanding_and_strictly_prior():
    df = _synth_games(n_days=60, games_per_day=6)
    folds = folds_mod.make_folds(df, date_col="gameday")
    assert len(folds) > 2, f"expected multiple folds, got {len(folds)}"
    sizes = [len(f.train_idx) for f in folds]
    assert all(b >= a for a, b in zip(sizes, sizes[1:])), \
        f"training folds not expanding: {sizes}"
    for f in folds:
        tr_end = pd.to_datetime(df.loc[f.train_idx, "gameday"]).max()
        va_start = pd.to_datetime(df.loc[f.val_idx, "gameday"]).min()
        assert tr_end < va_start, (
            f"fold {f.fold_id}: train ends {tr_end.date()} on/after "
            f"validation start {va_start.date()}")
    # Validation windows are the 7-day cadence, non-overlapping, chronological.
    for a, b in zip(folds, folds[1:]):
        assert a.val_start < a.val_end < b.val_start
        assert (b.val_start - a.val_start).days == config.RETRAIN_CADENCE_DAYS


def test_every_observed_window_is_retained_and_thin_ones_disclosed():
    """2026-09-30 contract: windows are never dropped for thinness.

    The previous MIN_VAL_FOLD_GAMES skip silently removed the playoff weeks
    and season ramps from the OOF population — the 2026-09-30 production run
    trained on 366 of 2795 core games it never validated, and dropped the
    final FULL-length tail too (only a partial tail was kept). Thin windows
    are now retained and DISCLOSED via undersized_windows, and every eligible
    game after the warm-up is validation evidence exactly once.
    """
    # 3 games/day = 21 games per 7-day window < MIN_VAL_FOLD_GAMES (40):
    # every window is below the old gate, so under the old contract only the
    # final partial tail survived.
    df = _synth_games(n_days=60, games_per_day=3, seed=13)
    folds = folds_mod.make_folds(df, date_col="gameday")
    assert folds, "a sparse slate still produces folds"
    # 60 observed dates, warm-up index 30, 7-date cadence → windows over
    # dates 30..36, 37..43, 44..50, 51..57, 58..59 (5 windows, last partial).
    assert len(folds) == 5, \
        f"expected all 5 observed windows retained, got {len(folds)}"
    # Every eligible game after the warm-up boundary is validated exactly once.
    covered = sorted(idx for f in folds for idx in f.val_idx)
    first_val_start = folds[0].val_start
    eligible = sorted(df.index[pd.to_datetime(df["gameday"]) >= first_val_start])
    assert covered == eligible, (
        "the OOF population no longer covers every eligible game — "
        "a window was dropped")
    for a, b in zip(folds, folds[1:]):
        assert a.val_start < a.val_end < b.val_start

    # Thin windows are disclosed by name, and disclosure never invents folds.
    thin = folds_mod.undersized_windows(folds)
    assert thin == [f for f in folds
                    if len(f.val_idx) < config.MIN_VAL_FOLD_GAMES]
    assert all(len(f.val_idx) > 0 for f in thin)

    # The geometry is independent of game density: a dense slate yields the
    # same window count, with its thin windows disclosed rather than filtered.
    dense = _synth_games(n_days=60, games_per_day=6)
    dense_folds = folds_mod.make_folds(dense, date_col="gameday")
    assert len(dense_folds) == len(folds)
    assert all(len(f.val_idx) > 0 for f in dense_folds)


def test_the_final_full_length_tail_is_retained():
    """The 2026-09-30 run's final window was 7 full observed dates carrying 2
    games — under the old rule it was NOT a partial tail and was dropped
    entirely, losing the newest games from OOF. Whatever the tail's length,
    it is retained."""
    # 58 observed dates: warm-up consumes 30, leaving windows over dates
    # 30..36, 37..43, 44..50, 51..57 — four FULL 7-date windows (no partial),
    # the last one necessarily sparse at 3 games/day.
    df = _synth_games(n_days=58, games_per_day=3, seed=13)
    folds = folds_mod.make_folds(df, date_col="gameday")
    assert len(folds) == 4, \
        f"expected the full-length final tail retained, got {len(folds)}"
    assert folds[-1].is_partial_tail is False
    assert len(folds[-1].val_idx) > 0


# ── folds: the ONE row order the fold labels are valid for ────────────────
# make_folds returns index LABELS, and the OOF consumers look those rows up
# POSITIONALLY after their own reset_index(drop=True). Every caller used to sort
# on the date column ALONE, and a single-column sort_values is an UNSTABLE
# quicksort — so two callers over the same data disagreed on the order of
# same-date games. The right games stayed in every fold (make_folds selects by
# DATE, so membership was never at risk); the boosting members were simply
# handed them in a different order under a fixed seed, which made a run
# unreproducible. canonical_sort is the one order both sides agree on.


def test_canonical_sort_is_a_total_order_independent_of_arrival_order():
    df = _synth_games(n_days=60, games_per_day=6)
    canonical = folds_mod.canonical_sort(df, "gameday")
    # Same games, same order, from any arrival order.
    arrived = df.sample(frac=1.0, random_state=3)
    shuffled = folds_mod.canonical_sort(arrived, "gameday")
    assert canonical["game_id"].tolist() == shuffled["game_id"].tolist(), \
        "canonical_sort is not order-independent — its labels are not a total order"
    # Fresh RangeIndex: fold labels are POSITIONS in exactly this frame.
    assert canonical.index.tolist() == list(range(len(df)))
    # Same-date ties break on the tiebreaker column, not on arrival order.
    assert bool(canonical.groupby("gameday")["game_id"]
                .apply(lambda s: s.is_monotonic_increasing).all())
    # The hazard itself: over a frame that ARRIVES in another order, a
    # date-only sort does NOT agree with it.
    date_only = arrived.sort_values("gameday").reset_index(drop=True)
    assert canonical["game_id"].tolist() != date_only["game_id"].tolist(), \
        "a date-only sort now agrees with canonical_sort — the pin is vacuous"


def test_fold_membership_survives_a_shuffled_arrival_order():
    df = _synth_games(n_days=60, games_per_day=6)
    canonical = folds_mod.canonical_sort(df, "gameday")
    shuffled = canonical.sample(frac=1.0, random_state=5).reset_index(drop=True)
    ref_folds = folds_mod.make_folds(canonical, date_col="gameday")
    arr_folds = folds_mod.make_folds(shuffled, date_col="gameday")
    assert len(arr_folds) == len(ref_folds)
    for ref, arr in zip(ref_folds, arr_folds):
        # Membership is a SET property; the ORDER inside a fold is what
        # canonical_sort pins. Same games either way.
        assert (set(canonical.loc[ref.train_idx, "game_id"])
                == set(shuffled.loc[arr.train_idx, "game_id"]))
        assert (set(canonical.loc[ref.val_idx, "game_id"])
                == set(shuffled.loc[arr.val_idx, "game_id"]))
    # Regenerating the labels on the canonicalized arrival frame reproduces
    # the production fold objects exactly — labels included.
    regen = folds_mod.make_folds(
        folds_mod.canonical_sort(shuffled, "gameday"), date_col="gameday")
    assert [f.val_idx.tolist() for f in regen] == \
           [f.val_idx.tolist() for f in ref_folds]


def test_no_fold_consumer_reintroduces_a_date_only_sort():
    """A bare sort_values(date_col) anywhere ahead of make_folds reopens the
    label-vs-position gap, so the canonical order is pinned at each call site
    by an ASSIGNMENT (a comment mentioning it does not satisfy this)."""
    import re
    pattern = re.compile(r"=\s*folds_mod\.canonical_sort\(")
    for fname in ("moneyline.py", "distributions.py",
                  "master_pipeline.py", "feature_selection.py"):
        src = (BACKEND_DIR / fname).read_text(encoding="utf-8")
        canonical_at = pattern.search(src)
        make_at = src.find("folds_mod.make_folds")
        assert canonical_at is not None, \
            f"{fname} never canonicalizes — its fold labels are positions "\
            f"under an order it does not pin"
        assert make_at != -1 and canonical_at.start() < make_at, \
            f"{fname} generates fold labels before canonicalizing the frame"


def test_member_oof_is_invariant_to_the_arrival_row_order():
    """Behavioural guardrail, not a decorative one.

    The stand-in members below are deliberately ROW-ORDER SENSITIVE (they
    weight training rows by position), which is the property the real fixed-seed
    boosters share. If walk_forward_oof generated fold labels under one row
    order and applied them under another, every training set is permuted and
    every prediction moves. Reverting moneyline.py to the date-only sort — or
    leaving a consumer un-canonicalized — fails this.
    """
    games = feat_mod.build_game_features(_synth_games(n_days=40))
    canonical = folds_mod.canonical_sort(games, "gameday")
    shuffled = canonical.sample(frac=1.0, random_state=11).reset_index(drop=True)

    class _OrderSensitiveModel:
        def __init__(self, name):
            self.name = name

        def fit(self, X, y, **kwargs):
            w = np.arange(1, len(y) + 1, dtype=float)
            self.p = float(np.average(np.asarray(y, dtype=float), weights=w))
            return self

        def predict_proba(self, X):
            p = np.full(len(X), self.p, dtype=float)
            return np.column_stack([1.0 - p, p])

    class _OrderSensitiveRegressor:
        def fit(self, df):
            w = np.arange(1, len(df) + 1, dtype=float)
            self.h = float(np.average(df["home_score"].to_numpy(float), weights=w))
            self.a = float(np.average(df["away_score"].to_numpy(float), weights=w))
            return self

        def predict(self, df):
            return (np.full(len(df), self.h), np.full(len(df), self.a))

    def _fake_member(name, fold=False, n_estimators=None, causal=False):
        return _OrderSensitiveModel(name)

    # The production path: each OOF canonicalizes the frame it is HANDED and
    # generates its own folds from that same canonical order.
    from unittest.mock import patch as _patch
    with _patch.object(ml_mod, "_make_member", side_effect=_fake_member), \
            _patch.object(dist_mod, "ScoreRegressor", _OrderSensitiveRegressor):
        ref = ml_mod.walk_forward_oof(canonical)["oof"]
        arr = ml_mod.walk_forward_oof(shuffled)["oof"]
        ref_d = dist_mod.walk_forward_oof(canonical)["oof"]
        arr_d = dist_mod.walk_forward_oof(shuffled)["oof"]

    # The order-sensitive members are actually sensitive — otherwise the
    # invariance below would be vacuously true.
    assert not np.allclose(ref["p_xgboost"].to_numpy(float),
                           np.full(len(ref), 0.5)), \
        "the stand-in member is not row-order sensitive; the pin proves nothing"

    pcols = [f"p_{m}" for m in config.ENSEMBLE_MEMBERS] + ["p_ensemble"]
    a = arr.set_index("game_id").sort_index()
    r = ref.set_index("game_id").sort_index()
    assert a.index.tolist() == r.index.tolist()
    for col in pcols:
        np.testing.assert_allclose(a[col].to_numpy(float), r[col].to_numpy(float),
                                   rtol=0, atol=1e-12,
                                   err_msg=f"{col} moved under a different "
                                           f"arrival row order")

    ad = arr_d.set_index("game_id").sort_index()
    rd = ref_d.set_index("game_id").sort_index()
    assert ad.index.tolist() == rd.index.tolist()
    for col in ("mu_h", "mu_a"):
        np.testing.assert_allclose(ad[col].to_numpy(float), rd[col].to_numpy(float),
                                   rtol=0, atol=1e-12,
                                   err_msg=f"{col} moved under a different "
                                           f"arrival row order")


# ── feature views: the ONE list, routed per model family ──────────────────

def test_linear_view_excludes_raw_sides_and_team_ids():
    df = _feature_frame()
    lv = ml_mod.member_matrix("elasticnet", df)
    expected = [c for c in config.active_moneyline_feature_cols()
                if c not in config.RAW_PER_SIDE_COLS]
    assert list(lv.columns) == expected
    assert "is_home" in lv.columns                       # constant anchor
    assert not ({"home_team_id", "away_team_id"} & set(lv.columns))
    assert not (config.RAW_PER_SIDE_COLS & set(lv.columns))


def test_tree_view_carries_the_categorical_team_id_pair():
    df = _feature_frame()
    tv = ml_mod.member_matrix("xgboost", df)
    lgb = ml_mod.member_matrix("lightgbm", df)
    active = list(config.active_moneyline_feature_cols())
    active_set = set(active)
    # Scenario B (2026-12-14): the XGBoost moneyline view is the raw-side
    # view. Twin diffs (both halves served) are dropped; diffs with no side
    # twin stay, because nothing replaces them.
    twin_diffs = {c for c in active if c.endswith("_diff")
                  and f"{c[:-5]}_home" in active_set
                  and f"{c[:-5]}_away" in active_set}
    assert twin_diffs, "contract sanity: there are twin diffs to drop"
    want = (set(active) - twin_diffs) | set(config.TREE_CATEGORICAL_COLS)
    assert set(tv.columns) == want, "tree view must be raw-side contract + team-ID pair"
    assert not (twin_diffs & set(tv.columns)), "a twin diff survived the sides view"
    assert {"off_rating_diff", "def_rating_diff", "net_rating_diff"} <= set(tv.columns)
    assert len(tv.columns) == len(set(tv.columns)), "duplicate column in tree view"
    assert list(tv[config.TREE_CATEGORICAL_COLS].dtypes) == ["int64", "int64"]
    # Scenario E (2026-12-16): LightGBM carries the FULL tree view — every
    # active numeric column (diff + raw sides) plus the team-ID pair.
    assert config.MONEYLINE_LGB_FULL_TREE is True
    assert set(lgb.columns) == set(active) | set(config.TREE_CATEGORICAL_COLS)
    assert twin_diffs <= set(lgb.columns), "LightGBM full view must keep the diffs"
    assert list(lgb[config.TREE_CATEGORICAL_COLS].dtypes) == ["int64", "int64"]
    # The linear family never sees the pair; tree_numeric_columns() agrees.
    assert "home_team_id" not in feat_cols_tree_numeric()


def feat_cols_tree_numeric() -> list[str]:
    import features as feat_mod
    cols = feat_mod.tree_numeric_columns()
    assert not ({"home_team_id", "away_team_id"} & set(cols))
    assert cols == config.active_moneyline_feature_cols()
    return cols


def test_team_category_ids_stable_with_unknown_fallback():
    import features as feat_mod
    df = _feature_frame(5)
    ids = feat_mod.team_category_ids(df)
    assert int(ids.loc[0, "home_team_id"]) == config.NHL_TEAM_ID["TOR"]
    assert int(ids.loc[1, "away_team_id"]) == config.NHL_TEAM_ID["SEA"]
    # Unseen / historical / defunct abbreviations map to the reserved UNK slot
    # (only the 32 active franchises are in NHL_TEAM_ID — ATL/PHX are not).
    assert config.team_category_id("XYZ") == config.UNK_TEAM_ID
    assert config.team_category_id(None) == config.UNK_TEAM_ID
    assert config.team_category_id("ATL") == config.UNK_TEAM_ID
    assert config.team_category_id(" tor ") == config.NHL_TEAM_ID["TOR"]


def test_single_list_active_matches_universe_after_reset():
    config.reset_feature_subset()
    assert config.active_moneyline_feature_cols() == list(config.MONEYLINE_FEATURE_COLS)
    # The candidate pool never overlaps the served universe.
    assert not (set(config.RFE_CANDIDATE_COLS) & set(config.MONEYLINE_FEATURE_COLS))
    # Subset application rebuilds in canonical pool order and validates.
    try:
        cols = list(config.MONEYLINE_FEATURE_COLS)[:5]
        config.set_feature_subset(cols)
        assert config.active_moneyline_feature_cols() == cols
    finally:
        config.reset_feature_subset()


# ── blend weights: the rolling SLSQP re-earn contract ─────────────────────

def _member_preds(n: int = 400, seed: int = 5):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(float)
    mk = lambda strength, off: np.clip(
        0.5 + off + strength * (y - 0.5) + rng.normal(0, 0.15, n), 0.02, 0.98)
    return y, {"xgboost": mk(0.30, 0.02), "lightgbm": mk(0.26, -0.01),
               "elasticnet": mk(0.22, 0.0)}


def test_blend_weights_sum_exactly_to_one():
    y, members = _member_preds()
    w = ml_mod.compute_adaptive_weights(members, y)
    assert set(w) == set(config.ENSEMBLE_MEMBERS)
    assert abs(sum(w.values()) - 1.0) < 1e-9, f"weights do not sum to 1: {w}"
    assert all(v >= 0.0 for v in w.values())


def test_blend_skips_mismatched_members_and_renormalizes():
    y, members = _member_preds()
    broken = dict(members)
    broken["lightgbm"] = members["lightgbm"][:-1]        # wrong length
    broken["elasticnet"] = None                          # failed member
    w = ml_mod.compute_adaptive_weights(broken, y)
    assert "lightgbm" not in w and "elasticnet" not in w
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_blend_best_member_takeover_and_empty_inputs():
    y, members = _member_preds()
    perfect = dict(members)
    perfect["xgboost"] = np.clip(y, 1e-7, 1 - 1e-7)      # near-zero logloss
    w = ml_mod.compute_adaptive_weights(perfect, y)
    assert w["xgboost"] >= 0.99, f"best member did not take over: {w}"
    # Empty pool / empty labels degrade to empty dicts, never raise.
    assert ml_mod.compute_adaptive_weights({}, y) == {}
    assert ml_mod.compute_adaptive_weights(members, np.array([])) == {}
    # A single surviving member takes the entire weight.
    w1 = ml_mod.compute_adaptive_weights({"lightgbm": members["lightgbm"]}, y)
    assert w1 == {"lightgbm": 1.0}


def test_blend_is_logit_space_simplex_slsqp():
    # The optimizer runs over the simplex (bounds [0,1], eq sum-1) in LOGIT
    # space: an interior optimum must respect both constraints structurally.
    y, members = _member_preds()
    w = ml_mod.compute_adaptive_weights(members, y)
    assert max(w.values()) < 1.0 and min(w.values()) > 0.0, \
        f"interior optimum collapsed to a vertex without cause: {w}"


# ── config pins: MLB copies + geometry ─────────────────────────────────────

def test_ensemble_members_are_the_mlb_ensemble():
    assert config.ENSEMBLE_MEMBERS == ["xgboost", "lightgbm", "elasticnet"]
    assert config.LINEAR_MEMBERS if False else True  # LINEAR_MEMBERS lives in moneyline
    assert ml_mod.LINEAR_MEMBERS == {"elasticnet"}


def test_member_params_nhl_tuned_xgb_plus_mlb_copies():
    """The NHL tree blocks are TUNED ON NHL DATA under the CAUSAL protocol.
    The v2 exercise (tmp_audit/TUNING_VERDICT_V2.md; 120 Optuna trials,
    no-fence spaces incl. L1/L2 and the protocol knobs) ran in the
    MACHINE-STABLE regime — xgb nthread=1, so thread-order float
    reductions are gone and every walk is run-to-run deterministic
    (xgb member OOF spread 26.7 bps across thread regimes without the
    pin; the 19:56 zero-weight surprise was that artifact). Cross-machine
    BIT-identity is a separate boundary, measured on the 2026-09-29 run:
    lgbm/elasticnet reproduce bit-identically across machines and library
    versions, while xgb additionally requires the serving environment's
    build (Kaggle 3.2.0 ll=0.67625 vs local 3.4.0 ll=0.67382 on the same
    frame) — weights are earned where the model serves. XGB v2 gates:
    seeds +33.1/+35.2/+16.2 (all hold), member sealed last-4 +6.3, blend
    full −5.3. The LGBM v2 candidate REVERSED on the sealed last-4
    (−106.4 bps; third documented tune-gain-does-not-survive-the-holdout)
    so the LGBM v1 block stands. Elastic-net remains the shared MLB block.
    v3 (2026-10-21, 30 Optuna trials from scratch, num_threads=1, 5-fold
    tune + sealed last-4 x seeds 42/43/44): LGBM trial1 adopted — 6/6
    paired WINs (tune −17/−17/−22, sealed −33/−88/−61 bps), blend serve
    0.66953 vs 0.66981 (−2.8 bps). XGB: no challenger passed the gate."""
    # SCENARIO B (2026-12-14): both tree blocks are the full R-sides retune
    # winner on the raw-side view (tune folds[:-4], seeds 42/43/44; pooled
    # 0.66747 vs 0.66761 incumbent). The v1/v2/v3 provenance above is the
    # history of the blocks these supersede.
    xg = config.XGBOOST_PARAMS
    assert (xg["max_depth"], xg["min_child_weight"],
            round(xg["gamma"], 10), round(xg["subsample"], 10),
            round(xg["colsample_bytree"], 10),
            round(xg["colsample_bylevel"], 10),
            round(xg["colsample_bynode"], 10),
            round(xg["learning_rate"], 10),
            round(xg["reg_lambda"], 10), round(xg["reg_alpha"], 10),
            xg["grow_policy"], xg["max_bin"], xg["nthread"]) == \
        (3, 8.430416363132162, 2.5875033093, 0.6206734910, 0.2352215011,
         0.5546394683, 0.6418146137, 0.0441281369, 6.9087107913,
         0.0002516900, "depthwise", 341, 1)
    # The tuned tree count rides in as the probe CEILING; the causal
    # mechanism still ships each fold at PRIOR folds' measured median.
    assert (config.XGBOOST_FOLD_ROUNDS, config.XGBOOST_EARLY_STOP) == (1481, 61)
    assert "n_estimators" not in xg
    lg = config.LIGHTGBM_PARAMS
    assert (lg["n_estimators"], lg["max_depth"], lg["num_leaves"],
            lg["min_child_samples"], round(lg["min_gain_to_split"], 10),
            round(lg["bagging_fraction"], 10), lg["bagging_freq"],
            round(lg["feature_fraction"], 10),
            round(lg["feature_fraction_bynode"], 10),
            round(lg["learning_rate"], 10), lg["extra_trees"],
            lg["max_bin"], round(lg["reg_lambda"], 10),
            round(lg["reg_alpha"], 10)) == \
        (172, 6, 71, 66, 0.5494477791, 0.7098161410, 1, 0.5453388587,
         0.5717868931, 0.0272961609, True, 432, 0.0134499853, 0.0001627950)
    en = config.ELASTICNET_PARAMS
    assert (en["l1_ratio"], en["C"], en["max_iter"]) == (0.5, 0.03, 4000)
    # Elastic-net numeric parity against the MLB source of truth, verified
    # in-tree. The tree blocks are deliberately decoupled (NHL-tuned under
    # the causal, machine-stable protocol) and are NOT parity-checked
    # against MLB.
    mlb_config_path = BACKEND_DIR.parents[1] / "mlb-backend" / "backend" / "config.py"
    assert mlb_config_path.exists()
    text = mlb_config_path.read_text(encoding="utf-8", errors="replace")
    for token in ('"l1_ratio": 0.5', '"C": 0.03'):
        assert token in text, f"MLB elastic-net param {token} drifted in-tree"


def test_config_pins_one_sigma_bar():
    """The NHL RFE commit bar is 1 standard error of the PAIRED per-game
    logloss difference — numeric parity with the MLB RFE bar
    (RFE_NOISE_SIGMA = 1.0, same 0.0005 floor and AUC/ECE guards)."""
    assert config.RFE_NOISE_SIGMA == 1.0
    assert config.RFE_COMMIT_SE_MULTIPLE == 1.0
    mlb_config_path = BACKEND_DIR.parents[1] / "mlb-backend" / "backend" / "config.py"
    text = mlb_config_path.read_text(encoding="utf-8", errors="replace")
    import re as _re
    m = _re.search(r"RFE_NOISE_SIGMA\s*=\s*([0-9.]+)", text)
    assert m and float(m.group(1)) == 1.0, "MLB RFE bar drifted from 1σ"


def test_config_geometry_and_contract_pins():
    assert config.NHL_FIRST_SEASON == 2023
    assert config.WARMUP_DAYS == 30
    assert config.MIN_VAL_FOLD_GAMES == 40  # disclosure threshold, not a filter
    assert config.RETRAIN_CADENCE_DAYS == 7
    assert config.ELO_K == 20.0 and config.ELO_HOME_ADV == 65.0
    assert abs(config.ELO_REVERT_FACTOR - 1 / 3) < 1e-12
    assert config.SPREAD_GRID == list(range(-8, 9))
    assert config.TOTAL_GRID == list(range(4, 13))
    assert config.HALF_STOP_LINES == [-0.5, 0.5]
    assert config.RUN_ENGINE_FIXED_TOTALS == (5, 6, 7)
    assert config.RUN_ENGINE_CANONICAL_SPREADS == (1, 2)
    assert len(config.NHL_TEAM_ID) == 32
    assert set(config.NHL_TEAM_ID) == {
        "ANA", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL", "DAL", "DET",
        "EDM", "FLA", "LAK", "MIN", "MTL", "NJD", "NSH", "NYI", "NYR", "OTT",
        "PHI", "PIT", "SEA", "SJS", "STL", "TBL", "TOR", "UTA", "VAN", "VGK",
        "WPG", "WSH"}
    assert config.UNK_TEAM_ID == 99
    assert config.TREE_CATEGORICAL_COLS == ["home_team_id", "away_team_id"]
    assert config.GOALIE_FIELDS == [
        "g_home_name", "g_home_sv_pct", "g_home_gaa", "g_home_starts",
        "g_away_name", "g_away_sv_pct", "g_away_gaa", "g_away_starts"]


# ── manifest parity ────────────────────────────────────────────────────────

def test_manifest_validate_parity():
    problems = manifest.validate()
    assert problems == [], f"FEATURE_MANIFEST out of parity: {problems}"


def test_candidate_manifest_parity():
    problems = config.assert_candidate_manifest_parity()
    assert problems == [], f"CANDIDATE_MANIFEST out of parity: {problems}"
    # Every documented candidate carries the tree-only raw-side routing.
    from manifest import CANDIDATE_MANIFEST
    for name, meta in CANDIDATE_MANIFEST.items():
        if name.endswith("_home") or name.endswith("_away"):
            assert meta["model_family_availability"] == ["tree"]
        else:
            assert set(meta["model_family_availability"]) == {"linear", "tree"}


# ── grid keys ──────────────────────────────────────────────────────────────

def test_grid_key_formatting():
    assert dist_mod._grid_key("p_over", 8) == "p_over_8"
    assert dist_mod._grid_key("p_over", 8.5) == "p_over_8_5"
    assert dist_mod._grid_key("p_home_cover", -2) == "p_home_cover_m2"
    assert dist_mod._grid_key("p_home_cover", -0.5) == "p_home_cover_m0_5"
    assert dist_mod._grid_key("p_home_cover", 0.5) == "p_home_cover_0_5"


# ── retention: blanket 10-day window, NHL filename-aged SHAP ──────────────

def test_retention_board_families_age_out_on_the_10_day_window():
    """Blanket 10-day window (anchor -10 .. anchor): dated board families
    keep inside and go stale together beyond it; the frontend serves a
    rolling 10 days, never a historical archive. The SHAP entries here use
    the LEGACY date-embedded id (YYYYMMDD_AWAY@HOME); official NHL numeric
    ids carry no date and are covered in test_run_engine_pit."""
    import retention_policy as rp

    keep = {"current", "seen", "protected"}
    retention_dates = {"20260914", "20260920", "20260923"}
    for rel in (
        "nhl-backend/data_delivery/nhl_moneyline_v1_20260920.json",
        "nhl-backend/data_delivery/nhl_run_engine_markets_20260920.csv",
        "nhl-backend/data_delivery/nhl_run_engine_markets_20260920.meta.json",
        "nhl-backend/data_delivery/nhl_predictions_history_20260920.csv",
        "nhl-backend/data_delivery/nhl_goalie_matchup_20260920.json",
        "nhl-backend/data_delivery/nhl_shap_game_20260920_TOR@MTL.csv",
    ):
        verdict = rp.classify_artifact(
            rel, seen=set(), retention_dates=retention_dates,
            recent_dates=set(), board_dates=set(), anchor_date="20260923")
        assert verdict in keep, f"{rel} classified {verdict} — in-window keep broken"

    # Older than the window: every card family is stale TOGETHER.
    for rel in (
        "nhl-backend/data_delivery/nhl_moneyline_v1_20260911.json",
        "nhl-backend/data_delivery/nhl_run_engine_markets_20260911.csv",
        "nhl-backend/data_delivery/nhl_run_engine_markets_20260911.meta.json",
        "nhl-backend/data_delivery/nhl_predictions_history_20260911.csv",
        "nhl-backend/data_delivery/nhl_shap_game_20260911_TOR@MTL.csv",
    ):
        verdict = rp.classify_artifact(
            rel, seen=set(), retention_dates=set(), recent_dates=set(),
            board_dates=set(), anchor_date="20260923")
        assert verdict == "stale", f"{rel} classified {verdict} — survives the window"

    # A board STILL TRACKED keeps its COMPANIONS even outside the window.
    with_board = rp.classify_artifact(
        "nhl-backend/data_delivery/nhl_predictions_history_20260911.csv",
        seen=set(), retention_dates=set(), recent_dates=set(),
        board_dates={"20260911"}, anchor_date="20260923")
    assert with_board == "current"

    # ...but in the NHL the tracked board IS the markets family, so it must
    # not be its own companion: a board-backed board would put its own date
    # into board_dates and rescue itself out of the window forever. MLB
    # cannot have this shape - its board is todays_games_, a separate and
    # non-board-backed family.
    self_rescue = rp.classify_artifact(
        "nhl-backend/data_delivery/nhl_run_engine_markets_20260911.csv",
        seen=set(), retention_dates=set(), recent_dates=set(),
        board_dates={"20260911"}, anchor_date="20260923")
    assert self_rescue == "stale", (
        "the markets board reprieved itself via its own date in board_dates; "
        "the board family must be allowlisted and NOT board-backed")

    # Backfill safety: artifacts NEWER than the run's anchor keep.
    backfill = rp.classify_artifact(
        "nhl-backend/data_delivery/nhl_moneyline_v1_20260930.json",
        seen=set(), retention_dates=set(), recent_dates=set(),
        board_dates=set(), anchor_date="20260923")
    assert backfill == "current"

    # Series / never-delete families are untouched by the window.
    for rel in (
        "nhl-backend/data_delivery/nhl_run_engine_monitor_20260911.json",
        "nhl-backend/data_delivery/models/nhl_ensemble_latest.joblib",
        "nhl-backend/data_delivery/nhl_production_cards_history.csv",
        "nhl-backend/data_delivery/nhl_production_cards_history.meta.json",
        "nhl-backend/data_delivery/nhl_feature_selection_state.json",
        "nhl-backend/data_delivery/nhl_pipeline_summary.json",
        "nhl-backend/data_delivery/nhl_injury_snapshot_history.parquet",
        "nhl-backend/data_delivery/nhl_leave_events.json",
        "nhl-backend/data_delivery/nhl_pregame_availability_events.parquet",
        "nhl-backend/data_delivery/nhl_pregame_goalie_starters.parquet",
    ):
        verdict = rp.classify_artifact(
            rel, seen=set(), retention_dates=set(), recent_dates=set(),
            board_dates=set(), anchor_date="20260923")
        assert verdict == "protected", f"{rel} classified {verdict} — must be protected"

    # Training-process dumps are NOT masters (2026-09-30 retention audit):
    # they no longer belong in data_delivery at all (the pipeline writes them
    # to backend/run_diagnostics/). If a stale runner ever re-creates one
    # here it is DATELESS and UNREGISTERED — classify "stale" so the Phase 14
    # tripwire names it loudly instead of the old table silently protecting
    # it forever.
    for rel in (
        "nhl-backend/data_delivery/nhl_oof_moneyline.csv",
        "nhl-backend/data_delivery/nhl_oof_distribution.csv",
        "nhl-backend/data_delivery/nhl_fold_table.csv",
    ):
        assert not rp.is_never_delete(rel), f"{rel} must not be a master"
        verdict = rp.classify_artifact(
            rel, seen=set(), retention_dates=set(), recent_dates=set(),
            board_dates=set(), anchor_date="20260923")
        assert verdict == "stale", f"{rel} classified {verdict} — training dump back in delivery"

    # predictions_history is MLB's board-backed COMPANION contract: no
    # retention window of its own, kept while its board date is tracked
    # (the board family itself rides the blanket 10-day window, so the
    # companion ages out with it).
    fam = {f.family: f for f in rp.FAMILY_POLICY}["predictions_history"]
    assert fam.retention_days is None and fam.board_supported
    assert fam.allowlisted

    # An unresolvable SHAP id is never guessed — protected.
    unresolvable = rp.classify_artifact(
        "nhl-backend/data_delivery/nhl_shap_game_TOR@MTL.csv",
        seen=set(), retention_dates=set(), recent_dates=set(),
        board_dates=set(), anchor_date="20260923")
    assert unresolvable == "protected"


def test_shap_age_uses_the_embedded_game_date():
    """Legacy date-embedded ids age by filename; official NHL numeric ids
    must NOT be truncated into a bogus date."""
    import retention_policy as rp
    rel = "nhl-backend/data_delivery/nhl_shap_game_20260921_TOR@MTL.csv"
    assert rp.shap_game_date(rel) == "20260921"
    assert rp.artifact_date(rel) == "20260921"
    assert rp.is_never_delete(rel) is False
    numeric = "nhl-backend/data_delivery/nhl_shap_game_2026020001.csv"
    assert rp.shap_game_date(numeric) is None
    assert rp.artifact_date(numeric) is None, \
        "a 10-digit NHL game id must never parse as a truncated date"


def test_training_diagnostics_live_outside_the_delivery_tree():
    """The training-process dump dir must sit OUTSIDE data_delivery/ (the
    2026-09-30 retention audit): delivery carries serving artifacts and
    cumulative serving state only, so the OOF stores and the fold table
    write to config.RUN_DIAGNOSTICS_DIR — local, gitignored, untouched by
    the delivery retention policy and the artifact sync."""
    import config

    diag = config.RUN_DIAGNOSTICS_DIR.resolve()
    delivery = config.DATA_DELIVERY_DIR.resolve()
    assert delivery not in diag.parents, \
        f"{diag} must not live inside the delivery tree {delivery}"
    assert diag != delivery


def test_retention_never_prunes_the_leave_ledger_or_injury_history():
    """The availability stack's two source-of-record masters are dateless and
    cumulative, so neither can age through a window: the leave ledger is
    replayed into stints on every run, and the injury snapshot history is the
    only record that a status was ever known.

    The 2026-09-29 13:14 run pruned nhl_leave_events.json in Phase 14 — after
    Phases 3/11 had loaded it fine — and the artifact-sync commit then deleted
    it from the repo. The ledger was dateless and unregistered, so it fell
    through classify_artifact's "dateless -> stale" branch. Registering both
    masters in EXACT_MASTER_NAMES is the whole fix; this pins it.
    """
    import retention_policy as rp

    for rel in (
        "nhl-backend/data_delivery/nhl_leave_events.json",
        "nhl-backend/data_delivery/nhl_injury_snapshot_history.parquet",
    ):
        assert rp.is_never_delete(rel), f"{rel} is not never-delete"
        verdict = rp.classify_artifact(
            rel, seen=set(), retention_dates=set(), recent_dates=set(),
            board_dates=set(), anchor_date="20260929")
        assert verdict == "protected", (
            f"{rel} classified {verdict} — retention must never prune a "
            "source-of-record master, even with an empty window")


def test_pruner_warns_loudly_before_deleting_a_dateless_file(caplog):
    """A dateless file that survives every keep-verdict and is not a SHAP
    card must trip a loud warning before its unlink — the 13:14 run deleted
    the ledger silently. The classification stays "stale" (the fix for a
    dateless master is registering it, not guessing), and a run-dated file
    going stale must NOT trip the warning."""
    import logging

    import master_pipeline as mp

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "nhl-backend" / "data_delivery"
        out_dir.mkdir(parents=True)
        dateless = out_dir / "nhl_some_unregistered_master.json"
        dateless.write_text("{}", encoding="utf-8")
        dated = out_dir / "nhl_calibration_20260612.json"
        dated.write_text("{}", encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger="nhl_master_pipeline"):
            mp._prune_old_artifacts(
                out_dir, "20260614", seen=set(), anchor_iso="2026-09-29")

        assert not dateless.exists(), (
            "the dateless file must still classify stale and be deleted; "
            "the tripwire documents, it does not reprieve")
        assert not dated.exists()
        dateless_warned = [r for r in caplog.records
                           if "STALE DATELESS" in r.getMessage()
                           and "nhl_some_unregistered_master.json"
                           in r.getMessage()]
        assert dateless_warned, (
            "retention deleted a dateless file without the loud "
            "STALE DATELESS warning")
        assert not any("nhl_calibration_20260612.json" in r.getMessage()
                       and "STALE DATELESS" in r.getMessage()
                       for r in caplog.records), (
            "a run-DATED stale file must not trip the dateless tripwire")


def test_pruner_does_not_warn_for_undated_shap_numeric_ids(caplog):
    """Official NHL numeric game ids carry no date token by design — SHAP
    cards age through the game-date map, so they are not "dateless strays"
    and must not trip the tripwire."""
    import logging

    import master_pipeline as mp

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "nhl-backend" / "data_delivery"
        out_dir.mkdir(parents=True)
        shap = out_dir / "nhl_shap_game_2026020001.csv"
        shap.write_text("a,b\n1,2\n", encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger="nhl_master_pipeline"):
            mp._prune_old_artifacts(
                out_dir, "20260614", seen=set(), anchor_iso="2026-09-29")

        assert shap.exists(), (
            "an unresolvable SHAP id is protected by classify_artifact — it "
            "must never be pruned at all")
        assert not any("STALE DATELESS" in r.getMessage()
                       for r in caplog.records), (
            "a SHAP card with a numeric game id is not a dateless stray; "
            "the tripwire must not fire for it")


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    for name, fn in fns:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(fns)} grid/RFE tests passed (offline, no data needed)")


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
    frame = pd.DataFrame({"home_score": hs, "away_score": aws, "game_id": [f"g{i}" for i in range(n)]})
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
