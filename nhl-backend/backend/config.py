"""Central configuration for the NHL production backend.

Structural mirror of ``nfl-backend/backend/config.py`` (which itself mirrors
MLB): single source of truth for every knob the production pipeline reads —
seeds, Elo parameters, trailing-window lookbacks, walk-forward fold geometry,
model hyperparameters, grids, and artifact paths.

The ensemble is MLB-IDENTICAL (XGBoost / LightGBM / elastic-net with MLB's
tuned member params; equal-thirds fold-0 priors with rolling SLSQP blend
re-earning in logit space). The feature contract is NHL-native (official NHL
API boxscore rollups + Elo + goalie-insensitive team stats).

Market-independence policy: no sportsbook/market data is ingested or used
anywhere in this backend. All outputs are model-derived/fair.
"""
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def resolve_run_end_date(pinned: str) -> str:
    """Resolve an NHL end-date pin with a stale-pin guard (T7, MLB parity).

    The Kaggle notebook pins a literal ``NHL_END_DATE`` for rebuilds
    ("omit = runs through today") and leaves the pin there afterwards —
    the window end (and the gameday bound derived from it) is that pin, so
    a pin that resolves before today would freeze the daily slate on every
    later run: the 2026-10-06 rebuild pinned 2026-10-06, and from
    2026-10-07 on the pipeline would keep re-predicting the 10-06 slate.
    The notebook is Kaggle-owned (standing guardrail: never edit it from
    the repo), so the PIPELINE defends itself instead: a pin before today
    extends to TODAY, keeping daily runs fresh.

    Semantics pinned to ``master_pipeline._env_end_bounds``:
      * only literal ``YYYY-MM-DD`` pins are ever extended — the 4-digit
        season-alias path (NHL_END_SEASON=2026 → Dec 31 / Jul 15 bounds)
        returns before this guard runs and is never rewritten;
      * "today" is the SAME clock as the default fallback (ET, the
        league's operational clock), so the guard cannot disagree with the
        no-pin default across a timezone boundary;
      * a pin that still reaches today, a deliberate future window (the
        lookahead NHL_END_DATE operators push past today), and malformed
        input all pass through untouched — ``_env_date`` keeps failing
        loudly on malformed input before this runs, and a same-day rebuild
        pin keeps working exactly as written.
    """
    try:
        pin = datetime.strptime(pinned, "%Y-%m-%d").date()
    except ValueError:
        return pinned
    today = datetime.now(ZoneInfo("America/New_York")).date()
    return today.isoformat() if pin < today else pinned

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent          # nhl-backend/
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DELIVERY_DIR = ROOT_DIR / "data_delivery"
MODELS_DIR = DATA_DELIVERY_DIR / "models"

#: Local-only diagnostic dump dir for TRAINING-process residue (OOF member
#: stores, the fold table) — deliberately OUTSIDE data_delivery/: the
#: delivery tree carries serving artifacts and cumulative serving state
#: only (2026-09-30 retention audit, MLB parity). Nothing on the frontend
#: or in any later pipeline stage reads these files back; they exist so a
#: finished run can be inspected offline. Never committed, never shipped,
#: never prune-protected — data_delivery's retention policy does not apply
#: here, and the dir is gitignored.
RUN_DIAGNOSTICS_DIR = ROOT_DIR / "run_diagnostics"

#: Versioned ledger of public non-medical leave-of-absence announcements
#: (Dahlin/Meier/Winterton shapes). No free live feed publishes these events
#: (verified 2026-09-29: the official NHL API serves no transactions
#: endpoint and ESPN carries no leave rows in either its injury or its
#: transactions payloads), so the ledger is the source of record. Every
#: event carries the UTC announcement instant — the moment the information
#: became public, which is exactly the point-in-time boundary the exclusion
#: replay needs. See ingestion.load_leave_events.
LEAVE_EVENTS_LEDGER = "nhl_leave_events.json"

SPORT_DIR_NAME = "nhl-backend"
REPO_SUBDIR = SPORT_DIR_NAME

# ---------------------------------------------------------------------------
# Reproducibility — explicit seeds for every stochastic component
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
NUMPY_SEED = 42

# ---------------------------------------------------------------------------
# Historical eligibility policy
# ---------------------------------------------------------------------------
# Data starts season 2023 (the 2023-24 NHL season). There is NO NFL-style
# warm-up season; instead the walk-forward carries an MLB-style 30-DAY
# warm-up: OOF validation windows begin only after the first 30 distinct
# dates of core data, so every fold trains on at least ~30 days of settled
# history. All of season 2023+ is OOF-eligible.
NHL_FIRST_SEASON = 2023
WARMUP_SEASONS: list[int] = []            # no warm-up season (30-day warm-up instead)
OOF_FIRST_SEASON = NHL_FIRST_SEASON       # OOF population starts here
CORE_SEASONS = list(range(OOF_FIRST_SEASON, 2027))   # 2023..2026 inclusive
ALL_SEASONS = CORE_SEASONS
# gameType 2 = regular season, 3 = playoffs (official NHL API convention).
GAME_TYPES = {2, 3}
GAME_TYPE_REG = 2
GAME_TYPE_POST = 3

# MLB-style warm-up: the first OOF validation index is this many observed
# game dates after the first core game date (fold geometry in folds.py).
WARMUP_DAYS = 30
MIN_TRAIN_DAYS = WARMUP_DAYS

# ---------------------------------------------------------------------------
# Elo (MLB values — K=20, home advantage 65, 1/3 season-to-season revert)
# ---------------------------------------------------------------------------
ELO_PRIOR = 1500.0
ELO_K = 20.0
ELO_SCALE = 400.0
ELO_HOME_ADV = 65.0
ELO_REVERT_FACTOR = 1 / 3     # applied at each season boundary
# Adopted 2026-10-20 (z=1.5 gate; walk-forward z=-1.67, n=3796): margin-of-
# victory multiplier on the Elo K update. False restores the binary update.
ELO_MARGIN_MULT = True

# ---------------------------------------------------------------------------
# Trailing windows (NHL game cadence is dense; windows are game-count based
# like MLB's, with the EWM halflife and rolling windows sized for ~3 games
# per team-week)
# ---------------------------------------------------------------------------
FORM_WINDOW = 5       # net goals/game window
WINPCT_WINDOW = 12    # trailing win% window (NFL/MLB value)
GOALS_AGAINST_WINDOW = 5   # trailing goals-allowed window
EWM_HALFLIFE = 3      # decaying-window halflife (games; dense NHL cadence)
# A goalie with only a relief cameo must not define the starter's rolling
# quality. The official boxscore provides per-goalie goals/shots; the threshold
# prevents short, non-representative appearances from dominating GAA/SV%.
MIN_GOALIE_TOI_MINUTES = 10.0
PBP_ROLL_WINDOW = 5   # trailing flat window for shot/faceoff candidate metrics
OPP_ADJ_WINDOW = 6    # opponent-adjusted trailing window (games)

# RFE commit gate (MLB parity, 2026-09-23: RFE_NOISE_SIGMA = 1.0 — the
# commit threshold is max(0.0005, 1.0 x paired per-game SE). The paired
# construction still makes junk features self-calibrate a high bar.
RFE_COMMIT_SE_MULTIPLE = 1.0
RFE_NOISE_SIGMA = 1.0
RFE_MAX_STEPS = 120

# ---------------------------------------------------------------------------
# Walk-forward fold geometry (observed-date based, NEVER season-day based)
# ---------------------------------------------------------------------------
RETRAIN_CADENCE_DAYS = 7   # validation-window width in observed game dates
# NOT a fold filter anymore (2026-09-30): every observed window is retained —
# the old skip silently thinned playoff and season-ramp stretches out of the
# OOF population (the 2026-09-30 run validated 2429 of 2795 core games, its
# last OOF window ending 2026-04-20 while data ran to 2026-09-29). This is
# now the disclosure threshold: windows under it are reported by name via
# folds.undersized_windows so thin validation evidence is visible, not hidden.
# (NFL's own fold filter uses 15; NHL regular-season weeks fill past 40.)
MIN_VAL_FOLD_GAMES = 40

# ---------------------------------------------------------------------------
# Feature set version
# ---------------------------------------------------------------------------
# Corrected hockey inputs + true XGB categories and shared fit/refit policy.
# Existing v1.1/v1.2 bundles require a full feature rebuild/OOF/refit, not reuse.
# v1.6 (2026-11-24): G3S240 goal ratings replace the Elo/win-pct strength block.
# v1.7 (2026-12-14): scenario B — the moneyline tree members (XGBoost,
# LightGBM) read the raw-side view (see MONEYLINE_TREE_SIDES_ONLY) and both
# carry their re-tuned blocks. A stale v1.6 bundle was fit on the diff view
# and must not serve it.
# v1.8 (2026-12-16): scenario E — LightGBM reads the FULL tree view (diff +
# raw-side + team IDs, see MONEYLINE_LGB_FULL_TREE) with the same shipped
# params. XGBoost keeps the raw-side view and Elastic Net keeps diff-only.
# A stale v1.7 bundle was fit on the raw-side LightGBM view and must not
# serve it.
FEATURE_SET_VERSION = "nhl-prod-v1.8-lgb-full-tree-e"

# ---------------------------------------------------------------------------
# Moneyline calibration (MLB structural parity; favored-team space ONLY)
# ---------------------------------------------------------------------------
CALIBRATION_MODE = "platt"
MIN_OOF_FOR_FIT = 300

# Prequential per-fold calibration gate (2026-10-01 remediation):
# fold k's per-fold Platt map is applied only when a candidate
# fitted on the EARLIER part of the prior evidence beats the raw
# blend on the MOST RECENT slice of it (a nested prequential
# holdout — the only out-of-sample evidence that exists before
# fold k). Without the gate, a 2-parameter map fitted on rolling
# near-calibrated evidence adds variance, not signal: the 2026-10-01
# run moved logloss 0.67583->0.67731, brier 0.24148->0.24217 and
# ECE 0.01036->0.01466 while the pooled serving calibrator sat at
# a=1.0124 b=-0.0069.
CAL_GATE_HOLDOUT_FRAC = 0.25   # tail slice of prior evidence held out
CAL_GATE_MIN_HOLDOUT = 200     # minimum rows in the nested holdout
# Materiality bar, not a rounding tolerance: on the 2026-10-01
# population the 48 fittable folds' nested-holdout gains average
# ~-1.25e-3 nats with SD ~2.7e-3 (best +3.4e-3, ~1.3 sigma), so
# an eps of 1e-4 admitted noise. ~2 sigma of that noise (~5e-3
# nats) keeps noise-level maps out; genuine drift-scale gains
# (>=1e-2 nats, the scale a real regime break produces) still
# clear the bar.
CAL_GATE_EPS = 5e-3            # minimum out-of-sample logloss gain (nats)

# ---------------------------------------------------------------------------
# THE feature contract — ONE master list (MLB/NFL structural parity)
# ---------------------------------------------------------------------------
# The binary moneyline defines the production feature list below. Every other
# consumer PULLS it; none declares its own list. Member routing is a RULE over
# this list (linear members -> the list minus RAW_PER_SIDE_COLS; tree members
# -> the full list + the categorical team-ID pair).
MONEYLINE_FEATURE_COLS = [
    # Fitted strength block, adopted 2026-11-24 (replaces elo_/win_pct_).
    # Causal ridge team goal ratings: goals per team-game, higher is better,
    # 240-day half-life, weekly refit, opponent-goalie + prior-season blocks.
    # G3S240 A/B (500 paired weekly-bootstrap draws): pooled AUC 0.6178 ->
    # 0.6188, pooled logloss 0.6678 -> 0.6673, 45-55% band AUC 0.5437 ->
    # 0.5457 and logloss 0.6909 -> 0.6908. The band interval still spans zero
    # and the layout came from a small search; owner-directed adoption.
    "off_rating_diff", "def_rating_diff", "net_rating_diff",
    # served diffs (home − away; positive = home advantage)
    "rest_days_diff",
    "ewm_net_goals_diff", "ewm_goal_share_diff",
    "ga_per_game_diff", "shots_for_per_game_diff",
    "shots_against_per_game_diff", "pp_success_diff",
    "faceoff_win_diff", "back_to_back_diff",
    # puck management, adopted 2026-11-06 (owner directive; turnover trial
    # arm C: full-population paired t -0.71, market-edge t -1.24 — below
    # the -2.5 gate, recorded override): committed/forced split
    "nhl_giveaways_pg_ewm_diff", "nhl_takeaways_pg_ewm_diff",
    # goalie quality (season-to-date rolling SV%/GAA diffs — the NHL analog
    # of MLB's starting-pitcher ERA/K-9 pair; pre-game facts from the
    # season's rolling goalie stats, NaN when a goalie has no prior starts)
    "goalie_sv_pct_diff", "goalie_gaa_diff", "goalie_starts_diff",
    # game-level facts
    "is_playoffs",
    # Symmetric match strength: net_home + net_away, identical for both sides.
    # Restores the combined-quality signal the retired Elo/win-pct side levels
    # used to give the tree members without re-introducing a side preference.
    "net_rating_sum",
    # raw per-side levels (tree family's home/away representations).
    "ewm_net_goals_home", "ewm_net_goals_away",
    "ewm_goal_share_home", "ewm_goal_share_away",
    "rest_days_home", "rest_days_away",
    "ga_per_game_home", "ga_per_game_away",
    "shots_for_per_game_home", "shots_for_per_game_away",
    "shots_against_per_game_home", "shots_against_per_game_away",
    "pp_success_home", "pp_success_away",
    "faceoff_win_home", "faceoff_win_away",
    "back_to_back_home", "back_to_back_away",
    "nhl_giveaways_pg_ewm_home", "nhl_giveaways_pg_ewm_away",
    "nhl_takeaways_pg_ewm_home", "nhl_takeaways_pg_ewm_away",
    "goalie_sv_pct_home", "goalie_sv_pct_away",
    "goalie_gaa_home", "goalie_gaa_away",
    "goalie_starts_home", "goalie_starts_away",
    # constant home anchor last, so the linear member's positional contract
    # is unchanged by the raw-side block above (MLB parity)
    "is_home",
    # Player pool (MLB's _LINEUP_AGG_ROSTER shape): the healthy-pool mean XPM
    # per 60, averaged across C/L/R/D and served home / away / diff. One
    # combined pool: EVO+PPO+PK are summed inside each player-game before the
    # trailing-30 window, and the served rate is the raw window rate (no
    # shrinkage). Scenario B, adopted 2026-11-23: the position-free rollup
    # improves 45-55% band logloss 0.6932 -> 0.6918 (94% of paired draws) and
    # pooled 0.6683 -> 0.6677 (84% of draws), with 3 columns instead of 12;
    # the paired 95% intervals still span zero (owner-directed adoption). The
    # injury flag REMOVES players from the pool before this mean; it is never
    # a column of its own, because MLB applies a flag and emits none.
    "pl_xpm_away", "pl_xpm_home", "pl_xpm_diff",
    # Individual-xG pool, adopted 2026-11-23: the same four-situation
    # (5on5+5on4+4on5+other), raw trailing-30, position-free construction as
    # XPM, rated on individual I_F_xGoals instead of the on-ice differential.
    # Adds player-level shooting to the on-ice two-way value. A/B on the
    # 4,550-game frame: pooled AUC 0.6146 -> 0.6158 and logloss 0.6688 ->
    # 0.6685; in the 45-55% band logloss 0.6935 -> 0.6922 and Brier 0.2502 ->
    # 0.2495 (both proper scores exclude zero there, 98.6% of paired draws).
    "pl_xg_away", "pl_xg_home", "pl_xg_diff",
]

# The individual-xG pool triplet (served with XPM since 2026-11-23). Named
# here because the feature builder attaches it through its own ratings table.
NHL_PLAYER_XG_COLS = ["pl_xg_away", "pl_xg_home", "pl_xg_diff"]

# Retired by the G3S240 adoption (2026-11-24). features.py still builds these
# columns and KNOWN_FEATURE_COLS still carries them, so the A/B harness can
# reconstruct the pre-adoption incumbent exactly; they are no longer served.
RETIRED_STRENGTH_COLS = [
    "elo_diff", "win_pct_diff",
    "elo_home", "elo_away", "win_pct_home", "win_pct_away",
]

# ---------------------------------------------------------------------------
# NHL team IDs for the tree-member categorical context (NFL pattern: a stable
# abbreviation -> integer ID map declared ONCE, never derived from data
# order, so bundles map teams to the same IDs across processes/retrains).
# 32 NHL franchise abbreviations (official NHL API `abbrev`), fixed
# alphabetical order. Historical abbreviations (ATL, PHX, etc.) are NOT
# special-cased: they map to UNK_TEAM_ID like any unseen label.
# ---------------------------------------------------------------------------
NHL_TEAM_ID: dict[str, int] = {
    "ANA": 0, "BOS": 1, "BUF": 2, "CAR": 3, "CBJ": 4, "CGY": 5,
    "CHI": 6, "COL": 7, "DAL": 8, "DET": 9, "EDM": 10, "FLA": 11,
    "LAK": 12, "MIN": 13, "MTL": 14, "NJD": 15, "NSH": 16, "NYI": 17,
    "NYR": 18, "OTT": 19, "PHI": 20, "PIT": 21, "SEA": 22, "SJS": 23,
    "STL": 24, "TBL": 25, "TOR": 26, "UTA": 27, "VAN": 28, "VGK": 29,
    "WPG": 30, "WSH": 31,
}
UNK_TEAM_ID = 99

#: Vendor labels that mean a club in ``NHL_TEAM_ID`` under another name.
#:
#: MoneyPuck writes the Utah club ``ARI`` through the 2023-24 season and
#: ``UTA`` after the relocation; the score sheet only ever writes ``UTA``.
#: Nothing else in the repo invents a team name, so the ratings frame is the
#: ONLY place two vocabularies meet, and this is where they are reconciled.
#:
#: Without it the join in ``injury_stints._expand_to_games`` simply does not
#: match, and the failure is invisible: that club gets NO player pool at all
#: for the affected seasons, so the ``pl_*`` columns fall back to the
#: position prior and the injury flag has no roster to exclude anyone from.
#: Measured: 31 rated skaters and ~82 team-sides of the 2024-25 OOF window
#: were reading the prior instead of a rate.
NHL_TEAM_ALIASES: dict[str, str] = {"ARI": "UTA"}


def canonical_team(abbr: object) -> object:
    """Fold a vendor team label to the repo's canonical abbreviation."""
    if not isinstance(abbr, str):
        return abbr
    return NHL_TEAM_ALIASES.get(abbr, abbr)


def team_category_id(abbr: object) -> int:
    """Map a team abbreviation to its categorical ID (UNK_TEAM_ID fallback)."""
    if not isinstance(abbr, str):
        return UNK_TEAM_ID
    return NHL_TEAM_ID.get(abbr.strip().upper(), UNK_TEAM_ID)


# Adopted categorical set (tree members only; home first, away second).
TREE_CATEGORICAL_COLS = ["home_team_id", "away_team_id"]

# ---------------------------------------------------------------------------
# Candidate pool (RFE trial space). Declared ONCE here; served names are
# derived. Every candidate rides features._trailing_ewm / _trailing_per_team
# so the shift(1) leakage discipline is inherited, never reimplemented.
# ---------------------------------------------------------------------------
TEAM_CANDIDATE_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    "pp_goals_pg": ("ewm", "roll"),        # power-play goals per game
    "pp_attempts_pg": ("ewm", "roll"),    # power-play opportunities per game
    "pim_pg": ("roll",),                  # penalty minutes per game (discipline)
    "hits_pg": ("ewm", "roll"),           # physicality
    "blocked_shots_pg": ("ewm", "roll"),  # shot-blocking volume
    "giveaways_pg": ("ewm",),             # puck management
    "takeaways_pg": ("ewm",),             # puck management
    "goal_diff_pg": ("ewm", "roll"),      # raw scoring margin per game
    "sog_pg": ("ewm", "roll"),            # shot volume
    "faceoff_win_pct": ("ewm",),          # possession-start quality
    "pp_success_rate": ("ewm",),          # PP conversion rate
}

CANDIDATE_FAMILIES: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "nhl": {"base": TEAM_CANDIDATE_TRAILING_SPECS},
}

# Served candidate names, derived from the specs — never hand-listed.
NHL_CANDIDATE_COLS: list[str] = list(dict.fromkeys(
    f"nhl_{metric}_{window}_{rep}"
    for spec in CANDIDATE_FAMILIES.values()
    for base_spec in spec.values()
    for metric, windows in base_spec.items()
    for window in windows
    for rep in ("diff", "home", "away")
))

# Member-family routing over the master list — a SELECTOR, not a feature list.
RAW_PER_SIDE_COLS = frozenset({
    "elo_home", "elo_away",
    "win_pct_home", "win_pct_away",
    "ewm_net_goals_home", "ewm_net_goals_away",
    "ewm_goal_share_home", "ewm_goal_share_away",
    "rest_days_home", "rest_days_away",
    "ga_per_game_home", "ga_per_game_away",
    "shots_for_per_game_home", "shots_for_per_game_away",
    "shots_against_per_game_home", "shots_against_per_game_away",
    "pp_success_home", "pp_success_away",
    "faceoff_win_home", "faceoff_win_away",
    "back_to_back_home", "back_to_back_away",
    "goalie_sv_pct_home", "goalie_sv_pct_away",
    "goalie_gaa_home", "goalie_gaa_away",
    "goalie_starts_home", "goalie_starts_away",
} | {f"nhl_{m}_{w}_{s}"
     for spec in CANDIDATE_FAMILIES.values()
     for base_spec in spec.values()
     for m, ws in base_spec.items() for w in ws for s in ("home", "away")})

# SCENARIO B (adopted 2026-12-14, owner directive): the XGBoost moneyline
# member reads raw per-side levels only. Every `*_diff` whose `_home` and
# `_away` halves are both in the active contract is dropped from that tree
# view, so the split learns the contrast instead of receiving it. Diffs with
# no side twin stay (only off_rating_diff / def_rating_diff /
# net_rating_diff here — the adopted G3S240 block ships no side levels).
# Team-ID categoricals stay. The Elastic Net NEVER sees this flag: it keeps
# the full linear (diff) view. Run-line/totals models keep the full tree
# view they were tuned on and call with sides_only=False.
#   Measured (full-tree retune, n=4158 graded): B pooled OOF logloss 0.66747
#   vs incumbent A 0.66761 — B - A -0.00015, 95% CI [-0.00071, +0.00042].
#   The interval spans zero; adopted as an owner-directed no-regression
#   change, not a gate win.
MONEYLINE_TREE_SIDES_ONLY = True

# SCENARIO E (adopted 2026-12-16, owner directive): the LightGBM moneyline
# member reads the FULL tree view (diff + raw per-side + team IDs) with the
# same shipped params. XGBoost stays on the raw-side view above; Elastic Net
# stays diff-only. Shared baseline A/B/C/D/E, same frame and folds, n=4206
# graded games: E 0.66728 logloss / 0.61946 AUC vs A 0.66747 / 0.61846
# (logloss +1.88 bps, paired t -0.59; AUC +9.93 bps, DeLong z +1.01;
# LightGBM blend weight 0.2658). Run-line/totals models keep their full tree
# view via sides_only=False.
MONEYLINE_LGB_FULL_TREE = True

# The full candidate list (RFE trial space), defined ONCE.
RFE_CANDIDATE_COLS: list[str] = list(dict.fromkeys(
    [c for c in NHL_CANDIDATE_COLS if c not in set(MONEYLINE_FEATURE_COLS)]))

# Trial / validation pool: universe first (canonical), then trial-only
# columns, then candidates.
KNOWN_FEATURE_COLS = list(dict.fromkeys(
    list(MONEYLINE_FEATURE_COLS) + list(RETIRED_STRENGTH_COLS)
    + list(RFE_CANDIDATE_COLS)))

# RFE governance: None during ordinary production runs.
_FEATURE_SUBSET: list[str] | None = None


def active_moneyline_feature_cols() -> list[str]:
    """Model-facing contract: adopted RFE subset, else the full universe."""
    return list(_FEATURE_SUBSET) if _FEATURE_SUBSET is not None \
        else list(MONEYLINE_FEATURE_COLS)


def set_feature_subset(cols: list[str]) -> None:
    """Apply an adopted subset, rebuilt in canonical pool order."""
    global _FEATURE_SUBSET
    if len(cols) < 1:
        raise ValueError("invalid NHL feature subset: empty")
    unknown = [c for c in cols if c not in KNOWN_FEATURE_COLS]
    if unknown:
        raise ValueError(f"NHL feature subset contains non-pool columns: {unknown[:6]}")
    chosen = set(cols)
    _FEATURE_SUBSET = [c for c in KNOWN_FEATURE_COLS if c in chosen]


def reset_feature_subset() -> None:
    global _FEATURE_SUBSET
    _FEATURE_SUBSET = None


def assert_candidate_manifest_parity() -> list[str]:
    """Declared candidates <-> manifest.CANDIDATE_MANIFEST, name-for-name."""
    try:
        from backend import manifest as _m
    except ImportError:  # running as a top-level module
        import manifest as _m
    problems: list[str] = []
    declared = list(RFE_CANDIDATE_COLS)
    documented = list(_m.CANDIDATE_MANIFEST)
    for f in declared:
        if f not in documented:
            problems.append(f"declared candidate {f!r} missing from candidate manifest")
    for f in documented:
        if f not in declared:
            problems.append(f"candidate-manifest entry {f!r} is not a declared candidate")
    return problems

# ---------------------------------------------------------------------------
# Ensemble members (moneyline) — MLB-IDENTICAL tuned params
# ---------------------------------------------------------------------------
ENSEMBLE_MEMBERS = ["xgboost", "lightgbm", "elasticnet"]

# Fallback prior weights: fold 0 blends on these (equal thirds); after every
# fold the blend weights are re-earned by moneyline.compute_adaptive_weights
# (simplex SLSQP minimizing pooled OOF log-loss in LOGIT space, no floor/cap).
# Keep the objective explicit: unlike the retained historical MLB experiment
# flag, NHL production is log-loss only.
ADAPTIVE_WEIGHT_METRIC = "logloss"
ENSEMBLE_WEIGHTS = {
    "xgboost": 1 / 3,
    "lightgbm": 1 / 3,
    "elasticnet": 1 / 3,
}

# NHL tree-member blocks — TUNED ON NHL DATA under the CAUSAL protocol
# (offline harness driving production walk_forward_oof; provenance:
# tmp_audit/TUNING_VERDICT.md (v1) and TUNING_VERDICT_V2.md (v2), exercises
# 2026-09-29, adoptions owner-approved).
#   * v1 (40 trials, causal walk per 2669d32): adopted XGB depth-1 + the
#     LGBM block below (seeds +6.1/+14.3/+2.1, sealed +16.8). The original
#     depth-2 "tune" (pooled 0.66509, xgb weight 1.000) was measured under
#     val-selected early stopping — the leak 2a9554b quantified at ~+163
#     bps here — and is void.
#   * v2 (120 trials, MACHINE-STABLE: xgb nthread=1 / lgbm num_threads=1,
#     no-fence spaces incl. L1/L2 and the protocol knobs): XGB re-tuned
#     and re-adopted below — search 0.67415 vs pinned 0.67767 (−35.2 bps),
#     seeds +33.1/+35.2/+16.2 (all hold), member sealed last-4 +6.3,
#     blend full −5.3 bps with xgb re-earning real weight. The regime is
#     thread-invariant (lightgbm default-vs-pinned proven bit-identical;
#     xgb 26.7 bps spread across thread regimes), so these numbers are
#     deterministic on every machine — tune-adopt decisions are portable.
#     Boundary measured on the 2026-09-29 run: thread-invariance removes
#     RUN-TO-RUN noise everywhere, and lgbm/elasticnet member evidence
#     reproduced bit-identically across machines AND library versions;
#     xgb additionally requires the SERVING environment's build (Kaggle
#     3.2.0: ll=0.67625 vs local 3.4.0 ll=0.67382 on the same frame), so
#     raw bit-identity is environment-bound — weights are earned where
#     the model serves, which keeps serving numbers honest regardless.
#     LGBM v2 candidate REJECTED: seeds held but sealed reversed −106.4
#     bps (third documented tune-gain-does-not-survive-the-holdout).
#   * Elastic-net remains the shared MLB block.
# 2026-09-30 NHL FULL RETUNE (owner directive: every parameter on the
#     table, single-threaded): 73 Optuna trials per member over the full
#     space (budgets included) on the production fold geometry. XGB member
#     gate found challengers (best screen 0.67533 vs fixed-budget incumbent
#     0.68218) — but the §4 BLEND GATE REJECTED the adopt: under the
#     production causal-budget walk the challenger scored WORSE in-walk
#     (ll 0.67709 vs 0.67654, ECE 0.0149 vs 0.0093) and the ensemble
#     degraded (AUC −0.0013, ECE +0.0012). Fixed-budget member-gate wins
#     do not survive the causal walk — fourth documented instance. LGBM:
#     no challenger passed even the member gate (selection wins reversed
#     on the seal, same shape as the v2 rejection). Config CONFIRMED.
# SCENARIO B BLOCK (adopted 2026-12-14): the full R-sides retune winner on
# the cumulative tune folds (folds[:-4], seeds 42/43/44), measured on the
# raw-side tree view this config now defaults to. Tree count is NOT pinned
# here: XGBOOST_FOLD_ROUNDS carries the tuned 1481 as the probe ceiling and
# the causal fold refit still ships the prior folds' median.
XGBOOST_PARAMS = {
    "grow_policy": "depthwise",
    "max_depth": 3,
    "min_child_weight": 8.430416363132162,
    "gamma": 2.5875033093462565,
    "subsample": 0.6206734910372183,
    "colsample_bytree": 0.23522150110164228,
    "colsample_bylevel": 0.5546394682930722,
    "colsample_bynode": 0.6418146136981832,
    "learning_rate": 0.04412813686940762,
    "reg_lambda": 6.908710791270023,
    "reg_alpha": 0.00025168998410751177,
    "max_bin": 341,
    # Machine-stable regime: single-threaded histogram building removes
    # thread-order float reductions, so the walk is run-to-run deterministic
    # and the causal budget chain is reproducible within an environment
    # (also faster on this geometry: 3.0s vs 6.3s per 45-fold walk). Note
    # the separate cross-machine boundary from the 2026-09-29 review: xgb
    # member evidence is build-sensitive (xgboost 3.2.0 vs 3.4.0 differ),
    # so bit-portability additionally requires the serving build.
    "nthread": 1,
    "random_state": RANDOM_SEED,
    "eval_metric": "logloss",
    "enable_categorical": True,
}
# Trial-selected protocol knobs (v2 searched them as dimensions, no
# fences): the walk's early-stop patience and rounds ceiling. The causal
# mechanism still selects each fold's SHIPPED budget from PRIOR folds'
# measured best-iterations; these bound the probe and the priors.
# Scenario B (2026-12-14): 886 -> 1481, the tuned tree count from the full
# retune, shipped as the probe ceiling under the unchanged causal rule.
XGBOOST_FOLD_ROUNDS = 1481
XGBOOST_EARLY_STOP = 61
# Causal fold-rounds priors (MLB parity, 2026-09-30 PIT remediation): the
# SHIPPED fold model is refit at the median of PRIOR folds' early-stopped
# best_iteration measurements (never its own window); these static priors
# cover fold 0 and degenerate walks with no measurements. MLB's L7 probe
# measured ~19-26 median rounds on its depth-2 block; this walk measures
# its own median from fold 1 onward, so 50 is only the fold-0/refit prior.
XGBOOST_FOLD0_ROUNDS = 50
XGBOOST_REFIT_ROUNDS = 50
# v3 (2026-10-21 full from-scratch retune, 30 Optuna trials, num_threads=1,
#     5-fold tune + sealed last-4 holdout x seeds 42/43/44, logloss objective):
#     trial1 adopted — 6/6 paired WINs vs the v1 block (tune −17/−17/−22
#     bps, sealed −33/−88/−61 bps; gate mean −39.7 bps). Full-blend serve:
#     0.66953 vs incumbent 0.66981 (−2.8 bps), brier −1.3 bps, lgbm weight
#     share 0.198 -> 0.335. XGB: no challenger passed the gate (best won
#     5/6 with a sealed reversal) — XGB block unchanged.
# SCENARIO B BLOCK (adopted 2026-12-14): full retune winner on the
# raw-side tree view; the tree count here is a fixed budget (172).
LIGHTGBM_PARAMS = {
    "n_estimators": 172,
    "max_depth": 6,
    "num_leaves": 71,
    "min_child_samples": 66,
    "min_gain_to_split": 0.5494477790910499,
    "bagging_fraction": 0.7098161409533289,
    "bagging_freq": 1,
    "feature_fraction": 0.5453388587376817,
    "feature_fraction_bynode": 0.5717868931258113,
    "learning_rate": 0.02729616089800985,
    "extra_trees": True,
    "max_bin": 432,
    "reg_lambda": 0.013449985278472125,
    "reg_alpha": 0.00016279499809650712,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}
ELASTICNET_PARAMS = {
    "penalty": "elasticnet",
    "l1_ratio": 0.5,
    "C": 0.03,
    "solver": "saga",
    "max_iter": 4000,
    "tol": 1e-4,
    "random_state": RANDOM_SEED,
}

# Regression members (goals + total regressions) — the run-line model's
# per-side Poisson regressors (MLB/NFL structural parity).
XGBOOST_REG_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "verbosity": 0,
}
# 2026-10-14 NBA-protocol walk-forward tune (scratch/mean_tuning_multisport.
# py, 2,686 priced OOF rows / 60 folds, judged at seeds 42 AND 44 on fixed-line
# proper scores + mu RMSE + derived-ML AUC, winner-card as no-regression
# check): winner ff05 = half-rate feature subsampling (colsample 0.6315 ->
# 0.5 plus feature_fraction 0.5, the one direction of NBA's shipped winner
# that survives here). EVERY priced line improves at BOTH seeds (totals
# 5/6/7 logloss -0.0005/-0.0007/-0.0009, spreads -0.0006/-0.0006/-0.0006/
# -0.0001 at seed 42; all seven negative at 44) with AUC up on every line;
# derived moneyline AUC 0.5897 -> 0.5929 (0.5891 vs 0.5887 at seed 44),
# logloss 0.6772 -> 0.6766; mu_total RMSE 2.3098 -> 2.3065. NBA's deep-
# averaging and extra-trees arms both regress NHL's priced lines, so only
# the subsampling direction transfers. Supersedes the 2026-09 Optuna
# run-line tune (dev_mean 1.06797), which optimized pooled Poisson deviance
# alone rather than the priced market. Record:
# scratch/mean_tuning_nhl_report.json (scratch/ is gitignored).
LIGHTGBM_REG_PARAMS = {
    "n_estimators": 139,
    "max_depth": 5,
    "num_leaves": 10,
    "min_child_samples": 49,
    "min_gain_to_split": 1.8356,
    "learning_rate": 0.0243,
    "subsample": 0.6649,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "feature_fraction": 0.5,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}

# Distribution score ensemble (elasticnet + xgboost + lightgbm for the
# per-side score means mu_h/mu_a), structured on the binary moneyline:
# same member matrices and train-fold-only preprocessing, same causal
# expanding OOF, but the blending objective is pooled Poisson deviance
# (the count-data logloss) in log space. Weights start equal and are
# earned per fold on strictly-prior OOF; the simplex is plain (no
# caps/floors). NBA structural port: production ScoreRegressor stays the
# served path until the ablation admits the blend (tune under the
# noise-floor-first, two-gate protocol before changing).
SCORE_ENSEMBLE_MEMBERS = ["xgboost", "lightgbm", "elasticnet"]
SCORE_ENSEMBLE_WEIGHTS = {"xgboost": 0.3333, "lightgbm": 0.3333,
                          "elasticnet": 0.3334}
# XGBoost regression leg, starting point: the moneyline classifier geometry
# that survived tuning (depth 5, min_child_weight 3, subsampled), moved to
# count:poisson with a regression-rate learning_rate and a 500-tree budget
# (NBA precedent: classifier geometry -> poisson, tune before changing).
# nthread=1 keeps the NHL machine-stable regime (deterministic walk).
# max_depth 5 -> 3 adopted from the 2026-10-16 XGB tune (depth3: member gain
# +0.0436 vs 0.0079 noise floor, all 5 seeds, tail +0.0443); see scratch/nhl_xgb_tune.json.
SCORE_XGBOOST_PARAMS = {
    "objective": "count:poisson", "max_depth": 3, "min_child_weight": 3,
    "subsample": 0.5404961775466538, "colsample_bytree": 0.2523419543290211,
    "learning_rate": 0.05, "reg_lambda": 1.8112200716183435,
    "reg_alpha": 0.7554847263809663,
    "n_estimators": 500, "nthread": 1,
    "random_state": RANDOM_SEED, "eval_metric": "poisson-nloglik",
    "enable_categorical": True, "tree_method": "hist",
}
# Elastic-net full-view (STRUCTURALLY ADOPTED 2026-10-23, owner-directed
# NBA alignment): when True the score ensemble's elastic net trains on
# the linear view PLUS the standardized raw per-side columns (team-ID
# categoricals stay excluded —
# arbitrary IDs as linear ordinals would be a bug, not a feature).
# Trial verdict (2,518 games): B/C identical, z=+0.28 favors A — neither
# clears the 2.5 gate. Adopted anyway 2026-10-23 (owner-directed) for
# cross-sport structural parity with NBA-C; served path switches to the
# ensemble below. NOT a gate promotion.
SCORE_EN_ELASTICNET_FULL_VIEW = True
# Elastic-net regression leg (standardized features, raw-count target).
SCORE_ELASTICNET_PARAMS = {
    "alpha": 1.0, "l1_ratio": 0.5,
    "max_iter": 4000, "tol": 1e-4, "random_state": RANDOM_SEED,
}

# ---------------------------------------------------------------------------
# Goal / total distribution grids (run-line model)
# ---------------------------------------------------------------------------
SPREAD_GRID = list(range(-8, 9))            # margin thresholds L: -8..+8
TOTAL_GRID = list(range(4, 13))             # totals U: 4..12
# Canonical lines the Run-Engine Model card scores per-line OOF metrics at.
RUN_ENGINE_FIXED_TOTALS = (5, 6, 7)
RUN_ENGINE_CANONICAL_SPREADS = (1, 2)
# Half-stop lines the ±0.5 derived-ML stop prices from.
HALF_STOP_LINES = [-0.5, 0.5]
# NHL totals slope-shrinkage (2026-10-19, DEFAULT ON): at each origin the
# run-engine total location is shrunk toward the prior-history mean
# (measured pooled-OOF slope of actual totals on mu_total ~0.14 at
# correlation ~0.02 — the spread carries no signal and the fair-line
# winner card ran 56.2% predicted vs 50.8% actual). Fitted causally on
# strictly-prior OOF outcomes only; margin pricing untouched. Other
# sports never read this flag.
DISTRIBUTION_TOTAL_SHRINK_NHL = True

# Drift windows (MONITORING ONLY — nothing in the fit or serve path reads
# these): PSI compares the LAST N decided games ("current") against a
# trailing tail of the history that immediately precedes them ("baseline").
# The tail geometry is MLB's (mlb pipeline: prior.tail(max(3 * len(current),
# 250))): a baseline drawn from the same recent era as the current window so
# a PSI row answers "did the recent game change?" rather than mixing in
# whole seasons ago — full-history baselines light the monitor up with
# season-boundary effects every early-season run (goalie_starts resets,
# playoff-window levels). One pair of knobs so the drift step, its coverage
# companion, and every test quote the same geometry.
DRIFT_CURRENT_GAMES = 60
DRIFT_BASELINE_MIN_GAMES = 250
# Season-seam re-check (MLB 2026-09-30 parity): months_back offsets — the
# same calendar phase of prior years — a surviving location shift is
# re-measured against before it pages. A clean re-check labels the row
# OK-SEASONAL instead of ALERT, so the first window of a new season does
# not cry regime-break on regular seasonal movement (goalie_starts reset
# to ~0, rest_days carries the off-season gap). One knob, quoted by the
# drift step and its tests alike.
DRIFT_PHASE_EXTENSION_MONTHS = (-1, -2)

# ---------------------------------------------------------------------------
# Artifact naming (frontend family contracts)
# ---------------------------------------------------------------------------
DATE_FMT = "%Y%m%d"

MONEYLINE_JSON = "nhl_moneyline_v1_{date}.json"
CALIBRATION_JSON = "nhl_calibration_{date}.json"
PREDICTIONS_HISTORY_CSV = "nhl_predictions_history_{date}.csv"
POWER_RANKINGS_CSV = "nhl_power_rankings_{date}.csv"
MARKETS_CSV = "nhl_run_engine_markets_{date}.csv"
MARKETS_META_JSON = "nhl_run_engine_markets_{date}.meta.json"
MARKETS_MONITOR_JSON = "nhl_run_engine_monitor_{date}.json"
GOALIE_MATCHUP_JSON = "nhl_goalie_matchup_{date}.json"
FEATURE_JSON = "nhl_feature_v1_{date}.json"
MODEL_MONITOR_JSON = "nhl_model_monitor_{date}.json"
SHAP_GAME_PREFIX = "nhl_shap_game"
MODEL_BUNDLE = MODELS_DIR / "nhl_ensemble_latest.joblib"
# 2026-10-04 audit: this constant still pointed at data_delivery while the
# 2026-09-30 retention audit routed every OOF store to run_diagnostics/ — a
# future writer using it would have put training residue back in delivery
# (and a dateless unregistered file gets eaten mid-run by the Phase 14
# pruner). Repointed to match the audited routing.
OOF_STORE_CSV = RUN_DIAGNOSTICS_DIR / "nhl_oof_store.csv"

# Goalie serving contract (enrichment only — never fabricated). The NHL
# analog of the NFL QB matchup: per-side starting-goalie blocks rendered as
# SV% · GAA on the game cards (the pitcher ERA · K/9 analog).
GOALIE_FIELDS = [
    "g_home_name", "g_home_sv_pct", "g_home_gaa", "g_home_starts",
    "g_away_name", "g_away_sv_pct", "g_away_gaa", "g_away_starts",
]

# Coin-flip threshold for model_pick display
COIN_FLIP_THRESHOLD = 0.02

# ---------------------------------------------------------------------------
# Player-level ratings (combined EVO+PPO+PK XPM) — the NHL analogue of wOBA
# ---------------------------------------------------------------------------
# Built by backend/player_ratings.py from MoneyPuck's regular-season skater
# game logs. These per-game rolling ratings feed the 3 pl_xpm_* production
# features and therefore require a fresh OOF validation/model refit under the
# feature version above before new bundles can safely serve them.
#
# Rated value follows player_ratings.NHL_PLAYER_METRIC: 'xpm' (shipped
# default, on-ice expected differential — signed, so losing-team pools can read
# negative) or 'xg' (legacy, individual offense). The shipped pool combines
# the three situations into one bucket and serves the raw trailing rate
# (player_ratings.NHL_RATE_ARM); the shrinkage value is stored beside it.
#
# Shrinkage: each rating is pulled toward a POSITION-SEGMENTED league prior.
# A single league mean is wrong for hockey because the situations do not share
# an opportunity: a defenceman's individual 5on5 xG rate is ~25% of a winger's
# (0.0030 vs 0.0116 per 60, measured 2023-25), so one prior would over-rate
# every defenceman ~2.7x. Prior strength mirrors MLB's 120-PA convention, which
# is 20% of a 600-PA season, carried over per position in ice time:
#     k[position, situation] = PLAYER_RATING_SHRINK_FRACTION * mean season ice time
# which puts ~17% prior weight on a player at his own average season.
# Shipped schedule: bayesian w = n/(n + k). A ramp alternative
# (w = min(n / k, 1), prior fully washed out at k — MLB's adopted form)
# was A/B-gated 2026-10-02 and returned a wash: NOT adopted for now,
# selectable with NHL_SHRINK_ARM=ramp.
PLAYER_RATING_SHRINK_FRACTION = 0.20
# Trailing played-game rows summed per player; the shipped pool combines the
# three situations into one row per player-game before this window.
PLAYER_RATING_PRIOR_ROWS = 30
# MoneyPuck situations: 5on5 is even strength (EVO), 5on4 is the power play
# (PPO), 4on5 is the penalty kill (PK), and `other` is 4v4 / 3v3 / extra
# attacker. All four enter the SHIPPED combined pool, summed inside each
# player-game before the rolling window (all-in bucket, adopted 2026-11-23;
# artifacts/nhl_goal/allin measured it a wash pooled with a mild 45-55% tilt).
PLAYER_RATING_SITUATIONS = ("5on5", "5on4", "4on5", "other")
PLAYER_RATING_POSITIONS = ("C", "L", "R", "D")
# MoneyPuck publishes one player-game archive per season START-YEAR, and
# PLAYER_RATING_FIRST_SEASON is the earliest one the pipeline has ever read.
#
# The set of seasons to load is DERIVED from the calendar, never listed. A
# literal list is a gate, and the 2008..2025 list that shipped here is exactly
# how the 2026-27 season went missing: training graded 13 real 2026-27 games
# off NHL-API boxscores while every ``pl_*`` column was rated from 2025-26
# rows, because nothing ever asked for season 2026. Any end-year literal rots
# the same way the moment the season rolls over.
#
# The source-date gate—not a season-end serving label—still decides which
# player-game rows are eligible for each target game; deriving the season set
# only controls which archives are read.
PLAYER_RATING_FIRST_SEASON = 2008


def current_nhl_season(today: object = None) -> int:
    """Season start-year containing ``today`` (default: local today).

    Mirrors ``player_ratings._season_ids`` so the two never disagree: an NHL
    season spans July through June, so January-June belongs to the season that
    began the previous July onward. 2026-10-03 -> 2026; 2026-04-15 -> 2025.
    """
    stamp = date.today() if today is None else today
    if isinstance(stamp, str):
        stamp = date.fromisoformat(stamp[:10])
    if isinstance(stamp, datetime):
        stamp = stamp.date()
    return int(stamp.year) - (1 if int(stamp.month) < 7 else 0)


def player_rating_seasons(today: object = None) -> tuple[int, ...]:
    """Every MoneyPuck season from the first published one through ``today``.

    Includes the season IN PROGRESS, so current-season games reach the rating
    builder the day MoneyPuck publishes them instead of a year late.
    """
    first = int(PLAYER_RATING_FIRST_SEASON)
    last = max(current_nhl_season(today), first)
    return tuple(range(first, last + 1))
