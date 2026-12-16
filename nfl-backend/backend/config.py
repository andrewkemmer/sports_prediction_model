"""Central configuration for the NFL production backend.

Single source of truth for every knob the production pipeline reads:
seeds, Elo parameters, trailing-window lookbacks, walk-forward fold
geometry, model hyperparameters, grids, and artifact paths.

Market-independence policy: no sportsbook/market data is ingested or used
anywhere in this backend. All outputs are model-derived/fair.
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def resolve_run_end_date(pinned: str) -> str:
    """Resolve an NFL end-date pin with a stale-pin guard (T7, MLB parity).

    The Kaggle notebook pins a literal ``NFL_END_DATE`` for rebuilds
    ("omit = runs through today") and leaves the pin there afterwards —
    the window end (and the gameday bound derived from it) is that pin, so
    a pin that resolves before today would freeze the daily slate on every
    later run: the schedule filter keeps ``gameday <= window_end``, so from
    the day after a stale pin the pipeline would keep re-predicting the
    pinned day's slate. (The daily runner's FORWARD-looking
    ``NFL_END_DATE`` — set to cover the upcoming slate — never trips this
    guard.) The notebook is Kaggle-owned (standing guardrail: never edit
    it from the repo), so the PIPELINE defends itself instead: a pin before
    today extends to TODAY, keeping daily runs fresh.

    Semantics pinned to ``master_pipeline._env_end_bounds``:
      * only literal ``YYYY-MM-DD`` pins are ever extended — the 4-digit
        season-alias path (NFL_END_SEASON=2026 → Dec 31 / Feb 28 bounds)
        returns before this guard runs and is never rewritten;
      * "today" is the SAME clock as the default fallback (ET, the
        league's operational clock), so the guard cannot disagree with the
        no-pin default across a timezone boundary;
      * a pin that still reaches today, a deliberate future window (the
        forward-slate runner pin), and malformed input all pass through
        untouched — ``_env_date`` keeps failing loudly on malformed input
        before this runs, and a same-day rebuild pin keeps working exactly
        as written.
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
ROOT_DIR = Path(__file__).resolve().parent.parent          # nfl-backend/
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DELIVERY_DIR = ROOT_DIR / "data_delivery"
# Training-process residue (RFE workbooks, run-review dumps) is NOT delivery:
# nothing reads it back, so it writes to this local gitignored dir (NHL
# 2026-09-30 retention-audit pattern, adopted for parity 2026-10-04).
RUN_DIAGNOSTICS_DIR = ROOT_DIR / "run_diagnostics"
MODELS_DIR = DATA_DELIVERY_DIR / "models"

SPORT_DIR_NAME = "nfl-backend"
REPO_SUBDIR = SPORT_DIR_NAME

# ---------------------------------------------------------------------------
# Reproducibility — explicit seeds for every stochastic component
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Historical eligibility policy
# ---------------------------------------------------------------------------
WARMUP_SEASONS = [2016]          # trailing priors only — never OOF-evaluated
OOF_FIRST_SEASON = 2017          # OOF population starts here
CORE_SEASONS = list(range(OOF_FIRST_SEASON, 2027))   # 2017..2026 inclusive
ALL_SEASONS = WARMUP_SEASONS + CORE_SEASONS
# Regular season + postseason; preseason (and the Pro Bowl) excluded. The
# nflverse schedule spells postseason by ROUND -- WC / DIV / CON / SB --
# and never "POST": matching only "POST" silently dropped all 122 playoff
# games in the 2016+ window (verified against nflreadpy.load_schedules:
# value counts REG/WC/DIV/CON/SB only), leaving the OOF playoff-free and
# January/February slates empty. "POST" is kept as legacy-spelling
# insurance for fixtures and older exports.
GAME_TYPES = {"REG", "POST", "WC", "DIV", "CON", "SB"}

# ---------------------------------------------------------------------------
# Elo (authoritative semantics — unchanged from the validated definitions)
# ---------------------------------------------------------------------------
ELO_PRIOR = 1500.0
ELO_K = 32.0
ELO_SCALE = 400.0
ELO_SEASON_REVERT = 1 / 3  # toward ELO_PRIOR at each season flip (MLB/NHL/NBA parity)
# Adopted 2026-10-18 (z=1.5 gate; walk-forward z=-1.75, n=1704): margin-of-
# victory multiplier on the Elo K update. False restores the binary update.
ELO_MARGIN_MULT = True
# Season-boundary revert toward ELO_PRIOR (owner decision 2026-09-29, for
# cross-sport alignment): MLB (ELO_REVERT_FACTOR), NHL and NBA all revert
# 1/3 toward the prior at each season flip; NFL now matches. The gate was
# measured first (paired walk-forward, identical folds): pooled logloss gain
# +0.00033 +/- 0.00099 (0.33 SE, under the RFE commit gate) and week-1
# logloss -0.0104/game vs the no-revert baseline - adopted for structural
# parity, not gate strength; the audit numbers live on _elo_apply.

# ---------------------------------------------------------------------------
# Trailing windows (authoritative semantics — unchanged)
# ---------------------------------------------------------------------------
FORM_WINDOW = 4       # net pts/game window
WINPCT_WINDOW = 12    # trailing win% window
YPP_WINDOW = 5        # net yards/play window
EWM_HALFLIFE = 2      # decaying-window halflife (games)
OPP_ADJ_WINDOW = 6    # opponent-adjusted trailing window (games; roll_opp)
OPP_ADJ_SHRINKAGE = 8.0  # games of opponent-defensive evidence before the prior is fully trusted

# RFE commit gate: a trial commits when its pooled logloss gain beats this
# multiple of the paired per-game SE (floor 0.0005). 1.0 = ~84% one-sided
# confidence — deliberately looser than the old 2.0 (97.5%); every trial
# stays visible in the trace/workbook either way.
RFE_COMMIT_SE_MULTIPLE = 1.0

# Scored-trial budget for one RFE sweep (feature_selection.run_rfe). A full
# sweep needs enough budget for every incumbent removal plus every declared
# candidate addition; targeted callers may supply a smaller explicit budget.
# This remains a configured runtime cap rather than a feature-count formula.
RFE_MAX_STEPS = 220

# Hourly precipitation/snowfall thresholds for the production PIT weather
# features. Values come from the latest Open-Meteo hour strictly before kickoff;
# daily aggregates and raw schedule weather are never model inputs.
PRECIP_FLAG_IN = 0.1
SNOW_FLAG_IN = 0.1
PACE_WINDOW = 4       # trailing plays/min window (games)
PBP_ROLL_WINDOW = 4   # trailing flat window for the pbp candidate metrics

# Venue / schedule facts
PRIME_TIME_HOUR = 17  # nflverse gametime is ET; >= this = evening kickoff

# ---------------------------------------------------------------------------
# Walk-forward fold geometry (calendar-day based, NEVER week-ID based)
# ---------------------------------------------------------------------------
RETRAIN_CADENCE_DAYS = 7   # validation-window width in calendar days
MIN_VAL_FOLD_GAMES = 15    # ordinary OOF validation minimum; final tail retained

# ---------------------------------------------------------------------------
# Feature set version
# ---------------------------------------------------------------------------
# v9.8 (2026-10-08): causal-evaluation remediation (NHL 42027979 / MLB
# f414970b parity) — headline p_ensemble stays the rolling causal blend
# (final-weight replay demoted to p_ensemble_retrospective), every
# calibrator origin uses the same nested prior-evidence gate, and the tree
# members now fit the team-ID pair as TRUE pandas/LightGBM categoricals
# with the pinned config vocabulary (was: ordinal int64 in both). The
# representation change invalidates old bundles: rerun features, OOF,
# blend/calibration and the final refit together.
# Pending rows no longer advance trailing result/rest state. Rebuild/refit.
# v10.0 adopts the F subset (2026-11-01, by owner directive): the 12
# pace-scaled EPA legs replace the 12 legacy legs and the 6 pace-scaled
# yards legs join them; the 12 legacy EPA legs, 6 pace-projection/game
# columns, 3 net columns and 6 unscaled yards legs retire to the
# trial-candidate pool (still generated, still documented, still
# pool-routed). The walk-forward verdict favored F: F vs the A-subset
# dLL -0.001508 (reduces logloss), se 0.001112, z=-1.36 - directionally
# favorable but short of the -1.5 adopt gate, so adopted by owner directive.
# F was never trialed against the 103-wide production universe it replaces,
# so the re-test stands. (E arm, unscaled yards: dLL +0.000293, worse -
# corroborates deleting the unscaled legs in v10.1. F also led all arms on
# ECE at 3.31%.)
# v10.1 drops the unscaled legs from the code (2026-11-01, owner-directed):
# the 27 legacy structural legs are deleted outright - not served, not
# trialed, not manifested. The served pace legs take the original clean
# names, so the production feature SET is unchanged (same values, new
# labels). Rebuild features, OOF and refits together - old bundles keyed
# on _scaled names no longer match. Contract stays 76 columns.
# v10.2 adopts the 3 PBWR matchup legs (2026-11-01, owner-directed):
# the served contract grows 76 -> 79 columns. Rebuild features,
# OOF and refits together - old 76-wide bundles no longer match.
# v11.0 adopts the fitted off/def/net scoring block (2026-11-24): elo_* and
# win_pct_* retire from serving (still generated, still in the known pool)
# and the seven rating names enter. Width 79 -> 80. The rating VALUES changed
# again with the win-channel blend and canonical team identity, so bundles
# keyed on the old values must be rebuilt.
# v11.1 adds the trailing components panel to the rating fit (2026-11-25):
# the served list is unchanged at 80, but every rating value moves, so old
# v11.0 bundles must be rebuilt again.
# v11.2 changes the moneyline TREE-MEMBER view (2026-12-14, scenario B):
# xgboost/lightgbm read the raw per-side columns only, so their matrix is
# narrower than the served list. The served contract is unchanged, but every
# stored moneyline bundle trained on the full tree view is incompatible.
# v11.3 changes the LightGBM moneyline view again (2026-12-16, scenario E):
# LightGBM reads the FULL tree view (diff + raw per-side + team IDs) with the
# same shipped params; XGBoost keeps the raw-side view and Elastic Net stays
# diff-only. Every stored v11.2 bundle is incompatible.
FEATURE_SET_VERSION = "nfl-prod-v11.3-lgb-full-tree-e"

# ---------------------------------------------------------------------------
# Moneyline calibration (MLB structural parity; favored-team space ONLY)
# ---------------------------------------------------------------------------
# "platt" (default): the favored-space 2-parameter logistic map.
# "identity": publish the raw blend — the calibrated path returns p unchanged.
# The switch is reversible (CALIBRATION_MODE env var / set_calibration_mode)
# and default stays "platt". All fits and applications happen in FAVORED-team
# space (the side with probability > 50%), never home-team space.
CALIBRATION_MODE = "platt"

# Pooled OOF games required before trusting a fitted Platt correction. Below
# this, a 2-param fit can chase noise; identity is the safer map (MLB parity:
# calibration.MIN_OOF_FOR_FIT).
MIN_OOF_FOR_FIT = 300

# Nested calibration gate (NHL 42027979 / MLB f414970b parity): every
# calibrator origin — each prequential fold AND the final serving fit —
# accepts a map only when a chronological holdout of the strictly-prior
# CAUSAL blend evidence beats raw by CAL_GATE_EPS; otherwise identity. The
# final origin no longer bypasses the gate with an ungated all-OOF fit.
CAL_GATE_HOLDOUT_FRAC = 0.25   # tail slice of prior evidence held out
CAL_GATE_MIN_HOLDOUT = 200     # minimum rows in the nested holdout
CAL_GATE_EPS = 5e-3            # minimum out-of-sample logloss gain (nats)

# ---------------------------------------------------------------------------
# THE feature contract — ONE master list (MLB structural parity)
# ---------------------------------------------------------------------------
# The binary moneyline defines the production feature list below. Every other
# consumer PULLS it; none of them declares or synthesizes its own list:
#
#   binary moneyline members ....... active_moneyline_feature_cols()
#   run-line / totals regressors .. features.tree_view() over the same list
#                                   (distributions.ScoreRegressor._matrix)
#   RFE trials ..................... same list for removals; additions come
#                                   only from KNOWN_FEATURE_COLS (candidates)
#   monitoring / manifest / workbook  same list
#
# Member routing is a RULE over this list, never a second list:
#   tree members (xgboost, lightgbm) -> the full list
#   linear members (elasticnet, mlp) -> the list minus TREE_ONLY_COLS
#     (raw per-side levels plus the two collinear rating component diffs)
# so `features.linear_view` / `features.tree_view` are pure projections of
# whatever appears here. A column that is not in this list cannot reach a
# model, and a column that is in it is unique by construction — no view needs
# duplicate protection.
MONEYLINE_FEATURE_COLS = [
    # Fitted two-sided scoring block, adopted 2026-11-24 (replaces elo_ and
    # win_pct_); the trailing component panel joined the design 2026-11-25.
    # Causal weekly ridge on side rows (points scored, team offence/opponent
    # defence one-hots, trailing own-offence components and opponent
    # defensive EPA, shrunk prior-season scoring, 240-day half-life) plus a
    # 25% causal win-strength channel folded into the net; team labels are
    # canonicalised across relocation seams.  Signed higher-is-better; the net
    # is the two-channel net blended 55/45 with the Elo prior, so it is NOT
    # off + def.  The Elo tilt keeps the three diffs off a single collinear
    # plane, so every family receives all three; only the raw per-side levels
    # are tree-only.
    # Final A/B/C on the 2016-2025 frame (1,626 graded, 500-draw weekly
    # bootstrap): pooled AUC 0.6994 vs 0.7023, logloss 0.6287 vs 0.6268 (CI
    # includes 0; flat); 40-60 band AUC 0.5548 vs 0.5503, logloss 0.6894 vs
    # 0.6903 (better).  Keeping elo/win_pct and adding the block (D) was also
    # pooled-flat (+0.00086 logloss) with a smaller band gain, so the removal
    # layout is retained.
    "off_rating_diff", "def_rating_diff", "net_rating_diff",
    # served diffs (home − away; positive = home advantage)
    "rest_days_diff", "is_dome_home",
    "ewm_net_pts_diff", "ewm_ypp_diff",
    "pace_plays_min_diff", "rest_short_diff", "rest_short_home",
    "rest_short_away", "div_game",
    "travel_miles_diff", "altitude_home", "prime_time",
    # Playing surface plus hourly Open-Meteo environment at the venue. Weather
    # uses the latest forecast/observation timestamp STRICTLY before kickoff;
    # daily archive aggregates and unproven schedule weather are not used.
    # Roof/venue facts fall back to the committed nfl_stadiums.csv table when
    # the schedule is silent, but only a venue with no roof at all settles
    # weather eligibility: a retractable or domed venue says nothing about the
    # game-day state, so it keeps failing closed.
    "is_turf_home", "temp_f", "wind_mph", "is_precip", "is_snow",
# Weekly-report injury availability (2026-09-27 Tier B promotion): the
# former four injury out-counts were removed because they lacked a PIT-safe
# join; this family is that signal, rebuilt. A (season, week, team) report
# row is pre-kickoff information for that team-week's game by league rule
# (REPORT CYCLE — validated >=99% agreement with the strict-PIT loader on
# 2016-2024, where timestamps exist), so no publication timestamp is needed
# and the family covers 2025/2026 where the strict-PIT source is empty.
# Out/IR/Doubtful rows are priced with the player's own last-8 unit-snap
# share (cross-team, as-of strictly before the flag week; no history -> 0.0,
# never NaN). Diff serves every family; raw per-side levels route tree-only
# via RAW_PER_SIDE_COLS. Evidence: .nfl_cache/_probe_inj/ab_results.json.
    # RFE promotion (2026-09-22 sweep, 1-SE gate): trailing passing depth,
    # the sweep's only committed addition. The diff serves every family; the
    # raw per-side levels route tree-only via RAW_PER_SIDE_COLS below.
    "pbp_air_yards_att_ewm_diff", "pbp_air_yards_att_ewm_home",
    "pbp_air_yards_att_ewm_away",
    # Structural promotion (2026-09-27) over an RFE DECLINE: trailing defensive
    # EPA allowed per play, halflife-2 EWM. The 2026-09-23 sweep trialled all
    # six pbp_def_epa_play_* names and committed none — every one lost logloss
    # (+0.00062 .. +0.00119 against a 0.00915 SE, i.e. 0.07-0.13 SE, so
    # statistically indistinguishable from zero but consistently the wrong
    # way). This promotion is a structural decision, not a measured win, and
    # the comment is here so nobody later reads the gate's silence as
    # approval. Two reasons it is worth the linear/MLP members' ~0.001
    # logloss: (1) before it, the served contract carried NO defensive
    # quantity at all — defensive quality reached the model only as a second-
    # order consequence of the opponent's Elo/win%/net-points series; (2) the
    # raw per-side levels are tree-only, so the only column the linear/MLP
    # members see is the diff. Methodology is unchanged from the candidate
    # family: the same _trailing_ewm halflife-2 primitive as ewm_net_pts, so
    # the recency semantics match the rest of the contract. Sign is NOT
    # negated (lower = stingier defense, the football convention), which
    # makes the diff read opposite to the level: a POSITIVE diff means the
    # AWAY defense is stingier.
    "pbp_def_epa_play_ewm_diff", "pbp_def_epa_play_ewm_home",
    "pbp_def_epa_play_ewm_away",
    # raw per-side levels (the tree family's home/away representations).
    # Declared HERE, never synthesized by a view: the served list stays the
    # only place a feature can appear.
    # 2026-09-27: travel_miles_diff's own halves promoted for the same
    # structural reason as the NHL level twins — the diff alone cannot answer
    # how far each team actually traveled. Served from the same
    # strictly-prior home-venue computation as the diff, tree-only routing.
    "travel_miles_home", "travel_miles_away",
    "off_rating_home", "off_rating_away",
    "def_rating_home", "def_rating_away",
    "ewm_net_pts_home", "ewm_net_pts_away",
    "ewm_ypp_home", "ewm_ypp_away",
    "rest_days_home", "rest_days_away",
    # 2026-09-27: raw magnitude for pace. The diff only ever answers "who is
    # faster"; the levels answer "how fast is this game likely to be" (both
    # teams slow -> low-scoring total, regardless of the gap). Same trailing
    # level the diff reads, tree-only routing like every other side level.
    "pace_plays_min_home", "pace_plays_min_away",
    # v10.1 (2026-11-01, owner-directed): the lineup-quality family is
    # served by the pace legs under the original clean names (sides
    # tree-only, diffs shared). The unscaled legs were deleted outright.
    "pl_epa_qb_home", "pl_epa_qb_away", "pl_epa_qb_diff",
    "pl_epa_wr_home", "pl_epa_wr_away", "pl_epa_wr_diff",
    "pl_epa_te_home", "pl_epa_te_away", "pl_epa_te_diff",
    "pl_epa_rb_home", "pl_epa_rb_away", "pl_epa_rb_diff",
    # Projected-lineup yardage (v10.1): the pace legs serve under clean
    # names (sides tree-only, diffs shared); the unscaled legs were
    # deleted outright.
    "pl_exp_pass_yds_home", "pl_exp_pass_yds_away",
    "pl_exp_pass_yds_diff",
    "pl_exp_rush_yds_home", "pl_exp_rush_yds_away",
    "pl_exp_rush_yds_diff",
    # constant home anchor last, so the linear member's positional contract is
    # unchanged by the raw-side block above (MLB parity: training.RAW_PER_SIDE_COLS)
    # 2026-09-27 Tier B injury-share family (18 columns): OL/DEF availability.
    "inj_ol_out_home", "inj_ol_out_away", "inj_ol_out_diff",
    "ol_snaps_lost_share_home", "ol_snaps_lost_share_away",
    "ol_snaps_lost_share_diff",
    "ol_key_out_home", "ol_key_out_away", "ol_key_out_diff",
    "inj_def_out_home", "inj_def_out_away", "inj_def_out_diff",
    "def_snaps_lost_share_home", "def_snaps_lost_share_away",
    "def_snaps_lost_share_diff",
    "def_key_out_home", "def_key_out_away", "def_key_out_diff",
    # 2026-11-01 PBWR adoption (owner-directed; A/B/B_raw/C/C_raw trial):
    # net pass-block-win matchup edge (own OL clean-pocket rate minus the
    # opponent DL pressure rate, both shrunk prior EWMs). The diff serves
    # every family; the raw sides route tree-only through RAW_PER_SIDE_COLS
    # (auto-included via CANDIDATE_FAMILIES, same rule as every raw level).
    # B_raw led on point estimate on the full sample and the SI-market
    # edge>5% slice; C carried only the edge slice. Contract 76 -> 79.
    "pbp_pbwr_edge_ewm_diff",
    "pbp_pbwr_edge_ewm_home", "pbp_pbwr_edge_ewm_away",
    "is_home",
]

# ---------------------------------------------------------------------------
# pbp candidate-pool spec (2026-09-22 expansion)
# ---------------------------------------------------------------------------
# Per-game play-by-play metrics the feature engine rolls up (features.py
# _add_pbp_metrics), the trailing windows each is served at, and the served
# names derived from them — the RFE candidate list, defined ONCE here.
#
#   "ewm"  — per-team EWM (halflife EWM_HALFLIFE) of the per-game metric
#   "roll" — per-team 4-game mean (PBP_ROLL_WINDOW)
#   "roll_opp" — per-team OPP_ADJ_WINDOW-game mean of an opponent-ADJUSTED
#                series (see PBP_OPP_ADJ_TRAILING_SPECS below)
# All ride features._trailing_ewm / _trailing_per_team, so every candidate
# inherits the production shift(1) leakage discipline.
#
# Each <metric>_<window> serves THREE candidates:
#   pbp_<metric>_<window>_diff  home−away gap (every model family)
#   pbp_<metric>_<window>_home  raw home level (tree family only)
#   pbp_<metric>_<window>_away  raw away level (tree family only)
# Candidates stay OUT of serving width until an RFE adoption promotes them;
# being declared here only makes them triable (features._attach_pbp_candidate
# _features still generates the columns so trials score real signal, and a
# declared-but-ungenerated column is narrowed out of trials by _trial_space).
PBP_CANDIDATE_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    # Offensive efficiency beyond yards (High impact / Low cost in the audit)
    "epa_play": ("ewm", "roll"),
    "qb_epa_dropback": ("ewm",),
    "cpoe_play": ("ewm",),          # needs pbp cache v2 (air_yards-family pull)
    "air_yards_att": ("ewm",),      # needs pbp cache v2
    "yac_epa_att": ("ewm",),        # YAC-as-EPA per attempt (nflreadpy has no raw yac; pbp cache v3)
    # Opponent-adjusted EPA lives in PBP_OPP_ADJ_TRAILING_SPECS below (the
    # ladder pre-pass produces it from epa_play x def_epa_play).
    # Defensive efficiency: EPA allowed per play on the team's defensive
    # snaps (lower = stingier defense; the served diff is home minus away).
    "def_epa_play": ("ewm", "roll"),
    # Turnover margin as two symmetric sides (protection vs takeaway edge)
    "turnovers": ("ewm", "roll"),
    "takeaways": ("ewm", "roll"),
    # Pressure / playcalling (OL + tendency)
    "sack_rate": ("ewm",),
    "dropback_rate": ("ewm",),
    # Trench family (2026-11-01 trial): defensive sacks generated per
    # opponent dropback (the rush half of the OL-vs-DL battle; the offense
    # half is sack_rate above) and QB hits absorbed per dropback (the
    # higher-frequency pressure sibling; needs pbp cache v7).
    "def_sack_rate": ("ewm",),
    "qb_hit_rate": ("ewm",),
    # Situational strength
    "third_down_rate": ("ewm",),
    "redzone_td_rate": ("ewm",),
    "start_field_pos": ("ewm",),
    # Discipline (flat 4-game volume window)
    "penalty_yards_pg": ("roll",),
    "penalties_pg": ("roll",),
    # Special teams
    "fg_accuracy": ("ewm", "roll"),
    # Formation/pace complements to pace_plays_min
    "shotgun_rate": ("ewm",),
    "no_huddle_rate": ("ewm",),
    "drives_pg": ("roll",),
    # ------------------------------------------------------------------
    # Platoon-style families (2026-09-23 expansion): personnel-grouping
    # tendencies, situational splits. FTN-charting inputs ride the
    # separate "ftn" family (2022+ source coverage, NaN before — honest
    # degradation, same policy as NGS pre-2016).
    # ------------------------------------------------------------------
    # Two-minute tendency: share of plays run while trailing in the
    # final 2 minutes of a half (hurry-up offense; needs qtr +
    # half_seconds_remaining + score_differential).
    "two_min_trail_share": ("ewm",),
    # Fourth-down aggression: share of fourth downs with ydstogo <= 2
    # that were gone-for (needs down/ydstogo/play_type).
    "fourth_go_rate": ("ewm", "roll"),
    # Fourth-down volume: fourth-down plays per game (how often a team
    # faces - and stays in - fourth downs).
    "fourth_downs_pg": ("roll",),
    # Scoring-context plays: share of run on non-goal-to-go snaps with
    # |score_differential| <= 8 (scripted early-down balance under pressure).
    "close_run_rate": ("ewm",),
}

# ---------------------------------------------------------------------------
# Opponent-adjustment pre-pass (features.team_stats_ladder)
# ---------------------------------------------------------------------------
# base per-game metric -> the DEFENSIVE metric it is adjusted against. The
# adjusted series  <base>_opp_adj = base + (prior league mean of the defense
# metric − the opponent's shrunk prior EWM of it)  rewards production against
# good defenses and discounts production against bad ones, using ONLY
# strictly-prior information: the opponent strength is the opponent's own
# shift(1) halflife-EWM shrunk toward the prior expanding league mean
# (OPP_ADJ_SHRINKAGE games of evidence before full trust) — the leakage
# contract is unchanged, and the adjusted series then rides the ordinary
# trailing windows in PBP_OPP_ADJ_TRAILING_SPECS.
PBP_OPP_ADJ_METRICS: dict[str, str] = {
    "epa_play": "def_epa_play",
    # Defensive mirror (2026-11-21): a defence is adjusted against the
    # OFFENSIVE quality it faced. ``epa_play`` is higher-is-better, so the
    # same ``base + (league_mean - strength)`` form subtracts for a strong
    # opponent and adds for a weak one -- exactly the mirror of the
    # offensive case, where a good defence (lower def_epa_play) adds.
    #
    # Without this, every defensive number in the pipeline is schedule-blind,
    # including the ``def_epa_play`` that the offensive adjustment itself uses
    # as its strength, so the one-sided adjustment was anchored on a
    # contaminated yardstick.
    "def_epa_play": "epa_play",
}

# Trailing windows for the opponent-adjusted series (same causal primitives;
# the flat window is the long-standing OPP_ADJ_WINDOW knob, finally armed).
PBP_OPP_ADJ_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    "epa_play_opp_adj": ("ewm", "roll_opp"),
    # Served as pbp_def_epa_play_opp_adj_ewm_{home,away,diff} by the generic
    # trailing machinery. Trial-only: not in MONEYLINE_FEATURE_COLS.
    "def_epa_play_opp_adj": ("ewm",),
}

# Trench-edge series (2026-11-01 trial): per-game net incoming pressure
# built on the ladder by features._add_trench_metrics from the two
# strictly-prior EWMs (opponent shrunk def_sack_rate prior minus own
# shrunk sack_rate-allowed prior). Trailed like every per-game metric;
# served pbp_trench_edge_ewm_{diff,home,away} by the generic machinery.
PBP_TRENCH_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    "trench_edge": ("ewm",),
}

# Pass-block-win matchup (2026-11-01 trial): per-team-game OL clean-pocket
# rate (ol_pbwr) and DL pressure-generated rate (dl_prwr) from play-level
# OR semantics (a dropback is a win only when neither sack nor QB hit --
# 94.6% of sacks also carry qb_hit=1, so sums would double-count). The
# pre-pass combines shrunk prior EWMs into pbwr_edge (own OL minus
# opponent DL); the served game diff is exactly
# (home OL - away DL) - (away OL - home DL). Trailed like every per-game
# metric; served pbp_pbwr_edge_ewm_diff plus the raw pbp_dl_prwr_ewm legs.
PBP_PBWR_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    "dl_prwr": ("ewm",),
    "pbwr_edge": ("ewm",),
}

# FTN charting (nflreadpy.load_ftn_charting, 2022+): per-play offensive
# structure/tendency flags rolled up per (game, posteam) and trailed like
# every per-game metric. Family prefix ftn_. Seasons without charting
# (pre-2022) degrade to NaN per the documented missing-value policy — the
# same honest degradation as NGS before 2016. These are the charted
# personnel/structure signals (nflverse pbp does not publish personnel_o/d):
# box count, backfield shape, motion, play action, RPO, screen.
FTN_CANDIDATE_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    # Defensive box density: defenders in the box per play (stacked boxes
    # vs light boxes — the run-fit commitment the offense faces).
    "def_box": ("ewm", "roll"),
    # Backfield shape: offensive players in the backfield per play
    # (11/12 personnel essence: single-back vs two-back sets).
    "off_backfield": ("ewm", "roll"),
    # Pre-snap motion share of plays (movement-based offense).
    "motion_rate": ("ewm",),
    # Play-action share of dropbacks (deception tendency).
    "play_action_rate": ("ewm",),
    # RPO share of plays (run-pass option usage).
    "rpo_rate": ("ewm",),
    # Screen share of passes (throw-length tendency).
    "screen_rate": ("ewm",),
}

# Snap-count participation (nflreadpy.load_snap_counts, 2013+): per-(game,
# team) shares of offensive/defensive snaps by position group, trailed like
# every per-game metric. Family prefix sc_. These are the snap-share
# complements to the ps_ production shares (carries/targets): personnel
# grouping by actual participation — backfield/TE heaviness, WR1 workload,
# QB availability, and defensive sub-package rates.
SC_CANDIDATE_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    # RB+FB snap share of team offensive snaps (backfield commitment)
    "rb_snap_share": ("ewm", "roll"),
    # TE snap share (12/13-personnel heaviness proxy)
    "te_snap_share": ("ewm",),
    # snaps by TEs beyond the team's most-used TE / total (true multi-TE usage)
    "te2_snap_share": ("ewm",),
    # most-used WR snap share (WR1 workload/availability)
    "wr1_snap_share": ("ewm",),
    # QB snap share (mid-game switches / health proxy; 1.0 = every snap)
    "qb_snap_share": ("ewm",),
    # DB snap share of team defensive snaps (nickel/dime sub-package rate)
    "db_snap_share": ("ewm",),
    # DL snap share of team defensive snaps (big-body rotation; flat window)
    "dl_snap_share": ("roll",),
}

# Skill-position usage (weekly player stats): per-(game, team) shares served
# at the same causal windows. Family prefix ps_.
PS_CANDIDATE_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    # RB carries / team rushing attempts (committee vs workhorse backfield)
    "rb_load_share": ("ewm", "roll"),
    # max WR target share (a true WR1 threat vs target dispersal)
    "wr1_target_share": ("ewm", "roll"),
}

# Next-Gen Stats weekly tracking efficiency, trailed like every per-game
# metric. The family prefix makes the served names (ngs_cpoe_* etc.); week-0
# season aggregates never reach here.
NGS_CANDIDATE_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    "cpoe": ("ewm", "roll"),      # NGS completion % above expectation (QBs)
    "rush_eff": ("ewm", "roll"),  # NGS rush yards over expected / attempt
    "sep": ("ewm", "roll"),       # NGS avg separation (WR/TE receiving)
}

# family prefix -> the trailing specs behind it (served candidate names are
# DERIVED from this — never hand-listed).
CANDIDATE_FAMILIES: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "pbp": {
        "base": PBP_CANDIDATE_TRAILING_SPECS,
        "opp_adj": PBP_OPP_ADJ_TRAILING_SPECS,
        "trench": PBP_TRENCH_TRAILING_SPECS,
        "pbwr": PBP_PBWR_TRAILING_SPECS,
    },
    "ps": {"base": PS_CANDIDATE_TRAILING_SPECS},
    "ngs": {"base": NGS_CANDIDATE_TRAILING_SPECS},
    "ftn": {"base": FTN_CANDIDATE_TRAILING_SPECS},
    "sc": {"base": SC_CANDIDATE_TRAILING_SPECS},
}

# ---------------------------------------------------------------------------
# Tree-member categorical context (MLB structural parity: training.py
# TREE_CATEGORICAL_COLS). Team identifiers for the tree family ONLY — NOT in
# MONEYLINE_FEATURE_COLS and never seen by the linear/MLP family, exactly
# like MLB's adopted team-ID pair. The tree family consumes them through
# features.tree_view, which appends this pair AFTER the served contract.
# ---------------------------------------------------------------------------

# Stable abbreviation -> integer ID map, declared ONCE and never derived from
# data order. Deliberately NOT MLB's lazy auto-ID assignment: NFL bundles
# (nfl_ensemble_latest.joblib) must map teams to the same IDs across
# processes and retrains, so the map is part of the versioned config. 32
# nflverse franchise abbreviations, fixed alphabetical order.
NFL_TEAM_ID: dict[str, int] = {
    "ARI": 0, "ATL": 1, "BAL": 2, "BUF": 3, "CAR": 4, "CHI": 5,
    "CIN": 6, "CLE": 7, "DAL": 8, "DEN": 9, "DET": 10, "GB": 11,
    "HOU": 12, "IND": 13, "JAX": 14, "KC": 15, "LA": 16, "LAC": 17,
    "LV": 18, "MIA": 19, "MIN": 20, "NE": 21, "NO": 22, "NYG": 23,
    "NYJ": 24, "PHI": 25, "PIT": 26, "SEA": 27, "SF": 28, "TB": 29,
    "TEN": 30, "WAS": 31,
}

# Reserved "unknown" category: genuinely unrecognized labels — malformed,
# international, or missing values (JST and friends) and any unseen
# abbreviation map here — a dedicated near-zero-presence category trees
# learn a neutral weight for, never a silent alias of a real team.
# Historical franchise spellings (SD, OAK, STL) are deliberately NOT
# parked here anymore: canonical_team folds them onto their modern ID
# first (2026-10-08 coverage audit), so one franchise keeps one identity
# across its relocation seam.
UNK_TEAM_ID = 99

# ---------------------------------------------------------------------------
# One label space for every join (2026-10-08 coverage audit, HIGH finding:
# "team identity is inconsistent across sources and state").
#
# The schedule keeps its ERA labels (OAK 2016-17, SD through 2017, LA for
# the Rams) — that is the display and game-identity truth. nflverse PBP and
# player stats modernize those spellings retroactively (LV, LAC), and NGS
# spells the Rams LAR where every other feed says LA. Exact-label joins
# therefore dropped 65 Oakland + 16 San Diego team-games of PBP/player
# usage (48 Oakland games with no yards/play diff at all), 185 NGS
# team-games, and kept OAK/SD/LAR as SEPARATE identities in every piece of
# state keyed by team — Elo, records, the 34-row power-rankings board, the
# tree categorical IDs.
#
# Every source/event boundary maps through canonical_team, and the mapping
# is idempotent (canonical == canonical), so BOTH sides of a join may apply
# it without knowing which space the other side arrived in. Game ids and
# display fields are never touched.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "LAR": "LA", "STL": "LA"}


def canonical_team(label):
    """Fold a franchise's historical spellings into ONE join key.

    Non-string input passes through unchanged: a NaN team stays NaN — a
    missing label must never alias onto a real franchise.
    """
    if not isinstance(label, str):
        return label
    key = label.strip().upper()
    return TEAM_ALIASES.get(key, key)


def team_category_id(abbr: object) -> int:
    """Map a team abbreviation to its categorical ID (UNK_TEAM_ID fallback).

    Canonical first: OAK/SD/STL resolve to their MODERN franchise's ID
    instead of the unknown bucket, so the tree family prices one identity
    per franchise across the relocation seam.
    """
    if not isinstance(abbr, str):
        return UNK_TEAM_ID
    return NFL_TEAM_ID.get(canonical_team(abbr), UNK_TEAM_ID)


# The adopted categorical set (tree members only; ordering is contractual:
# home first, away second, so positional consumers stay stable).
TREE_CATEGORICAL_COLS = ["home_team_id", "away_team_id"]

# ---------------------------------------------------------------------------
# Unserved static side facts that RFE may consider.
STATIC_SIDE_CANDIDATES: list[str] = ["travel_miles"]
STATIC_DIFF_CANDIDATES: list[str] = []

# Projected-lineup EPA quality bases. The position-specific builders live
# in features.py; these bases are now INTERNAL scaling inputs only - the
# symmetric unscaled columns are computed, pace-scaled in place (same
# names since v10.1), and never named in any surface: not served, not
# trialed, not manifested.
# The rest_short_diff halves ride the same RAW_PER_SIDE_COLS routing rule
# (structural promotion 2026-09-27); they are listed literally above because
# the flag is a ladder flag column, not a STATIC_SIDE_CANDIDATES base.
EPA_QUALITY_BASES: tuple[str, ...] = ("pl_epa_qb", "pl_epa_wr", "pl_epa_te", "pl_epa_rb")
# Expected-game pace projection (removed from all named surfaces
# 2026-11-01): proj_team_plays_* / league_avg_plays / proj_game_plays_total
# / s_game are still computed inside features.py - the pace legs derive
# from them - then dropped from the output frame. They never reach a
# model, a trial, or the manifest.
# Pace legs in expected-game pace units (served under the original clean
# names since v10.1; the unscaled legs were deleted outright 2026-11-01).
# Sides route tree-only, diffs serve every family.
EPA_PACE_SCALED_BASES: tuple[str, ...] = ("pl_epa_qb", "pl_epa_wr",
                                          "pl_epa_te", "pl_epa_rb")
EPA_PACE_SCALED_FEATURE_COLS: list[str] = [
    f"{base}_{rep}" for base in EPA_PACE_SCALED_BASES
    for rep in ("home", "away", "diff")
]
# Projected-lineup DVOA (challenger, unvalidated trial pool only -- never
# the production contract; the guard below deliberately excludes these).
DVOA_QUALITY_BASES: tuple[str, ...] = ("pl_dvoa_qb", "pl_dvoa_wr",
                                       "pl_dvoa_te", "pl_dvoa_rb")
DVOA_SCALED_FEATURE_COLS: list[str] = [
    f"{base}_{rep}" for base in DVOA_QUALITY_BASES
    for rep in ("home", "away", "diff")
]
# Unit-fixed cross-matched net (deleted 2026-11-01 with the unscaled legs).
if not set(EPA_PACE_SCALED_FEATURE_COLS) <= set(MONEYLINE_FEATURE_COLS):
    raise RuntimeError("pace EPA features must all be in the "
                       "production contract")
# Projected-lineup yardage. Served: expected gross passing / rushing yards
# per game in expected pace units, under the original clean names (the
# unscaled legs were deleted outright 2026-11-01). The unscaled legs are
# INTERNAL scaling inputs only - computed, scaled in place, never named
# in any surface. Receiving stays a generated diagnostic only (team
# receiving identically equals team gross passing) and never enters the
# served contract.
YDS_BASES: tuple[str, ...] = ("pl_exp_pass_yds", "pl_exp_rush_yds")
YDS_SCALED_BASES: tuple[str, ...] = ("pl_exp_pass_yds",
                                     "pl_exp_rush_yds")
YDS_SCALED_FEATURE_COLS: list[str] = [
    f"{base}_{rep}" for base in YDS_SCALED_BASES
    for rep in ("home", "away", "diff")
]
YDS_DIAG_BASES: tuple[str, ...] = ("pl_exp_rec_yds",)
YDS_SCALED_DIAG_BASES: tuple[str, ...] = ("pl_exp_rec_yds_scaled",)
YDS_DIAG_COLS: list[str] = (
    [f"{base}_{rep}" for base in YDS_DIAG_BASES
     for rep in ("home", "away", "diff")]
    + [f"{base}_{rep}" for base in YDS_SCALED_DIAG_BASES
       for rep in ("home", "away", "diff")])
if not set(YDS_SCALED_FEATURE_COLS) <= set(MONEYLINE_FEATURE_COLS):
    raise RuntimeError("pace yardage features must all be in the "
                       "production contract")
if set(YDS_DIAG_COLS) & set(MONEYLINE_FEATURE_COLS):
    raise RuntimeError("receiving diagnostic must never enter the contract")

# Unscaled-leg removal (2026-11-01, owner-directed): the 27 legacy
# structural legs (12 unscaled EPA, 6 pace-projection/game, 3 net,
# 6 unscaled yards) were deleted outright - not served, not trialed, not
# manifested. Only internal intermediates remain, overwritten in place or
# dropped from the frame after scaling (features._drop_pace_intermediates).

# Promoted weekly-report injury-share bases (2026-09-27 Tier B). Built by
# features.injury_share_table from the weekly reports, the pfr-keyed snap
# counts and the GSIS->PFR crosswalk; served home/away/diff per base with
# the diff routed to every family and the raw levels tree-only.
INJURY_SHARE_BASES: tuple[str, ...] = (
    "inj_ol_out", "ol_snaps_lost_share", "ol_key_out",
    "inj_def_out", "def_snaps_lost_share", "def_key_out")
INJURY_SHARE_FEATURE_COLS: list[str] = [
    f"{base}_{rep}" for base in INJURY_SHARE_BASES
    for rep in ("home", "away", "diff")
]
if not set(INJURY_SHARE_FEATURE_COLS) <= set(MONEYLINE_FEATURE_COLS):
    raise RuntimeError("injury-share features must all be in the production contract")

# Served candidate names, derived from the specs — never hand-listed.
PBP_CANDIDATE_COLS: list[str] = list(dict.fromkeys(
    f"{family}_{metric}_{window}_{rep}"
    for family, specs in CANDIDATE_FAMILIES.items()
    for spec in specs.values()
    for metric, windows in spec.items()
    for window in windows
    for rep in ("diff", "home", "away")
))

# Member-family routing over the master list — a SELECTOR, not a feature list.
# Mirrors MLB's training.RAW_PER_SIDE_COLS: the linear/MLP family consumes the
# diff/anchor view, tree members consume every column. Includes the pbp
# candidate raw levels too: an adopted candidate promotes into serving width,
# where the same routing rule must apply (a promoted raw level must never
# reach the linear members).
RAW_PER_SIDE_COLS = frozenset({
    "off_rating_home", "off_rating_away",
    "def_rating_home", "def_rating_away",
    "elo_home", "elo_away",
    "win_pct_home", "win_pct_away",
    "ewm_net_pts_home", "ewm_net_pts_away",
    "ewm_ypp_home", "ewm_ypp_away",
    "rest_days_home", "rest_days_away",
    "pace_plays_min_home", "pace_plays_min_away",
} | {f"{family}_{m}_{w}_{s}"
     for family, specs in CANDIDATE_FAMILIES.items()
     for spec in specs.values()
     for m, ws in spec.items() for w in ws for s in ("home", "away")}
    | {"rest_short_home", "rest_short_away"}
    | {f"{m}_{s}" for m in STATIC_SIDE_CANDIDATES for s in ("home", "away")}
    | {f"{m}_{s}" for m in EPA_PACE_SCALED_BASES for s in ("home", "away")}
    | {f"{m}_{s}" for m in DVOA_QUALITY_BASES for s in ("home", "away")}
    | {f"{m}_{s}" for m in YDS_SCALED_BASES for s in ("home", "away")}
    | {f"{m}_{s}" for m in INJURY_SHARE_BASES for s in ("home", "away")})

# The rating block is NOT collinear as served: `net_rating_diff` is a
# strength index that blends the scoring net with the causal win channel and
# the pre-kickoff Elo prior, so it carries a direction the off/def
# decomposition does not.  All three rating diffs are therefore served to
# every family; giving the linear/MLP pair only the net cost a full strength
# direction (pooled AUC 0.69943 versus 0.70267 once the decomposition was
# restored).  Only the raw per-side rating levels stay tree-only.
#: Columns the linear/MLP family never receives: the raw per-side levels.
#: `features.linear_feature_columns` is the only consumer of this selector;
#: the tree view stays the full contract.
TREE_ONLY_COLS = RAW_PER_SIDE_COLS

#: Scenario B (adopted 2026-12-14): the XGBoost moneyline member consumes
#: raw per-side columns only — every ``*_diff`` whose ``_home`` and
#: ``_away`` halves are both in the ACTIVE contract is dropped from its
#: matrix (23 diffs here; ``net_rating_diff`` has no twin and stays). The
#: linear/MLP family is untouched (``linear_view``), and
#: ``features.tree_view`` keeps the full contract so the run-line and
#: distribution models are unchanged.
#:
#: Evidence: R-sides full tree-count retune (4 sealed folds, seeds 42/43/44),
#: tree-member logloss 0.62971 / 0.70099 vs the incumbent 0.63052 / 0.69985;
#: paired B-vs-A mean delta -0.00081 with 95% CI [-0.00219, +0.00057]. The
#: interval crosses zero, so this is an owner-directed adoption, not a gate
#: win. Blend weights under B: xgboost 0.642 / lightgbm 0.358 / elasticnet 0.0.
MONEYLINE_TREE_SIDES_ONLY = True

#: Scenario E (adopted 2026-12-16, owner directive): the LightGBM moneyline
#: member consumes the FULL tree view (diff + raw per-side columns + team-ID
#: categoricals) with the same shipped params. XGBoost keeps the raw-side
#: view above; Elastic Net keeps the diff-only linear view. Shared baseline
#: A/B/C/D/E, same frame and folds, n=1749 graded games: E 0.62853 logloss /
#: 0.70248 AUC vs A 0.62902 / 0.70177 (logloss +4.96 bps, paired t -1.44;
#: AUC +7.14 bps, DeLong z +1.14; LightGBM blend weight 0.4994).
MONEYLINE_LGB_FULL_TREE = True

# The full candidate list (RFE trial space), defined ONCE. Additions may only
# name these; the RFE never derives candidates from a frame. A candidate must
# be a PIT-safe, pre-game column the feature engine produces and that is NOT
# already in the universe above — RFE promotions leave the trial space here
# (the structural promotion lives in MONEYLINE_FEATURE_COLS, not in an RFE
# adoption record, so the universe stays the single source of truth).
RFE_CANDIDATE_COLS: list[str] = list(dict.fromkeys(
    [c for c in PBP_CANDIDATE_COLS if c not in set(MONEYLINE_FEATURE_COLS)]
    + [f"{m}_{s}" for m in STATIC_SIDE_CANDIDATES for s in ("home", "away")
       # A structurally promoted static side (travel_miles, 2026-09-27) is a
       # served member now, never a trial candidate — the same exclusion the
       # PBP candidate list applies above.
       if f"{m}_{s}" not in set(MONEYLINE_FEATURE_COLS)]
    + [f"{m}_{s}" for m in STATIC_DIFF_CANDIDATES for s in ("diff",)]
    # DVOA challenger trial pool (2026-11-01, unvalidated): the 12
    # defense-adjusted lineup legs, served home/away/diff like the EPA
    # legs they challenge. Pool-only; never the contract.
    + [f"{m}_{s}" for m in DVOA_QUALITY_BASES
       for s in ("home", "away", "diff")]))

# Retired by the 2026-11-24 fitted-scoring adoption: features.py still
# builds these, and the known pool still carries them so the A/B harness can
# reconstruct the pre-adoption incumbent and an old bundle can validate.
RETIRED_STRENGTH_COLS = [
    "elo_diff", "win_pct_diff",
    "elo_home", "elo_away", "win_pct_home", "win_pct_away",
]

# Trial / validation pool: universe first (canonical), then retired strength
# columns and candidates. set_feature_subset validates against the POOL,
# because an adopted RFE record may promote candidates into serving width.
# Only an explicit owner-directed structural deletion removes names from it
# (2026-11-01 unscaled removal: pool 268 -> 241).
KNOWN_FEATURE_COLS = list(dict.fromkeys(
    list(MONEYLINE_FEATURE_COLS) + list(RETIRED_STRENGTH_COLS)
    + list(RFE_CANDIDATE_COLS)))

if not set(EPA_PACE_SCALED_FEATURE_COLS
            + YDS_SCALED_FEATURE_COLS) <= set(MONEYLINE_FEATURE_COLS):
    raise RuntimeError("pace legs must all be in the contract")

# RFE governance: this remains None during ordinary production runs. An
# explicit adoption action may set it; RFE trials never mutate it.
_FEATURE_SUBSET: list[str] | None = None


def active_moneyline_feature_cols() -> list[str]:
    """Model-facing contract: adopted RFE subset, else the full universe."""
    return list(_FEATURE_SUBSET) if _FEATURE_SUBSET is not None \
        else list(MONEYLINE_FEATURE_COLS)


def set_feature_subset(cols: list[str]) -> None:
    """Apply an adopted subset, rebuilt in canonical pool order.

    Membership (not the caller's sequence) and canonical order make a subset
    unique and positionally stable by construction, so no consumer needs its
    own duplicate or ordering protection. Raises on non-pool names — a subset
    naming an unknown feature is an upstream bug, not something to intersect
    away.
    """
    global _FEATURE_SUBSET
    if len(cols) < 1:
        raise ValueError("invalid NFL feature subset: empty")
    unknown = [c for c in cols if c not in KNOWN_FEATURE_COLS]
    if unknown:
        raise ValueError(f"NFL feature subset contains non-pool columns: {unknown[:6]}")
    chosen = set(cols)
    _FEATURE_SUBSET = [c for c in KNOWN_FEATURE_COLS if c in chosen]


def reset_feature_subset() -> None:
    global _FEATURE_SUBSET
    _FEATURE_SUBSET = None


def assert_candidate_manifest_parity() -> list[str]:
    """Declared candidates <-> manifest.CANDIDATE_MANIFEST, name-for-name.

    The pipeline calls this before the RFE phase so an undocumented candidate
    (a spec name with no manifest entry, or a stale manifest entry) fails
    loudly at run start instead of surfacing as blank workbook rows inside a
    trial. Returns the problem list (empty = parity)."""
    try:
        from backend import manifest as _m
    except ImportError:  # running as a top-level module
        import manifest as _m
    problems: list[str] = []
    declared = list(RFE_CANDIDATE_COLS)   # the effective trial space (post-promotion)
    documented = list(_m.CANDIDATE_MANIFEST)
    for f in declared:
        if f not in documented:
            problems.append(f"declared candidate {f!r} missing from candidate manifest")
    for f in documented:
        if f not in declared:
            problems.append(f"candidate-manifest entry {f!r} is not a declared candidate")
    return problems

# ---------------------------------------------------------------------------
# Ensemble members (moneyline) — NFL-specific hyperparameters
# ---------------------------------------------------------------------------
# The blend objective is POOLED OOF log loss and nothing else (2026-10-14
# four-sport audit; declared explicitly now — NFL previously implied it by
# absence, while NBA/NHL both declare it and hard-refuse any other value).
# moneyline.compute_adaptive_weights raises if this ever leaves "logloss".
ADAPTIVE_WEIGHT_METRIC = "logloss"
ENSEMBLE_MEMBERS = ["xgboost", "lightgbm", "elasticnet"]

# Fallback prior weights: fold 0 blends on these (1/3 each); after every
# fold the blend weights are re-earned by moneyline.compute_adaptive_weights
# (MLB structural parity: simplex SLSQP minimizing pooled OOF log-loss in
# LOGIT space, re-earned from strictly-prior evidence, no floor/cap).
ENSEMBLE_WEIGHTS = {
    "xgboost": 1 / 3,
    "lightgbm": 1 / 3,
    "elasticnet": 1 / 3,
}

# Moneyline xgboost member — TUNED 2026-09-25 under docs/model_tuning_policy.md.
# Optuna, 40 TPE trials, seed 42, pooled OOF log-loss objective, on the
# identical production walk-forward folds/seeds/frame.
#
# Diagnosis: the previous config (300 trees @ lr 0.05, depth 3, gamma 1.0,
# min_child_weight 5) was badly UNDERFIT, and reg_alpha/reg_lambda were never
# tuned at all. 37 of 40 trials beat it; the top 10 cluster tightly in pooled
# log-loss (0.6338-0.6350 vs 0.6771), so this is a robust region, not one draw.
#
# Gate verdicts, re-run under the canonical row order (folds.canonical_sort —
# before that fix these numbers moved with the row order and meant nothing).
# Evidence: .adhoc/nfl_xgb_fixed.json, .adhoc/order_band.json (uncommitted by
# design).
#   MEMBER GATE  6/6 PASS
#               pooled OOF  logloss -0.038022  auc +0.028752  ece -0.049846
#               sealed 28d  logloss -0.029191  auc +0.025000  ece -0.011559
#   BLEND  GATE  3/4 — auc +0.001967, logloss -0.001746, brier -0.000881 and
#               member ece -0.049846 all PASS; blend ECE +0.005340 FAILS.
#               Earned weight 0.000 -> 0.4710.
#
# The failing blend-ECE condition is not evidence against this config. Re-running
# both arms under four legitimate deterministic row orders moves the blend ECE
# DELTA across zero (-0.003065 .. +0.005340, sign-flipping, passing under 1 of
# 4), so its effect size is smaller than the row-order noise it is compared
# against. The same four orders leave auc, logloss and brier improved in EVERY
# case, so the candidate is a real and order-robust gain on everything ECE can
# currently measure. Treat blend ECE as advisory for this config.
#
# The sealed window is still thin (the 2026 season is ~3 weeks old, so the
# 28/60/90/180-day windows are the SAME 31 games; at 365d, n=187). This config
# is deliberately conservative (predictions compressed, std 0.166 vs 0.220),
# which costs ECE on a small window and improves it 3.6x pooled.
#
# ADOPTED 2026-09-25. RE-TUNE AT SEASON END 2026 and re-run both gates against
# a properly sized sealed holdout before this is treated as settled.
# SCENARIO B ADOPTION (2026-12-14, owner directive): the R-sides full
# tree-count retune's arm-B winner replaces the 2026-09-25 block. The search
# covered every model parameter AND the tree count; it ran on the raw-side
# tree view (config.MONEYLINE_TREE_SIDES_ONLY), so the block is only valid on
# that view. max_delta_step is gone because the retune never used it. NFL has
# no XGBOOST_FOLD_ROUNDS surface (no early-stopped fold probe): the tuned
# 813-tree count goes straight into n_estimators.
XGBOOST_PARAMS = {
    "n_estimators": 813,
    "grow_policy": "depthwise",
    "max_depth": 2,
    "min_child_weight": 14.606370276586409,
    "gamma": 4.131895178079748,
    "subsample": 0.745892847554841,
    "colsample_bytree": 0.393189739201471,
    "colsample_bylevel": 0.5244649447122472,
    "colsample_bynode": 0.6479529760566916,
    "learning_rate": 0.005382901649498726,
    "reg_alpha": 0.015180521813248617,
    "reg_lambda": 0.004812504720209133,
    "max_bin": 422,
    "random_state": RANDOM_SEED,
    "eval_metric": "logloss",
    # True pandas-categorical team columns (moneyline.member_fit_input
    # pins the config vocabulary). Without this XGBoost fits the team-ID
    # pair as ordinal NUMBERS — the 2026-10-08 representation fix.
    "enable_categorical": True,
    "verbosity": 0,
}
# Moneyline lightgbm member — TUNED 2026-09-25 under docs/model_tuning_policy.md.
# Optuna, 40 TPE trials, seed 42, pooled OOF log-loss objective, on the
# identical production walk-forward folds/seeds/frame. Evidence:
# .adhoc/nfl_lgbm_tune.json (uncommitted by design).
#
# Diagnosis: the previous config (200 trees @ lr 0.05, depth 4, 12 leaves) was
# underfit, and reg_alpha/reg_lambda/min_split_gain were never set at all. 31
# of 40 trials beat it; best pooled log-loss 0.633796 vs 0.676888.
#
# Gate verdicts, under the canonical row order (folds.canonical_sort):
#   MEMBER GATE  5/6 — pooled OOF logloss -0.043093, auc +0.034026, ece
#               -0.046127 (3/3 PASS); sealed 28d logloss -0.017737 and ece
#               -0.113216 pass, auc -0.020833 FAILS at n=31.
#   BLEND  GATE  3/4 — auc +0.000294, logloss -0.000083, brier -0.000063 and
#               member ece -0.046127 all PASS; blend ECE +0.000054 FAILS.
#               Paired 568 better / 694 worse of 1657.
#
# The blend gain here is real in sign but ~20x smaller than xgboost's, and this
# member is REDUNDANT: the shipped blend already gives lightgbm 0.0000 weight
# (xgboost 0.5192, elasticnet 0.4808), because two GBDTs on the same tree view
# plus the linear view saturate the signal. An order band over four legitimate
# deterministic row orders confirms the three blend deltas are sign-stable
# (so this is a genuine if tiny effect, not measurement noise) while the ECE
# delta is noise (range 0.002136, sign-flipping) and cannot decide anything.
#
# ADOPTED 2026-09-25 on the member-level win, which is the same order of
# magnitude as xgboost's (-0.043 vs -0.038) and turns the worst-calibrated
# member into the second best (ece 0.0705 -> 0.0243). The tuned config also
# earns lightgbm a 0.1077 seat in the blend instead of zero. The small blend
# delta and the paired 568/694 split are recorded deliberately, not buried.
# RE-TUNE AT SEASON END 2026 with a properly sized sealed holdout.
# SCENARIO B ADOPTION (2026-12-14, owner directive): arm-B winner of the
# R-sides full tree-count retune (native LightGBM names; the old block used
# the sklearn aliases). 153 trees is a fixed budget — the retune tuned it and
# LightGBM has no causal round-transfer surface here. Measured on the
# raw-side tree view (config.MONEYLINE_TREE_SIDES_ONLY); scenario E ships
# these same params on the full tree view (config.MONEYLINE_LGB_FULL_TREE).
LIGHTGBM_PARAMS = {
    "n_estimators": 153,
    "max_depth": 4,
    "num_leaves": 98,
    "min_child_samples": 58,
    "min_gain_to_split": 0.10758850102008588,
    "bagging_fraction": 0.8135461178353445,
    "bagging_freq": 1,
    "feature_fraction": 0.5678689175086011,
    "feature_fraction_bynode": 0.5805806465164852,
    "learning_rate": 0.023509501900831516,
    "extra_trees": True,
    "max_bin": 400,
    "reg_alpha": 3.1362084025060695e-05,
    "reg_lambda": 0.009759388240603992,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}
ELASTICNET_PARAMS = {
    "penalty": "elasticnet",
    "l1_ratio": 0.5,
    "C": 0.03,
    "solver": "saga",
    "max_iter": 4000,
    "random_state": RANDOM_SEED,
}
RF_PARAMS = {
    "n_estimators": 400,
    "max_depth": 8,
    "min_samples_leaf": 20,
    "min_samples_split": 10,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}
MLP_PARAMS = {
    "hidden_layer_sizes": (32, 16),
    "alpha": 0.01,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "max_iter": 400,
    "learning_rate_init": 0.001,
    "n_iter_no_change": 12,
    "activation": "relu",
    "random_state": RANDOM_SEED,
}

# Regression members (margin + total point regressions)
# The score regressors are LightGBM Poisson fits (distributions._build_member);
# there is no xgboost regressor, so only one params dict belongs here.
# 2026-10-14 NBA-protocol walk-forward tune (scratch/mean_tuning_multisport.
# py, 2,568 priced OOF rows / 200 folds, judged at seeds 42 AND 44 on fixed-line
# proper scores + mu RMSE + derived-ML AUC, winner-card as no-regression
# check): winner shallow_extra_trees = NBA's shipped shallow extra-trees
# geometry (depth 3 / 85 leaves / mcs 50 / extra_trees / max_bin 500) on
# NFL's own budget. Every spread line improves at BOTH seeds
# (-0.0016/-0.0036/-0.0032/-0.0022 logloss at 42; -0.0007/-0.0017/-0.0022/
# -0.0017 at 44, AUC +0.004..+0.011 on every line); totals 40/48 improve
# and 44 is flat (+0.0007/+0.0012, inside the seed spread). Derived moneyline
# AUC 0.6897 -> 0.6990 (0.6991 at seed 44), logloss 0.6353 -> 0.6321;
# mu_total RMSE 13.6486 -> 13.6311, mu_margin 13.2341 -> 13.2092. Supersedes
# the 2026-09-27 Optuna run-line tune (run_line_tuning_20260927.json): that
# search optimized pooled Poisson deviance alone, this one prices the OOF
# through the production causal_distribution_frame path. Record:
# scratch/mean_tuning_nfl_report.json (scratch/ is gitignored).
LIGHTGBM_REG_PARAMS = {
    "n_estimators": 224,
    "max_depth": 3,
    "num_leaves": 85,
    "min_child_samples": 50,
    "min_gain_to_split": 2.497328,
    "learning_rate": 0.0214,
    "subsample": 0.6636,
    "subsample_freq": 1,
    "colsample_bytree": 0.5825,
    "extra_trees": True,
    "max_bin": 500,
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
# that survived tuning (depth 2, min_child_weight 24, subsampled), moved to
# count:poisson with a regression-rate learning_rate and a 500-tree budget
# (NBA precedent: classifier geometry -> poisson, tune before changing).
# max_depth 2 -> 1 adopted from the 2026-10-16 XGB tune (depth1: member gain
# +0.1004 vs 0.0133 noise floor, all 5 seeds, tail +0.0304); see scratch/nfl_xgb_tune.json.
# lr 0.05 -> 0.03 + subsample/colsample -> 0.7 adopted from the 2026-10-17
# XGB member tune (step 3 of the mean challenge): 6-config x 3-seed screen
# on identical 201-fold OOF, 5-seed confirmation of g1/g2/g3; g2 mean
# 4.34196 vs incumbent 4.36379 with complete seed separation (every g2
# seed beats every incumbent seed). Ensemble-only path — the served
# single-LGBM incumbent is untouched.
SCORE_XGBOOST_PARAMS = {
    "objective": "count:poisson", "max_depth": 1, "min_child_weight": 24,
    "subsample": 0.7, "colsample_bytree": 0.7,
    "learning_rate": 0.03, "reg_lambda": 2.724319750551711,
    "reg_alpha": 0.0011200063571888054,
    "n_estimators": 500,
    "random_state": RANDOM_SEED, "eval_metric": "poisson-nloglik",
    "enable_categorical": True, "tree_method": "hist",
}
# Elastic-net full-view (STRUCTURALLY ADOPTED 2026-10-23, owner-directed
# NBA alignment): the score ensemble's elastic net trains on the linear
# view PLUS the standardized raw per-side columns (team-ID categoricals
# stay excluded). Trial verdict (1,704 games): B z=-0.77 / C z=-0.72,
# C-vs-B +0.10 favors B — neither clears the 2.5 gate. Adopted anyway
# for cross-sport structural parity with NBA-C (served path switches to
# the ensemble below); NOT a gate promotion.
SCORE_EN_ELASTICNET_FULL_VIEW = True
# Elastic-net regression leg (standardized features, raw-count target).
# alpha 1.0 -> 0.3 adopted from the 2026-10-17 leg ladder (member-level
# gate, two-gate protocol gate 1): 0.3 beat the 1.0 baseline at paired
# z=-4.01 on identical 201-fold OOF (nnz ~10 -> ~20 per side); refinement
# 0.2/0.4/0.5 all lost to 0.3. The tuned leg rejoined the blend at ~0.19
# weight (E arm) vs 0.00 for the 1.0 leg (B arm). Ensemble-only path —
# the served single-LGBM incumbent is untouched.
SCORE_ELASTICNET_PARAMS = {
    "alpha": 0.3, "l1_ratio": 0.5,
    "max_iter": 4000, "tol": 1e-4, "random_state": RANDOM_SEED,
}
# Totals pace-tilt trial (2026-10-18, DEFAULT OFF): per-origin totals-
# location tilt on pace deviation, same mechanism as the NBA V3a adoption
# (NBA diagnostic: top-quintile bias +2.81, z=+3.08; NFL diagnostic:
# +1.39, z=+2.15, halves slopes +0.41/+0.32 both z>2). Trial-only until a
# walk-forward verdict clears the gate (run_diagnostics/nfl_tilt_trial.py).
# ADOPTED 2026-10-18 (trial verdict: top-quintile over-47 gap +0.0400 ->
# -0.0053, hot lift z=+40.2, CRPS neutral at z=+0.12). Watched every run
# by the tilt_watch panel (slope-sign guard + top-quintile gap at line 47).
DISTRIBUTION_TOTAL_TILT_PACE = True

# ---------------------------------------------------------------------------
# Margin / total distribution grids (spec sections 21/23)
# ---------------------------------------------------------------------------
SPREAD_GRID = list(range(-14, 15))          # margin thresholds L: -14..+14
TOTAL_GRID = list(range(24, 67))            # totals U: 24..66

# Drift windows (MONITORING ONLY — nothing in the fit or serve path reads
# these): PSI compares the LAST N decided games ("current") against a
# trailing tail of the history that immediately precedes them ("baseline").
# The tail geometry is MLB's (mlb pipeline: prior.tail(max(3 * len(current),
# 250))) and NHL's (monitoring.drift_windows, 2026-09-27): a baseline drawn
# from the same recent era as the current window so a PSI row answers "did
# the recent game change?" rather than mixing in whole seasons ago — the
# full-history baseline flagged pace_plays_min_away ALERT (0.327) on a slow
# multi-year league-wide pace decline that the recent-era baseline measures
# as unremarkable. One pair of knobs so the drift step, its coverage
# companion, and every test quote the same geometry.
DRIFT_CURRENT_GAMES = 60
DRIFT_BASELINE_MIN_GAMES = 250
# Season-seam guard (MLB 2026-09-30 / NHL b698f90b parity): when a
# location shift survives the trailing baseline, monitoring re-measures it
# against the SAME calendar phase of prior years — shifted back one and
# two years, ±7 days — before it pages. A clean re-check labels the row
# OK-SEASONAL instead of ALERT, so the first window of a new season does
# not cry regime-break on regular seasonal movement (rest_days carrying
# the off-season gap, pace resetting with the schedule). One knob, quoted
# by the drift step and its tests alike.
DRIFT_PHASE_EXTENSION_MONTHS = (-1, -2)
# Canonical lines the Run-Engine Model card scores per-line OOF metrics at
# (the pooled-diagnostics tab's fixed totals + the NFL key-number spread).
RUN_ENGINE_FIXED_TOTALS = (38, 42, 46, 50, 54)
RUN_ENGINE_CANONICAL_SPREADS = (3,)
# Half-stop lines the ±0.5 derived-ML stop prices from.
HALF_STOP_LINES = [-0.5, 0.5]
# Diagnostic margin-push extension (2026-10-16): integer margins whose push
# mass ships for the Distribution tab only (push legs, no cover/away legs —
# the traded spread grid SPREAD_GRID is unchanged). Blowouts reach +-50 while
# the traded grid stops at +-14; the tab plots to +-30.
#
# BOTH arms ship to +-30. The positive arm crosses TOTAL_GRID (24..66) at
# +24..+30; that overlap is safe because the totals push family lives in its
# own ``p_push_total_<U>`` namespace and every totals reader resolves that
# name FIRST -- frontend utils._run_engine_grid_usable (the slate/board grid
# gate), nfl_slate_view.total_columns, the diagnostics' 3-way legs and
# monitor stats, backend monitoring._run_engine_line_pairs, and
# master_pipeline's per-line coherence gate. The legacy ``p_push_<U>``
# totals dup is an artifact-vintage alias, never the live read, so a totals
# line still resolves its own mass while the shared name answers only the
# margin read. The writer-hygiene gate (test_production.py, "no totals mass
# in the margin push namespace") exempts exactly this overlap by
# construction, and test_lattice_correction pins that both namespaces ship,
# are distinct columns, and stay mirrors of the frontend's list.
MARGIN_PUSH_EXTENSION = [*range(-30, -14), *range(15, 31)]

# Distribution model: side residual variance/correlation and asymmetric
# Gaussian widths learned on prior OOF; causal CRPS CDF calibration and
# reproducible Monte Carlo in distributions.py / gaussian_family.py.

# ---------------------------------------------------------------------------
# Artifact naming (frontend family contracts)
# ---------------------------------------------------------------------------
MONEYLINE_JSON = "nfl_moneyline_v1_{date}.json"
CALIBRATION_JSON = "nfl_calibration_{date}.json"
PREDICTIONS_HISTORY_CSV = "nfl_predictions_history_{date}.csv"
POWER_RANKINGS_CSV = "nfl_power_rankings_{date}.csv"
MARKETS_CSV = "nfl_run_engine_markets_{date}.csv"
MARKETS_META_JSON = "nfl_run_engine_markets_{date}.meta.json"
MARKETS_MONITOR_JSON = "nfl_run_engine_monitor_{date}.json"
QB_MATCHUP_JSON = "nfl_qb_matchup_{date}.json"
FEATURE_JSON = "nfl_feature_v1_{date}.json"
MODEL_MONITOR_JSON = "nfl_model_monitor_{date}.json"
SHAP_GAME_PREFIX = "nfl_shap_game"
MODEL_BUNDLE = MODELS_DIR / "nfl_ensemble_latest.joblib"

# QB serving contract (enrichment only — never fabricated)
QB_FIELDS = [
    "qb_home_name", "qb_home_rating", "qb_home_td_per_game",
    "qb_home_cmp_pct", "qb_home_yards_per_attempt", "qb_home_ints",
    "qb_away_name", "qb_away_rating", "qb_away_td_per_game",
    "qb_away_cmp_pct", "qb_away_yards_per_attempt", "qb_away_ints",
]
