"""NFL production master pipeline — the ONE authoritative entry point.

Sequence (spec section 31):
  1. configuration         8. ensemble/calibration
  2. eligible ingestion    9. evaluation/diagnostics
  3. point-in-time features 10. final full-history fit
  4. fold generation       11. current-slate serving
  5. moneyline OOF         12. artifact persistence
  6. run-line OOF          13. schema validation
  7. totals OOF            14. monitoring

Zero dependency on obsolete NFL research/production modules. Market-free.
Run:  python3 master_pipeline.py            (from nfl-backend/backend/)
      python3 master_pipeline.py --skip-pull   (use cached nflverse pulls)
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config  # noqa: E402
import ingestion  # noqa: E402
import features as feat_mod  # noqa: E402
import weather as weather_mod  # noqa: E402
import folds as folds_mod  # noqa: E402
import moneyline as ml_mod  # noqa: E402
import distributions as dist_mod  # noqa: E402
import evaluation as eval_mod  # noqa: E402
import serving as serve_mod  # noqa: E402
import qb_enrichment  # noqa: E402
import monitoring  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("nfl_master_pipeline")


# Phase clock (2026-10-25 log review). The delivered run log could show the
# grand total ("DONE — 207 artifacts in 1857s") and nothing else: the 2026-10-
# 25 run spent 6m10s in weather and 6m in each OOF pass, but a reader had to
# difference timestamps to find that out. Each banner now reports the seconds
# since the previous one — i.e. the cost of the phase it closes. Display only:
# no phase branches on this and nothing is re-ordered.
_PHASE_AT: float | None = None


def _banner(phase: str, msg: str = "") -> None:
    global _PHASE_AT
    now = time.perf_counter()
    # DONE already states the run total, so it does not repeat a phase span.
    elapsed = ("" if _PHASE_AT is None or phase == "DONE"
               else f"  ({now - _PHASE_AT:.0f}s)")
    _PHASE_AT = now
    print(f"\n{'━' * 70}\n  {phase} — {msg}{elapsed}\n{'━' * 70}\n", flush=True)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_date(primary: str, legacy: str, fallback: str) -> str:
    """Read canonical date controls, retaining the old season aliases."""
    raw = (os.environ.get(primary) or os.environ.get(legacy) or fallback).strip()
    try:
        return date.fromisoformat(raw[:10]).isoformat()
    except ValueError:
        # A legacy integer season remains valid and maps to the season start.
        try:
            return date(int(raw), 1, 1).isoformat()
        except (TypeError, ValueError):
            raise SystemExit(f"{primary}/{legacy} must be YYYY-MM-DD or a season") from None


def _env_end_bounds() -> tuple[str, str]:
    """(seasons-range end, gameday window end) from the end controls.

    A legacy integer season alias (``NFL_END_SEASON=2026``) bounds the
    SEASONS at that year but the gameday window at that season's calendar
    tail (Feb 28 of the following year) — an NFL postseason runs into
    January/February, and capping at Dec 31 silently drops the season's
    own playoff games (the 20260919 run lost the 31 games of Jan 2027).
    An explicit ``NFL_END_DATE`` bounds both literally; the default bounds
    both at today (ET).

    Stale-pin guard (2026-10-06 NFL log review, T7 — MLB/NHL parity): the
    Kaggle notebook leaves a literal ``NFL_END_DATE`` behind after a
    rebuild, and that pin bounds BOTH the seasons range and the gameday
    window — unguarded, every later run would freeze on the pinned day's
    slate. A literal pin before today extends to today via
    ``config.resolve_run_end_date`` (logged as a WARNING by the caller,
    through the run-log tee); the 4-digit season-alias branch returns
    above the guard and is never rewritten. The daily runner's forward-
    looking pin (>= today) passes through untouched.
    """
    raw = (os.environ.get("NFL_END_DATE") or os.environ.get("NFL_END_SEASON") or "").strip()
    if raw.isdigit() and len(raw) == 4:
        year = int(raw)
        return (date(year, 12, 31).isoformat(), date(year + 1, 2, 28).isoformat())
    # Single timezone for BOTH window bounds and the artifact run-date stamp:
    # ET (the league's operational clock). Mixing ET here with UTC in
    # run_date produced a one-day stamp skew — a 03:50-UTC run (23:50 ET on
    # the 21st) windowed data through 2026-09-21 but stamped artifacts
    # _20260922, and the serving pass found no unplayed in-window game while
    # the artifact date claimed a day the window never covered.
    day = _env_date("NFL_END_DATE", "NFL_END_SEASON",
                    datetime.now(ZoneInfo("America/New_York")).date().isoformat())
    day = config.resolve_run_end_date(day)
    return (day, day)


def _env_flag(name: str) -> bool:
    """Truthy env flag (1/true/yes) — mirrors MLB_FULL_REPULL parsing."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _library_stack() -> dict[str, str]:
    """Versions of the libraries whose numerics shape the ensemble verdict.

    The blend weights are earned by SLSQP on member OOF log-losses, and the
    members themselves are seeded-but-environment-sensitive (xgboost booster
    numerics, scipy SLSQP iteration path). Two environments on the same data
    can therefore ship different weight vectors from the same code. Recording
    the stack per run makes every weight verdict interpretable against the
    exact libraries that earned it — drift shows up in the artifact instead
    of being discoverable only by cross-run forensics.
    """
    stack = {}
    for dist, key in (("scipy", "scipy"), ("scikit-learn", "sklearn"),
                      ("xgboost", "xgboost"), ("lightgbm", "lightgbm"),
                      ("pandas", "pandas"), ("numpy", "numpy")):
        try:
            stack[key] = importlib.metadata.version(dist)
        except Exception:  # noqa: BLE001 — absent optional dist must never block a run
            stack[key] = "unknown"
    return stack


def main(argv: list[str] | None = None) -> int:
    # Run-log tee (2026-10-01, MLB parity — run_log_tee.py):
    # capture the whole run into ONE rolling master file in
    # data_delivery/. The end-of-run _sync_data_delivery stages
    # the complete delivery tree (git add -A), so the log rides
    # along like any artifact, and retention_policy protects the
    # dateless master name from the prune — the latest run's full
    # log is reviewable from a plain git pull. A run that dies
    # before the sync pushes just the log (crash delivery).
    # Degrades to console-only on failure. Installed before
    # argparse so EVERYTHING the run prints lands in the file.
    from run_log_tee import (
        install_crash_log_pusher,
        install_run_log_tee,
    )
    # Never tee during a test run (NBA precedent, 5673874c): the install
    # opens the rolling log with "w", so a pytest that reaches main()
    # would TRUNCATE the committed nfl_pipeline_run_log.txt at the tee's
    # own header (measured at 143 bytes for NBA). PYTEST_CURRENT_TEST
    # covers in-test calls, pytest being loaded covers collection-time
    # probes, and a production launch (Kaggle/Colab) has neither.
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        _log_path = None
    else:
        _log_path = install_run_log_tee(config.DATA_DELIVERY_DIR)
    # Same hardcoded coordinates _sync_data_delivery pushes to.
    install_crash_log_pusher(
        _log_path, "andrewkemmer", "sports_prediction_model")

    ap = argparse.ArgumentParser(description="NFL production master pipeline")
    ap.add_argument("--skip-pull", action="store_true",
                    help="use cached nflverse pulls (no network)")
    ap.add_argument("--out-dir", default=None,
                    help="override artifact output directory")
    args = ap.parse_args(argv)

    t0 = time.time()
    global _PHASE_AT
    _PHASE_AT = time.perf_counter()
    _banner("PHASE 1", "configuration (date window, repull, library stack)")
    out_dir = Path(args.out_dir) if args.out_dir else config.DATA_DELIVERY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Artifact stamp on the SAME ET clock as the data window (see
    # _env_end_bounds): keeps run_date, the window, and the slate day aligned.
    run_date = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    date_c = run_date.replace("-", "")

    # MLB-style date controls. The window START follows the eligibility
    # contract: min(config.WARMUP_SEASONS) — the warmup season supplies the
    # trailing priors, so the delivered game timeline must reach back to it
    # (a hardcoded 2018 starved a 2016 warmup of its season). Legacy
    # *_SEASON aliases are accepted.
    full_repull = _env_flag("NFL_FULL_REPULL")
    start_date = _env_date(
        "NFL_START_DATE", "NFL_START_SEASON",
        f"{min(config.WARMUP_SEASONS)}-01-01")
    end_date, window_end = _env_end_bounds()
    # The guard runs inside _env_end_bounds (before the logger call here,
    # but AFTER install_run_log_tee above), so re-announcing through the
    # logger is what lands the extension in the pushed run log — a reader
    # sees why the window no longer matches the notebook's pin.
    _pinned_end = (os.environ.get("NFL_END_DATE")
                   or os.environ.get("NFL_END_SEASON") or "").strip()
    if _pinned_end and not (_pinned_end.isdigit() and len(_pinned_end) == 4) \
            and _pinned_end != end_date:
        logger.warning(
            "NFL end-date pin %s is stale (before today) — extended to %s so "
            "the daily slate and retention anchor cannot freeze; re-date the "
            "notebook pin (or unset it) for a past-window backfill",
            _pinned_end, end_date)
    if start_date > window_end:
        raise SystemExit(f"invalid date window: {start_date} > {window_end}")
    seasons = list(range(int(start_date[:4]), int(end_date[:4]) + 1))
    logger.info("nflverse date window: %s..%s (seasons %d..%d)",
                start_date, window_end, seasons[0], seasons[-1])
    repull_receipt: dict | None = None
    if full_repull:
        # Source-only rebuild: the pipeline's parquet store AND nflreadpy's own
        # download cache are purged and the latter pinned off for this process
        # (see ingestion.begin_full_repull). Logged, because "cache cleared"
        # previously said nothing about the second cache or what it removed.
        repull_receipt = ingestion.begin_full_repull()
        logger.info("NFL_FULL_REPULL=1 — nflverse cache cleared for full rebuild "
                    "(%d local parquet file(s) removed; nflreadpy cache %s)",
                    repull_receipt["cache_files_removed"],
                    repull_receipt["nflreadpy_cache"])
    logger.info("library stack: %s", json.dumps(_library_stack()))
    config_meta = {
        "feature_set_version": config.FEATURE_SET_VERSION,
        "warmup_seasons": config.WARMUP_SEASONS,
        "oof_first_season": config.OOF_FIRST_SEASON,
        "retrain_cadence_days": config.RETRAIN_CADENCE_DAYS,
        "min_val_fold_games": config.MIN_VAL_FOLD_GAMES,
        "game_types": sorted(config.GAME_TYPES),
        "ensemble_members": config.ENSEMBLE_MEMBERS,
        "ensemble_blend": {
            "method": "rolling_logloss_slsqp",
            "space": "logit",
            "prior": "fold0_static_thirds",
            "reearn": "per_fold_pooled_oof_strictly_prior",
            "gates": "none",
        },
        # The exact libraries that earned this run's blend weights (see
        # _library_stack): member numerics and the SLSQP path are
        # environment-sensitive, so weight verdicts are only interpretable
        # against the stack that produced them.
        "library_stack": _library_stack(),
        "run_line_model": {
            "home_model": "score_ensemble",
            "away_model": "score_ensemble",
            "members": list(config.SCORE_ENSEMBLE_MEMBERS),
            "member_views": {
                "xgboost": "full_tree",
                "lightgbm": "full_tree",
                "elasticnet": ("full_view"
                               if getattr(config, "SCORE_EN_ELASTICNET_FULL_VIEW", False)
                               else "diff_only"),
            },
            "distribution": "two_sided_asymmetric_gaussian_split_skew",
            "simulation": "monte_carlo",
            "mc_draws": dist_mod.MC_DRAWS,
            # The run line owns no feature list: it consumes the binary
            # moneyline contract in full plus the team-ID pair (MLB parity —
            # run_engine strict parity mode). Recorded explicitly so the
            # artifact states which set both models were fit on.
            "feature_contract": "binary_moneyline",
            "feature_columns": list(config.active_moneyline_feature_cols()),
            "appended_categorical_cols": list(config.TREE_CATEGORICAL_COLS),
        },
        "random_seed": config.RANDOM_SEED,
        "weather": {
            "provider": "Open-Meteo",
            "cadence": "hourly",
            "cutoff": "latest weather_time_utc strictly before kickoff_utc",
            "forecast_provenance": "fetched_at_utc strictly before kickoff_utc",
            "daily_aggregates_allowed": False,
        },
        "market_independence": True,
    }

    # ── 2. Eligible game ingestion ────────────────────────────────────────
    _banner("PHASE 2", "nflverse ingestion")
    # Fresh schedule each run unless --skip-pull; pbp uses per-season cache
    # with incremental top-up (full repull above cleared it).
    schedule = ingestion.load_schedule(
        seasons=seasons,
        use_cache=args.skip_pull and not full_repull,
    )
    schedule = ingestion.eligible_games(schedule)
    schedule["gameday"] = pd.to_datetime(schedule["gameday"], errors="coerce")
    # The configured date window bounds the complete delivered game
    # population, including scheduled dashboard games. This keeps NFL_END_DATE
    # structurally aligned with MLB: games on the inclusive end date remain,
    # while future games are not emitted into the dashboard artifact.
    schedule = schedule[
        (schedule["gameday"] >= pd.Timestamp(start_date))
        & (schedule["gameday"] <= pd.Timestamp(window_end))].copy()
    logger.info("schedule rows (date window): %d", len(schedule))
    # MLB parity (2d58210e ingestion.warn_missing_finals): a frame whose
    # horizon lags the official finals keeps those games out of
    # predictions_history / Today's Record forever, and no gate reads what
    # is NOT in the frame. Warn-only — the next run's forward top-up
    # recovers genuine nflverse posting lag; an id that keeps re-warning
    # stays visible instead of silently resolving nothing.
    _late_finals = ingestion.warn_missing_finals(schedule)
    if _late_finals:
        logger.warning(
            "%d recent game(s) past their gameday with no final score in "
            "the frame: %s%s", len(_late_finals),
            ", ".join(_late_finals[:8]),
            " …" if len(_late_finals) > 8 else "")

    # Weather is a separate, provenance-bearing source. Historical games use
    # hourly archive observations (with MLB-style recent-past fallback); pending
    # games use forecasts fetched before kickoff. The feature boundary validates
    # every source/valid-time/fetch-time tuple again before model attachment.
    try:
        if args.skip_pull and not full_repull:
            pit_weather = weather_mod.cached_weather_for_games(schedule)
            logger.info("PIT weather: cache-only mode (--skip-pull)")
        else:
            pit_weather = weather_mod.fetch_games_weather(
                schedule, keep_history=not full_repull)
    except Exception as exc:  # noqa: BLE001 - unsafe/missing weather stays NaN
        pit_weather = pd.DataFrame()
        logger.warning("PIT weather unavailable; four weather features stay NaN: %s", exc)
    logger.info("PIT weather rows: %d", len(pit_weather))

    # MLB parity: MLB walks its ingestion in 60-day windows and logs each one
    # (results.SCHEDULE_CHUNK_DAYS; MLB's Open-Meteo interval is separately 14
    # days, and NFL keeps that in weather.py). The nflverse loaders stay
    # per-SEASON because every nflverse endpoint is season-keyed — load_pbp /
    # load_player_stats / load_nextgen_stats / load_snap_counts /
    # load_ftn_charting all take `seasons` and no date range — so a 60-day
    # QUERY is not expressible. Slicing a per-season pull into 60-day windows
    # would re-download the same file per slice and discard most of it: same
    # data, several times the requests. So 60 days is the reporting interval,
    # and the bar counts the real per-season fetch units so the phase shows
    # genuine movement instead of five coarse steps.
    _win_chunks = list(ingestion.chunk_date_range(start_date, window_end))
    logger.info("ingestion window %s .. %s in %d x %d-day chunks (MLB parity)",
                str(pd.Timestamp(start_date).date()),
                str(pd.Timestamp(window_end).date()),
                len(_win_chunks), ingestion.POPULATE_CHUNK_DAYS)
    _units = ingestion.population_unit_counts(seasons)
    logger.info("nflverse population: %d season/source units %s",
                sum(_units.values()), json.dumps(_units, sort_keys=True))
    _pop = ingestion.StageProgress(
        sum(_units.values()), "nflverse population (season/source units)")

    pbp = ingestion.load_pbp(seasons=seasons, use_cache=not full_repull,
                             progress=_pop.advance)
    logger.info("pbp rows: %s", 0 if pbp is None else len(pbp))
    # Skill-position usage, tracking efficiency, and availability (candidate
    # sources + pre-game facts). Trailing windows need a warmup season, so the
    # pull extends one season back (same pattern as the slate QB enrichment).
    ps = ingestion.load_player_stats(
        seasons=[seasons[0] - 1] + seasons, use_cache=not full_repull,
        progress=_pop.advance)
    ngs = ingestion.load_nextgen(
        seasons=[seasons[0] - 1] + seasons, use_cache=not full_repull,
        progress=_pop.advance)
    # Snap-count participation (2013+; cache v2 carries pfr_player_id so the
    # injury-share family can price report rows with snap history) and FTN
    # charting (2022+): the platoon candidate sources. The snap pull reaches
    # back to SNAPS_HISTORY_FIRST_SEASON because a report week is priced from
    # the player's own PRIOR-season snap history.
    snaps = ingestion.load_snap_counts(
        seasons=ingestion.snap_count_seasons(seasons), use_cache=not full_repull,
        progress=_pop.advance)
    ftn = ingestion.load_ftn_charting(seasons=seasons,
                                      use_cache=not full_repull,
                                      progress=_pop.advance)
    # Refresh the current/upcoming season's injury report on ordinary runs;
    # --skip-pull remains network-free and uses cached PIT-safe report rows.
    injuries = ingestion.load_injuries_pit(
        schedule, seasons=seasons, use_cache=not full_repull,
        refresh_upcoming=not args.skip_pull, progress=_pop.advance)
    # Weekly report-cycle injury rows + the GSIS->PFR crosswalk for the
    # injury-share family (config.INJURY_SHARE_BASES). The weekly loader is
    # the report-cycle source that covers 2025/2026, where the strict-PIT
    # feed above is empty (no date_modified published).
    weekly_injuries = ingestion.load_injuries_weekly(
        seasons=seasons, use_cache=not full_repull, progress=_pop.advance)
    crosswalk = ingestion.load_player_id_crosswalk(
        use_cache=not full_repull)
    # Weekly roster snapshots -> per-player unavailable table. The snapshots
    # are frozen BEFORE their week's games (no backward leak), so the rows
    # are pre-kickoff information without any timestamp gate — the channel
    # that covers Reserve/Injured (absent from every weekly report) and the
    # strict-PIT-blind 2025/2026 seasons.
    weekly_rosters = ingestion.load_weekly_rosters(
        seasons=seasons, use_cache=not full_repull, progress=_pop.advance)
    roster_unavailable = ingestion.roster_unavailable_table(weekly_rosters)
    _pop.close()
    logger.info("PIT injury designation rows: %s",
                len(injuries))
    logger.info("weekly injury report rows: %s | player crosswalk rows: %s",
                len(weekly_injuries), len(crosswalk))
    logger.info("weekly roster rows: %s | roster-unavailable rows: %s",
                len(weekly_rosters), len(roster_unavailable))
    logger.info("player stats rows: %s | ngs rows: %s",
                0 if ps is None else len(ps),
                0 if ngs is None else len(ngs))
    logger.info("snap count rows: %s | ftn charting rows: %s",
                0 if snaps is None else len(snaps),
                0 if ftn is None else len(ftn))
    if repull_receipt is not None:
        # The replication receipt (2026-10-25): one line that states what this
        # rebuild pulled from source and how many frames (if any) came off
        # disk. Under FULL_REPULL every loader runs use_cache=False, so the
        # count MUST be 0; a non-zero count is logged at ERROR because it means
        # stored history entered a source-only rebuild.
        _rr = ingestion.repull_receipt()
        logger.info(
            "full-repull replication receipt: schedule=%d pbp=%s "
            "player_stats=%s ngs=%s snaps=%s ftn=%s injuries=%d "
            "weekly_injuries=%d rosters=%d crosswalk=%d weather=%d | "
            "cache file(s) removed=%d, frames served from disk=%d",
            len(schedule), 0 if pbp is None else len(pbp),
            0 if ps is None else len(ps), 0 if ngs is None else len(ngs),
            0 if snaps is None else len(snaps), 0 if ftn is None else len(ftn),
            len(injuries), len(weekly_injuries), len(weekly_rosters),
            len(crosswalk), len(pit_weather),
            _rr["cache_files_removed"], _rr["cache_serves"])
        if _rr["cache_serves"]:
            logger.error(
                "full repull served %d frame(s) from disk: %s -- stored "
                "history entered a source-only rebuild",
                _rr["cache_serves"], _rr["cache_served_files"])

    decided_all = schedule[schedule["home_score"].notna()
                           & schedule["away_score"].notna()].copy()
    warmup = decided_all[pd.to_numeric(decided_all["season"]) < config.OOF_FIRST_SEASON]
    core = decided_all[pd.to_numeric(decided_all["season"]) >= config.OOF_FIRST_SEASON]
    logger.info("decided games: warmup %d, core (OOF population) %d",
                len(warmup), len(core))

    # ── 3. Point-in-time features ─────────────────────────────────────────
    _banner("PHASE 3", "point-in-time feature engine")
    game_df = feat_mod.build_game_features(
        decided_all, pbp, ps=ps, ngs=ngs, snaps=snaps,
        ftn=ftn, weather=pit_weather, injuries=injuries,
        weekly_injuries=weekly_injuries, crosswalk=crosswalk,
        roster_unavailable=roster_unavailable,
        weekly_rosters=weekly_rosters)
    # Canonical (date_col, game_id) order: the one order every fold index is
    # valid for. See folds.canonical_sort for why a single-column sort is not
    # enough — fold labels are positional and the tree members are
    # row-order sensitive under a fixed seed.
    game_df = folds_mod.canonical_sort(game_df, "gameday")
    logger.info("feature frame: %d decided games, %d columns",
                len(game_df), game_df.shape[1])
    cov = feat_mod.feature_coverage_report(game_df)
    logger.info("feature coverage:\n%s", cov.to_string(index=False))
    # Feature coverage contract (MLB parity — mlb master_pipeline's
    # "feature coverage contract failed"): the served feature universe must
    # exist in the built frame with at least one observation. Schema absence
    # or wholly-starved history is not acceptable as a successful rebuild —
    # a source that silently stops publishing a served column would
    # otherwise train and ship a model blind on it. Fail BEFORE training,
    # while the run is still cheap (the column-level sibling of the NHL
    # c9bcc3b8 ingestion-coverage gate, which fails the run when a covered
    # season's leading games never arrive).
    _absent, _starved = _feature_coverage_gaps(
        game_df, config.active_moneyline_feature_cols())
    if _absent or _starved:
        raise ValueError(
            f"NFL feature coverage contract failed: missing={_absent}, "
            f"entirely_unobserved={_starved}; repair sources before training")

    # Record-only RFE (NBA parity, 2026-10-25): the production feature set is
    # the config contract. An adopted RFE record in data_delivery is a verdict
    # artifact, never a serving lever — a stored JSON must not define the
    # moneyline/distribution model width. feature_selection.apply_adopted_subset
    # now reports the record without mutating config, so nothing can re-wire it.
    logger.info("feature subset: %d served column(s) from config "
                "(record-only RFE; a stored state file is never applied)",
                len(config.active_moneyline_feature_cols()))

    # ── 4. Fold generation ────────────────────────────────────────────────
    _banner("PHASE 4", "walk-forward fold generation")
    fold_diag: dict = {}
    fold_list = folds_mod.make_folds(game_df, date_col="gameday",
                                     diagnostics=fold_diag)
    fold_info = folds_mod.fold_summary(fold_list)
    fold_info.update(fold_diag)
    for _block_key in _OOF_BLOCK_KEYS:
        fold_info.setdefault(_block_key, {"n": 0, "sufficient": False})
    fold_tbl = folds_mod.fold_table(game_df, fold_list, date_col="gameday")
    if not fold_list:
        raise RuntimeError(
            "PHASE 4 produced ZERO folds — walk-forward OOF cannot proceed. "
            "Check eligible-game ingestion and OOF_FIRST_SEASON geometry.")
    first_val_season = pd.to_numeric(
        game_df.loc[fold_list[0].val_idx, "season"]).min() if fold_list else None
    if first_val_season != config.OOF_FIRST_SEASON:
        raise RuntimeError(
            f"fold geometry violation: first validation season {first_val_season} "
            f"!= OOF_FIRST_SEASON {config.OOF_FIRST_SEASON}")
    # MLB parity: the minimum validation gate intentionally leaves some core
    # games outside scored OOF folds. Those games remain in the expanding
    # history and may train later folds; no full-population equality guard is
    # applied here.
    # Meaningful, visible Phase 4 report (print → stdout, same stream as the
    # phase banners; logger goes to stderr and was easy to miss).
    gd_dates = pd.to_datetime(game_df["gameday"])
    print(f"  eligible settled games : {len(game_df)}")
    print(f"  game date range        : {gd_dates.min().date()} .. {gd_dates.max().date()}")
    print(f"  warmup seasons         : {config.WARMUP_SEASONS} (training-only)")
    print(f"  first OOF validation   : {fold_list[0].val_start.date()} "
          f"(fold 0, n_val={len(fold_list[0].val_idx)})")
    print(f"  last OOF validation    : {fold_list[-1].val_end.date()} "
          f"(fold {fold_list[-1].fold_id}, n_val={len(fold_list[-1].val_idx)})")
    print(f"  validation windows     : {len(fold_list)} "
          f"(7-calendar-day, non-overlapping, expanding training)")
    print(f"  training observations  : {fold_info['min_train']} (first) .. "
          f"{fold_info['max_train']} (last)")
    print(f"  validation observations: {fold_info['total_val_games']}")
    nv_arr = fold_tbl["n_validation"].to_numpy()
    print(f"  n_validation min/max/mean/median: {int(nv_arr.min())} / {int(nv_arr.max())} / "
          f"{round(float(nv_arr.mean()), 3)} / {float(np.median(nv_arr))} "
          "(windows are 7 CALENDAR days — game counts vary per window)")
    print("  complete n_validation distribution:")
    for k, v in fold_tbl["n_validation"].value_counts().sort_index().items():
        print(f"    {int(k):3d} games: {int(v)} folds")
    print("  representative folds (first 3 / last 3):")
    show = list(range(min(3, len(fold_tbl)))) + \
        list(range(max(3, len(fold_tbl) - 3), len(fold_tbl)))
    for i in show:
        r = fold_tbl.iloc[i]
        print(f"    fold {int(r['fold_id']):3d}  train_end={r['train_end_date']}  "
              f"val=[{r['validation_start']} .. {r['validation_end']}]  "
              f"n_train={int(r['n_train']):5d}  n_val={int(r['n_validation'])}")
    # Persist the per-fold table so Phase 4 output is inspectable post-run.
    # A TRAINING artifact with no serving reader (2026-09-30 delivery audit):
    # it goes to the ingestion cache, never data_delivery/ — the delivered
    # folder holds served artifacts only.
    ingestion.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fold_tbl.to_csv(ingestion.CACHE_DIR / "nfl_fold_table.csv", index=False)
    # The four oof_* keys were seeded with {"n": 0, "sufficient": False}
    # placeholders above, because Phase 4 runs BEFORE any OOF exists. Printing
    # fold_info verbatim therefore logged oof_all {"n": 0, "sufficient":
    # false} on EVERY run: the 2026-10-03 log said n=0 while the delivered
    # feature JSON recorded n=2432 — and a genuinely empty OOF would have
    # looked exactly the same. Geometry is logged here; the OOF blocks are
    # logged as their own line once Phase 8b has computed them for real.
    logger.info("folds: %s", json.dumps(
        {k: v for k, v in fold_info.items() if k not in _OOF_BLOCK_KEYS}))

    # ── 5. Moneyline OOF ──────────────────────────────────────────────────
    _banner("PHASE 5", "moneyline walk-forward OOF")
    _ml_bar = ingestion.StageProgress(len(fold_list), "moneyline OOF folds")
    ml = ml_mod.walk_forward_oof(game_df, fold_list=fold_list,
                                 progress=_ml_bar.advance)
    _ml_bar.close()
    oof_ml = ml["oof"]
    weights = ml["member_weights"]
    logger.info("moneyline OOF rows: %d; adaptive weights: %s",
                len(oof_ml), json.dumps({k: round(v, 3) for k, v in weights.items()}))

    # join targets/sides onto the OOF rows for evaluation/serving. The OOF
    # frame already carries home_win from walk_forward_oof — exclude it from
    # the key frame so the merge never suffixes the target column.
    key = game_df[["game_id", "gameday", "season", "week", "home_team",
                   "away_team", "home_score", "away_score", "margin",
                   "total", "stadium", "gametime",
                   "home_record", "away_record"]].copy()
    key["gameday"] = pd.to_datetime(key["gameday"])
    oof_ml["gameday"] = pd.to_datetime(oof_ml["gameday"])
    oof_ml = oof_ml.merge(key, on=["game_id", "gameday", "season"], how="left")

    # ── 6/7. Run-line + totals OOF (joint distribution model) ─────────────
    _banner("PHASE 6-7", "margin/total distribution OOF")
    _dist_bar = ingestion.StageProgress(len(fold_list), "distribution OOF folds")
    # STRUCTURALLY ADOPTED 2026-10-23 (owner-directed NBA alignment): the
    # distribution walk IS the score ensemble (earned Poisson-deviance
    # blends, full-view elastic net) — not the single-LGBM incumbent.
    # Trial verdict (B z=-0.77 / C z=-0.72) did NOT clear the 2.5 gate;
    # this is structural parity, not a gate promotion. The ensemble walk
    # has no per-fold progress hook (progress_every logging only), so the
    # bar advances once on completion.
    dist = dist_mod.walk_forward_oof_ensemble(game_df, fold_list=fold_list)
    _dist_bar.advance(len(fold_list))
    _dist_bar.close()
    logger.info("score-ensemble serving weights (OOF-earned): %s",
                  {k: round(float(v), 4)
                   for k, v in dist["member_weights"].items()})
    logger.info("score-ensemble distribution views: "
                "xgboost=full_tree, lightgbm=full_tree, elasticnet=%s",
                "full_view" if config.SCORE_EN_ELASTICNET_FULL_VIEW
                else "diff_only")
    oof_dist = dist["oof"]

    # ── 8. Ensemble calibration (prequential OOF Platt, FAVORED space) ──────────────────
    _banner("PHASE 8", "calibration")
    y_oof = oof_ml["home_win"].to_numpy(float)
    p_ens = oof_ml["p_ensemble"].to_numpy(float)
    okp = np.isfinite(p_ens)

    # MLB structural parity — two distinct calibration layers:
    #
    #   1. PREQUENTIAL per-fold OOF calibration (the honest evaluation layer):
    #      fold k's calibrated predictions come from a favored-space Platt map
    #      fitted strictly on folds 0..k-1's OOF pairs. Fold 0 has no prior
    #      OOF, so its calibrated twin IS the raw blend (identity). The green
    #      calibration-curve lever, the CALIBRATED reliability column, and
    #      the calibrated KPIs all render from this layer — they now match
    #      the OOF-fold calibration leverage exactly.
    #
    #   2. POOLED final calibrator (the serving layer): one favored-space map
    #      fit through the SAME nested prior-evidence gate as each fold
    #      origin (2026-10-08 causal-evaluation remediation, NHL/MLB
    #      parity) — a chronological holdout of strictly-prior CAUSAL blend
    #      evidence must show real out-of-sample gain or identity serves.
    #      Applied ONLY to tonight's slate — never used to score its own
    #      fitting population.
    #
    # All fits/applications are in FAVORED-team space (p_fav = max(p, 1-p),
    # the side with probability > 50%), never home-team space — matching
    # MLB's favored_platt_floor contract end to end.

    # The grading mask gates FIT EVIDENCE at every origin (Phase 8a/8b):
    # regular-season rows from windows at or above MIN_VAL_FOLD_GAMES.
    # Postseason and provisional rows stay in ``oof_ml`` — scored, shipped,
    # reported below as their own blocks — but they must not move a map
    # that then serves regular season.
    _grading = (oof_ml["grades_pooled"].to_numpy(bool)
                if "grades_pooled" in oof_ml
                else np.ones(len(oof_ml), dtype=bool))
    config_meta["moneyline_evaluation"] = {
        "headline_view": "causal_rolling_blend",
        "calibration_view": "gated_prequential_causal_blend",
        "training_population": "grades_pooled",
        "retrospective_column": "p_ensemble_retrospective",
        "retrospective_is_oof": False,
        "calibrator_gate": "nested_prior_evidence",
        "xgb_round_policy": "fixed_config_budgets_no_early_stop",
    }

    # 8a. Per-fold PREQUENTIAL calibrated twins (evaluation layer).
    fold_calibrators: dict[int, dict | None] = {}
    cal_fitted = 0
    cal_identity = 0
    # Uncapped degenerate/attempt counters around THIS block — the
    # per-block summary at the end reports the true denominator behind the
    # (capped) degenerate WARNINGs (MLB/NHL 2026-10-06 parity).
    _fit0 = getattr(ml_mod.fit_platt, "_fit_total", 0)
    _degen0 = getattr(ml_mod.fit_platt, "_degen_total", 0)
    p_cal_prequential = np.full(len(oof_ml), np.nan)
    fold_ids = oof_ml["fold_id"].to_numpy()
    cal_audit: dict = {"method": "nested_prior_evidence_gate",
                       "input_view": "causal_rolling_blend",
                       "training_population": "grades_pooled",
                       "fold_records": []}
    for fold in fold_list:
        val_mask = fold_ids == fold.fold_id
        # Fit evidence is STRICTLY-prior GRADING rows of the causal blend
        # (2026-10-08, NHL 42027979 / MLB f414970b parity): fold 0 has no
        # prior OOF (identity), postseason/provisional outcomes can never
        # move a fold map, and the SAME nested prior-evidence gate that
        # governs the final serving origin governs every fold origin.
        prior_mask = (fold_ids < fold.fold_id) & okp & _grading
        fold_cal, fold_rec = ml_mod.gated_calibrator(
            p_ens[prior_mask], y_oof[prior_mask])
        fold_rec["fold_id"] = int(fold.fold_id)
        cal_audit["fold_records"].append(fold_rec)
        fold_calibrators[int(fold.fold_id)] = fold_cal
        if fold_cal is None:
            cal_identity += 1
        else:
            cal_fitted += 1
        if val_mask.any() and okp[val_mask].any():
            p_cal_prequential[val_mask] = ml_mod.moneyline_apply(
                p_ens[val_mask], fold_cal)
    # Guard every row (NaN-safe identity fallback for un-scored rows).
    need_cal = okp & np.isnan(p_cal_prequential)
    p_cal_prequential[need_cal] = p_ens[need_cal]  # identity fallback
    oof_ml["p_ensemble_calibrated"] = p_cal_prequential
    # per-member prequential calibrated twins (MLB parity; diagnostics only)
    for name in config.ENSEMBLE_MEMBERS:
        col = f"p_{name}"
        if col in oof_ml.columns:
            pm = pd.to_numeric(oof_ml[col], errors="coerce").to_numpy(float)
            twin = np.full(len(oof_ml), np.nan)
            for fold in fold_list:
                val_mask = fold_ids == fold.fold_id
                if val_mask.any():
                    twin[val_mask] = ml_mod.moneyline_apply(
                        pm[val_mask], fold_calibrators[int(fold.fold_id)])
            oof_ml[f"p_{name}_calibrated"] = twin
    logger.info("prequential per-fold calibration: %d fitted, %d identity",
                cal_fitted, cal_identity)
    # The uncapped truth behind the capped WARNING lines (2026-10-06 NFL
    # log review, MLB/NHL parity): the reviewer sees how many of this
    # block's fits degenerated to identity, not just the first 3.
    _fits = getattr(ml_mod.fit_platt, "_fit_total", 0) - _fit0
    _degen = getattr(ml_mod.fit_platt, "_degen_total", 0) - _degen0
    if _degen:
        logger.info(
            "Calibration: %d of %d prequential Platt fits degenerated to "
            "identity (the WARNING line prints only the first 3)",
            _degen, _fits)

    # 8b. POOLED final calibrator — the serving layer (never used to score
    # its own fitting population). The SAME eligibility and nested
    # prior-evidence gate evaluated at the next origin on all prior CAUSAL
    # OOF pairs; retrospective final-weight replay never fits or grades a
    # map.
    _g_ok = okp & _grading
    fold_info.update(_oof_blocks(oof_ml, _grading))
    # Logged here rather than left to the Phase 4 line above: this is the
    # first moment the four blocks carry real counts.
    logger.info("oof blocks: %s", json.dumps(
        {k: fold_info[k] for k in _OOF_BLOCK_KEYS}))
    platt, final_cal_audit = ml_mod.gated_calibrator(
        p_ens, y_oof, grades=_grading)
    cal_audit["final_serving"] = final_cal_audit
    config_meta["calibration_gate"] = cal_audit
    if platt is not None:
        logger.info("final serving calibrator: pooled Platt a=%.4f b=%.4f "
                    "n=%d method=%s (nested prior-evidence gate: accepted)",
                    platt["a"], platt["b"], platt["n"], platt["method"])
    else:
        logger.info("final serving calibrator: identity (raw blend is "
                    "served); nested gate: %s",
                    final_cal_audit.get("reason"))

    # ── 9. Evaluation ─────────────────────────────────────────────────────
    _banner("PHASE 9", "evaluation / diagnostics")
    # Headline calibrated metrics are the PREQUENTIAL twins (honest per-fold
    # leverage), not pooled self-calibration (MLB parity) — and both are
    # measured on the GRADING population. The full frame (postseason +
    # provisional) is still written to the OOF store and to
    # *_predictions_history, and is reported alongside as oof_postseason /
    # oof_provisional / oof_all.
    raw_m = eval_mod.binary_metrics(oof_ml["p_ensemble"][_grading],
                                    y_oof[_grading])
    cal_m = eval_mod.binary_metrics(oof_ml["p_ensemble_calibrated"][_grading],
                                    y_oof[_grading])
    logger.info("moneyline OOF raw:    %s (causal rolling blend)",
                json.dumps(raw_m))
    # The final serving weights are valid for FUTURE games only — replaying
    # them over the OOF rows they were fitted on is a retrospective
    # diagnostic, never headline evidence or selection input (NHL 42027979 /
    # MLB f414970b parity). It is reported on the SAME grading population
    # so the deployed blend-vs-member comparison stays one population.
    retrospective_m = eval_mod.binary_metrics(
        oof_ml["p_ensemble_retrospective"][_grading], y_oof[_grading])
    logger.info("moneyline retrospective final-weight replay (NOT OOF / "
                "not selection evidence): %s", json.dumps(retrospective_m))
    # The calibrated twin needs its label ON the log line, because "calib
    # scores worse than raw" is the wrong conclusion to draw from these two
    # lines side by side. Each fold was mapped by its OWN prequential
    # calibrator (see the fitted/identity split above), so pooling the column
    # ranks games through a different map per fold: two games ordered by raw
    # probability can invert once they pass through different maps, and the
    # POOLED auc can fall even though every individual map is monotone. A
    # pooled delta between these two lines therefore measures cross-fold map
    # drift, not calibration quality. The map that actually serves is the
    # final pooled one, fitted once and so globally monotone -- it cannot
    # change auc at all, and only ece and logloss are free to move.
    logger.info("moneyline OOF calib:  %s   [PREQUENTIAL per-fold maps, "
                "pooled: pooled auc is NOT comparable to raw]", json.dumps(cal_m))
    # Serving-map provenance (2026-10-08 causal-evaluation remediation): the
    # final origin was decided by the SAME nested prior-evidence gate as
    # each fold origin (Phase 8b, ml_mod.gated_calibrator) — there is no
    # later post-hoc headline comparison that can move the map. The
    # artifact records whether that gate shipped identity.
    raw_m["calibrator_gated_out"] = bool(platt is None)
    # The one line that says which map actually serves: the nested gate
    # ruled in Phase 8b, so a reader never has to correlate an 8b line with
    # a later WARNING to know what shipped.
    logger.info(
        "serving calibrator: %s",
        ("identity (raw blend)" if platt is None else
         "pooled Platt a=%.4f b=%.4f n=%d method=%s"
         % (platt["a"], platt["b"], platt["n"], platt["method"])))
    # The two lines above score the CAUSAL walk-forward blend: every fold was
    # blended with the weights earned from PRIOR folds only — that is the
    # honest headline. The retrospective replay line reports what the final
    # serving weights would have scored on their own fitting outcomes, on the
    # same grading population, so the deployed blend and the per-member rows
    # (also grading-population) stay comparable. The member logloss is
    # printed alongside AUC/Brier because log-loss is the only metric the
    # weights are actually optimized on; a blend that trails a member on AUC
    # or Brier while leading on log-loss is the optimizer working, not
    # failing.
    member_rows = monitoring.ensemble_table(oof_ml, weights)
    for r in member_rows:
        logger.info("  member %-13s w=%.3f auc=%.4f logloss=%.4f brier=%.4f",
                    r["name"], r["weight"], r["auc"] or np.nan,
                    r["logloss"] or np.nan, r["brier"] or np.nan)


    # daily calibration rows (frontend contract)
    daily = []
    oof_ml["gd_date"] = pd.to_datetime(oof_ml["gameday"]).dt.strftime("%Y%m%d")
    for day, grp in oof_ml.groupby("gd_date"):
        m = eval_mod.binary_metrics(grp["p_ensemble_calibrated"], grp["home_win"])
        daily.append({
            "date": day, "n_games": m["n"],
            "wins": int(((grp["p_ensemble_calibrated"] >= 0.5)
                         == (grp["home_win"] > 0.5)).sum()),
            "losses": int(m["n"] - ((grp["p_ensemble_calibrated"] >= 0.5)
                                    == (grp["home_win"] > 0.5)).sum()),
            "metrics": {k: m[k] for k in ("auc", "brier", "logloss", "ece")},
            "buckets": eval_mod.calibration_buckets(
                grp["p_ensemble_calibrated"], grp["home_win"]),
        })

    # ── 10. Final full-history refit ──────────────────────────────────────
    _banner("PHASE 10", "final full-history refit")
    _fit_bar = ingestion.StageProgress(
        2, "final full-history refit")
    final_models, _ = ml_mod.fit_final_models(game_df)
    _fit_bar.advance()
    # Serving score means come from the ensemble, fitted on the full frame
    # and blended with the walk's OOF-earned weights — never equal priors,
    # never an in-sample optimum (moneyline fit_final_models convention).
    final_reg = dist_mod.ScoreEnsembleRegressor().fit(game_df)
    final_reg.set_weights(dist["member_weights"])
    _fit_bar.advance()
    _fit_bar.close()
    logger.info("final refit: %d members + score-ensemble regressors on %d games "
                "(weights %s)",
                len(final_models), len(game_df),
                {k: round(float(v), 4)
                 for k, v in dist["member_weights"].items()})

    # ── 11. Current-slate serving ─────────────────────────────────────────
    _banner("PHASE 11", "current-slate serving")
    slate = feat_mod.build_slate_features(
        schedule, pbp, ps=ps, ngs=ngs, snaps=snaps,
        ftn=ftn, weather=pit_weather, injuries=injuries,
        weekly_injuries=weekly_injuries, crosswalk=crosswalk,
        roster_unavailable=roster_unavailable,
        weekly_rosters=weekly_rosters,
        # The settled feature timeline is the rating fit's history; pending
        # rows have NaN targets and never enter the fit.
        history_features=game_df,
        serve_from=run_date)
    if len(slate):
        slate = slate.sort_values("gameday").reset_index(drop=True)
        p_home = ml_mod.predict_slate(final_models, slate, weights)
        # serve through the SAME POOLED favored-space calibrator the OOF fit
        # produced (the serving layer) — gated by CALIBRATION_MODE; identity
        # mode or a None/degenerate calibrator publishes the raw blend.
        p_home_cal = (ml_mod.moneyline_apply(p_home, platt)
                      if np.isfinite(p_home).any() else p_home)
        slate["mu_h"], slate["mu_a"] = final_reg.predict(slate)
        slate = dist_mod.apply_distribution(slate)
        slate["p_home_win"] = p_home_cal
        slate["p_away_win"] = 1.0 - p_home_cal
        slate["p_tie"] = slate["p_push_0"]
        slate["derived_ml"] = slate["p_home_win_derived"]
        slate["kind"] = "slate"
        slate["decided"] = False
        slate["frame_view"] = "slate"
        slate["pred_home"] = slate["mu_h"]
        slate["pred_away"] = slate["mu_a"]
        # QB enrichment (display only). The card window is CURRENT-SEASON
        # TO DATE (MLB sp_era/sp_k9 parity: season-partitioned, strictly
        # prior — a prior-season row never leaks into the slate), so only
        # the slate's own seasons are loaded; a failed/absent season
        # degrades to missing fields, never an error.
        qb_stats = {}
        try:
            from nflreadpy import load_player_stats
            seasons = sorted(set(int(x) for x in slate["season"].unique()))
            for s in seasons:
                try:
                    ps = load_player_stats(s)
                    df = ps.to_pandas() if hasattr(ps, "to_pandas") else ps
                    qb_stats[s] = df
                except Exception as exc:  # noqa: BLE001
                    logger.warning("player stats pull failed for %s: %s", s, exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("QB stats pull failed: %s", exc)
        qb_df = qb_enrichment.enrich_slate(
            slate, qb_stats,
            roster_unavailable=roster_unavailable,
            weekly_injuries=weekly_injuries)
    else:
        slate = pd.DataFrame()
        qb_df = pd.DataFrame()
        p_home = np.array([])
        p_home_cal = np.array([])
    logger.info("slate games: %d", len(slate))

    # decided OOF rows for the markets artifact (same schema as slate rows)
    # _build_oof_market_rows re-runs the Monte-Carlo distribution over EVERY
    # OOF game in one shot. On the 2026-10-03 run that stretch was the single
    # largest silent gap in the log — 156 s with no record and no bar between
    # "slate games: 0" and the Phase 12 banner. Bracket it so the cost is
    # attributable from the log instead of invisible.
    _mkt_t0 = time.time()
    logger.info("markets: Monte-Carlo distribution over %d OOF game(s), "
                "MC_DRAWS=%d", len(oof_ml), dist_mod.MC_DRAWS)
    oof_market_rows = _build_oof_market_rows(oof_ml, oof_dist)
    logger.info("markets: OOF market rows built in %.1fs",
                time.time() - _mkt_t0)
    # Calibrate one monotone CDF per market using strictly prior origins;
    # the final serving maps are reused for tonight's slate.
    # This is a separate multi-minute fit (154 s on the 2026-10-03 15:59
    # run — the last silent stretch left after the bracket above: no record
    # and no bar between "OOF market rows built" and the next line). Give it
    # its own start/end records and time it on its own clock, so the end
    # line reports THIS block instead of folding the Monte-Carlo time in.
    _cal_t0 = time.time()
    logger.info("markets: prior-fold market calibration start "
                "(%d OOF row(s))", len(oof_market_rows))
    oof_market_rows, market_calibration = dist_mod.calibrate_market_frame(oof_market_rows)
    dist_metrics = market_calibration.get("oof_metrics", {})
    logger.info("split-skew distribution OOF: %s", json.dumps(dist_metrics))
    oof_market_rows.attrs["challenger_bundle"] = market_calibration
    if len(slate):
        slate = dist_mod.apply_market_calibration(slate, market_calibration)
    logger.info("markets: prior-fold market calibration applied in %.1fs "
                "(%d OOF row(s))", time.time() - _cal_t0,
                len(oof_market_rows))

    # ── 4.5. Record-only RFE + workbook ───────────────────────────────────
    _rfe: dict = {"ran": False, "reason": "NFL_RFE_FORCE not set"}
    try:
        from feature_selection import maybe_run_rfe
        _rfe = maybe_run_rfe(game_df, end_date)
        if _rfe.get("ran"):
            logger.info("RFE: mode=%s trials=%s selected=%s trace=%s",
                        _rfe.get("run_mode"), _rfe.get("n_trials"),
                        _rfe.get("n_selected"), _rfe.get("trace"))
            from feature_workbook import generate_workbook
            _rfe["workbook"] = generate_workbook(trace_path=_rfe.get("trace"))
            logger.info("RFE workbook: %s", _rfe["workbook"] or "not written")
        else:
            # A silent RFE block is indistinguishable from a crashed one in
            # the log; say why it did not run.
            logger.info("RFE: not run (%s)",
                        _rfe.get("reason") or "no reason recorded")
    except Exception as exc:
        # Non-fatal by design (a selection hiccup must never block artifact
        # delivery) but never silent: the traceback goes to the log, and the
        # run summary records WHY — otherwise a crashed sweep is reported as
        # "NFL_RFE_FORCE not set" and the missing workbook looks intentional.
        _rfe["error"] = f"{type(exc).__name__}: {exc}"
        logger.warning("NFL RFE skipped (non-fatal): %s", exc, exc_info=True)

    # ── 12. Artifact persistence ──────────────────────────────────────────
    _banner("PHASE 12", "artifact persistence")
    artifacts: list[str] = []
    # RFE evidence travels with the run: the sweep trace plus the decision
    # workbook (both absent unless NFL_RFE_FORCE was set).
    for _rfe_path in (_rfe.get("trace"), _rfe.get("workbook")):
        if _rfe_path:
            artifacts.append(Path(_rfe_path).name)
    if len(slate):
        p = out_dir / config.MONEYLINE_JSON.format(date=date_c)
        serve_mod.write_moneyline_json(p, slate, p_home, p_home_cal,
                                       _team_names(use_cache=not full_repull), config_meta)
        artifacts.append(p.name)

        p = out_dir / config.QB_MATCHUP_JSON.format(date=date_c)
        serve_mod.write_qb_matchup_json(p, qb_df, slate)
        artifacts.append(p.name)

    p = out_dir / config.CALIBRATION_JSON.format(date=date_c)
    # MLB convention: the pooled reliability buckets are built from the RAW
    # blend (the table renders MEAN PREDICTED (RAW)) with the calibrated
    # twin carried separately in calibration.calibration_buckets_calibrated.
    # Headline calibration buckets and n_games describe the SAME grading
    # population as the headline metrics (2026-10-08, NHL parity); daily
    # rows keep the full causal view as their own separately-labeled block.
    cal_rec = serve_mod.write_calibration_json(
        p, raw_m, cal_m,
        eval_mod.calibration_buckets(oof_ml["p_ensemble"][_grading],
                                     y_oof[_grading]),
        daily, config_meta, platt=platt, run_date=date_c, n_games=int(_g_ok.sum()),
        calibrated_buckets=eval_mod.calibration_buckets_pair(
            oof_ml["p_ensemble"][_grading],
            oof_ml["p_ensemble_calibrated"][_grading],
            y_oof[_grading]),
        distribution_calibration=market_calibration)
    artifacts.append(p.name)

    p = out_dir / config.PREDICTIONS_HISTORY_CSV.format(date=date_c)
    serve_mod.write_predictions_history_csv(p, oof_ml,
                                            oof_ml["p_ensemble_calibrated"].to_numpy())
    artifacts.append(p.name)

    # Frozen first-publication card store (MLB parity with the adopted
    # Game-Totals run_engine_totals_history pattern): every game's
    # PRODUCTION prediction is priced ONCE and never mutated. Historical
    # cards serve from this store — on an ordinary run they must never revert
    # to OOF re-prices (the walk-forward column is an evaluation view, not
    # what was served). NFL_FULL_REPULL=1 is the one exception: a rebuild has
    # no publication record to inherit, so the ledger is re-derived from this
    # run's OOF (see _repull_card_store).
    _card_store = _update_cards_history_store(out_dir, oof_ml, slate, date_c,
                                              full_repull=full_repull)
    if _card_store:
        artifacts.append(_card_store)

    # Dated per-date board snapshots — the MLB ``todays_games_<date>.csv``
    # structural twin. Every game date the serving horizon covers gets its
    # own dated CSV carrying the frozen pre-game price with truthful
    # status/score, so (a) today's board includes games that already started
    # and (b) the rolling-10-day window serves REAL dated snapshots instead
    # of OOF-rebuilt rows. Beyond-window dates age out through the dated
    # retention family exactly like MLB's board family.
    if len(slate):
        try:
            _board_files = serve_mod.write_board_csv(
                out_dir, slate, p_home, p_home_cal,
                _team_names(use_cache=not full_repull))
            artifacts.extend(sorted(_board_files))
            if _board_files:
                logger.info("dated board snapshots: %d date(s) -> %s",
                            len(_board_files),
                            ", ".join(sorted(_board_files)[:3])
                            + (" ..." if len(_board_files) > 3 else ""))
        except Exception as exc:  # noqa: BLE001
            logger.error("dated board snapshot write FAILED (run continues): %s",
                         exc, exc_info=True)

    p = out_dir / config.POWER_RANKINGS_CSV.format(date=date_c)
    _write_power_rankings(p, game_df, use_cache=not full_repull)
    artifacts.append(p.name)

    p = out_dir / config.MARKETS_CSV.format(date=date_c)
    mp = out_dir / config.MARKETS_META_JSON.format(date=date_c)
    serve_mod.write_markets_csv(p, mp, oof_market_rows, slate, config_meta)
    artifacts.append(p.name)

    # Run-Line & Totals Monitor — winner cards from this run's decided OOF
    # store + today's slate_history point (the frontend folds the dated
    # monitors' histories into the rolling table). ml_reference is the
    # shared moneyline ensemble's pooled win rate (the derived-ML card's
    # comparison anchor), computed from THIS run's moneyline OOF store.
    ml_ref: dict = {}
    if "p_ensemble" in oof_ml.columns and "home_win" in oof_ml.columns:
        prob = pd.to_numeric(oof_ml["p_ensemble"], errors="coerce")
        yv = pd.to_numeric(oof_ml["home_win"], errors="coerce")
        ok = prob.notna() & yv.isin([0, 1])
        prob, yv = prob[ok], yv[ok].astype(int)
        if len(prob):
            pick_home = prob > 0.5
            win = float(((pick_home & (yv == 1))
                         | (~pick_home & (yv == 0))).mean())
            ml_ref = {"source": "ml_win_prob", "n": int(len(prob)),
                      "win_rate": round(win, 4),
                      "predicted_mean": round(float(prob.mean()), 4)}
    p = out_dir / config.MARKETS_MONITOR_JSON.format(date=date_c)
    monitoring.write_markets_monitor_json(p, date_c, oof_market_rows,
                                          config_meta, ml_reference=ml_ref)
    artifacts.append(p.name)

    # OOF prediction dumps — training-eval artifacts for post-run analysis.
    # Nothing serving or frontend reads them back and they were never
    # committed (git-ignored), so they live in the ingestion cache, NOT
    # data_delivery/ (2026-09-30 delivery audit: nothing model-training-only
    # is saved in the delivered folder).
    ingestion.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    oof_ml.to_csv(ingestion.CACHE_DIR / "nfl_oof_moneyline.csv", index=False)
    oof_dist.to_csv(ingestion.CACHE_DIR / "nfl_oof_distribution.csv", index=False)

    # feature manifest record
    p = out_dir / config.FEATURE_JSON.format(date=date_c)
    _write_feature_json(p, cov, config_meta, fold_info)
    artifacts.append(p.name)

    # model bundle (joblib)
    import joblib
    # Contract gate: the binary moneyline and the run line must ship the SAME
    # feature set, and both must match the code that will load this bundle.
    # Without this the artifact is self-describing but never verified, and a
    # narrower-than-serve frame fails deep inside predict() instead of here.
    _served_cols = list(config.active_moneyline_feature_cols())
    # Ensemble has no single feature_columns (per-member matrices); the
    # contract check uses the tree-leg columns (lightgbm preferred).
    _runline_cols = list(getattr(final_reg, "feature_columns", None) or
                         (final_reg.columns.get("lightgbm")
                          if isinstance(getattr(final_reg, "columns", None), dict)
                          else None) or
                         (final_reg.columns.get("xgboost")
                          if isinstance(getattr(final_reg, "columns", None), dict)
                          else None) or [])
    if _runline_cols[:len(_served_cols)] != _served_cols:
        raise RuntimeError(
            "refusing to persist a bundle whose run line does not match the "
            f"binary moneyline contract ({len(_served_cols)} vs "
            f"{len(_runline_cols)} columns)")
    bundle = {
        "moneyline_models": {k: v["model"] for k, v in final_models.items()},
        "moneyline_preprocessors": {k: v["pre"] for k, v in final_models.items()},
        "ensemble_weights": weights,
        "platt": platt,
        "moneyline_fit_policy": config_meta["moneyline_evaluation"],
        "score_regressor": final_reg,
        "distribution": market_calibration,
        "market_calibration": market_calibration,
        "feature_set_version": config.FEATURE_SET_VERSION,
        "feature_columns": _served_cols,
        "run_line_feature_columns": _runline_cols,
        "trained_utc": _now_utc(),
        "config": config_meta,
    }
    joblib.dump(bundle, config.MODEL_BUNDLE)
    artifacts.append(str(config.MODEL_BUNDLE.name))

    # ── 12b. Per-game SHAP attribution cards ─────────────────────────────
    # The explainer, the retention family (nfl_shap_game_) and the frontend's
    # per-card SHAP expander all existed, but NOTHING called the producer: the
    # module shipped with zero callers, so every slate game rendered the
    # "no attributions" state while 257 committed cards went stale. Wire it
    # here, from the SAME bundle just persisted (never a refit).
    #
    # compute_nfl_shap_per_game reads ``home_win_prob_model`` to decide the
    # favored-team perspective, but the slate frame carries the calibrated
    # probability as ``p_home_win``. Without the alias the column is absent,
    # the negation never fires, and every card would claim the HOME team
    # pushed the favorite — the most plausible-looking wrong answer there is.
    # Supply it from the served value, exactly as serving.py publishes it.
    _n_shap = 0
    try:
        from shap_explain import compute_nfl_shap_per_game
        if len(slate):
            _shap_in = slate.copy()
            _shap_in["home_win_prob_model"] = _shap_in["p_home_win"]
            _n_shap = compute_nfl_shap_per_game(bundle, _shap_in, out_dir)
        else:
            logger.info("SHAP: no slate games — no attribution cards written")
    except Exception as exc:  # noqa: BLE001
        # Display-only feature: a missing/failed explainer must never block
        # artifact delivery, but it must never be silent either.
        logger.warning("NFL SHAP skipped (non-fatal): %s", exc, exc_info=True)
    # Name the cards in `artifacts` so retention sees them as staged by THIS
    # run (classify_artifact checks `seen` first) instead of pruning the very
    # files the phase just wrote. The glob deliberately reaches every card on
    # disk, so its length is the retention set and NOT this run's output --
    # counting it as "written" is what made a 14-game run report 257.
    if _n_shap:
        _shap_names = sorted(a.name for a in out_dir.glob(
            f"{config.SHAP_GAME_PREFIX}_*.csv"))
        artifacts.extend(_shap_names)
        logger.info("SHAP attribution cards: %d written this run (%d on disk, "
                    "all retained)", _n_shap, len(_shap_names))

    # ── 13. Monitoring ───────────────────────────────────────────────────
    _banner("PHASE 13", "monitoring")
    # The drift comparison's windows, sliced here ONCE (MLB trailing-tail
    # geometry via monitoring.drift_windows): "current" is the last N decided
    # games, "baseline" the tail of history immediately preceding them. One
    # slice so the drift step, the coverage companion, and the CSV writer all
    # describe identical populations. MONITORING ONLY — the training path is
    # untouched (expanding walk-forward over the full pool).
    drift_baseline, recent = monitoring.drift_windows(game_df)
    feature_weights = monitoring.feature_importance_weights(
        final_models, weights, feature_frame=game_df)
    drift = monitoring.feature_drift(drift_baseline, recent,
                                     weights=feature_weights,
                                     phase_frame=game_df)
    cov_rows = monitoring.coverage(drift_baseline, current_df=recent,
                                   phase_frame=game_df)
    # The Totals & Run Lines (run-engine) drift table reports the DISTRIBUTION
    # model's own MODEL WEIGHT — pooled split-gain of the shipped per-side
    # Poisson fits (MLB parity: the binary moneyline blend's weights never
    # fill the run line's weight column). Empty/failed -> None, so the CSV
    # carries no weight and the frontend omits the column instead of
    # rendering moneyline weights or zeros. The moneyline drift above keeps
    # the moneyline blend's weights unchanged.
    run_line_weights = monitoring.run_line_feature_weights(
        final_reg, feature_frame=game_df)
    run_drift_name, run_cov_name = monitoring.write_run_engine_feature_artifacts(
        out_dir, date_c, drift_baseline, recent,
        weights=run_line_weights or None,
        phase_frame=game_df)
    artifacts.extend([run_drift_name, run_cov_name])
    rb = monitoring.rolling_brier(oof_ml)
    baseline = float(1.0 - y_oof.mean())  # constant always-predict-home baseline Brier
    p = out_dir / config.MODEL_MONITOR_JSON.format(date=date_c)
    # The shared Model Monitor page's TOTAL row reads the artifact's headline
    # `metrics` block (the same numbers the Calibration KPI cards show), so
    # hand it the block write_calibration_json just persisted -- the same dict,
    # not a second computation of the same numbers. The key was missing
    # entirely before, so the TOTAL (blended ensemble) row rendered em-dashes
    # next to fully-populated member rows.
    monitoring.write_monitor_json(p, date_c, drift, cov_rows, member_rows,
                                  rb, baseline, config_meta, fold_info,
                                  metrics=cal_rec["metrics"], platt=platt)
    artifacts.append(p.name)
    # Say what the monitoring phase actually found. A banner and a filename are
    # not a result: a drifted or starved feature is exactly what an operator
    # reads this log for, and silence reads as "nothing to report". Reuse the
    # thresholds and the row keys monitoring itself computed, rather than
    # re-deciding them here.
    #
    # The Brier result is NOT logged here. ``monitoring.rolling_brier`` returns
    # a record and logs its own all-scalar summary (MLB parity); the previous
    # line formatted that record's series list into a ``%.4f`` slot, raising
    # "TypeError: must be real number, not list" and dumping 200 rows of arg
    # dump instead of a summary line.
    #
    # Count the drift verdicts the label claims. "ALERT/WARN" is not "!= OK":
    # INSUFFICIENT is a third status meaning "this window is too small to
    # judge", and folding it into the headline number made the label lie.
    _verdicts = [d for d in drift if isinstance(d, dict)
                 and d.get("status") in ("ALERT", "WARN")]
    _no_verdict = [d for d in drift if isinstance(d, dict)
                   and d.get("status") == "INSUFFICIENT"]
    _structural_drift = [d for d in drift if isinstance(d, dict)
                         and d.get("status") == "STRUCTURAL"]
    _starved = [c for c in cov_rows
                if isinstance(c, dict) and c.get("status") in ("STARVED",
                                                               "LOW_COVERAGE")]
    _structural = [c for c in cov_rows
                   if isinstance(c, dict) and c.get("status") == "STRUCTURAL"]
    logger.info("monitoring: %d features scored, %d drift (ALERT/WARN), "
                "%d insufficient-window, %d drift structural, "
                "%d coverage (STARVED/LOW), "
                "%d coverage structural (documented policy)",
                len(drift), len(_verdicts), len(_no_verdict),
                len(_structural_drift), len(_starved), len(_structural))
    for _d in _verdicts + _no_verdict:
        # Report the value the verdict was actually made on. status is gated on
        # psi_adjusted (and a location gate), so pairing it with raw psi made
        # lines like "wind_mph ALERT psi=1.470" impossible to interpret. The
        # floor is the MEASURED sampling null for this feature at these two
        # sizes, and the median is what half of same-distribution windows score
        # -- the scale of noise the adjustment is removing.
        logger.warning("  drift   %-34s %-12s psi_adj=%.3f (raw %.3f, "
                       "null %.3f med %.3f)",
                       _d.get("feature", "?"), _d.get("status", "?"),
                       float(_d.get("psi_adjusted") or 0),
                       float(_d.get("psi_raw") or 0),
                       float(_d.get("noise_floor") or 0),
                       float(_d.get("psi_null_median") or 0))
    for _d in _structural_drift:
        # A feature constant at the SAME value in both windows cannot
        # drift, so the stable fact is recorded at INFO with its reason
        # -- not re-emitted as a WARNING with a null psi (the three
        # permanent INSUFFICIENT rows of the 2026-09-29..10-01 logs,
        # which a reader had to audit by hand to learn the means were
        # equal). A constant baseline whose current window MOVED stays
        # INSUFFICIENT above and still warns: that is the corruption
        # class the degenerate-baseline guard exists for.
        logger.info("  drift   %-34s %-12s %s",
                    _d.get("feature", "?"), _d.get("status", "?"),
                    _d.get("structural_reason")
                    or "constant in both windows (cannot drift)")
    for _c in _starved:
        # No [:5] cap: the headline count promises every flagged feature, and
        # the 2026-09-28 run proved the cap lies in practice -- it printed 5
        # of 24 flagged coverage rows, so 19 warnings existed only in the CSV
        # the log never pointed at.
        logger.warning("  coverage %-32s %-13s %.1f%%", _c.get("feature", "?"),
                       _c.get("status", "?"),
                       float(_c.get("pct_nonnull", 0) or 0))
    if _verdicts or _no_verdict or _starved:
        logger.warning("  full tables: %s, %s", run_drift_name, run_cov_name)

    # ── 14. Schema validation (gates) ─────────────────────────────────────
    _banner("PHASE 14", "schema validation")
    gates = _validate_outputs(out_dir, date_c, oof_ml, slate, fold_info,
                              schedule=schedule, window_start=start_date,
                              window_end=window_end)
    for name, ok in gates.items():
        logger.info("gate %-28s %s", name, "PASS" if ok else "FAIL")
    if not all(gates.values()):
        failed = [k for k, v in gates.items() if not v]
        raise RuntimeError(f"validation gates failed: {failed}")

    # retention: enforce the rolling-retention policy (retention_policy.py;
    # MLB parity 10-day blanket window). Files staged by THIS run are "seen"
    # and never touched; the anchor is today ET unless the run's end date
    # points into the past (an explicit backfill — MLB's "END_DATE when set"
    # rule; see _retention_anchor). The forward-looking NFL_END_DATE that
    # daily runs set to cover the upcoming slate is a DATA-window bound, not
    # a retention directive — anchoring on it froze/shifted the rolling
    # window (2026-09-30 audit).
    # Name what was written. A count alone cannot answer "did the slate JSON
    # land?", which is the question this phase exists to answer, and a writer
    # that silently skipped an artifact still produced the right count.
    # Per-game SHAP cards are named as a family: there are hundreds of them and
    # one line each buried the eleven artifacts an operator is actually looking
    # for under a wall of identical filenames.
    _cards = [a for a in artifacts
              if a.startswith(config.SHAP_GAME_PREFIX)]
    logger.info("artifacts written: %d", len(artifacts))
    for _a in artifacts:
        if not _a.startswith(config.SHAP_GAME_PREFIX):
            logger.info("  -> %s", _a)
    if _cards:
        logger.info("  -> %s_*.csv (%d per-game cards, e.g. %s .. %s)",
                    config.SHAP_GAME_PREFIX, len(_cards),
                    _cards[0], _cards[-1])
    # Two roots, not one: the model bundle is written to
    # data_delivery/models/ (config.MODEL_BUNDLE) while every other artifact
    # lands directly in out_dir. Checking out_dir alone reported the bundle as
    # "absent on disk" on a run that had written and committed it.
    _missing = [a for a in artifacts
                if not ((out_dir / a).exists()
                        or (config.MODELS_DIR / a).exists())]
    if _missing:
        logger.error("artifacts listed but absent on disk: %s", _missing)
    _prune_old_artifacts(out_dir, date_c, seen=set(artifacts),
                         anchor_iso=_retention_anchor(end_date))

    _banner("DONE", f"{len(artifacts)} artifacts in {time.time() - t0:.0f}s")
    summary = {
        "status": "ok",
        "run_date": run_date,
        "artifacts": artifacts,
        "moneyline_oof": raw_m,
        "moneyline_oof_calibrated": cal_m,
        "moneyline_retrospective_not_oof": retrospective_m,
        "moneyline_evaluation": config_meta["moneyline_evaluation"],
        "run_line_oof": dist_metrics["run_line"],
        "totals_oof": dist_metrics["totals"],
        "weights": weights,
        "folds": fold_info,
        "n_slate": int(len(slate)),
        "rfe": _rfe,
    }
    (out_dir / "nfl_pipeline_summary.json").write_text(
        json.dumps(summary, indent=1, default=str))

    # The Kaggle wrapper intentionally remains MLB-shaped: it runs this
    # pipeline and expects the pipeline itself to deliver data_delivery/.
    # Sync the complete NFL directory dynamically; Git's existing ignore rules
    # determine which generated files are production-deliverable.
    sync_result = _sync_data_delivery(repo_root=BACKEND_DIR.parent.parent)
    if sync_result["staged_files"]:
        print(
            f"NFL artifacts pushed and remotely verified: "
            f"{len(sync_result['staged_files'])} files"
        )
    else:
        print("NFL artifact sync: nothing new to push")
    # ── Delivery record (2026-11-12 remote log review, NBA parity) ──
    # _sync_data_delivery copies the run log into the clone it pushes, so
    # the delivered file can never contain the result of its own push:
    # every copy on main ended on the "Final run-log delivery"
    # announcement with no record of whether the artifacts landed. Print
    # the outcome that is already known here, BEFORE the log is staged,
    # so the remote copy closes with the result. A log line must never
    # fail a delivered run.
    try:
        _n_files = len(sync_result.get("staged_files") or [])
        _git_head, _git_branch = "", "main"
        try:
            _git_head = subprocess.run(
                ["git", "rev-parse", "--short=10", "HEAD"],
                cwd=str(BACKEND_DIR.parent.parent), check=True,
                capture_output=True, text=True).stdout.strip()
            _git_branch = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(BACKEND_DIR.parent.parent), check=True,
                capture_output=True, text=True).stdout.strip() or "main"
        except Exception:  # noqa: BLE001 - the sha is informative only
            pass
        print("\n" + "━" * 70 + "\n  run delivery\n" + "━" * 70 + "\n")
        print(f"  status {summary['status']}, "
              f"{time.time() - t0:.0f}s")
        if _n_files:
            print(f"  artifacts — {_n_files} file(s) committed to "
                  f"{_git_branch}"
                  + (f" at {_git_head}" if _git_head else "")
                  + ", remotely verified")
        else:
            print("  artifacts — not pushed: "
                  f"{sync_result.get('skipped') or 'sync did not run'}")
        print("  run log — this file, re-delivered after the sync so the "
              "run's final state ships with it")
    except Exception:  # noqa: BLE001 - a log record must never fail a run
        pass

    # ── Final run-log delivery (2026-10-06 NFL log review, MLB/NHL parity) ──
    # _sync_data_delivery stages the run log like any other artifact — a
    # SNAPSHOT taken before the push confirmation and THIS announcement
    # ever reached the file, so every pushed log ends at the DONE banner
    # (the 2026-10-06 review found exactly that on remote: 1,431 lines
    # ending at DONE, the sync prints absent). Re-stage the now-complete
    # log and push it as the run's LAST delivery: the DONE banner above is
    # already flushed, so the staged file carries the whole run up to this
    # announcement — the file cannot contain its own push (git output
    # after the add lands in the working copy only). Never fatal: the
    # artifacts are already remotely verified, and a failed log push must
    # not fail a delivered run.
    if _log_path and os.environ.get("GITHUB_TOKEN", "").strip() \
            and not _env_flag("NFL_NO_PUSH"):
        try:
            print("  📝 Final run-log delivery — pushing the complete log "
                  "(the sync staged a snapshot before sync finished)")
            _rel = _log_path.relative_to(BACKEND_DIR.parent.parent).as_posix()

            def _git_log(*args: str):
                return subprocess.run(
                    ["git", *args], cwd=str(BACKEND_DIR.parent.parent),
                    check=True, capture_output=True, text=True)

            for _attempt in (1, 2):
                try:
                    _git_log("add", "--", _rel)
                    _git_log("-c", "user.name=NFL Production Pipeline",
                             "-c", "user.email=nfl-pipeline@users.noreply.github.com",
                             "commit", "-m", "NFL pipeline run log (final delivery)")
                    _git_log("push", "origin", "main")
                    break
                except subprocess.CalledProcessError:
                    if _attempt == 2:
                        raise
                    _git_log("pull", "--rebase", "origin", "main")
            print("  ✅ Run log pushed and remotely verified — sync output "
                  "included")
        except Exception as _log_exc:  # noqa: BLE001
            print(f"  ⚠️  Final run-log delivery did not complete: {_log_exc}")
    return 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sync_data_delivery(repo_root: Path, branch: str = "main") -> dict:
    """Commit and push the complete NFL delivery tree without static file lists.

    The Kaggle launcher is deliberately unchanged from the MLB pattern: the
    model process owns artifact delivery and raises on a failed push. Only the
    NFL data_delivery subtree is ever staged; model/training logic is untouched.
    """
    delivery_rel = Path("nfl-backend") / "data_delivery"
    delivery_dir = repo_root / delivery_rel
    # Local-run guard: NFL_NO_PUSH=1 (or an absent GITHUB_TOKEN) skips the
    # git delivery entirely. Kaggle runs always set the token and never set
    # the flag, so scheduled delivery is unchanged; local runs — RFE sweeps,
    # research — keep their artifacts on disk (the trace/workbook are written
    # BEFORE this step, so they exist either way).
    if _env_flag("NFL_NO_PUSH"):
        logger.info("NFL_NO_PUSH=1 — artifact delivery skipped (local run)")
        return {"staged_files": [], "skipped": "NFL_NO_PUSH=1"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        logger.warning("GITHUB_TOKEN absent — artifact delivery skipped (local run)")
        return {"staged_files": [], "skipped": "GITHUB_TOKEN absent"}
    if not delivery_dir.is_dir():
        raise RuntimeError(f"NFL delivery directory does not exist: {delivery_dir}")

    auth_url = (
        "https://x-access-token:"
        f"{quote(token, safe='')}"
        "@github.com/andrewkemmer/sports_prediction_model.git"
    )
    def git(*args: str) -> subprocess.CompletedProcess:
        # Capture output on every git call. The run-log tee wraps the
        # Python-level streams, but an uncaptured subprocess inherits
        # the raw fds, so git's own chatter ("Unstaged changes after
        # reset:", commit banners, fetch/rebase/push remote lines)
        # clutters the console transcript. Capturing keeps the console
        # as clean as the delivered log; failures still surface their
        # captured output via _git_error_detail below.
        return subprocess.run(
            ["git", *args], cwd=repo_root, check=True,
            capture_output=True, text=True,
        )

    def _git_error_detail(exc: Exception) -> str:
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            return f"\n{exc.stderr.strip()}"
        return ""

    git("remote", "set-url", "origin", auth_url)
    git("config", "user.name", os.environ.get("GIT_USER_NAME", "NFL Production Pipeline"))
    git("config", "user.email", os.environ.get("GIT_USER_EMAIL", "nfl-pipeline@users.noreply.github.com"))
    last_error = None
    for attempt in range(1, 4):
        try:
            # Stage dynamically; no artifact family names are maintained here.
            git("reset")
            git("add", "-A", "--", delivery_rel.as_posix())
            staged = git("diff", "--cached", "--name-only").stdout.splitlines()
            if any(not p.startswith(f"{delivery_rel.as_posix()}/") for p in staged):
                raise RuntimeError(f"NFL delivery scope violation: {staged}")

            if staged:
                git("commit", "-m", "Update NFL production artifacts")

            # The worktree is clean before rebase, so a concurrent push can be
            # healed without stashing or touching any non-NFL path.
            git("fetch", "origin", branch)
            git("rebase", f"origin/{branch}")
            git("push", "origin", branch)
            git("fetch", "origin", branch)
            remote = git(
                "ls-tree", "-r", "--name-only", f"origin/{branch}",
                delivery_rel.as_posix(),
            ).stdout.splitlines()
            if not any(p.startswith(f"{delivery_rel.as_posix()}/") for p in remote):
                raise RuntimeError("remote NFL delivery directory is empty")
            return {"staged_files": staged}
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == 3:
                break
            logger.warning(
                "NFL artifact sync attempt %d failed; retrying: %s%s",
                attempt, exc, _git_error_detail(exc),
            )
    raise RuntimeError(
        f"NFL artifact delivery failed after 3 attempts: {last_error}"
        f"{_git_error_detail(last_error)}"
    )


def _team_names(use_cache: bool = True) -> dict[str, str]:
    try:
        return ingestion.load_team_names(use_cache=use_cache)
    except Exception:
        return {}


def _build_oof_market_rows(oof_ml: pd.DataFrame, oof_dist: pd.DataFrame,
                           ) -> pd.DataFrame:
    """Decided OOF rows in the markets schema: distribution grids from the
    OOF mu pair + honest outcomes (y_*), plus the calibrated moneyline."""
    m = oof_ml[["game_id", "gameday", "season", "week", "fold_id",
                "home_team", "away_team", "stadium", "gametime", "home_record",
                "away_record", "home_score", "away_score", "margin",
                "total", "home_win", "p_ensemble",
                "p_ensemble_calibrated"]].copy()
    d = oof_dist[["game_id", "mu_h", "mu_a"]].copy()
    df = m.merge(d, on="game_id", how="inner")
    if not len(df):
        return pd.DataFrame()
    df = dist_mod.apply_distribution(df)
    # the markets schema's p_home_win is the CALIBRATED moneyline (falling
    # back to the raw blend when calibration is unavailable for a row)
    df["p_home_win"] = df["p_ensemble_calibrated"].where(
        df["p_ensemble_calibrated"].notna(), df["p_ensemble"])
    df["p_away_win"] = 1.0 - df["p_home_win"]
    df["p_tie"] = df["p_push_0"]
    df["derived_ml"] = df["p_home_win_derived"]
    df["kind"] = "oof"
    df["decided"] = True
    df["frame_view"] = "oof"
    df["pred_home"] = df["mu_h"]
    df["pred_away"] = df["mu_a"]
    df["spread_line"] = np.nan
    df["total_line"] = np.nan
    df["has_offer"] = False
    df["p_cover_offered"] = np.nan
    df["p_push_offered"] = np.nan
    df["p_over_offered"] = np.nan
    df["p_under_offered"] = np.nan
    df["p_push_total_offered"] = np.nan
    # honest outcomes at the fair lines
    def _outcome_row(r) -> dict:
        fair_s = r.fair_spread
        fair_t = r.fair_total
        eps = 1e-12
        y_cover = 1.0 if r.margin > fair_s else 0.0
        y_push_s = 1.0 if r.margin == fair_s else 0.0
        y_over = 1.0 if r.total > fair_t else 0.0
        y_push_t = 1.0 if r.total == fair_t else 0.0
        return {
            "y_over_fair": y_over, "y_under_fair": 1.0 - y_over - y_push_t,
            "y_push_fair": y_push_t,
            "y_cover_fair": y_cover, "y_push_spread_fair": y_push_s,
            "y_home_win": float(r.home_win),
        }
    outs = [_outcome_row(r) for r in df.itertuples(index=False)]
    for c in outs[0]:
        df[c] = [o[c] for o in outs]
    return df


def _write_power_rankings(path: Path, game_df: pd.DataFrame,
                          use_cache: bool = True) -> None:
    """Elo-based power rankings from the feature engine's state.

    The row-building is ``serve_mod.write_power_rankings_csv``'s job: it was
    duplicated here verbatim (same columns, same rounding) and this copy was
    the only one ever called, leaving the shared writer dead. One
    implementation, in the module that owns the other artifact writers.
    """
    ev = feat_mod.team_events(game_df)
    _, ratings = feat_mod._elo_apply(ev)
    decided = ev[ev["team_win"].notna()].copy()
    rec = decided.groupby("team").agg(
        wins=("team_win", lambda s: float((s >= 0.5).sum())),
        losses=("team_win", lambda s: float((s < 0.5).sum())),
        net=("net_from_team", "sum"),
    )
    records = {team: (int(row.wins), int(row.losses))
               for team, row in rec.iterrows()}
    # Per-team derived columns for the power-rankings CSV: run_diff (net
    # margin), l10 (last 10 decided), and the home/away win% splits — the same
    # four columns MLB's reference writer publishes. ``kickoff_utc`` keeps the
    # within-season chronological order for the l10 window.
    # A TIE scores ``team_win == 0.5`` (features.team_events keeps a real
    # equal score at 0.5), so summing that column would pay out a HALF-win
    # that never happened. The NFL is the one frame that still has ties — the
    # 20261009 markets carry 8 of them — and the half-win inflated the splits
    # while the sibling ``wins`` column, which counts only ``team_win >= 0.5``,
    # stayed honest: PHI read home_pct 0.672 from 58.5/87 beside a 58-win
    # record. Both splits now count STRICT wins and divide by every decided
    # home/away game, so they agree with ``pct`` and ``record``. NHL/NBA have
    # no ties (0 in the same frame), so this is a no-op there.
    _is_win = decided["team_win"] == 1.0
    _home = decided["is_home"]
    home_w = decided[_home].assign(_w=_is_win[_home]).groupby("team")["_w"].sum()
    home_n = decided[_home].groupby("team").size()
    away_w = decided[~_home].assign(_w=_is_win[~_home]).groupby("team")["_w"].sum()
    away_n = decided[~_home].groupby("team").size()
    order_col = "kickoff_utc" if "kickoff_utc" in decided.columns else "gameday"
    order_cols = [c for c in (order_col, "game_id") if c in decided.columns]
    recent = decided.sort_values(order_cols, kind="stable").copy()
    # l10 window: after the stable time sort each team's rows are in
    # chronological order, so cumcount 0..n-1 ranks oldest->newest and
    # _seq >= n-10 selects the team's most recent 10 decided games.
    recent["_seq"] = recent.groupby("team").cumcount()
    last10 = recent[recent["_seq"] >= recent.groupby("team")["_seq"].transform("max") - 9]
    l10_agg = last10.groupby("team")["team_win"].agg(
        w=lambda s: float((s >= 0.5).sum()), n="size")
    derived = pd.DataFrame({
        "net": rec["net"],
        "l10": [f"{int(l10_agg.loc[t, 'w'])}-{int(l10_agg.loc[t, 'n'] - l10_agg.loc[t, 'w'])}"
                if t in l10_agg.index else "" for t in rec.index],
        "home_pct": [round(float(home_w.get(t, 0.0)) / max(int(home_n.get(t, 0)), 1), 3)
                     if int(home_n.get(t, 0)) else np.nan for t in rec.index],
        "away_pct": [round(float(away_w.get(t, 0.0)) / max(int(away_n.get(t, 0)), 1), 3)
                     if int(away_n.get(t, 0)) else np.nan for t in rec.index],
    })
    serve_mod.write_power_rankings_csv(path, ratings, records,
                                       _team_names(use_cache=use_cache),
                                       derived=derived)


# The four published OOF populations. Seeded as {"n": 0, "sufficient":
# False} placeholders by Phase 4 (which runs before any OOF exists) and
# replaced with real metrics by _oof_blocks in Phase 8b — so a verbatim
# fold_info log from Phase 4 reports zeros for a population that is not zero.
_OOF_BLOCK_KEYS = ("oof_regular", "oof_postseason", "oof_provisional",
                   "oof_all")


def _oof_blocks(oof: pd.DataFrame, grading: np.ndarray) -> dict:
    """Four scored populations, all published.

    ``oof_regular``      regular-season rows from windows at or above
                         ``MIN_VAL_FOLD_GAMES`` — the GRADING set that
                         defines the headline metrics, the blend weights and
                         the pooled calibrator.
    ``oof_postseason``   every playoff row: fit and scored, never a grader.
    ``oof_provisional``  every row in a window under the gate.
    ``oof_all``          the whole OOF frame, so the split hides nothing and
                         any block can be reconciled against it.

    ``sufficient`` says whether the block clears ``MIN_VAL_FOLD_GAMES``, so a
    thin block is disclosed as thin rather than mistaken for a verdict.
    """
    keys = _OOF_BLOCK_KEYS
    if oof is None or not len(oof):
        return {k: {"n": 0, "sufficient": False} for k in keys}
    gate = int(getattr(config, "MIN_VAL_FOLD_GAMES", 15))

    def _block(frame: pd.DataFrame) -> dict:
        if frame is None or not len(frame):
            return {"n": 0, "sufficient": False}
        metrics = eval_mod.binary_metrics(frame["p_ensemble_calibrated"],
                                          frame["home_win"])
        return {**metrics, "n": int(len(frame)),
                "sufficient": bool(len(frame) >= gate)}

    post = (oof[oof["is_playoffs"].astype(bool)]
            if "is_playoffs" in oof else oof.iloc[:0])
    prov = (oof[oof["provisional"].astype(bool)]
            if "provisional" in oof else oof.iloc[:0])
    return {
        "oof_regular": _block(oof[grading]),
        "oof_postseason": _block(post),
        "oof_provisional": _block(prov),
        "oof_all": _block(oof),
    }


def _write_feature_json(path: Path, cov: pd.DataFrame, config_meta: dict,
                        fold_info: dict) -> None:
    from manifest import FEATURE_MANIFEST
    record = {
        "created_utc": _now_utc(),
        "feature_set_version": config.FEATURE_SET_VERSION,
        "manifest": FEATURE_MANIFEST,
        "served_columns": config.active_moneyline_feature_cols(),
        "coverage": cov.to_dict(orient="records"),
        "fold_geometry": fold_info,
        "config": config_meta,
    }
    serve_mod._dump_json(path, record)


def _feature_coverage_gaps(frame: pd.DataFrame, cols) -> tuple[list, list]:
    """(absent, entirely-unobserved) columns of ``cols`` in ``frame``.

    Extracted from the Phase-3 contract so tests can pin the check without
    executing ``main()``: either list non-empty makes the run fail before
    training (MLB parity).
    """
    absent = [c for c in cols if c not in frame.columns]
    starved = [c for c in cols if c in frame.columns
               and not pd.to_numeric(frame[c], errors="coerce").notna().any()]
    return absent, starved


def _season_openers_ingested(schedule: pd.DataFrame | None,
                             window_start: str | None,
                             window_end: str | None) -> bool:
    """Ingestion-coverage gate: every covered season's week-1 band arrived.

    NHL parity (c9bcc3b8): a date-window regression or a clipped schedule
    filter silently drops leading games while every downstream gate only
    reads frames that ARE present. The first regular-season game of an
    nflverse season lands Sep 4-13 across 2016-2026, so for a season whose
    opener band the window was meant to cover, the frame's earliest REG
    gameday must fall in that band — anything later proves leading games
    were dropped, whatever the cause; zero REG rows for a covered season
    fails only once the window end has passed the opener band (a
    pre-season run legitimately has none). Seasons the window never
    covers are skipped (an operator's mid-season ``NFL_START_DATE`` is
    legitimate), and missing inputs fail CLOSED: coverage can only be
    certified from the frame that was pulled and the window that was
    asked for.
    """
    if schedule is None or window_start is None or window_end is None:
        return False
    if not len(schedule) or "gameday" not in schedule.columns \
            or "season" not in schedule.columns:
        return False
    try:
        start = pd.Timestamp(window_start)
        end = pd.Timestamp(window_end)
    except (TypeError, ValueError):
        return False
    gameday = pd.to_datetime(schedule["gameday"], errors="coerce")
    season = pd.to_numeric(schedule["season"], errors="coerce")
    gtype = (schedule["game_type"].astype("string").str.upper()
             if "game_type" in schedule.columns
             else pd.Series("REG", index=schedule.index, dtype="string"))
    ok = True
    for s in config.ALL_SEASONS:
        s = int(s)
        # An operator window opening after the opener band was never meant
        # to cover that season's first week — skip, don't fail.
        if start > pd.Timestamp(year=s, month=9, day=16):
            continue
        # A season entirely beyond the window (future) has nothing to
        # certify yet.
        if end < pd.Timestamp(year=s, month=9, day=1):
            continue
        first = gameday[(season == s) & gtype.eq("REG") & gameday.notna()].min()
        if pd.isna(first):
            if end >= pd.Timestamp(year=s, month=9, day=20):
                logger.error(
                    "season %d: window ends %s with zero regular-season "
                    "games ingested — the season's dates were never "
                    "requested", s, end.date())
                ok = False
            continue
        # Week 1 opens Sep 4-13 in this era; an earliest REG game after
        # Sep 20 of a covered season means leading games are missing.
        if first > pd.Timestamp(year=s, month=9, day=20):
            logger.error(
                "season %d opener coverage: earliest ingested REG game is "
                "%s — leading games are missing from the ingested frame",
                s, first.date())
            ok = False
    return ok


def _validate_outputs(out_dir: Path, date_c: str, oof_ml: pd.DataFrame,
                      slate: pd.DataFrame, fold_info: dict,
                      schedule: pd.DataFrame | None = None,
                      window_start: str | None = None,
                      window_end: str | None = None) -> dict:
    """Schema/coherence gates over the written artifacts.

    ``schedule`` / ``window_start`` / ``window_end`` feed the ingestion-
    coverage gate (``season_openers_ingested``); absent, that gate fails
    closed — coverage can only be certified from the frame that was pulled
    and the window that was asked for (NHL parity).
    """
    gates: dict[str, bool] = {}
    # moneyline probability coherence
    p = oof_ml["p_ensemble_calibrated"].to_numpy(float)
    p = p[np.isfinite(p)]
    gates["ml_probability_bounds"] = bool(((p >= 0) & (p <= 1)).all())
    gates["oof_population"] = bool(
        (pd.to_numeric(oof_ml["season"]) >= config.OOF_FIRST_SEASON).all())
    # distribution coherence on the OOF market rows
    p = out_dir / config.MARKETS_CSV.format(date=date_c)
    if p.exists():
        # 2026-10-18 remote-log remediation: the markets CSV mixes numeric
        # grids with string slate columns, so the default chunked inference
        # raised DtypeWarning (Columns (25) have mixed types). Parse the
        # whole file at once; this is a small validation read, not a hot loop.
        mk = pd.read_csv(p, low_memory=False)
        ok = True
        for L in config.SPREAD_GRID:
            label = f"m{-L}" if L < 0 else str(L)
            h, pu = mk.get(f"p_home_cover_{label}"), mk.get(f"p_push_{label}")
            if h is None or pu is None:
                ok = False
                break
            s = (h.fillna(0) + pu.fillna(0)).clip(0, 1)
            if not ((s <= 1.0 + 1e-9)).all():
                ok = False
                break
        gates["spread_grid_coherent"] = ok
        ok = True
        for U in config.TOTAL_GRID:
            o, u, pu = (mk.get(f"p_over_{U}"), mk.get(f"p_under_{U}"),
                        mk.get(f"p_push_total_{U}"))
            if o is None or u is None or pu is None:
                ok = False
                break
            s = (o.fillna(0) + u.fillna(0) + pu.fillna(0))
            if not ((np.abs(s - 1.0) < 1e-6)).all():
                ok = False
                break
        gates["totals_grid_coherent"] = ok
        # A zero-game slate is a LEGITIMATE daily state, not a delivery
        # failure: when the window ends on a day with no unplayed in-window
        # games (e.g. Tue/Wed in-season, or the late-UTC run at 03:50 ET where
        # ET-tomorrow's games fall outside the window), the markets CSV is
        # OOF-only by design and the serving writers already emit empty
        # games[] records. The gate must only fail when slate rows SHOULD
        # exist — i.e. the serving pass built them — but the written artifact
        # lost them. len(slate) is passed in precisely for that distinction.
        gates["markets_has_slate"] = (bool((mk["kind"] == "slate").any())
                                      if len(slate) else True)
    else:
        gates["spread_grid_coherent"] = False
        gates["totals_grid_coherent"] = False
        gates["markets_has_slate"] = False
    # serving contract fields on the slate rows
    need = {"game_id", "gameday", "home_team", "away_team", "mu_h", "mu_a",
            "fair_spread", "fair_total", "p_home_win_derived",
            "p_away_win_derived"}
    gates["slate_contract_fields"] = need.issubset(slate.columns) if len(slate) else True
    gates["fold_geometry"] = fold_info.get("n_folds", 0) > 0
    gates["season_openers_ingested"] = _season_openers_ingested(
        schedule, window_start, window_end)
    return gates


def _repull_card_store(oof_ml: pd.DataFrame, date_c: str) -> pd.DataFrame:
    """Every decided card re-derived from THIS run's OOF walk-forward.

    A FULL_REPULL rebuild may not inherit the delivered ledger, so the store
    is priced from the data the run itself reproduced: the calibrated
    walk-forward probability (the served view) on every decided OOF row,
    stamped with this run's artifact date. Columns mirror the store contract;
    the empty-frame return keeps the writer's "never fail the run" rule.
    """
    cols = ["game_id", "game_date", "start_time_utc", "home_team",
            "away_team", "home_team_name", "away_team_name", "home_record",
            "away_record", "venue", "p_home_win", "p_away_win", "model_pick",
            "correct", "home_score", "away_score", "actual_winner",
            "game_status", "source_artifact_date"]
    if oof_ml is None or not len(oof_ml) or "game_id" not in oof_ml.columns:
        return pd.DataFrame(columns=cols)
    if not {"home_score", "away_score"}.issubset(oof_ml.columns):
        return pd.DataFrame(columns=cols)
    dec = oof_ml[oof_ml[["home_score", "away_score"]].notna().all(axis=1)]
    p_col = ("p_ensemble_calibrated"
             if "p_ensemble_calibrated" in dec.columns else "p_ensemble")
    if p_col not in dec.columns or not len(dec):
        return pd.DataFrame(columns=cols)
    ph = pd.to_numeric(dec[p_col], errors="coerce")
    hs = pd.to_numeric(dec["home_score"], errors="coerce")
    asx = pd.to_numeric(dec["away_score"], errors="coerce")
    keep = ph.notna() & hs.notna() & asx.notna()
    dec, ph, hs, asx = dec[keep], ph[keep], hs[keep], asx[keep]
    if not len(dec):
        return pd.DataFrame(columns=cols)
    winner = np.where(hs > asx, dec["home_team"],
                      np.where(asx > hs, dec["away_team"], "TIE"))
    pick = np.where(ph >= 0.5, dec["home_team"], dec["away_team"])
    out = pd.DataFrame({
        "game_id": dec["game_id"].astype(str),
        "game_date": pd.to_datetime(dec["gameday"]).dt.strftime("%Y-%m-%d"),
        "home_team": dec["home_team"], "away_team": dec["away_team"],
        "p_home_win": ph.round(6), "p_away_win": (1.0 - ph).round(6),
        "model_pick": pick, "correct": pick == winner,
        "home_score": hs.to_numpy(), "away_score": asx.to_numpy(),
        "actual_winner": winner, "game_status": "Final",
        "source_artifact_date": date_c,
    })
    for extra in ("start_time_utc", "home_team_name", "away_team_name",
                  "home_record", "away_record", "venue"):
        if extra in dec.columns:
            out[extra] = dec[extra].to_numpy()
    return out.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _update_cards_history_store(out_dir: Path, oof_ml: pd.DataFrame,
                                slate: pd.DataFrame, date_c: str,
                                full_repull: bool = False) -> str | None:
    """Append newly-published games to the frozen card store (once).

    ``full_repull=True`` switches the store to a SOURCE-ONLY REBUILD: no prior
    store, board or history file is opened and every decided card is
    re-derived from this run's OOF (``_repull_card_store``), so a rebuild is
    complete without any delivered artifact.

    MLB parity (run_engine.update_totals_history_store): rows are priced at
    FIRST PUBLICATION and never mutated afterward. Seeding rebuilds from the
    retained dated predictions-history family (oldest first), whose rows ARE
    the production predictions as published and graded; subsequent runs
    append only game_ids the store has never seen. Returns the filename
    appended to the artifact manifest, or None on any failure (the store
    must never fail the run).

    PUBLISH-then-GRADE (the OOF-row substitution defect, fixed): since
    2026-09-27 the serving horizon prices today's slate BEFORE kickoff and
    the dated board snapshots carry those production prices, so a game is
    appended the day it is PLAYED from the slate row the horizon already
    published (``source_artifact_date`` = its publication run) — never
    retro-seeded from a decided OOF walk-forward row. The OOF branch below
    exists only as the pre-2026-09-27 seeding path (rows the store never
    saw published while the game was in the horizon); it is ERA-GATED to
    game dates before the first horizon-serving run and can never re-open
    a post-era game.

    Source precedence (2026-09-28 lesson): the frozen-price sources run
    FIRST — the run-date slate, then the dated board ledger (a game that
    settled BETWEEN runs is off the next run's slate but its publication
    price is preserved in its game-date board snapshot), then the
    settle-between-runs reconciliation (1c: a game-date board row frozen at
    "Live" is priced from that published row while this run's decided OOF
    pool supplies the authoritative result — the OOF price never touches
    the store row) — and the OOF seed runs last, era-confined. The
    2026-09-28 run caught the old order (OOF first, unconfined) pricing
    week-3 settle-between-runs games at OOF walk-forward re-prices instead
    of the production prices the board had already published.
    """
    store_path = out_dir / "nfl_production_cards_history.csv"
    meta_path = out_dir / "nfl_production_cards_history.meta.json"
    cols = ["game_id", "game_date", "start_time_utc", "home_team", "away_team",
            "home_team_name", "away_team_name", "home_record", "away_record",
            "venue", "p_home_win", "p_away_win", "model_pick", "correct",
            "home_score", "away_score", "actual_winner", "game_status",
            "source_artifact_date"]
    try:
        known: set[str] = set()
        added = 0
        if full_repull:
            # SOURCE-ONLY REBUILD (2026-10-25): no prior store, board or
            # history file is opened. Every card is re-derived from this run's
            # decided OOF pool, so a rebuild is complete without any delivered
            # artifact — including the post-era rows, which re-price at the
            # run's walk-forward view by design of a repull.
            store = _repull_card_store(oof_ml, date_c)
            known = set(store["game_id"].astype(str)) if len(store) else set()
            added = len(store)
        elif store_path.exists():
            # source_artifact_date is a date KEY (the publication run), not a
            # quantity — read it as a string or an all-numeric store column
            # round-trips to int64 and string comparisons downstream break.
            store = pd.read_csv(store_path, dtype={"game_id": str,
                                                   "source_artifact_date": str})
            known = set(store["game_id"].astype(str))
        else:
            # Seed from every retained dated history artifact (oldest first
            # so first-publication-wins is deterministic).
            frames = []
            for art in sorted(out_dir.glob("nfl_predictions_history_*.csv")):
                try:
                    df = pd.read_csv(art, dtype={"game_id": str})
                except Exception:
                    continue
                if df.empty or "game_id" not in df.columns:
                    continue
                src = art.stem.rsplit("_", 1)[-1]
                df = df[~df["game_id"].astype(str).isin(known)]
                known.update(df["game_id"].astype(str))
                df["source_artifact_date"] = src
                frames.append(df)
            store = (pd.concat(frames, ignore_index=True) if frames
                     else pd.DataFrame())
        run_day = pd.to_datetime(date_c, format="%Y%m%d")
        # (1) First-publication append: slate rows for games PLAYED by this
        # run's date — priced by an earlier serving horizon, never re-priced.
        # gameday is datetime-normalized first: the production slate carries
        # Timestamps, but the writer must also tolerate string-typed callers.
        if slate is not None and len(slate):
            _gd = pd.to_datetime(slate["gameday"], errors="coerce") \
                if "gameday" in slate.columns else pd.Series(dtype="datetime64[ns]")
            played = slate[_gd < run_day] if len(_gd) else pd.DataFrame()
            played = played[~played["game_id"].astype(str).isin(known)] \
                if len(played) else pd.DataFrame()
            if len(played):
                ph = pd.to_numeric(played["p_home_win"], errors="coerce")
                hs = pd.to_numeric(played["home_score"], errors="coerce")
                asx = pd.to_numeric(played["away_score"], errors="coerce")
                winner = np.where(hs > asx, played["home_team"],
                                  np.where(asx > hs, played["away_team"], "TIE"))
                out = pd.DataFrame({
                    "game_id": played["game_id"].astype(str),
                    "game_date": pd.to_datetime(played["gameday"]).dt.strftime("%Y-%m-%d"),
                    "home_team": played["home_team"], "away_team": played["away_team"],
                    "p_home_win": ph.round(6), "p_away_win": (1.0 - ph).round(6),
                    "model_pick": np.where(ph >= 0.5, played["home_team"],
                                           played["away_team"]),
                    "correct": np.where(ph >= 0.5, played["home_team"],
                                        played["away_team"]) == winner,
                    "home_score": hs, "away_score": asx,
                    "actual_winner": winner,
                    "game_status": "Final",
                    "source_artifact_date": date_c,
                })
                added += len(out)
                store = pd.concat([store, out], ignore_index=True)
        # (1b) Dated-board ledger append: a game that settled BETWEEN runs
        _led = pd.DataFrame()
        # A source-only rebuild opens no delivered boards: the ledger it
        # just rebuilt from OOF already covers every decided game, and a
        # stored board must not be able to add a row to a repull.
        for art in (() if full_repull
                    else sorted(out_dir.glob("nfl_board_*.csv"))):
            try:
                bdf = pd.read_csv(art, dtype={"game_id": str})
            except Exception:
                continue
            if bdf.empty or "game_id" not in bdf.columns \
                    or "game_status" not in bdf.columns:
                continue
            bdf = bdf[(bdf["game_status"] == "Final")]
            bdf = bdf[~bdf["game_id"].astype(str).isin(known)]
            if not len(bdf):
                continue
            bdf["source_artifact_date"] = art.stem.rsplit("_", 1)[-1]
            _led = pd.concat([_led, bdf], ignore_index=True)
            if len(_led):
                ph = pd.to_numeric(_led["home_win_prob_model"], errors="coerce")
                hs = pd.to_numeric(_led["home_score"], errors="coerce")
                asx = pd.to_numeric(_led["away_score"], errors="coerce")
                winner = np.where(hs > asx, _led["home_team"],
                                  np.where(asx > hs, _led["away_team"], "TIE"))
                # The board row CARRIES the published pick/correct — derived
                # from the raw pre-calibration probability, which is not
                # recoverable from the stored (calibrated) field. Re-deriving
                # from p=0.5 would flip exact-tie picks (2026-09-27: raw
                # 0.49997 published pick=away, calibrated field 0.5).
                _derived_pick = np.where(ph >= 0.5, _led["home_team"],
                                         _led["away_team"])
                _derived_pick = pd.Series(_derived_pick, index=_led.index)
                _derived_ok = pd.Series(_derived_pick == winner, index=_led.index)
                if "model_pick" in _led.columns:
                    _pick = _led["model_pick"].fillna(_derived_pick)
                else:
                    _pick = _derived_pick
                if "model_correct" in _led.columns:
                    _ok = _led["model_correct"].astype("boolean").fillna(_derived_ok)
                else:
                    _ok = _derived_ok
                out = pd.DataFrame({
                    "game_id": _led["game_id"].astype(str),
                    "game_date": _led["game_date"],
                    "home_team": _led["home_team"], "away_team": _led["away_team"],
                    "p_home_win": ph.round(6), "p_away_win": (1.0 - ph).round(6),
                    "model_pick": _pick,
                    "correct": _ok.astype(object),
                    "home_score": hs, "away_score": asx,
                    "actual_winner": winner,
                    "game_status": "Final",
                    "source_artifact_date": _led["source_artifact_date"],
                })
                out = out[ph.notna() & hs.notna() & asx.notna()]
                out = out[~out["game_id"].isin(set(store["game_id"].astype(str)))] \
                    if len(store) else out
                if len(out):
                    added += len(out)
                    store = pd.concat([store, out], ignore_index=True)
                    known.update(out["game_id"].astype(str))
        # (1c) Settle-between-runs reconciliation (2026-09-30 defect): a
        # decided game whose game-date board row froze at "Live" has NO
        # working collection channel above — (1) skips it (the next run's
        # horizon starts at the run date), (1b) requires a "Final" board row
        # that no later run ever writes (past-date boards are never
        # rewritten), and (2) is era-confined by design. Its PUBLICATION
        # price is recoverable (the game-date board row carries the frozen
        # pre-game prediction) and its authoritative RESULT is in this run's
        # OOF decided pool — reconcile the two while never letting the OOF
        # price touch the store row. No board price -> the game stays out
        # (never a re-price); no decided OOF row -> stays out (never a
        # fabricated grade).
        _SERVING_ERA_START = pd.Timestamp("2026-09-27")
        if (not full_repull and oof_ml is not None and len(oof_ml)
                and "game_id" in oof_ml.columns):
            _dec = oof_ml.copy()
            _dec["_gd"] = pd.to_datetime(_dec["gameday"], errors="coerce")
            _dec = _dec[_dec["_gd"].notna()
                        & (_dec["_gd"] >= _SERVING_ERA_START)]
            _dec = _dec[_dec[["home_score", "away_score"]].notna().all(axis=1)] \
                if {"home_score", "away_score"}.issubset(_dec.columns) \
                else _dec.iloc[0:0]
            _dec = _dec[~_dec["game_id"].astype(str)
                        .isin(set(store["game_id"].astype(str)))] \
                if len(store) else _dec
            for _gid, _orow in _dec.set_index("game_id").iterrows():
                _bday = pd.Timestamp(_orow["_gd"]).strftime("%Y%m%d")
                _bpath = out_dir / f"nfl_board_{_bday}.csv"
                if not _bpath.exists():
                    continue
                try:
                    _bdf = pd.read_csv(_bpath, dtype={"game_id": str})
                except Exception:
                    continue
                _brow = _bdf[_bdf["game_id"] == str(_gid)] \
                    if "game_id" in _bdf.columns else _bdf.iloc[0:0]
                if _brow.empty or "home_win_prob_model" not in _brow.columns:
                    continue
                _bp = pd.to_numeric(_brow["home_win_prob_model"],
                                    errors="coerce").iloc[0]
                if pd.isna(_bp):
                    continue
                _brow = _brow.iloc[0]
                _hs = float(pd.to_numeric(_orow["home_score"], errors="coerce"))
                _asx = float(pd.to_numeric(_orow["away_score"], errors="coerce"))
                _winner = (_orow["home_team"] if _hs > _asx
                           else (_orow["away_team"] if _asx > _hs else "TIE"))
                _pick = _brow.get("model_pick")
                _pick = (_pick if isinstance(_pick, str) and _pick
                         else (_orow["home_team"] if _bp >= 0.5
                               else _orow["away_team"]))
                out = pd.DataFrame([{
                    "game_id": str(_gid),
                    "game_date": pd.Timestamp(_orow["_gd"]).strftime("%Y-%m-%d"),
                    "home_team": _orow["home_team"],
                    "away_team": _orow["away_team"],
                    "p_home_win": round(float(_bp), 6),
                    "p_away_win": round(1.0 - float(_bp), 6),
                    "model_pick": _pick,
                    "correct": _pick == _winner,
                    "home_score": _hs, "away_score": _asx,
                    "actual_winner": _winner,
                    "game_status": "Final",
                    "source_artifact_date": _bday,
                }])
                added += len(out)
                store = pd.concat([store, out], ignore_index=True)
                known.update(out["game_id"].astype(str))
        # (2) Legacy seeding append: decided OOF rows the store has never
        # seen — ERA-CONFINED to game dates before the first horizon-serving
        # run (2026-09-27). Post-era games must enter through the frozen-
        # price branches above; letting the OOF seed touch them is exactly
        # the substitution defect this store exists to prevent.
        if oof_ml is not None and len(oof_ml) and "game_id" in oof_ml.columns:
            dec = oof_ml[oof_ml["game_id"].astype(str).isin(known) == False].copy()
            dec = dec[pd.to_datetime(dec["gameday"], errors="coerce")
                      < _SERVING_ERA_START]
            dec = dec[dec[["home_score", "away_score"]].notna().all(axis=1)] \
                if {"home_score", "away_score"}.issubset(dec.columns) else dec
            if len(dec):
                ph = pd.to_numeric(dec["p_ensemble_calibrated"], errors="coerce") \
                    if "p_ensemble_calibrated" in dec.columns \
                    else pd.to_numeric(dec["p_ensemble"], errors="coerce")
                pr = pd.to_numeric(dec["p_ensemble"], errors="coerce")
                pick = np.where(ph >= 0.5, dec["home_team"], dec["away_team"])
                winner = np.where(dec["home_win"] > 0.5, dec["home_team"],
                                  np.where(dec["home_win"] < 0.5, dec["away_team"], "TIE"))
                out = pd.DataFrame({
                    "game_id": dec["game_id"].astype(str),
                    "game_date": pd.to_datetime(dec["gameday"]).dt.strftime("%Y-%m-%d"),
                    "home_team": dec["home_team"], "away_team": dec["away_team"],
                    "p_home_win": ph.round(6), "p_away_win": (1.0 - ph).round(6),
                    "model_pick": pick,
                    "correct": np.where(ph >= 0.5, dec["home_team"], dec["away_team"])
                    == winner,
                    "home_score": dec["home_score"], "away_score": dec["away_score"],
                    "actual_winner": winner,
                    "game_status": "Final",
                    "source_artifact_date": date_c,
                })
                out = out[~out["game_id"].isin(set(store["game_id"].astype(str)))] \
                    if len(store) else out
                added += len(out)
                store = pd.concat([store, out], ignore_index=True)
        # (3) Same-run settle: today's horizon rows that FINISHED inside this
        # run (same-run final). The store row carries the FROZEN pre-game
        # price the horizon published — never a mid-game/OOF re-price.
        if slate is not None and len(slate):
            _gd = pd.to_datetime(slate["gameday"], errors="coerce") \
                if "gameday" in slate.columns else pd.Series(dtype="datetime64[ns]")
            dec_s = slate[_gd == run_day] if len(_gd) else pd.DataFrame()
            dec_s = dec_s[dec_s[["home_score", "away_score"]].notna().all(axis=1)] \
                if {"home_score", "away_score"}.issubset(dec_s.columns) \
                else pd.DataFrame()
            dec_s = dec_s[~dec_s["game_id"].astype(str)
                          .isin(set(store["game_id"].astype(str)))] \
                if len(dec_s) and len(store) else dec_s
            if len(dec_s):
                ph = pd.to_numeric(dec_s["p_home_win"], errors="coerce")
                hw = (pd.to_numeric(dec_s["home_score"], errors="coerce")
                      > pd.to_numeric(dec_s["away_score"], errors="coerce"))
                winner = np.where(hw, dec_s["home_team"],
                                  np.where(~hw & (pd.to_numeric(dec_s["away_score"], errors="coerce")
                                                  > pd.to_numeric(dec_s["home_score"], errors="coerce")),
                                           dec_s["away_team"], "TIE"))
                out = pd.DataFrame({
                    "game_id": dec_s["game_id"].astype(str),
                    "game_date": pd.to_datetime(dec_s["gameday"]).dt.strftime("%Y-%m-%d"),
                    "home_team": dec_s["home_team"], "away_team": dec_s["away_team"],
                    "p_home_win": ph.round(6), "p_away_win": (1.0 - ph).round(6),
                    "model_pick": np.where(ph >= 0.5, dec_s["home_team"],
                                           dec_s["away_team"]),
                    "correct": np.where(ph >= 0.5, dec_s["home_team"],
                                        dec_s["away_team"]) == winner,
                    "home_score": dec_s["home_score"],
                    "away_score": dec_s["away_score"],
                    "actual_winner": winner,
                    "game_status": "Final",
                    "source_artifact_date": date_c,
                })
                added += len(out)
                store = pd.concat([store, out], ignore_index=True)
        if not len(store):
            return None
        store = store.sort_values(["game_date", "game_id"]).reset_index(drop=True)
        tmp = store_path.with_suffix(".csv.tmp")
        store.to_csv(tmp, index=False)
        tmp.replace(store_path)
        meta_path.write_text(json.dumps(
            {"run_date": date_c, "rows_added": added, "n_rows": int(len(store))},
            indent=2), encoding="utf-8")
        if full_repull:
            logger.info("cards history store: %d rows rebuilt from this run's "
                        "OOF under NFL_FULL_REPULL=1 (no prior ledger read) -> %s",
                        len(store), store_path.name)
        else:
            logger.info("cards history store: %d rows (%d added this run) -> %s",
                        len(store), added, store_path.name)
        return store_path.name
    except Exception as exc:  # noqa: BLE001 — the store must never fail the run
        logger.error("cards history store update FAILED (run continues): %s",
                     exc, exc_info=True)
        return None


def _retention_anchor(end_date: str) -> str:
    """The rolling-retention anchor (MLB rev-2 effective parity).

    Today in America/New_York on every daily run; ``end_date`` anchors only
    when it points into the PAST — an explicit backfill/rebuild, mirroring
    MLB's "MLB_END_DATE when set" rule (MLB daily runs never set it). The
    NFL runner sets NFL_END_DATE on every daily run to cover the forward
    slate, so anchoring retention on it verbatim would (a) freeze the window
    whenever the notebook is left at a stale date — nothing ever ages out,
    and (b) shift it into the future on forward-slate runs — a band prunes
    one day early, and an NFL_END_SEASON run (end date = the season's
    calendar tail, Feb 28) would classify EVERY dated artifact stale except
    seen/protected. Files newer than the anchor stay backfill-safe through
    classify_artifact's anchor guard regardless.
    """
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    try:
        if date.fromisoformat(end_date) < today_et:
            return end_date
    except ValueError:
        pass
    return today_et.isoformat()


def _prune_old_artifacts(out_dir: Path, date_c: str, seen: set | None = None,
                         anchor_iso: str | None = None) -> None:
    """Enforce the rolling-retention policy (retention_policy.py).

    MLB parity: blanket 10-day window anchor..anchor-10 (anchor = today ET
    unless the run's end date is a past backfill date — _retention_anchor),
    never-delete masters and series readers untouched, backfill-safe anchor
    guard, board-backed safety net resolved from nfl_board_ FILE dates, and
    SHAP files aged through the game_id -> game_date map. Replaces the old
    newest-3-copies count rule. Pure-policy enforcement: every removal flows
    into the artifact sync's scoped git add as a forward commit, so git
    history retains every blob.
    """
    import retention_policy as rp

    seen = seen or set()
    anchor = (anchor_iso or date_c).replace("-", "")
    anchor_obj = datetime.strptime(anchor, "%Y%m%d").date()
    retention_dates = {(anchor_obj - timedelta(days=i)).strftime("%Y%m%d")
                       for i in range(11)}
    recent_dates = {(anchor_obj - timedelta(days=i)).strftime("%Y%m%d")
                    for i in range(3)}

    # Board dates (MLB parity): every date a navigable board FILE exists
    # (nfl_board_<date>.csv — the todays_games_ structural twin). FILE dates
    # only: the previous rule also seeded board dates from moneyline and
    # predictions-history CONTENT, and a history file always contains a game
    # on its own artifact date, so the content seed kept every history file
    # (and its board-backed markets companions) alive forever — 324 dates
    # back to 2017 on the 2026-09-30 audit disk. The moneyline games[] and
    # history rows still seed the SHAP game-date map below, their actual
    # consumer.
    board_dates: set[str] = set()
    for rec in out_dir.glob("nfl_board_*.csv"):
        d = rp.artifact_date(str(rec.relative_to(out_dir.parent)))
        if d:
            board_dates.add(d)
    # SHAP game-date map seeds: moneyline games[] (authoritative
    # game_id -> game_date rows) first.
    game_dates: dict[str, str] = {}
    for rec in out_dir.glob("nfl_moneyline_v1_*.json"):
        try:
            for g in json.loads(rec.read_text(encoding="utf-8")).get("games", []):
                d = str(g.get("game_date", ""))[:10].replace("-", "")
                if len(d) == 8 and d.isdigit():
                    gid = str(g.get("game_id", ""))
                    if gid:
                        game_dates.setdefault(gid, d)
        except Exception:
            continue

    # SHAP aging map continued: game_id -> YYYYMMDD (NFL ids embed season+week,
    # not dates — moneyline boards above, then the frozen card store, then the
    # newest history artifact; unresolvable ids stay protected, never guessed).
    cards = out_dir / "nfl_production_cards_history.csv"
    hist_sources = ([cards] if cards.exists() else []) \
        + sorted(out_dir.glob("nfl_predictions_history_*.csv"), reverse=True)
    for src in hist_sources:
        try:
            df = pd.read_csv(src, usecols=lambda c: c in ("game_id", "game_date"))
        except Exception:
            continue
        if df.empty or not {"game_id", "game_date"}.issubset(df.columns):
            continue
        for gid, gd in zip(df["game_id"].astype(str),
                           df["game_date"].astype(str)):
            d = gd[:10].replace("-", "")
            if len(d) == 8 and d.isdigit() and gid not in game_dates:
                game_dates[gid] = d
        if cards.exists() and src == cards:
            break

    stale: list[Path] = []
    kept_protected = 0
    kept_current = 0
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("~$"):
            continue
        rel = str(p.relative_to(out_dir.parent))
        verdict = rp.classify_artifact(
            rel, seen, retention_dates, recent_dates, board_dates,
            anchor_date=anchor, game_dates=game_dates)
        if verdict == "seen":
            continue
        if verdict == "protected":
            kept_protected += 1
            continue
        if verdict == "current":
            kept_current += 1
            continue
        stale.append(p)
    if kept_protected:
        logger.info("retention: kept %d protected file(s)", kept_protected)
    logger.info("retention: kept %d artifact(s) within the window (anchor %s -10d)",
                kept_current, anchor)
    if stale:
        for old in stale:
            try:
                old.unlink()
                logger.info("retention: pruned stale artifact %s", old.name)
            except OSError:
                pass
        logger.info("retention: removed %d stale file(s)", len(stale))
    else:
        logger.info("retention: no stale files")


if __name__ == "__main__":
    sys.exit(main())
