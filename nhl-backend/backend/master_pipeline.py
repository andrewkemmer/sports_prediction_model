"""NHL production master pipeline — the ONE authoritative entry point.

Structural mirror of the NFL master pipeline (MLB lineage), phased:

  1. configuration         8. ensemble/calibration
  2. eligible ingestion    9. evaluation/diagnostics
  3. point-in-time features 10. final full-history fit
  4. fold generation       11. current-slate serving
  5. moneyline OOF         12. artifact persistence
  6. run-line OOF          13. schema validation
  7. totals OOF            14. monitoring (+ retention + delivery)

Zero dependency on any other sport's modules. Market-free.
Run:  python3 master_pipeline.py            (from nhl-backend/backend/)
      python3 master_pipeline.py --skip-pull (use cached NHL API pulls)
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config  # noqa: E402
import ingestion  # noqa: E402
import features as feat_mod  # noqa: E402
import folds as folds_mod  # noqa: E402
import moneyline as ml_mod  # noqa: E402
import distributions as dist_mod  # noqa: E402
import evaluation as eval_mod  # noqa: E402
import serving as serve_mod  # noqa: E402
import monitoring  # noqa: E402
import market_offset as _market  # noqa: E402
import market_offset_f0 as _f0_mod  # noqa: E402

# The Stats Insider ingestion lives at the repo root, beside the backends.
# Appended, not inserted: the backend's own modules keep precedence.
_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR) not in sys.path:
    sys.path.append(str(_ROOT_DIR))
try:  # optional: without it the run is a clean D0 (b_SI = 0), not broken.
    import si_model_odds as _si_odds  # noqa: E402
except Exception:  # noqa: BLE001
    _si_odds = None

# Logs go to STDOUT, the same stream as the phase banners. They used to go to
# stderr while _banner printed to stdout, and the two are separate file
# descriptors, so a merged capture (2>&1) interleaved them arbitrarily: in a
# real run the "folds:", "prequential per-fold calibration" and "moneyline OOF
# raw" records all appeared under the PREVIOUS phase's banner, because they
# belong to phases 4, 8 and 9. Reading such a log sends you to the wrong phase
# with three phases of work misplaced. One stream means one true order, and it
# also means `> run.log` captures the log instead of silently dropping every
# record to the terminal. Nothing parses this stream.
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger("nhl_master_pipeline")

# The four published OOF population blocks (fold_info keys) — filled by
# _oof_blocks after Phase 5's walk-forward, placeholder-setdefaulted at
# fold generation so no reader ever misses the key.
_OOF_BLOCK_KEYS = ("oof_regular", "oof_postseason", "oof_provisional",
                   "oof_all")


def _log_coverage_verdict(cov_rows: list[dict]) -> None:
    """One honest line per coverage window: measured, cold (by design), warm.

    Only WARM problems are defects — a warm null (missing) or a warm default
    (a value the builder fabricated from a documented fallback, e.g. the
    position prior a pool with no row for that side is served). A reader who
    sees a coverage percentage with no such split cannot tell "the season
    started" from "something is broken", and the goalie family once read
    96-98% on a decided pool that was publishing nulls for every slate game —
    while the pool columns read 100% non-null off fallback priors.
    """
    for window in sorted({r.get("window", "?") for r in cov_rows}):
        rows = [r for r in cov_rows if r.get("window") == window]
        if not rows:
            continue
        warm = [r for r in rows if int(r.get("n_warm_null") or 0) > 0]
        cold = sum(int(r.get("n_cold_null") or 0) for r in rows)
        defaults = [r for r in rows if int(r.get("n_default_zero") or 0) > 0]
        warm_def = [r for r in rows if int(r.get("n_warm_default") or 0) > 0]
        total = sum(int(r.get("n_measured") or 0) for r in rows)
        elig = sum(int(r.get("n_games") or 0) - int(r.get("n_cold_null") or 0)
                   - int(r.get("n_cold_default") or 0) for r in rows)
        pct = round(100.0 * total / elig, 3) if elig else 0.0
        logger.info("coverage [%s]: %d/%d features, %.3f%% measured on eligible "
                    "games, %d cold null(s) by design (team debut or season "
                    "opener)",
                    window, len(rows), len(rows), pct, cold)
        if defaults:
            # Disclosure, not an alarm: a COLD default is the documented
            # warm-up (the prior that seeds a slate with no pool yet), and a
            # WARM default that sits only on playoff games is the documented
            # source boundary (MoneyPuck archives are regular-season-only, so
            # through the Cup Final the pool's serve window ages out). Only a
            # warm default on a regular-season game is the true "warm gap"
            # the 2026-10-05 outage trained the WARNING on.
            detail = ", ".join(
                f"{r['feature']}({int(r['n_default_zero'])} default-filled)"
                for r in defaults[:8])
            bound = [r for r in warm_def
                     if r.get("cause") == "position_prior_postseason_boundary"]
            hole = [r for r in warm_def if r not in bound]
            if hole:
                logger.warning(
                    "coverage [%s]: %d feature(s) carry default-filled values "
                    "counted as UNMEASURED — a warm gap, not a warm-up%s: %s",
                    window, len(hole),
                    (f" (+{len(bound)} postseason-boundary feature(s), "
                     "disclosed as info)" if bound else ""),
                    ", ".join(f"{r['feature']}"
                              f"({int(r['n_default_zero'])} default-filled)"
                              for r in hole[:8]))
            if bound:
                logger.info(
                    "coverage [%s]: %d feature(s) serve position priors on "
                    "POSTSEASON games — the documented source boundary "
                    "(MoneyPuck player-game archives are regular-season-only; "
                    "past the pool's 45-day serve window the Cup Final has no "
                    "pool), counted UNMEASURED: %s",
                    window, len(bound),
                    ", ".join(f"{r['feature']}"
                              f"({int(r['n_default_zero'])} default-filled)"
                              for r in bound[:8]))
            if not warm_def:
                logger.info(
                    "coverage [%s]: %d feature(s) carry default-filled values "
                    "counted as UNMEASURED (cold rows only, by design): %s",
                    window, len(defaults), detail)
        if warm:
            detail = ", ".join(
                f"{r['feature']}({int(r['n_warm_null'])} {r.get('cause', 'null')}"
                + (f" @ {r['first_warm_null_game']}"
                   if r.get("first_warm_null_game") else "")
                + ")"
                for r in warm[:8])
            logger.warning("coverage [%s]: %d feature(s) with WARM nulls — a "
                           "defect, not a cold start: %s", window, len(warm), detail)
        else:
            # A default-filled value is non-null but NOT measured (the same
            # function counts it as unmeasured above), so the clean line must
            # not claim full measurement when warm defaults exist.
            warm_gaps = [r for r in rows if int(r.get("n_warm_default") or 0) > 0]
            if warm_gaps:
                detail = ", ".join(
                    f"{r['feature']}({int(r['n_warm_default'])} warm default-filled)"
                    for r in warm_gaps[:8])
                logger.info("coverage [%s]: no warm nulls — every warm game "
                            "non-null; %d feature(s) default-filled on warm "
                            "games (see above): %s", window, len(warm_gaps), detail)
            else:
                logger.info("coverage [%s]: no warm nulls — every warm game measured",
                            window)


def _banner(phase: str, msg: str = "") -> None:
    print(f"\n{'-' * 70}\n  {phase} - {msg}\n{'-' * 70}\n", flush=True)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_date(primary: str, legacy: str, fallback: str) -> str:
    raw = (os.environ.get(primary) or os.environ.get(legacy) or fallback).strip()
    try:
        return date.fromisoformat(raw[:10]).isoformat()
    except ValueError:
        try:
            return date(int(raw), 1, 1).isoformat()
        except (TypeError, ValueError):
            raise SystemExit(f"{primary}/{legacy} must be YYYY-MM-DD or a season") from None


def _env_end_bounds() -> tuple[str, str]:
    """(seasons-range end, gameday window end) from the end controls.

    An NHL season runs Oct..Jun, so a legacy integer season alias bounds the
    gameday window at Jul 15 of the following year; an explicit
    ``NHL_END_DATE`` bounds both literally; the default bounds both at
    today (ET) — the league's operational clock, the same single-timezone
    discipline the NFL pipeline applies to artifact stamping.

    Stale-pin guard (2026-10-06 NHL log review, T7 — MLB parity): the
    Kaggle notebook leaves a literal ``NHL_END_DATE`` behind after a
    rebuild, and that pin bounds BOTH the seasons range and the gameday
    window — unguarded, every later run would freeze on the pinned day's
    slate. A literal pin before today extends to today via
    ``config.resolve_run_end_date`` (logged as a WARNING by the caller,
    through the run-log tee); the 4-digit season-alias branch returns
    above the guard and is never rewritten.
    """
    raw = (os.environ.get("NHL_END_DATE") or os.environ.get("NHL_END_SEASON") or "").strip()
    if raw.isdigit() and len(raw) == 4:
        year = int(raw)
        return (date(year, 12, 31).isoformat(), date(year + 1, 7, 15).isoformat())
    day = _env_date("NHL_END_DATE", "NHL_END_SEASON",
                    datetime.now(ZoneInfo("America/New_York")).date().isoformat())
    day = config.resolve_run_end_date(day)
    return (day, day)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _env_on(name: str, default: str = "1") -> bool:
    """On unless explicitly switched off - the mirror of ``_env_flag``."""
    return os.environ.get(name, default).strip().lower() not in (
        "0", "false", "no", "off")


def _round_or_none(v, ndigits: int = 6):
    """Round a diagnostic for JSON, or None when it is not finite.

    NaN is not valid JSON and a strict reader would reject the whole monitor
    file; the F0 diagnostics are absent on a price-only run.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, ndigits) if np.isfinite(f) else None


def _f0_fold_evidence(coef: dict, diag: dict) -> str:
    """The fold evidence behind the clean-F0 coefficients that serve.

    The served coefficients are ONE pooled fit over the whole decided
    history; ``bA_mean``/``bSI_mean`` come from expanding windows that start
    at ``MIN_TRAIN`` rows and are averaged with equal weight. The two can
    disagree hard, and the mean is the one that flatters: the 2026-12-06 NHL
    run served ``b_SI`` = 0.0000 while 40 of 97 folds put positive weight on
    the vendor, because the coefficient decays with history -- +0.103 in
    2023, +0.044 in 2024, 0.0000 in every 2025 and 2026 window -- and the
    unconstrained pooled fit lands at -0.564. Printing the row-weighted and
    last-fold numbers beside the mean is what stops "the folds earned weight"
    from being read as "the slate uses it".
    """
    scored = int(diag.get("folds_scored", 0))
    if coef.get("si_used"):
        si_bits = ("b_SI %+.4f served, %+.4f mean / %+.4f row-weighted / "
                   "%+.4f last fold, pinned in %d/%d fold(s)"
                   % (float(coef.get("bSI", 0.0)),
                      float(diag.get("bSI_mean", 0.0)),
                      float(diag.get("bSI_row_weighted", 0.0)),
                      float(diag.get("bSI_last_fold", 0.0)),
                      int(diag.get("si_pinned_folds", 0)), scored))
    else:
        si_bits = "no vendor term identified"
    return ("market offset folds: b_A %+.4f served, %+.4f mean / %+.4f "
            "row-weighted / %+.4f last fold, pinned in %d/%d fold(s); %s"
            % (float(coef.get("bA", 0.0)),
               float(diag.get("bA_mean", 0.0)),
               float(diag.get("bA_row_weighted", 0.0)),
               float(diag.get("bA_last_fold", 0.0)),
               int(diag.get("a_pinned_folds", 0)), scored, si_bits))


def _f0_serving_note(coef: dict) -> str | None:
    """Say it plainly when the served card IS the de-vigged price.

    Every coefficient on the non-negativity bound means ``apply`` returns
    ``sigmoid(m)`` -- the price -- on every priced game. That is a legitimate
    outcome of the form, but it cannot be read off "b_A +0.0000, b_SI
    +0.0000": the model and the vendor still ran and contributed nothing to
    the board. Returns None when any term carries weight.
    """
    b_a = float(coef.get("bA", 0.0) or 0.0)
    b_si = float(coef.get("bSI", 0.0) or 0.0)
    if b_a > 0.0 or (coef.get("si_used") and b_si > 0.0):
        return None
    terms = ("b_A and b_SI are both 0.0000" if coef.get("si_used")
             else "b_A is 0.0000 and no vendor term was identified")
    return ("market offset serving: %s, so the offset arm returns the "
            "de-vigged price unchanged on every priced game - this slate's "
            "moneyline carries no model or vendor weight" % terms)


def _si_prob_vector(game_df: pd.DataFrame, target: pd.DataFrame,
                    m_logit: np.ndarray) -> tuple[np.ndarray | None, float]:
    """SI model probability aligned to ``target``'s rows, plus its coverage.

    Clean F0 scores ``b_SI * (logit(p_si) - m)``, so a game with no vendor row
    must contribute exactly zero. Those rows are filled with the market's own
    probability (``sigmoid(m)``) instead of NaN: a NaN would make
    ``_usable_columns`` score the column on a finite subset and then poison the
    L-BFGS-B objective (which returns the zero vector), and on the slate it
    would publish a NaN card for an otherwise priced game.

    Returns ``(None, coverage)`` when the join is thinner than the floor, so
    the caller runs at b_SI = 0 for that run rather than on a bad series.
    """
    if _si_odds is None:
        return None, 0.0
    try:
        _g, _cov = _si_odds.attach_si_and_market(game_df, "nhl")
    except Exception as _exc:  # noqa: BLE001
        logger.warning("SI model: attach failed (%s) - clean F0 runs at "
                       "b_SI=0", _exc)
        return None, 0.0
    # copy=True: the merged Series can hand back a read-only view, and the
    # market fill below writes into the array in place.
    p = pd.to_numeric(
        target[["game_id"]].merge(_g[["game_id", "si_p_home"]],
                                  on="game_id", how="left")["si_p_home"],
        errors="coerce").to_numpy(dtype=float, copy=True)
    cov = float(np.isfinite(p).mean()) if len(p) else 0.0
    floor = float(os.environ.get("NHL_SI_MIN_COVERAGE", "0.90"))
    if cov < floor:
        logger.warning(
            "SI model: joined %.1f%% of rows, below the %.0f%% floor - clean "
            "F0 stays at b_SI=0 for this run (NHL_SI_MIN_COVERAGE accepts a "
            "thinner join)", 100.0 * cov, 100.0 * floor)
        return None, cov
    miss = ~np.isfinite(p)
    if miss.any():
        m = np.asarray(m_logit, dtype=float)
        p[miss] = 1.0 / (1.0 + np.exp(-np.clip(m[miss], -700.0, 700.0)))
    logger.info("SI model: attached to %d/%d row(s) (%.1f%%)",
                int(np.isfinite(p).sum() - int(miss.sum())), len(p), 100.0 * cov)
    return p, cov


def _library_stack() -> dict[str, str]:
    stack = {}
    for dist, key in (("scipy", "scipy"), ("scikit-learn", "sklearn"),
                      ("xgboost", "xgboost"), ("lightgbm", "lightgbm"),
                      ("pandas", "pandas"), ("numpy", "numpy")):
        try:
            stack[key] = importlib.metadata.version(dist)
        except Exception:  # noqa: BLE001
            stack[key] = "unknown"
    return stack


def _assert_offset_coverage(priced: int, total: int) -> None:
    """Fail the run when the production market-offset arm cannot be built.

    2026-11-16: the offset is the shipped arm, so thin coverage is not a
    thinner model — it is a different one. With no prices attached every row
    carries NaN ``market_logit``, ``binary_metrics`` drops every row, and the
    summary still reports ``status ok`` with ``n: 0``. That is a hollow run
    that looks healthy, so it must stop here rather than reach Phase 12.

    ``NHL_MARKET_OFFSET=0`` never calls this (arm A has no offset).
    ``NHL_MARKET_OFFSET_MIN_COVERAGE`` relaxes the floor for a deliberate
    scoped run.
    """
    coverage = priced / max(total, 1)
    floor = float(os.environ.get("NHL_MARKET_OFFSET_MIN_COVERAGE", "0.90"))
    if coverage >= floor:
        return
    raise RuntimeError(
        f"market offset coverage {priced}/{total} games "
        f"({100.0 * coverage:.1f}%) is below the {100.0 * floor:.0f}% floor: "
        "the production arm cannot be built. Check that "
        "market_offset.DEFAULT_HISTORY exists and is complete, point "
        "NHL_ODDS_HISTORY at the real file, or set "
        f"NHL_MARKET_OFFSET_MIN_COVERAGE below {100.0 * coverage:.1f} to "
        "accept the shortfall. NHL_MARKET_OFFSET=0 runs arm A instead."
    )


def main(argv: list[str] | None = None) -> int:
    # Run-log tee (2026-10-02, MLB/NFL parity — run_log_tee.py):
    # capture the whole Kaggle run into ONE rolling master file in
    # nhl-backend/data_delivery/. The end-of-run _sync_data_delivery
    # stages the complete delivery tree (git add -A), so the log rides
    # along like any artifact, and retention_policy protects the
    # dateless master name from the prune — the latest run's full log
    # is reviewable from a plain git pull. A run that dies before the
    # sync pushes just the log (crash delivery). Degrades to
    # console-only on failure. Installed before argparse so EVERYTHING
    # the run prints lands in the file.
    from run_log_tee import (
        install_crash_log_pusher,
        install_run_log_tee,
    )
    # Never tee during a test run (NBA 5673874c / MLB / NFL parity):
    # install opens the rolling log with "w", so a pytest run that reaches
    # main() would TRUNCATE the committed nhl_pipeline_run_log.txt at the
    # tee's own header — the only record of the latest production run.
    # PYTEST_CURRENT_TEST covers in-test calls, pytest being loaded covers
    # collection-time probes, and a production launch (Kaggle) has neither.
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        _log_path = None
    else:
        _log_path = install_run_log_tee(config.DATA_DELIVERY_DIR)
    # Same hardcoded coordinates _sync_data_delivery pushes to.
    install_crash_log_pusher(
        _log_path, "andrewkemmer", "sports_prediction_model")

    ap = argparse.ArgumentParser(description="NHL production master pipeline")
    ap.add_argument("--skip-pull", action="store_true",
                    help="use cached NHL API pulls (no network)")
    ap.add_argument("--out-dir", default=None,
                    help="override artifact output directory")
    args = ap.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out_dir) if args.out_dir else config.DATA_DELIVERY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Configuration ──────────────────────────────────────────────
    _banner("PHASE 1", "configuration (date window, repull, library stack)")
    run_date = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    date_c = run_date.replace("-", "")

    full_repull = _env_flag("NHL_FULL_REPULL")
    start_date = _env_date("NHL_START_DATE", "NHL_START_SEASON", "2023-10-10")
    end_date, window_end = _env_end_bounds()
    # The guard runs inside _env_end_bounds (before the logger call here,
    # but AFTER install_run_log_tee above), so re-announcing through the
    # logger is what lands the extension in the pushed run log — a reader
    # sees why the window no longer matches the notebook's pin.
    _pinned_end = (os.environ.get("NHL_END_DATE")
                   or os.environ.get("NHL_END_SEASON") or "").strip()
    if _pinned_end and not (_pinned_end.isdigit() and len(_pinned_end) == 4) \
            and _pinned_end != end_date:
        logger.warning(
            "NHL end-date pin %s is stale (before today) — extended to %s so "
            "the daily slate and retention anchor cannot freeze; re-date the "
            "notebook pin (or unset it) for a past-window backfill",
            _pinned_end, end_date)
    if start_date > window_end:
        raise SystemExit(f"invalid date window: {start_date} > {window_end}")
    seasons = list(range(int(start_date[:4]), int(end_date[:4]) + 1))
    logger.info("NHL API date window: %s..%s (seasons %d..%d)",
                start_date, window_end, seasons[0], seasons[-1])
    if full_repull:
        ingestion.clear_cache()
        logger.info("NHL_FULL_REPULL=1 — NHL API cache cleared for full rebuild")
    logger.info("library stack: %s", json.dumps(_library_stack()))
    config_meta = {
        "feature_set_version": config.FEATURE_SET_VERSION,
        "warmup_days": config.WARMUP_DAYS,
        "first_season": config.NHL_FIRST_SEASON,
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
        "library_stack": _library_stack(),
        "run_line_model": {
            "home_model": "lightgbm_poisson",
            "away_model": "lightgbm_poisson",
            "distribution": "two_sided_asymmetric_gaussian_split_skew",
            "simulation": "monte_carlo",
            "mc_draws": dist_mod.MC_DRAWS,
            "feature_contract": "binary_moneyline",
            "feature_columns": list(config.active_moneyline_feature_cols()),
        },
        "random_seed": config.RANDOM_SEED,
        "market_independence": True,
    }

    # ── 2. Eligible game ingestion ────────────────────────────────────────
    _banner("PHASE 2", "official NHL API ingestion")
    # Build the per-day date span per configured season (Sep 1 .. Jul 15),
    # then union the bounded operational serving tail.  ``season_dates``
    # starts Sep 1 (2026-10-07 run review): the old Oct 1 start silently
    # skipped the 2026-09-29/30 regular-season slate — the 8 games never
    # entered the frame, so entering records and trailing features for the
    # Oct 1+ games of those 14 clubs were computed as season debuts (and
    # the serving-tail union below could not cover them: on an Oct 7 run
    # ``max(start_date, run_date)`` is Oct 7 itself). The gameType filter
    # in ``eligible_games`` drops preseason rows from the same stretch.
    dates: set[str] = set()
    for season in seasons:
        dates.update(ingestion.season_dates(season))
    serving_start = max(pd.Timestamp(start_date), pd.Timestamp(run_date))
    serving_end = pd.Timestamp(window_end)
    if serving_start <= serving_end:
        dates.update(pd.date_range(serving_start, serving_end, freq="D")
                     .strftime("%Y-%m-%d"))
    dates = sorted(dates)
    # Never request a date the window filter below will discard anyway. A run
    # builds season spans for every season in range, so a September run also
    # asks for the whole not-yet-started season (288 dates today). Those pages
    # carry the published but UNPLAYED schedule, so their games have null
    # scores, never reach decided_all, and are dropped by the gameday <=
    # window_end filter regardless — the clip is provably behaviour-preserving
    # and saves a round trip per day, growing with every season. The real cost
    # of that span is invisible in the log, which is what made the cold-cache
    # pull below read as a hang.
    horizon = pd.Timestamp(window_end)
    requested = len(dates)
    dates = [d for d in dates if pd.Timestamp(d) <= horizon]
    if len(dates) < requested:
        logger.info("score-date span clipped to the %s window: %d dates "
                    "(dropped %d dates the window would discard anyway)",
                    window_end, len(dates), requested - len(dates))
    schedule = ingestion.load_score_dates(dates, use_cache=args.skip_pull and not full_repull)
    schedule = ingestion.eligible_games(schedule)
    schedule["gameday"] = pd.to_datetime(schedule["game_date"], errors="coerce")
    schedule = schedule[
        (schedule["gameday"] >= pd.Timestamp(start_date))
        & (schedule["gameday"] <= pd.Timestamp(window_end))].copy()
    logger.info("schedule rows (date window): %d", len(schedule))

    decided_all = schedule[schedule["home_score"].notna()
                           & schedule["away_score"].notna()].copy()
    core = decided_all[pd.to_numeric(decided_all["season"]) >= config.OOF_FIRST_SEASON]
    logger.info("decided games: core (OOF population) %d", len(core))

    # ── 2b. Market price history (Option A, 2026-11-16) ───────────────────
    # The offset's training input is maintained by the run itself: no separate
    # scraper job. The refresh merges onto the committed CSV (a Kaggle clone
    # has no per-match cache), adds ids missing from the file and re-prices
    # only the games still inside their pre-game window. It never raises —
    # a run with a one-run-stale history is late, not broken.
    if args.skip_pull:
        logger.info("odds history: skipped (--skip-pull: no network)")
    elif os.environ.get("NHL_ODDS_REFRESH", "1").strip().lower() in (
            "0", "false", "no", "off"):
        logger.info("odds history: skipped (NHL_ODDS_REFRESH=0)")
    else:
        try:
            import odds_history as _odds_hist
            _oh = _odds_hist.refresh()
            if _oh.get("ok"):
                logger.info("odds history: %d rows (+%d new, %d moved) "
                            "from %d price request(s) in %.1fs",
                            _oh["rows"], _oh["added"], _oh["updated"],
                            _oh["fetched"], _oh["elapsed"])
            else:
                logger.warning("odds history: refresh no-op (%s)",
                               _oh.get("skipped") or "unknown")
        except Exception as _oh_exc:  # noqa: BLE001
            logger.warning("odds history: refresh failed, continuing with the "
                           "committed file: %s", _oh_exc)

    # ── 2c. Stats Insider model series (2026-12-04) ───────────────────────
    # The clean F0 offset's second feature, maintained by the run exactly as
    # the price history above is: one /pre GET per match the sidecar is
    # missing or behind, clocked by the market history's own stamps, so the
    # closing model odds land in the same ingestion as the closing market
    # odds. Never raises -- a one-run-stale series is late, not broken.
    if not _env_on("NHL_SI_MODEL"):
        logger.info("SI model: disabled (NHL_SI_MODEL=0); clean F0 runs at "
                    "b_SI=0")
    elif args.skip_pull:
        logger.info("SI model: skipped (--skip-pull: no network)")
    elif not _env_on("NHL_SI_REFRESH"):
        logger.info("SI model: refresh skipped (NHL_SI_REFRESH=0)")
    elif _si_odds is None:
        logger.warning("SI model: si_model_odds is not importable; clean F0 "
                       "runs at b_SI=0")
    else:
        try:
            _si_sum = _si_odds.refresh_from_base("nhl")
            logger.info("SI model: %d row(s) in the sidecar (+%d new, %d "
                        "moved) from %d fetch(es) over %d target(s)",
                        _si_sum.get("side_rows", 0), _si_sum.get("added", 0),
                        _si_sum.get("updated", 0), _si_sum.get("fetched", 0),
                        _si_sum.get("targets", 0))
        except Exception as _si_exc:  # noqa: BLE001
            logger.warning("SI model: refresh failed, continuing with the "
                           "committed sidecar: %s", _si_exc)
    # Materialise the series onto the history file's own columns (no network):
    # the price refresh appends rows with those columns blank, and the file is
    # what the analysis/parquet view reads.
    if _env_on("NHL_SI_MODEL") and _si_odds is not None:
        try:
            _sy = _si_odds.sync_from_sidecar("nhl")
            logger.info("SI model: history file carries the series on %d "
                        "row(s) (%d updated, %d newly filled)", _sy["rows"],
                        _sy["updated"], _sy["new"])
        except Exception as _sy_exc:  # noqa: BLE001
            logger.warning("SI model: history sync failed: %s", _sy_exc)

    # ── 3. Point-in-time features ─────────────────────────────────────────
    _banner("PHASE 3", "point-in-time feature engine")
    # Pregame-channel refresh (availability + PIT-confirmed starting
    # goalies). Phase 3 replays the frozen ``nhl_pregame_availability_*``
    # parquets verbatim, so without this step a FULL_REPULL rebuild
    # refetches scores/boxscores/MoneyPuck yet serves identical pre-game
    # evidence — channel-backed logic then applies to zero training games
    # (verified 2026-10-24: 4 confirmation rows, both in the serving slate,
    # 0 of 4165 OOF games). The training set must not depend on a static
    # designation archive, so the refresh fully re-populates on FULL_REPULL
    # (every game re-resolved, artifacts + attempted ledger replaced) and
    # otherwise tops off the whole window incrementally: every game missing
    # from the frozen artifacts is attempted, minus already-frozen games
    # and already-attempted games settled >=2 days past (their articles are
    # final — re-crawling them burns fetches on a throttling source for no
    # gain). Recent attempts are retried, which keeps tonight's
    # confirmations fresh without a manual backfill. --skip-pull implies no
    # network anywhere, so it skips too; any failure degrades to replaying
    # the frozen channel, never a crash.
    if not args.skip_pull:
        try:
            from pit_availability import backfill as _pregame_backfill
            from pit_availability import refresh_scope as _refresh_scope
            from pit_availability import load_pregame_attempted as _load_att
            from pit_availability import load_pregame_events as _load_prev
            import requests as _requests
            try:
                _prev = _load_prev()
                _frozen_ids = (set(_prev["game_id"].astype(str))
                               if _prev is not None and len(_prev)
                               and "game_id" in _prev.columns else set())
            except Exception:  # noqa: BLE001
                _frozen_ids = set()
            try:
                _attempted_ids = set(_load_att())
            except Exception:  # noqa: BLE001
                _attempted_ids = set()
            _scope = _refresh_scope(schedule, run_date, window_end,
                                    full_repull,
                                    skip_ids=_frozen_ids,
                                    attempted_ids=_attempted_ids)
            if len(_scope):
                _sess = _requests.Session()
                _sess.headers.update(
                    {"User-Agent": "Mozilla/5.0 (compatible; NHL-PIT-backfill)"})
                try:
                    _rate = float(os.environ.get(
                        "NHL_PREGAME_RATE_LIMIT_SEC", "0.5") or 0.5)
                except (TypeError, ValueError):
                    _rate = 0.5
                _cov = _pregame_backfill(
                    [dict(r) for r in _scope.to_dict("records")],
                    _sess, write_artifact=True, resume=True,
                    fresh=full_repull,
                    rate_limit_seconds=_rate)
                try:
                    _n_cov = len(_cov)
                    _n_ev = int((_cov["coverage"] != "NO_EVIDENCE").sum()) \
                        if "coverage" in _cov.columns else -1
                except Exception:  # noqa: BLE001
                    _n_cov, _n_ev = -1, -1
                if full_repull:
                    logger.info("pregame refresh (FULL REPOPULATE): %d game(s) "
                                "re-resolved, %d report(s) (%d with evidence) — "
                                "artifacts replaced",
                                len(_scope), _n_cov, _n_ev)
                else:
                    logger.info("pregame refresh (incremental top-off): %d "
                                "game(s) due (%d frozen + %d settled-attempted "
                                "skipped), %d report(s) (%d with evidence)",
                                len(_scope), len(_frozen_ids),
                                len(_attempted_ids), _n_cov, _n_ev)
            else:
                logger.info("pregame refresh: nothing due in scope "
                            "(%d frozen, %d attempted)",
                            len(_frozen_ids), len(_attempted_ids))
        except Exception as exc:  # noqa: BLE001
            logger.warning("pregame refresh failed (frozen channel replayed): %s",
                           exc)
    else:
        logger.info("pregame refresh skipped (--skip-pull: no network)")
    # Leave-ledger reconciliation (2026-10-25): the curated ledger is the
    # durable record; the pre-game channel's explicit personal/leave rows are
    # the only automatic historical evidence in the tree. Fold them in on
    # every run — after the refresh above, so a FULL_REPULL rebuild sees the
    # freshly replaced artifact — and keep the curated rows verbatim. This
    # never fails the run: a failed sync leaves the existing ledger in place
    # and is logged.
    try:
        _leave_sync = ingestion.sync_leave_events_from_pregame()
        if _leave_sync.get("error"):
            logger.warning(
                "leave-ledger sync failed (%s); the existing ledger is used",
                _leave_sync.get("error"))
        else:
            logger.info(
                "leave-ledger sync: %d pre-game personal row(s) -> %d leave "
                "group(s), %d auto event(s) added, %d curated row(s) kept, "
                "%d total event(s)",
                _leave_sync.get("pregame_personal_events", 0),
                _leave_sync.get("auto_groups", 0),
                _leave_sync.get("auto_events_added", 0),
                _leave_sync.get("curated_preserved", 0),
                _leave_sync.get("total_events", 0))
    except Exception as exc:  # noqa: BLE001 - availability must not abort a run
        logger.warning("leave-ledger sync failed (%s); the existing ledger is "
                       "used", exc)
    decided_ids = decided_all["game_id"].astype(str).tolist()
    # The gameday mapping only groups the pull into 60-day windows for
    # progress reporting (MLB's _chunked_statcast shape); load_boxscores
    # restores the caller's id order, so the frame is unchanged by it.
    gameday_by_id = dict(zip(decided_all["game_id"].astype(str),
                             pd.to_datetime(decided_all["gameday"], errors="coerce")))
    boxscores = ingestion.load_boxscores(
        decided_ids, use_cache=args.skip_pull and not full_repull,
        gameday_by_id=gameday_by_id)
    logger.info("boxscore rows: %d", len(boxscores))
    # Build the ratings + combined exclusions ONCE (2026-10-26 run-log
    # review): Phase 11 rebuilt all of this from scratch ~30 min later
    # (~180s: MoneyPuck re-download, 1.57M-row ratings rebuild, three
    # channel replays) on byte-identical inputs — the boxscores, caches and
    # frozen channel artifacts do not move between the two builds. Reusing
    # the same objects also keeps the slate pool consistent with the
    # training pool it serves beside (a mid-run MoneyPuck refresh would
    # otherwise rate the slate on games the training frame never saw).
    _pool_ratings = feat_mod._load_player_ratings()
    _pool_excl, _pool_excl_sources = feat_mod._combined_exclusions(
        _pool_ratings)
    game_df = feat_mod.build_game_features(
        decided_all, boxscores, player_ratings=_pool_ratings,
        stints=_pool_excl, stints_sources=_pool_excl_sources)
    # Canonical (date_col, game_id) order: the one order every fold index is
    # valid for. See folds.canonical_sort for why a single-column sort is not
    # enough — fold labels are positional and the tree members are
    # row-order sensitive under a fixed seed.
    game_df = folds_mod.canonical_sort(game_df, "gameday")
    logger.info("feature frame: %d decided games, %d columns",
                len(game_df), game_df.shape[1])
    cov = feat_mod.feature_coverage_report(game_df)
    logger.info("feature coverage:\n%s", cov.to_string(index=False))

    # Apply only an explicitly adopted RFE state. Ordinary runs retain the
    # full production list; a trial never changes serving width.
    try:
        from feature_selection import apply_adopted_subset
        logger.info("feature subset: %s", apply_adopted_subset(list(game_df.columns)))
    except Exception as exc:
        logger.warning("feature-selection state ignored: %s", exc)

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
            "Check eligible-game ingestion and the 30-day warm-up geometry.")
    # Warm-up gate: the first validation window must start at least
    # WARMUP_DAYS after the first game date (the MLB-style warm-up contract).
    first_game_date = pd.to_datetime(game_df["gameday"]).min().normalize()
    if fold_list[0].val_start < first_game_date + pd.Timedelta(days=config.WARMUP_DAYS):
        raise RuntimeError(
            f"fold geometry violation: first validation start "
            f"{fold_list[0].val_start.date()} is within the "
            f"{config.WARMUP_DAYS}-day warm-up (first game "
            f"{first_game_date.date()})")
    first_val_season = pd.to_numeric(
        game_df.loc[fold_list[0].val_idx, "season"]).min() if fold_list else None
    if first_val_season != config.OOF_FIRST_SEASON:
        raise RuntimeError(
            f"fold geometry violation: first validation season {first_val_season} "
            f"!= OOF_FIRST_SEASON {config.OOF_FIRST_SEASON}")
    gd_dates = pd.to_datetime(game_df["gameday"])
    # Logged, not printed. This block is the run's central PIT claim - the
    # fold geometry every later phase rests on - and it was the only phase
    # output that carried no timestamp AND did not flush. Its position in a
    # captured run was a side effect of the logger call below flushing the
    # shared stdout buffer, not of the block itself: stdout is block-buffered
    # on a pipe (exactly the Kaggle subprocess), so these lines surface when
    # something ELSE happens to flush. `logging` writes to stdout too (see the
    # module header's one-stream rule) and its handler flushes every record,
    # so a single record here is both timestamped and self-flushing.
    #
    # The last window also names its ordinal next to its id. "fold 45" beside
    # Phase 5's "fold 46/46" reads as a contradiction unless you already know
    # one is a 0-based id and the other a count.
    logger.info("fold geometry:\n%s", "\n".join([
        f"  eligible settled games : {len(game_df)}",
        f"  game date range        : {gd_dates.min().date()} .. "
        f"{gd_dates.max().date()}",
        f"  warm-up                : {config.WARMUP_DAYS} days (MLB-style; "
        f"first OOF validation {fold_list[0].val_start.date()})",
        f"  last OOF validation    : {fold_list[-1].val_end.date()} "
        f"(last of {len(fold_list)} windows, fold_id {fold_list[-1].fold_id}, "
        f"n_val={len(fold_list[-1].val_idx)})",
        f"  validation windows     : {len(fold_list)} "
        f"(7-observed-date, non-overlapping, expanding training)",
        f"  training observations  : {fold_info['min_train']} (first) .. "
        f"{fold_info['max_train']} (last)",
        f"  validation observations: {fold_info['total_val_games']}",
    ]))
    # Fresh-clone safety (2026-10-01 03:35 Kaggle run): this write happens
    # in Phase 4, BEFORE the Phase 13 block that mkdirs the diagnostics dir.
    # run_diagnostics/ is deliberately gitignored (retention audit), so a
    # fresh clone does not have it and to_csv fails with "Cannot save file
    # into a non-existent directory" — mid-run, after the full refetch.
    config.RUN_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    fold_tbl.to_csv(config.RUN_DIAGNOSTICS_DIR / "nhl_fold_table.csv",
                    index=False)
    # The four oof_* blocks are computed only AFTER Phase 5's walk-forward
    # (fold_info.update(_oof_blocks(...)) below); the setdefaults above
    # exist so later readers always find the keys. Logging them HERE
    # printed {"n": 0, "sufficient": false} four times — reading as
    # "no OOF population" on a run that published 2,635 scored rows
    # (2026-10-06 log review). Log the geometry now; the real blocks are
    # logged where they are computed.
    logger.info("folds: %s (oof_* blocks: computed after Phase 5)",
                json.dumps({k: v for k, v in fold_info.items()
                            if k not in _OOF_BLOCK_KEYS}))

    # Disclosure (2026-09-30): windows whose validation population falls under
    # MIN_VAL_FOLD_GAMES are RETAINED, not skipped — the old skip silently
    # removed the playoff and season-ramp stretches from the OOF population
    # (366 of 2795 core games trained on but never validated). What cannot
    # happen is the OLD silent drop: the disclosure logged ONCE at fold
    # generation (folds.make_folds, bounded sample — 2026-10-05 run-log
    # review found this block re-logging the same verdict a second time,
    # lines 7003/7014 of nhl_pipeline_run_log.txt, the first an 840-char
    # full join of all 14 windows) and the reach gate below turn a
    # shrinking population into a loud one.
    reach = (fold_info["total_val_games"] / len(game_df)
             if len(game_df) else 0.0)
    logger.info("OOF reach: %d of %d eligible games validated (%.1f%%)",
                fold_info["total_val_games"], len(game_df), 100.0 * reach)
    if reach < 0.90:
        raise RuntimeError(
            f"OOF reach gate failed: only {fold_info['total_val_games']} of "
            f"{len(game_df)} eligible games were OOF-validated ({100*reach:.1f}% "
            f"< 90%). A walk-forward that skips windows hands the metrics a "
            "population that excludes exactly the games it serves.")

    # ── 5. Moneyline OOF ──────────────────────────────────────────────────
    _banner("PHASE 5", "moneyline walk-forward OOF")
    # Arm E (2026-11-15): de-vigged TAB market probability as the training
    # baseline. Same folds/features/members; only the fit baseline changes.
    # ADOPTED as the production default: the offset arm is what serves.
    # NHL_MARKET_OFFSET=0 restores arm A for a controlled comparison.
    _offset_col = None
    # Shipped FORM of the offset (adopted 2026-12-04). "clean" is the
    # market-anchored stack (market_offset_f0): the price enters at exactly 1
    # with no intercept, so the coefficients can only respond to
    # model-market disagreement. "raw" restores the pre-adoption raw-logit
    # stack for a controlled comparison without a deploy.
    _offset_form = (os.environ.get("NHL_OFFSET_FORM", "clean").strip().lower()
                    or "clean")
    _offset_env = os.environ.get("NHL_MARKET_OFFSET", "1").strip().lower()
    if _offset_env not in ("0", "false", "no", "off"):
        game_df = _market.attach(game_df)
        _priced = int(game_df["market_p_home"].notna().sum())
        logger.info("market offset: TAB price attached to %d/%d games (%.1f%%)",
                    _priced, len(game_df),
                    100.0 * _priced / max(len(game_df), 1))
        # Coverage is a reporting signal, never a substitution: thin price
        # coverage leaves the unpriced games at NaN (the same contract a
        # single missing price follows) instead of silently swapping in the
        # no-offset arm, which would publish a different model under the same
        # name. The arm stays on for the games that do carry a price.
        _offset_col = "market_logit"
        # Gate, not a warning (2026-11-16): the offset is what serves, so a
        # run whose prices did not attach must fail loudly here instead of
        # publishing an all-NaN arm that reports n=0 and status ok.
        _assert_offset_coverage(_priced, len(game_df))
    if os.environ.get("NHL_DUMP_FEATURES"):
        _dump = config.RUN_DIAGNOSTICS_DIR / "nhl_feature_frame.parquet"
        game_df.to_parquet(_dump, index=False)
        logger.info("feature frame dumped: %s (%d rows, %d cols)",
                    _dump, len(game_df), game_df.shape[1])
    ml = ml_mod.walk_forward_oof(game_df, fold_list=fold_list,
                                 offset_col=_offset_col)
    oof_ml = ml["oof"]
    weights = ml["member_weights"]
    # Adopted serving arm (2026-11-15): the offset blend IS production. Swap
    # the shipped series so calibration, headline metrics, daily rows,
    # monitoring and the markets artifact all describe the model that serves;
    # arm A is preserved beside it as *_nomarket for the controlled contrast.
    f0_coef = None
    if _offset_col:
        _swap = ([("p_ensemble", "p_ensemble_off_earned")]
                 + [(f"p_{n}", f"p_{n}_off") for n in config.ENSEMBLE_MEMBERS]
                 + [(f"weight_{n}", f"weight_off_{n}")
                    for n in config.ENSEMBLE_MEMBERS])
        for _dst, _src in _swap:
            if _src in oof_ml.columns:
                if f"{_dst}_nomarket" not in oof_ml.columns:
                    oof_ml[f"{_dst}_nomarket"] = oof_ml[_dst]
                oof_ml[_dst] = oof_ml[_src]
        weights = ml.get("offset_member_weights") or weights
        # Distillation teacher capture (Stage 1 output): the offset arm's
        # causal-earned blend BEFORE the clean-F0 overwrite below. This is
        # p_teacher_oof for the Stage-2 student targets. Captured RAW here;
        # the backtest also reports a prequential-Platt variant so small
        # early folds cannot hide Platt noise inside the targets.
        if "p_ensemble_off_earned" in oof_ml.columns:
            oof_ml["p_teacher_oof"] = oof_ml["p_ensemble_off_earned"]
        logger.info("serving arm: market offset (weights %s; arm A kept as "
                    "*_nomarket)", json.dumps({k: round(v, 3)
                                               for k, v in weights.items()}))
        # ── Clean F0 (adopted 2026-12-04) ────────────────────────────────
        # Re-weight the blend against the price with the market's coefficient
        # held at exactly 1 and NO intercept. The raw-logit stack this
        # replaces carried an effective market coefficient of (1+b1+b2) = 1.10
        # on this data, which manufactured a >=1% edge on 60% of the slate
        # from model-market agreement alone. Fold 0 and any fold with less
        # than MIN_TRAIN usable rows publish the price unchanged.
        if _offset_form != "raw":
            _mk = (game_df[["game_id", "market_p_home"]]
                   .drop_duplicates("game_id"))
            _pm = pd.to_numeric(
                oof_ml[["game_id"]].merge(_mk, on="game_id", how="left")
                ["market_p_home"], errors="coerce").to_numpy(float)
            _cov = float(np.isfinite(_pm).mean()) if len(_pm) else 0.0
            if _cov < 0.5:
                # A dtype/join mismatch here would otherwise fit the stack on
                # an all-NaN price column and silently publish p = market.
                raise RuntimeError(
                    f"clean F0: market join coverage {_cov:.1%} is below 50% "
                    "- refusing to fit the offset on unjoined prices")
            # SI model series: the second F0 feature. Absent, thin or
            # switched off, clean F0 degrades to D0 (b_SI = 0) -- never to a
            # NaN vector, and never to a filled-in 50%.
            _psi, _si_cov = (_si_prob_vector(game_df, oof_ml, _pm)
                             if _env_on("NHL_SI_MODEL") else (None, 0.0))
            _p_f0, _f0_diag = _f0_mod.walk_forward(
                oof_ml["fold_id"].to_numpy(),
                oof_ml["home_win"].to_numpy(float),
                oof_ml["p_ensemble"].to_numpy(float), _pm,
                p_si=_psi)
            oof_ml["p_ensemble_raw_offset"] = oof_ml["p_ensemble"]
            oof_ml["p_ensemble"] = _p_f0
            f0_coef = _f0_mod.final_coefficients(
                oof_ml["home_win"].to_numpy(float),
                oof_ml["p_ensemble_raw_offset"].to_numpy(float), _pm,
                p_si=_psi)
            if isinstance(fold_info, dict):
                fold_info["market_offset_f0"] = {
                    "form": "clean_f0", **f0_coef,
                    "folds_scored": _f0_diag["folds_scored"],
                    "fallback_folds": _f0_diag["fallback_folds"],
                    "bA_mean": _f0_diag["bA_mean"],
                    "bSI_mean": _f0_diag["bSI_mean"],
                    "si_coverage": round(float(_si_cov), 4),
                    # The served coefficient is a pooled fit; these say how
                    # far the fold population that produced the mean
                    # actually sits from it (NHL 2026-12-06: +0.0411 mean,
                    # +0.0401 weighted, +0.0000 last fold, -0.564
                    # unconstrained pooled).
                    "bA_row_weighted": round(float(
                        _f0_diag.get("bA_row_weighted", 0.0)), 6),
                    "bA_last_fold": round(float(
                        _f0_diag.get("bA_last_fold", 0.0)), 6),
                    "bSI_row_weighted": round(float(
                        _f0_diag.get("bSI_row_weighted", 0.0)), 6),
                    "bSI_last_fold": round(float(
                        _f0_diag.get("bSI_last_fold", 0.0)), 6),
                    "si_folds_earning": int(
                        _f0_diag.get("si_folds_earning", 0)),
                    "served_card_is_price": bool(
                        f0_coef["bA"] <= 0.0
                        and (not f0_coef.get("si_used")
                             or f0_coef["bSI"] <= 0.0)),
                    # Vendor scale against the price (1.0 = same spread)
                    # and the folds where b_SI sat on the non-negativity
                    # bound (2026-12-04 review).
                    "si_scale": round(float(_f0_diag.get("si_scale_mean", 1.0)), 4),
                    "si_pinned_folds": int(_f0_diag.get("si_pinned_folds", 0)),
                    "a_scale": round(float(_f0_diag.get("a_level_mean", 1.0)), 4),
                    "a_pinned_folds": int(_f0_diag.get("a_pinned_folds", 0)),
                    "card_logloss": (_round_or_none(_f0_diag.get("card_logloss"))),
                    "price_logloss": (_round_or_none(_f0_diag.get("price_logloss"))),
                    "vs_price": _round_or_none(_f0_diag.get("vs_price")),
                }
            # The card has to earn its place against its own null: the price.
            # (2026-12-04 NBA run: card 0.58491 vs price 0.58233, both
            # coefficients negative -- nothing in the log said so.)
            if np.isfinite(_f0_diag.get("vs_price", np.nan)) and _f0_diag["vs_price"] > 0:
                logger.warning(
                    "clean F0: the walk-forward card is WORSE than the price "
                    "on its own OOF (logloss %.5f vs %.5f, %+.5f) - the "
                    "folds' disagreement weight does not pay for itself; the "
                    "slate is served by the pooled fit (b_A %+.4f, b_SI %+.4f), "
                    "not by the fold mean",
                    _f0_diag["card_logloss"], _f0_diag["price_logloss"],
                    _f0_diag["vs_price"], f0_coef["bA"], f0_coef["bSI"])
            logger.info(
                "market offset form: clean F0 (b_A %+.4f%s, b_SI %+.4f%s, "
                "%d folds scored, %d fell back to the price; SI joined "
                "%.1f%%, SI scale %.3f; OOF card %.5f vs price %.5f (%+.5f); "
                "raw stack kept as p_ensemble_raw_offset)",
                f0_coef["bA"],
                # Why the bound was hit is the FOLDS line's job, below. This
                # line used to say "anti-predicts" for both terms, which the
                # 2026-12-06 runs contradicted on the vendor side: 40 of 97
                # NHL folds put positive weight on SI while the pooled fit
                # served zero. State the mechanism, not the inference.
                " pinned at 0 (the non-negativity bound)"
                if f0_coef["bA"] <= 0.0 else "",
                f0_coef["bSI"],
                " pinned at 0 (the non-negativity bound)"
                if f0_coef.get("si_used") and f0_coef["bSI"] <= 0.0
                else ("" if f0_coef.get("si_used") else " (not identified)"),
                _f0_diag["folds_scored"], len(_f0_diag["fallback_folds"]),
                100.0 * _si_cov,
                float(_f0_diag.get("si_scale_mean", 1.0)),
                float(_f0_diag.get("card_logloss", float("nan"))),
                float(_f0_diag.get("price_logloss", float("nan"))),
                float(_f0_diag.get("vs_price", float("nan"))))
            # The line above reports the SERVED coefficients but the fold
            # counts that explain them; this one puts the two side by side,
            # and the next says the consequence when every term is pinned.
            logger.info("%s", _f0_fold_evidence(f0_coef, _f0_diag))
            _f0_note = _f0_serving_note(f0_coef)
            if _f0_note:
                logger.info("%s", _f0_note)
        else:
            f0_coef = None
            logger.info("market offset form: raw logit stack (NHL_OFFSET_FORM=raw)")
    # Phase 4's geometry table cannot contain budgets/weights until the walk
    # has earned them. Enrich the SAME diagnostic file after Phase 5.
    learned_cols = [c for c in ml["fold_table"].columns
                    if c == "xgb_rounds" or c.startswith("weight_")]
    fold_tbl = fold_tbl.merge(ml["fold_table"][["fold_id", *learned_cols]],
                              on="fold_id", how="left", validate="one_to_one")
    fold_tbl.to_csv(config.RUN_DIAGNOSTICS_DIR / "nhl_fold_table.csv", index=False)
    logger.info("moneyline OOF rows: %d; adaptive weights: %s",
                len(oof_ml), json.dumps({k: round(v, 3) for k, v in weights.items()}))

    # ── Distillation backtest (flag-gated, default OFF) ───────────────────
    # NHL_DISTILL=1 runs the Stage-2 student walks on the captured teacher
    # OOF and grades every arm against HARD outcomes on the same folds.
    # The student may serve only when the gate passes (best student beats
    # arm A on logloss pooled AND on the last season, ECE within +0.005).
    # Default off changes nothing: production serves exactly as before.
    _distill_on = _env_flag("NHL_DISTILL")
    _distill_alphas: list[float] = []
    _distill_pass = False
    _distill_alpha_best: float | None = None
    _student_final_models = None
    _student_weights = None
    if _distill_on and "p_teacher_oof" in oof_ml.columns:
        try:
            _distill_alphas = [float(v) for v in os.environ.get(
                "NHL_DISTILL_ALPHAS", "").split(",") if v.strip()]
        except ValueError:
            _distill_alphas = []
        if not _distill_alphas:
            _distill_alphas = list(getattr(config, "DISTILL_ALPHAS",
                                           [0.0, 0.85, 0.9, 0.95, 1.0]))
        _teacher_by_game = (oof_ml.drop_duplicates("game_id")
                            .set_index("game_id")["p_teacher_oof"])
        _grading_mask = (oof_ml["grades_pooled"].astype(bool).to_numpy()
                         if "grades_pooled" in oof_ml
                         else np.ones(len(oof_ml), dtype=bool))
        _y_hard = oof_ml["home_win"].to_numpy(float)
        _last_season = (oof_ml["season"].max()
                        if "season" in oof_ml else None)
        _last_mask = ((oof_ml["season"].to_numpy() == _last_season)
                      if _last_season is not None
                      else np.zeros(len(oof_ml), dtype=bool))
        def _arm_metrics(p_series, mask):
            m = eval_mod.binary_metrics(
                np.asarray(p_series, dtype=float)[mask], _y_hard[mask])
            return {k: _round_or_none(m.get(k)) for k in
                    ("n", "logloss", "brier", "ece", "auc")}
        def _preq_platt(p_raw):
            """Teacher with prequential Platt (prior folds only) — the
            Platt-variant teacher the backtest must also grade."""
            p_raw = np.asarray(p_raw, dtype=float)
            out = p_raw.copy()
            fids = oof_ml["fold_id"].to_numpy()
            for fid in np.unique(fids):
                prior = (fids < fid) & _grading_mask & np.isfinite(p_raw)
                if prior.sum() < 2:
                    continue
                cal, _rec = ml_mod.gated_calibrator(
                    p_raw[prior], _y_hard[prior])
                if cal is not None:
                    here = fids == fid
                    out[here] = ml_mod.moneyline_apply(p_raw[here], cal)
            return out
        _p_teacher_raw = oof_ml["p_teacher_oof"].to_numpy(float)
        _p_teacher_platt = _preq_platt(_p_teacher_raw)
        _arms: dict = {
            "incumbent": _arm_metrics(
                oof_ml.get("p_ensemble_nomarket", oof_ml["p_ensemble"])
                .to_numpy(float) if "p_ensemble_nomarket" in oof_ml
                else oof_ml["p_ensemble"].to_numpy(float), _grading_mask),
            "teacher_raw": _arm_metrics(_p_teacher_raw, _grading_mask),
            "teacher_platt": _arm_metrics(_p_teacher_platt, _grading_mask),
        }
        # The teacher arms must be visible in the log, not only in the JSON:
        # teacher_platt degenerates to teacher_raw when the prequential
        # calibrator is gated out on every fold, and that must be stated.
        logger.info("distillation teacher arms (pooled): incumbent %s | "
                    "teacher_raw %s | teacher_platt %s",
                    _arms["incumbent"], _arms["teacher_raw"],
                    _arms["teacher_platt"])
        if _arms["teacher_platt"] == _arms["teacher_raw"]:
            logger.info("distillation teacher_platt equals teacher_raw — the "
                        "prequential Platt calibrator was gated out on every "
                        "fold, so no fold carried a fitted map")
        _inc_ll = _arms["incumbent"]["logloss"]
        _inc_ece = _arms["incumbent"]["ece"]
        _inc_last_ll = None
        if _inc_ll is not None and _last_mask.any():
            _p_inc = (oof_ml["p_ensemble_nomarket"].to_numpy(float)
                      if "p_ensemble_nomarket" in oof_ml
                      else oof_ml["p_ensemble"].to_numpy(float))
            _inc_last_ll = _arm_metrics(_p_inc, _last_mask)["logloss"]
        _student_rows: dict = {}
        _best = None  # (logloss, alpha, result, pooled, last)
        _plumbing_alpha0_max_dev = None
        _p_inc_full = (oof_ml["p_ensemble_nomarket"].to_numpy(float)
                       if "p_ensemble_nomarket" in oof_ml
                       else oof_ml["p_ensemble"].to_numpy(float))
        for _alpha in _distill_alphas:
            _stu = ml_mod.walk_forward_student(
                game_df, fold_list=fold_list,
                teacher_oof_by_game=_teacher_by_game, alpha=_alpha)
            _soof = _stu["oof"]
            if not len(_soof):
                continue
            _merged = _soof[["game_id", "p_ensemble"]].rename(
                columns={"p_ensemble": "_p_student"}).merge(
                oof_ml[["game_id"]].assign(_row=np.arange(len(oof_ml))),
                on="game_id", how="left")
            _p_stu = np.full(len(oof_ml), np.nan)
            _ok_rows = _merged["_row"].to_numpy(float)
            _fin = np.isfinite(_ok_rows)
            _p_stu[_ok_rows[_fin].astype(int)] = _merged["_p_student"].to_numpy(float)[_fin]
            _pooled = _arm_metrics(_p_stu, _grading_mask)
            _last = (_arm_metrics(_p_stu, _grading_mask & _last_mask)
                     if _last_mask.any() else {"logloss": None})
            _row_rec = {"pooled": _pooled, "last_season": _last,
                        "member_weights": {k: round(float(v), 4)
                                           for k, v in _stu["member_weights"].items()}}
            _student_rows[str(_alpha)] = _row_rec
            if float(_alpha) == 0.0:
                _both = _grading_mask & np.isfinite(_p_stu) & np.isfinite(_p_inc_full)
                if _both.any():
                    _plumbing_alpha0_max_dev = float(
                        np.max(np.abs(_p_stu[_both] - _p_inc_full[_both])))
            logger.info("distillation student alpha=%g: pooled %s | last "
                        "season %s (incumbent pooled logloss %s)",
                        _alpha, _pooled, _last, _inc_ll)
            _cand_ll = _pooled["logloss"]
            if _cand_ll is not None and (_best is None or _cand_ll < _best[0]):
                _best = (_cand_ll, _alpha, _stu, _pooled, _last)
        _gate_pass = False
        if _best is not None and _inc_ll is not None:
            _gate_pass = bool(
                _best[0] < _inc_ll
                and (_best[3]["ece"] is None or _inc_ece is None
                     or _best[3]["ece"] <= _inc_ece + 0.005)
                and (_inc_last_ll is None or _best[4]["logloss"] is None
                     or _best[4]["logloss"] < _inc_last_ll))
        _distill_pass = _gate_pass
        _distill_alpha_best = _best[1] if _best is not None else None
        fold_info["distillation"] = {
            "enabled": True,
            "alphas": _distill_alphas,
            "alpha_selected": _distill_alpha_best,
            "plumbing_alpha0_max_dev": _plumbing_alpha0_max_dev,
            "arms": {**_arms, "student": _student_rows},
            "teacher_variants": {"teacher_raw": "p_teacher_oof",
                                 "teacher_platt": "prequential Platt on teacher"},
            "gate": {"pass": bool(_gate_pass),
                     "rule": "best student logloss < incumbent pooled AND "
                             "last-season, ECE <= incumbent + 0.005"},
        }
        _best_ece = _best[3]["ece"] if _best else None
        _best_last_ll = (_best[4]["logloss"] if _best else None)
        logger.info("distillation gate: %s (alpha=%s, incumbent logloss %s, "
                    "best student %s; plumbing alpha=0 max dev %s; "
                    "incumbent last-season logloss %s, best student "
                    "last-season %s; incumbent ECE %s, best student ECE %s)",
                    "PASS" if _gate_pass else "FAIL", _distill_alpha_best,
                    _inc_ll, _best[0] if _best else None,
                    (f"{_plumbing_alpha0_max_dev:.2e}"
                     if _plumbing_alpha0_max_dev is not None else "n/a"),
                    _inc_last_ll, _best_last_ll, _inc_ece, _best_ece)
        if _gate_pass and _best is not None:
            # Student final fit: soft targets with the selected alpha,
            # hard outcome where the teacher never scored. No offset.
            _y_all = pd.to_numeric(game_df["home_win"], errors="coerce")
            _p_t_all = game_df["game_id"].astype(str).map(
                _teacher_by_game).to_numpy(float)
            _y_np = _y_all.to_numpy(float)
            _soft = _y_np.copy()
            _ok_t = np.isfinite(_p_t_all) & np.isfinite(_y_np)
            _soft[_ok_t] = (_distill_alpha_best * np.clip(_p_t_all[_ok_t], 0, 1)
                            + (1.0 - _distill_alpha_best) * _y_np[_ok_t])
            game_df = game_df.assign(y_student=np.clip(_soft, 0.0, 1.0))
            _student_final_models, _ = ml_mod.fit_final_models(
                game_df, xgb_best_rounds=_best[2].get("xgb_best_rounds"),
                student_target_col="y_student")
            _student_weights = _best[2]["member_weights"]
            logger.info("distillation: student final fit ready "
                        "(alpha=%g) — slate serves with NO market input",
                        _distill_alpha_best)
    elif _distill_on:
        fold_info["distillation"] = {"enabled": True, "gate": {"pass": False},
                                     "reason": "no p_teacher_oof (offset arm off)"}
        logger.warning("distillation requested but no teacher OOF exists "
                       "(market offset off) — student cannot be built")

    key = game_df[["game_id", "gameday", "season", "home_team",
                   "away_team", "home_score", "away_score", "margin",
                   "total", "venue", "start_time_utc",
                   "home_record", "away_record"]].copy()
    key["gameday"] = pd.to_datetime(key["gameday"])
    oof_ml["gameday"] = pd.to_datetime(oof_ml["gameday"])
    oof_ml = oof_ml.merge(key, on=["game_id", "gameday", "season"], how="left")

    # ── 6/7. Run-line + totals OOF (joint distribution model) ─────────────
    _banner("PHASE 6-7", "goal margin/total distribution OOF")
    # The SAME fold_list object the moneyline just walked. Expected-scoring
    # folds and moneyline folds are one geometry (MLB parity) — logged so a
    # future divergence is visible in the run log rather than silent.
    # STRUCTURALLY ADOPTED 2026-10-23 (owner-directed NBA alignment): the
    # distribution walk IS the score ensemble (earned Poisson-deviance
    # blends, full-view elastic net) — not the single-LGBM incumbent.
    # Trial verdict (B/C identical, z=+0.28 favors A) did NOT clear the
    # 2.5 gate; this is structural parity, not a gate promotion.
    dist = dist_mod.walk_forward_oof_ensemble(game_df, fold_list=fold_list)
    logger.info("score-ensemble serving weights (OOF-earned): %s",
                  {k: round(float(v), 4)
                   for k, v in dist["member_weights"].items()})
    oof_dist = dist["oof"]
    fcontract = dist.get("feature_contract", {}) or {}
    # Report the FITTED width next to the declared one. Both are in the
    # contract, but only the declared count was logged, so a frame that
    # resolved a narrower matrix read exactly like a healthy run and the
    # train/serve-skew audit this contract exists for was invisible in the log.
    logger.info("run-line feature contract: %s, %s active moneyline feature(s) "
                "+ %s tree categorical(s) = %s fitted column(s), resolved via %s",
                fcontract.get("mode"), fcontract.get("n_features"),
                len(fcontract.get("tree_categorical_cols", []) or []),
                fcontract.get("n_features_fitted", fcontract.get("n_features")),
                fcontract.get("resolved_via"))
    logger.info("run-line OOF folds: %d (shared with the moneyline walk-forward)",
                dist.get("n_folds", len(fold_list)))
    _fit_check = dist_mod.run_line_fit_check(oof_dist)
    logger.info("run-line fit check (MLB diagnostics shape): "
                "home pearson %.4f dev %.5f (baseline %.5f) | away pearson %.4f "
                "dev %.5f (baseline %.5f)",
                _fit_check["home"]["pearson"], _fit_check["home"]["deviance_model"],
                _fit_check["home"]["deviance_baseline"],
                _fit_check["away"]["pearson"], _fit_check["away"]["deviance_model"],
                _fit_check["away"]["deviance_baseline"])
    # ── 8. Ensemble calibration (prequential OOF Platt, FAVORED space) ────
    _banner("PHASE 8", "calibration")
    y_oof = oof_ml["home_win"].to_numpy(float)
    p_ens = oof_ml["p_ensemble"].to_numpy(float)
    okp = np.isfinite(p_ens)
    _grading = (oof_ml["grades_pooled"].to_numpy(bool)
                if "grades_pooled" in oof_ml
                else np.ones(len(oof_ml), dtype=bool))
    config_meta["moneyline_evaluation"] = {
        "headline_view": "causal_rolling_blend",
        "calibration_view": "gated_prequential_causal_blend",
        "training_population": "grades_pooled",
        "retrospective_column": "p_ensemble_retrospective",
        "retrospective_is_oof": False,
        "final_xgb_rounds": ml["final_xgb_rounds"],
        "xgb_best_rounds": ml["xgb_best_rounds"],
        "xgb_round_policy": "median_prior_probe_rounds",
    }

    # Two distinct calibration layers (MLB structural parity):
    #   1. PREQUENTIAL per-fold OOF calibration (evaluation layer): fold k's
    #      calibrated predictions come from a favored-space Platt map fitted
    #      strictly on folds 0..k-1's OOF pairs, and applied ONLY when a
    #      nested holdout on that prior evidence beats the raw blend
    #      out-of-sample (2026-10-01 remediation). Ungated, a 2-parameter
    #      Platt on rolling near-calibrated evidence adds variance, not
    #      signal: the ungated layer moved logloss 0.67583->0.67731 and ECE
    #      0.01036->0.01466 on this same OOF while the pooled calibrator
    #      sat at a=1.0124 b=-0.0069.
    #   2. FINAL serving calibrator: the same eligibility and nested gate
    #      evaluated at the next origin on all prior causal OOF pairs.
    #      Retrospective final-weight replay never fits or grades a map.
    fold_ids = oof_ml["fold_id"].to_numpy()
    fold_calibrators, cal_audit = ml_mod.prequential_fold_calibrators(
        p_ens, y_oof, fold_ids, grades=_grading)
    cal_identity_ids = sorted(fid for fid, cal
                              in fold_calibrators.items() if cal is None)
    cal_fitted = len(fold_calibrators) - len(cal_identity_ids)
    cal_identity = len(cal_identity_ids)
    p_cal_prequential = np.full(len(oof_ml), np.nan)
    for fold in fold_list:
        val_mask = fold_ids == fold.fold_id
        if val_mask.any() and okp[val_mask].any():
            p_cal_prequential[val_mask] = ml_mod.moneyline_apply(
                p_ens[val_mask], fold_calibrators[int(fold.fold_id)])
    need_cal = okp & np.isnan(p_cal_prequential)
    p_cal_prequential[need_cal] = p_ens[need_cal]  # identity fallback
    oof_ml["p_ensemble_calibrated"] = p_cal_prequential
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
    # Name the identity folds, and say why. A bare count cannot distinguish
    # the expected thin start (fold 0 has no prior OOF rows at all, and the
    # earliest windows hold a handful of games) from calibration failing on
    # folds scattered through the run - which would be a real defect. Their
    # probabilities are served uncalibrated, so the count is part of what
    # the calibrated OOF metrics below are measured over. Identity now has
    # two causes: the thin start (no fittable prior evidence) and the
    # nested-holdout gate below (prior evidence existed, but its most
    # recent slice said the map adds variance). Name both populations.
    _gated_ids = sorted(r["fold_id"] for r in cal_audit["folds"]
                        if r["reason"] == "gated_no_gain")
    _thin_ids = [f for f in cal_identity_ids if f not in set(_gated_ids)]
    logger.info("prequential per-fold calibration: %d fitted, %d identity%s",
                cal_fitted, cal_identity,
                f" (folds {cal_identity_ids}: served uncalibrated — thin "
                f"start {_thin_ids} lacks fittable prior OOF rows; gated "
                f"{_gated_ids} had prior evidence but no out-of-sample "
                f"gain)" if cal_identity_ids else "")
    logger.info("prequential calib gate (nested holdout): %d of %d folds "
                "kept a map — candidate fitted on the earlier %.0f%% of "
                "prior OOF evidence, scored against raw on the most recent "
                "slice (>= %d rows), kept only if out-of-sample logloss "
                "beat raw by > %.0e nats",
                cal_audit["n_fitted"], cal_audit["n_folds"],
                100.0 * (1.0 - config.CAL_GATE_HOLDOUT_FRAC),
                config.CAL_GATE_MIN_HOLDOUT, config.CAL_GATE_EPS)

    # The SHIPPED pooled calibrator is fitted on the GRADING population only
    # (regular-season rows from windows at or above MIN_VAL_FOLD_GAMES).
    # Postseason and provisional rows stay in ``oof_ml`` -- scored, shipped,
    # reported below as their own blocks -- but they must not move a map that
    # then serves regular season.
    _g_ok = okp & _grading
    fold_info.update(_oof_blocks(oof_ml, _grading))
    logger.info("folds oof blocks: %s",
                json.dumps({k: fold_info[k] for k in _OOF_BLOCK_KEYS}))
    platt, final_cal_audit = ml_mod.gated_calibrator(p_ens, y_oof, grades=_grading)
    cal_audit["final_serving"] = final_cal_audit
    if platt is not None:
        logger.info("final pooled calibrator: a=%.4f b=%.4f n=%d method=%s",
                    platt["a"], platt["b"], platt["n"], platt["method"])
    else:
        logger.info("final pooled calibrator: identity (raw blend is served); "
                    "same causal gate: %s", final_cal_audit["reason"])

    # ── 9. Evaluation ─────────────────────────────────────────────────────
    _banner("PHASE 9", "evaluation / diagnostics")
    # Headline pooled metrics describe the GRADING population; the full
    # frame (postseason + provisional included) is still written to the OOF
    # store and to *_predictions_history, and is reported alongside as
    # oof_postseason / oof_provisional / oof_all.
    raw_m = eval_mod.binary_metrics(oof_ml["p_ensemble"][_grading],
                                    y_oof[_grading])
    # Deployed-calibrator gate decision (MLB parity): True when the nested
    # prior-evidence gate declined the pooled map and this run serves the
    # raw blend — the calibration artifact records it as method="identity".
    raw_m["calibrator_gated_out"] = bool(platt is None)
    cal_m = eval_mod.binary_metrics(oof_ml["p_ensemble_calibrated"][_grading],
                                    y_oof[_grading])
    logger.info("moneyline OOF raw:    %s (causal rolling blend)", json.dumps(raw_m))
    retrospective_m = eval_mod.binary_metrics(
        oof_ml["p_ensemble_retrospective"][_grading], y_oof[_grading])
    logger.info("moneyline retrospective final-weight replay (NOT OOF / "
                "not selection evidence): %s", json.dumps(retrospective_m))
    # Name the layer. `cal_m` is the PREQUENTIAL per-fold map (fold k fitted on
    # folds < k only), NOT the pooled calibrator that serves tonight's slate
    # (logged one phase earlier). Different fold maps can change ranking;
    # raw/calibrated AUC on these same rows ARE comparable. The favored
    # probability floor can also create ties even under a single map.
    logger.info("moneyline OOF calib:  %s (prequential per-fold layer; the "
                "pooled calibrator is what serves the slate)", json.dumps(cal_m))
    # Disclosure, not a gate (2026-09-30; layer gated 2026-10-01): the
    # per-fold map is fitted on strictly-prior evidence, so it cannot be
    # gated on its own fold's outcome (that would read the window it scores).
    # Since 2026-10-01 each fold's map is additionally applied only when a
    # nested holdout on its prior evidence beat the raw blend out-of-sample,
    # so this warning firing means the gate's own holdout did not catch a
    # variance-adding map. When the layer still measures WORSE than raw —
    # the 2026-09-30 run moved logloss 0.6747->0.6762 and ECE 0.0098->
    # 0.0137 on the same rows while the pooled serving calibrator sat
    # near-identity (a=0.968 b=0.026) — say so loudly. This is disclosure,
    # not a retrospective gate; final serving uses the same nested prior-
    # evidence gate at its own origin, never this headline comparison.
    _worse = [m for m in ("logloss", "brier", "ece")
              if isinstance(raw_m.get(m), (int, float))
              and isinstance(cal_m.get(m), (int, float))
              and cal_m[m] > raw_m[m]]
    if _worse:
        logger.warning(
            "prequential calibration layer measures WORSE than raw on %s "
            "(%s) — per-fold Platt fit on rolling prior evidence is adding "
            "variance without signal; final serving uses the same prior-"
            "evidence gate at the next origin",
            " and ".join(_worse),
            ", ".join(f"{m} {raw_m[m]:.5f}->{cal_m[m]:.5f}" for m in _worse))
    member_rows = monitoring.ensemble_table(oof_ml, weights)
    for r in member_rows:
        logger.info("  member %-13s w=%.3f auc=%.4f brier=%.4f",
                    r["name"], r["weight"], r["auc"] or np.nan, r["brier"] or np.nan)


    # daily calibration rows (frontend contract) — MLB's
    # _daily_calibration_rows semantics: the RAW series owns the ``metrics``
    # raw keys and ``buckets``, and the prequential per-fold twin rides the
    # ``*_calibrated`` metric keys plus ``buckets_calibrated`` (the shared
    # page's raw→calibrated KPI arrows and the MLB-identical row shape). The
    # old builder scored the CALIBRATED series under the raw keys and had no
    # twin at all, so the daily row could never show the calibrated side.
    daily = []
    oof_ml["gd_date"] = pd.to_datetime(oof_ml["gameday"]).dt.strftime("%Y%m%d")
    for day, grp in oof_ml.groupby("gd_date"):
        m = eval_mod.binary_metrics(grp["p_ensemble"], grp["home_win"])
        mc = eval_mod.binary_metrics(grp["p_ensemble_calibrated"],
                                     grp["home_win"])
        n_correct = int(((grp["p_ensemble_calibrated"] >= 0.5)
                         == (grp["home_win"] > 0.5)).sum())
        daily.append({
            "date": day, "n_games": m["n"],
            "wins": n_correct,
            "losses": int(m["n"] - n_correct),
            "metrics": {
                **{k: m[k] for k in ("auc", "brier", "logloss", "ece")},
                "brier_calibrated": mc["brier"],
                "logloss_calibrated": mc["logloss"],
                "ece_calibrated": mc["ece"],
            },
            "buckets": eval_mod.calibration_buckets(
                grp["p_ensemble"], grp["home_win"]),
            "buckets_calibrated": eval_mod.calibration_buckets(
                grp["p_ensemble_calibrated"], grp["home_win"]),
        })

    # ── 10. Final full-history refit ──────────────────────────────────────
    _banner("PHASE 10", "final full-history refit")
    final_models, _ = ml_mod.fit_final_models(game_df,
                                             xgb_best_rounds=ml["xgb_best_rounds"])
    # Arm E serving (2026-11-15): a second final fit whose members start from
    # the de-vigged TAB logit, so the offset arm can reach a slate at all.
    final_models_off = None
    if _offset_col and "market_logit" in game_df.columns:
        final_models_off, _ = ml_mod.fit_final_models(
            game_df, xgb_best_rounds=ml["xgb_best_rounds"],
            offset_col=_offset_col)
        logger.info("final refit (arm E): %d member(s) fitted with a market "
                    "offset on %d decided games", len(final_models_off),
                    len(game_df))
    # Serving score means come from the ensemble, fitted on the full frame
    # and blended with the walk's OOF-earned weights — never equal priors,
    # never an in-sample optimum (moneyline fit_final_models convention).
    # Distillation serving switch: gate passed + student fitted => the
    # student IS production. The offset final fit is not built (or built and
    # unused) and no slate path may attach-live or re-score with a price.
    _serve_student = bool(_distill_pass and _student_final_models is not None)
    if _serve_student:
        final_models_off = None
        logger.info("distillation: serving the STUDENT (alpha=%s); market "
                    "offset arms bypassed", _distill_alpha_best)
    final_reg = dist_mod.ScoreEnsembleRegressor().fit(game_df)
    final_reg.set_weights(dist["member_weights"])
    # This phase builds the models that ACTUALLY SERVE tonight. It used to log
    # nothing at all, so a silently degraded refit (an all-NaN regressor, a
    # member that failed to fit) left no trace in the run log even though the
    # shipped joblib was already written. Report what was fitted and on what.
    _fitted = sorted(final_models) if hasattr(final_models, "__iter__") else []
    logger.info("final refit: %d moneyline member(s) %s + 1 distribution "
                "regressor on %d decided games",
                len(_fitted), _fitted or "(none)", len(game_df))
    if not _fitted:
        logger.warning("final refit produced NO moneyline members — the shipped "
                       "joblib cannot score a slate")

    # ── 11. Current-slate serving ─────────────────────────────────────────
    _banner("PHASE 11", "current-slate serving")
    # Slate timer (2026-10-22 run-log review): the 2026-10-21 run logged
    # nothing between the final refit and the slate pool build (~90s).
    _t11 = time.monotonic()
    slate = feat_mod.build_slate_features(schedule, boxscores,
                                          player_ratings=_pool_ratings,
                                          stints=_pool_excl)
    if len(slate):
        slate = slate.sort_values("gameday").reset_index(drop=True)
        if _serve_student:
            # Standalone inference: features only, no base_margin, works
            # with every price column blank. Platt below is refit on the
            # student OOF by the shared phase-8 path? No: phase 8 fitted
            # the offset arm. The student serves RAW causal-blend scores
            # here; display prices attach later for the card only.
            p_home = ml_mod.predict_slate(_student_final_models, slate,
                                          _student_weights)
            logger.info("distillation student slate: %d/%d game(s) scored "
                        "with no market input", int(np.isfinite(p_home).sum()),
                        len(slate))
        else:
            p_home = ml_mod.predict_slate(final_models, slate, weights)
        if final_models_off is not None:
            _sl = _market.attach_live(slate)
            # NaN, never None (2026-11-16): an absent price column must reach
            # predict_slate as an ABSENT OFFSET (which yields NaN) - passing
            # None means "no offset supplied" and silently prices arm A.
            _bm = (_sl["market_logit"].to_numpy(dtype=float)
                   if "market_logit" in _sl.columns
                   else np.full(len(slate), np.nan))
            # Arm 3 (2026-11-15): serve the offset models with the weights
            # earned on the offset members, not arm A's allocation.
            _off_weights = ml.get("offset_member_weights") or weights
            p_home_off = ml_mod.predict_slate(final_models_off, slate,
                                              _off_weights, base_margin=_bm)
            slate["p_home_win_off"] = p_home_off
            slate["market_p_home_off"] = _sl["market_p_home"].to_numpy(dtype=float) if "market_p_home" in _sl else np.nan
            # Card caption source (2026-11-16): the price the model priced
            # against, carried onto the slate so write_moneyline_json can
            # publish it beside the probability instead of repeating it.
            # price_utc/stale_minutes are TAB's - the OFFSET book, and the
            # series market_logit comes from. The serve-time freshness gate
            # and the card's age field both key on them (2026-11-18); the
            # novig pair is display only and moves on its own clock.
            for _mc in ("market_home_odds", "market_away_odds", "market_book",
                        "market_price_utc", "price_utc", "stale_minutes",
                        "market_logit", "market_p_home"):
                if _mc in _sl.columns:
                    slate[_mc] = _sl[_mc].to_numpy()
            logger.info("arm E slate: %d/%d game(s) priced live; mean p_home %s",
                        int(np.isfinite(_bm).sum()), len(slate),
                        (f"{float(np.nanmean(p_home_off)):.4f}"
                         if np.isfinite(p_home_off).any() else "nan (unpriced)"))
            if os.environ.get("NHL_DUMP_FEATURES"):
                slate[["gameday", "home_team", "away_team", "market_p_home_off",
                       "p_home_win_off"]].to_csv(
                    config.RUN_DIAGNOSTICS_DIR / "nhl_slate_arm_e.csv", index=False)
        # Serving arm (2026-11-15): the offset models are production, and
        # platt above was fitted on the swapped (offset) OOF series, so the
        # same map applies to the offset slate prediction.
        if final_models_off is not None:
            # NEVER fall back to arm A (2026-11-16): the OOF and every headline
            # number describe the offset arm, so an unpriced game must publish
            # NaN - never another model's probability under the same name.
            p_home = p_home_off
            if f0_coef is not None:
                # Clean F0 on the slate: the coefficients the OOF earned,
                # applied to tonight's price and the offset blend. An
                # unpriced game stays NaN, exactly as it did before.
                slate["p_home_win_raw_offset"] = p_home_off
                # Tonight's SI probability rides the same sidecar refresh as
                # the prices. A game with no vendor row is filled with the
                # market's own prob so the SI term contributes zero; games
                # the fit never identified (si_used False) ignore it anyway.
                _psi_slate, _ = (_si_prob_vector(slate, slate, _bm)
                                 if _env_on("NHL_SI_MODEL") else (None, 0.0))
                p_home = _f0_mod.apply(_bm, p_home_off, f0_coef,
                                       p_si=_psi_slate)
        p_home_cal = (ml_mod.moneyline_apply(p_home, platt)
                      if np.isfinite(p_home).any() else p_home)
        slate["mu_h"], slate["mu_a"] = final_reg.predict(slate)
        slate = dist_mod.apply_distribution(slate)
        logger.info("slate build + predict + distribution: %d game(s) %.1fs",
                    len(slate), time.monotonic() - _t11)
        slate["p_home_win"] = p_home_cal
        slate["p_away_win"] = 1.0 - p_home_cal
        slate["p_tie"] = slate["p_push_0"]
        slate["derived_ml"] = slate["p_home_win_derived"]
        slate["kind"] = "slate"
        slate["decided"] = False
        slate["frame_view"] = "slate"
        slate["pred_home"] = slate["mu_h"]
        slate["pred_away"] = slate["mu_a"]
        goalie_df = slate[[c for c in config.GOALIE_FIELDS
                           if c in slate.columns]].reindex(columns=config.GOALIE_FIELDS)
    else:
        slate = pd.DataFrame()
        goalie_df = pd.DataFrame()
        p_home = np.array([])
        p_home_cal = np.array([])
    logger.info("slate games: %d", len(slate))

    # decided OOF rows for the markets artifact (same schema as slate rows).
    # mc_meta records the derivation's simulation resolution and whether the
    # SE-guard bumped it (MLB mc_meta parity) — it rides the markets meta.
    _mc_meta: dict = {}
    oof_market_rows = _build_oof_market_rows(oof_ml, oof_dist,
                                             mc_meta_out=_mc_meta)
    oof_market_rows, market_calibration = dist_mod.calibrate_market_frame(oof_market_rows)
    dist_metrics = market_calibration.get("oof_metrics", {})
    logger.info("split-skew distribution OOF: %s", json.dumps(dist_metrics))
    oof_market_rows.attrs["challenger_bundle"] = market_calibration
    _mc_meta = market_calibration["monte_carlo"]
    logger.info("sealed holdout gate: %s", json.dumps(market_calibration["holdout"]))
    # Sealed-holdout tail (MLB derive_markets_v3 parity): the last
    # HOLDOUT_DAYS of OOF rows are stamped frame_view='sealed' so the
    # monitor's winner cards and per-line metrics score them separately.
    # The sealed window never fit the variance layer (pre-holdout-only
    # challenger variance/calibration freeze) and never fit the final market-line
    # calibrators, so its scores are the engine's honest recent-form
    # evaluation instead of the window validating itself.
    if len(oof_market_rows) and "gameday" in oof_market_rows.columns:
        _mdates = pd.to_datetime(oof_market_rows["gameday"], errors="coerce")
        if _mdates.notna().any():
            _cutoff = (_mdates.max().normalize()
                       - pd.Timedelta(days=dist_mod.HOLDOUT_DAYS))
            oof_market_rows.loc[_mdates >= _cutoff, "frame_view"] = "sealed"
    if len(slate):
        slate = dist_mod.apply_market_calibration(slate, market_calibration)

    # ── 4.5. Record-only RFE + workbook ───────────────────────────────────
    # Stamp with run_date, NOT end_date. `end_date` is the NHL API window
    # bound and operators routinely push it past today (NHL_END_DATE=2026-09-29
    # on the 2026-09-25 run) so the slate covers upcoming games — that is a
    # LOOKAHEAD, not the run's own date. Using it here wrote
    # nhl_feature_selection_20260929.json / nhl_feature_workbook_2026-09-29.xlsx
    # four days in the future, the only NHL artifacts disagreeing with the
    # `date_c` every other artifact uses. MLB has a single date variable for
    # the window, the RFE trace and the artifact stamps, so the two cannot
    # diverge there; matching that means the RFE trace carries the run date.
    _rfe: dict = {"ran": False, "reason": "NHL_RFE_FORCE not set"}
    try:
        from feature_selection import maybe_run_rfe
        _rfe = maybe_run_rfe(game_df, run_date)
        if _rfe.get("ran"):
            logger.info("RFE: mode=%s trials=%s selected=%s trace=%s",
                        _rfe.get("run_mode"), _rfe.get("n_trials"),
                        _rfe.get("n_selected"), _rfe.get("trace"))
            from feature_workbook import generate_workbook
            _rfe["workbook"] = generate_workbook(trace_path=_rfe.get("trace"))
            logger.info("RFE workbook: %s", _rfe["workbook"] or "not written")
    except Exception as exc:
        _rfe["error"] = f"{type(exc).__name__}: {exc}"
        logger.warning("NHL RFE skipped (non-fatal): %s", exc, exc_info=True)

    # ── 12. Artifact persistence ──────────────────────────────────────────
    _banner("PHASE 12", "artifact persistence")
    artifacts: list[str] = []
    for _rfe_path in (_rfe.get("trace"), _rfe.get("workbook")):
        if _rfe_path:
            artifacts.append(Path(_rfe_path).name)
    if len(slate):
        # Board files are stamped with the BOARD date, not the run date: the
        # date the frontend looks a board up by is the night its games are on.
        # They diverge whenever a run starts after that evening's puck drop
        # (the 2026-11-16 04:49Z Kaggle start = 23:49 ET on 11-15), and
        # writing the next night into the run-dated file left the date rail
        # without it - Today's Games showed no slate at all.
        # Serve-time quote freshness (2026-11-18): the board publishes the
        # price it can actually stand behind, with its age on the card.
        # The offset arm's own weights: the re-score inside must not score the
        # offset members with arm A's allocation (2026-12-04 review).
        # Distillation: in student mode the published probability must not
        # move with the quote. Passing final_models_off=None keeps the
        # display refresh but disables the offset re-score inside.
        slate, p_home, p_home_cal = _refresh_serve_quotes(
            slate, p_home, p_home_cal,
            None if _serve_student else final_models_off,
            ml.get("offset_member_weights") or weights, platt,
            None if _serve_student else f0_coef)
        _board = serve_mod.board_date(slate, run_date)
        _board_c = _board.replace("-", "") if _board else date_c
        p = out_dir / config.MONEYLINE_JSON.format(date=_board_c)
        serve_mod.write_moneyline_json(p, slate, p_home, p_home_cal,
                                       _team_names(), config_meta,
                                       run_date=run_date)
        artifacts.append(p.name)

        p = out_dir / config.GOALIE_MATCHUP_JSON.format(date=_board_c)
        serve_mod.write_goalie_matchup_json(p, goalie_df, slate,
                                             run_date=run_date)
        artifacts.append(p.name)

    p = out_dir / config.CALIBRATION_JSON.format(date=date_c)
    cal_rec = serve_mod.write_calibration_json(
        p, raw_m, cal_m,
        eval_mod.calibration_buckets(p_ens[_grading], y_oof[_grading]),
        daily, config_meta, platt=platt, run_date=date_c, n_games=int(_g_ok.sum()),
        calibrated_buckets=eval_mod.calibration_buckets_pair(
            p_ens[_grading], p_cal_prequential[_grading], y_oof[_grading]),
        distribution_calibration=market_calibration,
        prequential_gate=cal_audit)
    artifacts.append(p.name)

    p = out_dir / config.PREDICTIONS_HISTORY_CSV.format(date=date_c)
    serve_mod.write_predictions_history_csv(p, oof_ml,
                                            oof_ml["p_ensemble_calibrated"].to_numpy())
    artifacts.append(p.name)

    _card_store = _update_cards_history_store(out_dir, oof_ml, slate, date_c)
    if _card_store:
        artifacts.append(_card_store)

    # Repo-carried injury history: persist this run's captured ESPN snapshots
    # into data_delivery so a later sandbox run whose egress to the injury
    # endpoint is blocked (2026-09-28 Kaggle 403s) still replays real captured
    # state. Health is a data artifact, not a cache-local one.
    _inj_artifact = ingestion.export_injury_history_artifact()
    if _inj_artifact:
        artifacts.append(_inj_artifact)

    # Phase-12 section timers (2026-10-22 run-log review, mirroring the
    # phase-5 timers): the 2026-10-21 run went silent for ~13 minutes
    # between the injury-history write and the SHAP completion line, and
    # nothing in the log says which writer owned the gap. Each silent
    # section below reports its own elapsed time.
    _t12 = time.monotonic()
    p = out_dir / config.POWER_RANKINGS_CSV.format(date=date_c)
    _write_power_rankings(p, game_df)
    artifacts.append(p.name)

    p = out_dir / config.MARKETS_CSV.format(date=date_c)
    mp_path = out_dir / config.MARKETS_META_JSON.format(date=date_c)
    serve_mod.write_markets_csv(p, mp_path, oof_market_rows, slate, config_meta,
                                mc_meta=_mc_meta, run_line_fit_check=_fit_check)
    artifacts.append(p.name)
    logger.info("phase-12 writers: power-rankings + markets csv %.1fs",
                time.monotonic() - _t12)
    _t12 = time.monotonic()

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
                                          config_meta, ml_reference=ml_ref,
                                          distillation=fold_info.get("distillation"))
    artifacts.append(p.name)
    logger.info("phase-12 writers: monitor json %.1fs",
                time.monotonic() - _t12)
    _t12 = time.monotonic()

    # Training/diagnostic residue is NOT delivery (2026-09-30 retention
    # audit): the OOF member/distribution stores and the fold table are
    # model-training dumps nothing reads back, so they write to the local
    # gitignored run_diagnostics/ dir instead of data_delivery/ — the
    # delivery tree carries serving artifacts and cumulative serving state
    # only. (The run summary below stays a delivery-local operational record.)
    config.RUN_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    oof_ml.to_csv(config.RUN_DIAGNOSTICS_DIR / "nhl_oof_moneyline.csv",
                  index=False)
    oof_dist.to_csv(config.RUN_DIAGNOSTICS_DIR / "nhl_oof_distribution.csv",
                    index=False)

    p = out_dir / config.FEATURE_JSON.format(date=date_c)
    _write_feature_json(p, cov, config_meta, fold_info)
    artifacts.append(p.name)
    logger.info("phase-12 writers: oof stores + feature json %.1fs",
                time.monotonic() - _t12)
    _t12 = time.monotonic()

    # Per-game SHAP attributions for the current slate (display only).
    try:
        from shap_explain import compute_nhl_shap_per_game
        bundle_view = {
            "moneyline_models": {k: v["model"] for k, v in final_models.items()},
            "moneyline_preprocessors": {k: v["pre"] for k, v in final_models.items()},
            "ensemble_weights": weights,
        }
        if len(slate):
            slate_serving = slate.copy()
            slate_serving["home_win_prob_model"] = p_home_cal
            n_shap = compute_nhl_shap_per_game(bundle_view, slate_serving, out_dir)
            logger.info("SHAP attributions written: %d (%.1fs)", n_shap,
                        time.monotonic() - _t12)
    except Exception as exc:  # noqa: BLE001 — SHAP is display-only
        logger.warning("SHAP attribution pass skipped (non-fatal): %s", exc)

    # model bundle (joblib)
    import joblib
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
        "feature_columns": config.active_moneyline_feature_cols(),
        "trained_utc": _now_utc(),
        "config": config_meta,
    }
    joblib.dump(bundle, config.MODEL_BUNDLE)
    artifacts.append(str(config.MODEL_BUNDLE.name))

    # The drift comparison's windows, sliced here ONCE (MLB trailing-tail
    # geometry via monitoring.drift_windows): "current" is the last N decided
    # games, "baseline" the tail of history immediately preceding them. One
    # slice so the drift step, the coverage companion, and the CSV writer all
    # describe identical populations. MONITORING ONLY — the training path is
    # untouched (expanding walk-forward over the full pool).
    drift_baseline, recent = monitoring.drift_windows(game_df)
    feature_weights = monitoring.feature_importance_weights(
        final_models, weights, feature_frame=game_df)

    # ── 13. Schema validation (gates) ─────────────────────────────────────
    # Gates run BEFORE monitoring on purpose. This module's own header argues
    # that one STDOUT stream must show one TRUE order; the gates were still
    # printed under "PHASE 14 - monitoring" because the block was written
    # first, so every run log showed 14 -> 13 and the coverage verdict read as
    # if it belonged to the unvalidated delivery. It also meant the drift /
    # coverage CSVs and the monitor JSON were written, counted into
    # `artifacts` and could be synced before anything had validated them. Both
    # blocks read only pre-Phase-12 state, so ordering them numerically is
    # free: a failed gate now aborts BEFORE monitoring writes a word.
    _banner("PHASE 13", "schema validation")
    gates = _validate_outputs(out_dir, date_c, oof_ml, slate, fold_info,
                              challenger_bundle=market_calibration, n_eligible=len(game_df),
                              schedule=schedule, window_start=start_date,
                              window_end=window_end)
    for name, ok in gates.items():
        logger.info("gate %-28s %s", name, "PASS" if ok else "FAIL")
    if not all(gates.values()):
        failed = [k for k, v in gates.items() if not v]
        raise RuntimeError(f"validation gates failed: {failed}")

    # ── 14. Monitoring ────────────────────────────────────────────────────
    _banner("PHASE 14", "monitoring")
    # Season-seam re-check source (MLB 2026-09-30 parity): phase_frame is
    # the FULL decided pool — the trailing baseline holds no prior-season
    # rows, so a phase source that is the baseline itself could never
    # fire the OK-SEASONAL reclassification.
    drift = monitoring.feature_drift(drift_baseline, recent,
                                     weights=feature_weights,
                                     phase_frame=game_df)
    # The coverage windows are the drift windows, structurally (MLB parity):
    # sliced ONCE above from the same game_df both steps read — the same
    # guaranteed-shared-frames property MLB enforced after its 08-28 incident
    # ("coverage CSV on post-slate windows the drift never saw must be
    # structurally impossible"). The report's ``current`` window is exactly
    # the population each PSI row describes, and ``baseline`` is the trailing
    # tail behind it (same recent era — see monitoring.drift_windows).
    cov_rows = monitoring.coverage(drift_baseline, slate_df=slate,
                                   current_df=recent)
    # The Phase 3 table is a single coverage_pct per feature, which counts a
    # team's FIRST game (no prior history exists — cold nulls, by design) the
    # same as a genuine defect. A run logging 14 features at "99.28%" reads as
    # a data problem when the honest verdict is that every warm game is
    # measured. This is the split, and it was computed here all along but
    # written only to the artifact — invisible to whoever is watching a run.
    _log_coverage_verdict(cov_rows)
    # The writer gets the SAME ``drift_baseline`` slice cov_rows above was
    # computed on (2026-10-06 log review: it still received the full
    # ``game_df``, so the coverage CSV baseline read 2,827 games / 285 warm
    # nulls while the log verdict and the monitor JSON — both on the
    # 250-game drift tail — read "no warm nulls"; the drift CSV disagreed
    # with the JSON drift the same way, n_baseline 2,827 vs 250). One frame,
    # all four tables: log verdict, JSON drift/coverage, CSV drift/coverage.
    #
    # Run-engine MODEL WEIGHT source (2026-10-08, MLB parity — the same
    # remediation NFL shipped in ec73f857): the drift / coverage tables
    # beside the monitor report the DISTRIBUTION model's own contract —
    # pooled split-gain across ``final_reg``'s two per-side Poisson fits —
    # never ``feature_weights`` (the binary moneyline blend's importance,
    # which stays on the moneyline drift + monitor JSON above). Read-only
    # over the already-fitted ``final_reg``; a failed map returns {} and
    # ``or None`` omits the column (MLB's ``run_engine_block
    # feature_weights`` contract).
    run_line_weights = monitoring.run_line_feature_weights(
        final_reg, feature_frame=game_df)
    run_drift_name, run_cov_name = monitoring.write_run_engine_feature_artifacts(
        out_dir, date_c, drift_baseline, recent,
        weights=run_line_weights or None,
        slate_df=slate, phase_frame=game_df)
    artifacts.extend([run_drift_name, run_cov_name])
    rb = monitoring.rolling_brier(oof_ml)
    baseline = float(1.0 - y_oof.mean())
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

    # retention: enforce the rolling-retention policy (retention_policy.py).
    _prune_old_artifacts(out_dir, date_c, seen=set(artifacts),
                         anchor_iso=end_date)

    # "written", not "produced": the manifest counts files this run put on
    # disk, which is NOT what delivery pushed. 2026-09-26 wrote 15 and pushed
    # 14 - nhl_production_cards_history.csv had 0 new rows, so its bytes were
    # unchanged and git had nothing to commit for it. Counting the manifest
    # made the run look like it had dropped an artifact.
    _banner("DONE", f"{len(artifacts)} artifacts written in "
                    f"{time.time() - t0:.0f}s")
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
    (out_dir / "nhl_pipeline_summary.json").write_text(
        json.dumps(summary, indent=1, default=str))

    sync_result = _sync_data_delivery(repo_root=BACKEND_DIR.parent.parent)
    if sync_result["staged_files"]:
        print(
            f"NHL artifacts pushed and remotely verified: "
            f"{len(sync_result['staged_files'])} files"
        )
    else:
        print("NHL artifact sync: nothing new to push")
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
        print("\n" + "-" * 70 + "\n  run delivery\n" + "-" * 70 + "\n")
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

    # ── Final run-log delivery (2026-10-06 NHL log review, MLB parity) ──
    # _sync_data_delivery stages the run log like any other artifact — a
    # SNAPSHOT taken before the push confirmation and THIS announcement
    # ever reached the file, so every pushed log ends at the DONE banner
    # (the 2026-10-06 review found exactly that on remote: 7,262 lines
    # ending at DONE, the sync prints absent). Re-stage the now-complete
    # log and push it as the run's LAST delivery: the DONE banner above is
    # already flushed, so the staged file carries the whole run up to this
    # announcement — the file cannot contain its own push (git output
    # after the add lands in the working copy only). Never fatal: the
    # artifacts are already remotely verified, and a failed log push must
    # not fail a delivered run.
    # 2026-10-19 lesson: the retry below used to push with no fetch/rebase
    # and commit unconditionally, so any attempt-1 push failure (transient
    # flake, or origin moving mid-run — three commits landed inside the
    # 21:00–21:21 UTC window that night) was followed by pull --rebase +
    # a guaranteed-EMPTY second commit (exit 1, "nothing to commit") once
    # the rebase had replayed the already-committed log. The loop now
    # mirrors _sync_data_delivery: rebase onto the tip BEFORE pushing and
    # commit only when the add actually staged something.
    if _log_path and os.environ.get("GITHUB_TOKEN", "").strip() \
            and not _env_flag("NHL_NO_PUSH"):
        try:
            print("  📝 Final run-log delivery — pushing the complete log "
                  "(the sync staged a snapshot before sync finished)")
            _rel = _log_path.relative_to(BACKEND_DIR.parent.parent).as_posix()

            def _git_log(*args: str):
                return subprocess.run(
                    ["git", *args], cwd=str(BACKEND_DIR.parent.parent),
                    check=True, capture_output=True, text=True)

            def _log_has_staged_changes() -> bool:
                probe = subprocess.run(
                    ["git", "diff", "--cached", "--quiet"],
                    cwd=str(BACKEND_DIR.parent.parent))
                return probe.returncode != 0

            for _attempt in (1, 2):
                try:
                    # Stage and commit FIRST: the tee appends the sync
                    # confirmation after the sync snapshot is staged, so the
                    # checkout is dirty here by design and a rebase-before-add
                    # refuses it ("cannot rebase: You have unstaged changes" —
                    # the persistent failure this block exists to deliver).
                    # Mirrors _sync_data_delivery: commit, then rebase, then
                    # push. A committed tree rebases cleanly.
                    _git_log("add", "--", _rel)
                    if _log_has_staged_changes():
                        _git_log("-c", "user.name=NHL Production Pipeline",
                                 "-c", "user.email=nhl-pipeline@users.noreply.github.com",
                                 "commit", "-m", "NHL pipeline run log (final delivery)")
                    _git_log("fetch", "origin", "main")
                    _git_log("rebase", "origin/main")
                    _git_log("push", "origin", "main")
                    break
                except subprocess.CalledProcessError:
                    if _attempt == 2:
                        raise
            print("  ✅ Run log pushed and remotely verified — sync output "
                  "included")
        except Exception as _log_exc:  # noqa: BLE001
            # CalledProcessError carries captured stderr (the plain str()
            # shows only the argv + status, which is why the 2026-10-19
            # warning named the commit but hid git's reason). Surface it.
            _detail = (getattr(_log_exc, "stderr", "") or "").strip()
            print(f"  ⚠️  Final run-log delivery did not complete: {_log_exc}"
                  + (f" — {_detail}" if _detail else ""))
    return 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sync_data_delivery(repo_root: Path, branch: str = "main") -> dict:
    """Commit and push the complete NHL delivery tree without static file lists.

    Local-run guard: NHL_NO_PUSH=1 (or an absent GITHUB_TOKEN) skips the git
    delivery entirely. Only the NHL data_delivery subtree is ever staged.
    """
    delivery_rel = Path("nhl-backend") / "data_delivery"
    delivery_dir = repo_root / delivery_rel
    if _env_flag("NHL_NO_PUSH"):
        logger.info("NHL_NO_PUSH=1 - artifact delivery skipped (local run)")
        return {"staged_files": [], "skipped": "NHL_NO_PUSH=1"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        logger.warning("GITHUB_TOKEN absent - artifact delivery skipped (local run)")
        return {"staged_files": [], "skipped": "GITHUB_TOKEN absent"}
    if not delivery_dir.is_dir():
        raise RuntimeError(f"NHL delivery directory does not exist: {delivery_dir}")

    auth_url = (
        "https://x-access-token:"
        f"{quote(token, safe='')}"
        "@github.com/andrewkemmer/sports_prediction_model.git"
    )

    def git(*args: str, capture: bool = False):
        return subprocess.run(
            ["git", *args], cwd=repo_root, check=True,
            capture_output=capture, text=True,
        )

    git("remote", "set-url", "origin", auth_url)
    git("config", "user.name", os.environ.get("GIT_USER_NAME", "NHL Production Pipeline"))
    git("config", "user.email", os.environ.get("GIT_USER_EMAIL", "nhl-pipeline@users.noreply.github.com"))
    last_error = None
    for attempt in range(1, 4):
        try:
            git("reset")
            git("add", "-A", "--", delivery_rel.as_posix())
            staged = git("diff", "--cached", "--name-only", capture=True).stdout.splitlines()
            if any(not p.startswith(f"{delivery_rel.as_posix()}/") for p in staged):
                raise RuntimeError(f"NHL delivery scope violation: {staged}")

            if staged:
                git("commit", "-m", "Update NHL production artifacts")

            git("fetch", "origin", branch)
            git("rebase", f"origin/{branch}")
            git("push", "origin", branch)
            git("fetch", "origin", branch)
            remote = git(
                "ls-tree", "-r", "--name-only", f"origin/{branch}",
                delivery_rel.as_posix(), capture=True,
            ).stdout.splitlines()
            if not any(p.startswith(f"{delivery_rel.as_posix()}/") for p in remote):
                raise RuntimeError("remote NHL delivery directory is empty")
            return {"staged_files": staged}
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == 3:
                break
            logger.warning("NHL artifact sync attempt %d failed; retrying: %s", attempt, exc)
    raise RuntimeError(f"NHL artifact delivery failed after 3 attempts: {last_error}")


def _team_names() -> dict[str, str]:
    try:
        return ingestion.load_team_names()
    except Exception:
        return {}


def _stale_quote_detail(slate: pd.DataFrame, age: pd.Series,
                        max_age: float) -> tuple[int, str]:
    """Name the games past the freshness bar and the clock each book is on.

    The 2026-12-06 run's only warning read "oldest quote is 20.1 min old
    after the refresh - the feed is lagging, so the card carries the last
    number it published, not a fresh one". Six cards were served; it named
    none of them, could not tell one stale card from six, and never said
    whether the twenty-minute TAB anchor still agreed with the no-vig price
    the card publishes - which is the whole difference between an old stamp
    and a board priced against a market that has moved.

    ``market_p_home`` is the TAB de-vig that anchors the offset (the
    training series), while ``market_home_odds``/``market_away_odds`` are
    the no-vig DISPLAY pair the card is published against (``market_book``
    says which book filled them). Their gap on the stale rows is the only
    number that says whether a stale anchor matters. When the display pair
    came from TAB itself the gap is zero by construction and is not quoted.
    """
    if slate is None or not len(slate) or age is None or not len(age):
        return 0, ""
    frame = slate.reset_index(drop=True)
    ages = pd.to_numeric(pd.Series(age).reset_index(drop=True),
                         errors="coerce").to_numpy(float)
    if len(ages) != len(frame):
        return 0, ""
    stale = np.isfinite(ages) & (ages > float(max_age))
    n_stale = int(stale.sum())
    if not n_stale:
        return 0, ""
    worst = int(np.nanargmax(np.where(stale, ages, np.nan)))

    def _label(i: int) -> str:
        for cols in (("home_team", "away_team"), ("game_id",)):
            if all(c in frame.columns for c in cols) \
                    and pd.notna(frame[cols[0]].iloc[i]):
                if len(cols) == 2 and pd.notna(frame[cols[1]].iloc[i]):
                    return f"{frame[cols[0]].iloc[i]} vs {frame[cols[1]].iloc[i]}"
                return str(frame[cols[0]].iloc[i])
        return f"row {i}"

    parts = [f"oldest {_label(worst)} {ages[worst]:.1f} min"]

    if "market_price_utc" in frame.columns:
        stamp = pd.to_datetime(frame["market_price_utc"], errors="coerce",
                               utc=True)
        disp = (pd.Timestamp.now(tz="UTC") - stamp).dt.total_seconds() / 60.0
        if disp.notna().any():
            parts.append(f"no-vig display book {float(disp.max()):.1f} min old")

    if {"market_p_home", "market_home_odds", "market_away_odds"} <= set(frame.columns):
        anchor = pd.to_numeric(frame["market_p_home"], errors="coerce").to_numpy(float)
        try:
            shown = np.asarray(_market.de_vig(
                pd.to_numeric(frame["market_home_odds"], errors="coerce"),
                pd.to_numeric(frame["market_away_odds"], errors="coerce"))[0],
                dtype=float)
        except Exception:  # noqa: BLE001 - the detail must never fail a run
            shown = np.full(len(frame), np.nan)
        same_book = (frame["market_book"].astype(str).str.lower()
                     .to_numpy() == "tab" if "market_book" in frame.columns
                     else np.zeros(len(frame), bool))
        both = stale & np.isfinite(anchor) & np.isfinite(shown) & ~same_book
        if both.any():
            gap_pts = float(np.max(np.abs(anchor[both] - shown[both]))) * 100.0
            parts.append(f"stale TAB anchor ≤{gap_pts:.1f} pt from "
                         "the display price")

    return n_stale, "; ".join(parts)


def _refresh_serve_quotes(slate, p_home, p_home_cal, final_models_off,
                          weights, platt, f0_coef=None):
    """Re-pull the live price when the attached quote is already old.

    Phase 11 attaches prices, then the scoring, distribution and artifact
    writers run: the 2026-11-17 board attached BOS/LAK at 23:21:03 and
    published at 23:34:13 while logging "priced live". The card carried no
    age, so a reader could not tell a fresh quote from a lagging feed - and
    the NBA board had the same hole the same night.

    Past the bar this re-pulls once, keeps the prior number (and its stamp)
    where the feed is silent, and - when the price actually moved - re-scores
    the offset arm so the published probability is priced against the price
    the card shows. A failed refresh keeps the attached quote: a feed
    outage must never blank a board.

    The re-score keeps the SHIPPED form: ``f0_coef`` (clean F0, price at
    coefficient 1) is applied to the refreshed price exactly as Phase 11
    applied it, with the SI vector re-read for the same rows. Re-scoring with
    the raw stack published a different model than the OOF describes - its
    market coefficient is 1.10, so the level alone manufactured edges that
    were not there (2026-12-04 review).
    """
    if slate is None or not len(slate):
        return slate, p_home, p_home_cal
    max_age = float(os.environ.get("NHL_SERVE_QUOTE_MAX_AGE_MIN", "10"))
    age = _market.quote_age_minutes(slate)
    oldest = float(age.max()) if len(age) else float("nan")
    priced = int(pd.to_numeric(
        slate.get("market_p_home", pd.Series(dtype=float)),
        errors="coerce").notna().sum())
    if not _market.needs_quote_refresh(priced > 0, oldest, max_age):
        logger.info("serve quotes: %d/%d game(s) priced (reused), oldest "
                    "quote %s min against a %g-min bar", priced, len(slate),
                    ("n/a" if not np.isfinite(oldest) else f"{oldest:.1f}"),
                    max_age)
        return slate, p_home, p_home_cal

    base = slate.drop(columns=[c for c in _market.QUOTE_FIELDS
                               if c in slate.columns])
    try:
        fresh = _market.attach_live(base)
    except Exception as exc:  # noqa: BLE001 - a feed outage never fails a run
        logger.warning("serve quotes: refresh unavailable (%s) - keeping "
                       "the attached quote", exc)
        return slate, p_home, p_home_cal
    if fresh is None or len(fresh) != len(slate) or "market_logit" not in fresh.columns:
        logger.warning("serve quotes: refresh returned %s row(s) for %d "
                       "game(s) - keeping the attached quote",
                       (0 if fresh is None else len(fresh)), len(slate))
        return slate, p_home, p_home_cal

    before = (pd.to_numeric(slate["market_logit"], errors="coerce")
              .to_numpy(float) if "market_logit" in slate.columns else None)
    merged = _market.keep_prior_quotes(fresh.reset_index(drop=True),
                                       slate.reset_index(drop=True))
    for col in _market.QUOTE_FIELDS:
        if col in merged.columns:
            slate[col] = merged[col].to_numpy()
    after = pd.to_numeric(slate["market_logit"], errors="coerce").to_numpy(float)
    moved = before is None or not np.allclose(before, after, equal_nan=True)

    if moved and final_models_off is not None:
        try:
            p_home = ml_mod.predict_slate(
                final_models_off, slate.reset_index(drop=True), weights,
                base_margin=after)
            if f0_coef is not None:
                # Same coefficients, same SI vector, new price: the card must
                # stay in the form the OOF earned (see the docstring).
                _psi_now, _ = (_si_prob_vector(slate, slate, after)
                               if _env_on("NHL_SI_MODEL") else (None, 0.0))
                p_home = _f0_mod.apply(after, p_home, f0_coef,
                                       p_si=_psi_now)
            p_home_cal = (ml_mod.moneyline_apply(p_home, platt)
                          if np.isfinite(p_home).any() else p_home)
            slate["p_home_win"] = p_home_cal
            slate["p_away_win"] = 1.0 - p_home_cal
            slate["model_pick"] = np.where(p_home_cal >= 0.5,
                                           slate["home_team"],
                                           slate["away_team"])
        except Exception as exc:  # noqa: BLE001 - keep Phase-11 probabilities
            logger.warning("serve quotes: re-price failed (%s) - keeping the "
                           "Phase-11 probabilities", exc)

    age = _market.quote_age_minutes(slate)
    oldest = float(age.max()) if len(age) else float("nan")
    priced = int(pd.to_numeric(
        slate.get("market_p_home", pd.Series(dtype=float)),
        errors="coerce").notna().sum())
    logger.info("serve quotes: %d/%d game(s) priced (refreshed%s), oldest "
                "quote %s min against a %g-min bar",
                priced, len(slate), ", price moved" if moved else "",
                ("n/a" if not np.isfinite(oldest) else f"{oldest:.1f}"),
                max_age)
    if np.isfinite(oldest) and oldest > max_age:
        n_stale, detail = _stale_quote_detail(slate, age, max_age)
        logger.warning("serve quotes: %d/%d game(s) sit past the %g-min bar "
                       "after the refresh - the card is anchored on the last "
                       "TAB number, not a fresh one (%s)",
                       n_stale or 1, len(slate), max_age,
                       detail or f"oldest {oldest:.1f} min")
    return slate, p_home, p_home_cal


def _build_oof_market_rows(oof_ml: pd.DataFrame, oof_dist: pd.DataFrame,
                           mc_meta_out: dict | None = None) -> pd.DataFrame:
    """Decided OOF rows in the markets schema: distribution grids from the
    OOF mu pair + honest outcomes (y_*), plus the calibrated moneyline."""
    m = oof_ml[["game_id", "gameday", "season", "fold_id",
                "home_team", "away_team", "venue", "start_time_utc",
                "home_record", "away_record", "home_score", "away_score",
                "margin", "total", "home_win", "p_ensemble",
                "p_ensemble_calibrated"]].copy()
    d = oof_dist[["game_id", "mu_h", "mu_a"]].copy()
    df = m.merge(d, on="game_id", how="inner")
    if not len(df):
        return pd.DataFrame()
    df = dist_mod.apply_distribution(df, meta_out=mc_meta_out)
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

    def _outcome_row(r) -> dict:
        fair_s = r.fair_spread
        fair_t = r.fair_total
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
    if outs:
        for c in outs[0]:
            df[c] = [o[c] for o in outs]
    return df


def _write_power_rankings(path: Path, game_df: pd.DataFrame) -> None:
    """Elo-based power rankings from the feature engine's state.

    Structurally the MLB reference writer (``mlb master_pipeline._power_rankings_csv``):
    the same 12-column contract, and the same four derived columns — run_diff,
    l10, home_pct, away_pct — computed from the SAME decided ``team_events``
    rows the rest of the ranking uses. An undecided game (missing score) has
    ``team_win = NaN`` and is neither a win nor a loss, and its net margin is
    never fabricated into run_diff.
    """
    ev = feat_mod.team_events(game_df)
    _, ratings = feat_mod._elo_apply(ev)
    decided = ev[ev["team_win"].notna()].copy()

    # Per-team aggregates straight off the decided events (team perspective).
    agg = decided.groupby("team").agg(
        wins=("team_win", lambda s: float((s >= 0.5).sum())),
        losses=("team_win", lambda s: float((s < 0.5).sum())),
        net=("net_from_team", "sum"),
    )
    # home%/away% splits count STRICT wins over every decided home/away game —
    # the same ``team_win == 1.0`` rule the sibling ``wins`` column uses, so a
    # tie (0.5) can never pay out a half-win the record does not carry. The NHL
    # is tie-free after 1983 (OT/SO always yields a winner, 0 ties in the
    # 20261009 frame) so this matches a plain ``team_win`` sum today, but
    # keeping one tie policy across all three remediated writers is what stops
    # the NFL's half-win inflation (fixed in its writer) from being reintroduced
    # here by a future rule change. Matches the NFL writer's tie policy.
    _is_win = decided["team_win"] == 1.0
    _home = decided["is_home"]
    home_w = decided[_home].assign(_w=_is_win[_home]).groupby("team")["_w"].sum()
    home_n = decided[_home].groupby("team").size()
    away_w = decided[~_home].assign(_w=_is_win[~_home]).groupby("team")["_w"].sum()
    away_n = decided[~_home].groupby("team").size()
    # l10 = the last 10 decided games per team. Sort by gameday (with game_id
    # as a deterministic tiebreak) so within each team the rows are in
    # chronological order; cumcount then ranks each row 0..n-1 oldest->newest
    # and the >= n-10 slice is the team's most recent 10 decided games.
    _l10_keys = [c for c in ("gameday", "game_id") if c in decided.columns]
    recent = decided.sort_values(_l10_keys, kind="stable").copy()
    recent["_seq"] = recent.groupby("team").cumcount()
    last10 = recent[recent["_seq"] >= recent.groupby("team")["_seq"].transform("max") - 9]
    l10_agg = last10.groupby("team")["team_win"].agg(
        w=lambda s: float((s >= 0.5).sum()), n="size")

    names = _team_names()
    rows = []
    for team, elo in sorted(ratings.items(), key=lambda kv: -kv[1]):
        if team in agg.index:
            w = int(agg.loc[team, "wins"])
            l = int(agg.loc[team, "losses"])
            rd = int(round(float(agg.loc[team, "net"])))
        else:
            w = l = 0
            rd = 0
        hn, hw = int(home_n.get(team, 0)), float(home_w.get(team, 0.0))
        an, aw = int(away_n.get(team, 0)), float(away_w.get(team, 0.0))
        home_pct = round(hw / max(hn, 1), 3) if hn else np.nan
        away_pct = round(aw / max(an, 1), 3) if an else np.nan
        if team in l10_agg.index:
            lw, ln = int(l10_agg.loc[team, "w"]), int(l10_agg.loc[team, "n"])
            l10_str = f"{lw}-{ln - lw}"
        else:
            l10_str = ""
        rows.append({"rank": 0, "team": team, "team_name": names.get(team, team),
                     "elo": round(float(elo), 1), "wins": w, "losses": l,
                     "record": f"{w}-{l}",
                     "pct": round(w / (w + l), 3) if (w + l) else np.nan,
                     "run_diff": rd, "l10": l10_str, "home_pct": home_pct,
                     "away_pct": away_pct})
    df = pd.DataFrame(rows)
    df["rank"] = range(1, len(df) + 1)
    df.to_csv(path, index=False)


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
    keys = ("oof_regular", "oof_postseason", "oof_provisional", "oof_all")
    if oof is None or not len(oof):
        return {k: {"n": 0, "sufficient": False} for k in keys}
    gate = int(getattr(config, "MIN_VAL_FOLD_GAMES", 40))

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


def _season_openers_ingested(schedule: pd.DataFrame | None,
                             window_start: str | None,
                             window_end: str | None) -> bool:
    """Removed 2026-10-19 per operator decision (MLB parity: the 30-distinct-date
    walk-forward warm-up is the coverage rule). Always passes; the Sep-2026
    late-September hole it once guarded is covered by ``season_dates`` starting
    Sep 1 plus the ``oof_reach`` gate below.
    """
    return True


def _validate_outputs(out_dir: Path, date_c: str, oof_ml: pd.DataFrame,
                      slate: pd.DataFrame, fold_info: dict,
                      challenger_bundle: dict | None = None,
                      n_eligible: int = 0,
                      schedule: pd.DataFrame | None = None,
                      window_start: str | None = None,
                      window_end: str | None = None) -> dict:
    """Schema/coherence gates over the written artifacts.

    ``n_eligible`` is the caller's eligible settled-game count (the 2026-09-30
    15:43 run crashed with NameError: game_df here — a main()-local name
    referenced from a helper that never receives it).
    ``schedule`` / ``window_start`` / ``window_end`` are retained for call
    compatibility; the opener-number coverage gate was removed 2026-10-19
    (MLB parity) and ``season_openers_ingested`` now always passes.
    """
    gates: dict[str, bool] = {}
    p = oof_ml["p_ensemble_calibrated"].to_numpy(float)
    p = p[np.isfinite(p)]
    gates["ml_probability_bounds"] = bool(((p >= 0) & (p <= 1)).all())
    gates["oof_population"] = bool(
        (pd.to_numeric(oof_ml["season"]) >= config.OOF_FIRST_SEASON).all())
    p = out_dir / config.MARKETS_CSV.format(date=date_c)
    if p.exists():
        # ``low_memory=False``: total_line/spread_line are contract columns an
        # unpriced game leaves empty, so a chunked read infers int and float
        # across chunks and raises DtypeWarning (columns (24) on 2026-11-16).
        # The frame is a few thousand rows; reading it whole is free and the
        # gate below then compares one stable dtype.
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
        gates["markets_has_slate"] = (bool((mk["kind"] == "slate").any())
                                      if len(slate) else True)
    else:
        gates["spread_grid_coherent"] = False
        gates["totals_grid_coherent"] = False
        gates["markets_has_slate"] = False
    need = {"game_id", "gameday", "home_team", "away_team", "mu_h", "mu_a",
            "fair_spread", "fair_total", "p_home_win_derived",
            "p_away_win_derived", "home_record", "away_record"}
    if not len(slate):
        gates["slate_contract_fields"] = True
    else:
        # Presence is not enough (2026-10-07 run review): the 17:39 UTC run
        # PASSED this gate while all five slate rows carried
        # home_record/away_record null — the fields were checked only for
        # EXISTENCE and records weren't even in ``need``. A serving-contract
        # record must be a populated W-L string: records attach from the
        # combined event frame, which always covers both clubs (season
        # openers serve "0-0"), so null/empty means the attaching frame lost
        # the slate's own keys — the defect that shipped null records on the
        # Oct 6-7 moneyline boards.
        def _records_populated(df: pd.DataFrame) -> bool:
            for col in ("home_record", "away_record"):
                if col not in df.columns:
                    return False
                ok = df[col].astype("string").str.fullmatch(r"\d+-\d+")
                if not bool(ok.fillna(False).all()):
                    return False
            return True

        gates["slate_contract_fields"] = bool(
            need.issubset(slate.columns) and _records_populated(slate))
    gates["fold_geometry"] = fold_info.get("n_folds", 0) > 0
    # Opener-number coverage gate removed 2026-10-19 (MLB parity). The Sep 1
    # ``season_dates`` span plus ``oof_reach`` below is the coverage rule;
    # the key stays so downstream readers keep a stable gate schema.
    gates["season_openers_ingested"] = _season_openers_ingested(
        schedule, window_start, window_end)
    # OOF reach (2026-09-30): the validation population must cover the
    # eligible games. The MIN_VAL_FOLD_GAMES skip once removed 366 of 2795
    # core games — every playoff stretch — from OOF without a single warning.
    gates["oof_reach"] = bool(
        n_eligible
        and fold_info.get("total_val_games", 0) >= 0.90 * n_eligible)
    # Require dated challenger variance/calibration sealed evaluation scope.
    gates["sealed_holdout_gate"] = bool(((challenger_bundle or {}).get("holdout") or {}).get("cutoff"))
    # Delivery consistency (2026-10-02 postmortem): commit cf7ecc0
    # ("Rotate NHL 20260925 data-delivery artifacts", 2026-09-27)
    # deleted the 20260925 markets/predictions/monitor/coverage family
    # while leaving nhl_run_engine_markets_20260925.meta.json behind —
    # an orphaned manifest describing 2440 rows of markets that no
    # longer existed. Every schema gate still passed because each gate
    # reads files that ARE present; nothing checked a manifest against
    # its payload, and the retention window (anchor 20261001 -10d =
    # 20260921) never authorized the deletion. Pair every *.meta.json
    # with its sibling data file (and every serving board CSV with its
    # meta) so a half-deleted delivery fails the next run loudly
    # instead of shipping silently.
    orphans: list[str] = []
    for meta in sorted(out_dir.glob("*.meta.json")):
        stem = meta.name[: -len(".meta.json")]
        siblings = [f for f in out_dir.glob(stem + ".*")
                    if f.name != meta.name]
        if not siblings:
            orphans.append(meta.name)
    for board in sorted(out_dir.glob("nhl_run_engine_markets_*.csv")):
        # The board's manifest is <stem>.meta.json — the .csv
        # suffix is REPLACED, not appended (a board named
        # nhl_run_engine_markets_<d>.csv pairs with
        # nhl_run_engine_markets_<d>.meta.json).
        if not (out_dir / board.with_suffix(".meta.json").name).exists():
            orphans.append(board.name)
    gates["delivery_consistency"] = not orphans
    if orphans:
        logger.warning("delivery consistency: %d orphaned artifact(s): %s",
                       len(orphans), ", ".join(orphans[:8]))
    return gates


# Serving-era boundary for the frozen card store: the first published
# slate's game date (nhl_moneyline_v1_20260926.json's 2026-09-29 slate —
# the day the NHL serving horizon started publishing pre-game prices).
# Post-era games may only enter the store at their PUBLISHED price; OOF
# walk-forward seeding is confined to the pre-serving-era population (NFL
# store parity: "OOF seed is era-confined — post-2026-09-26 games never
# enter via OOF").
NHL_SERVING_ERA_GAME_DATE = 20260929


def _update_cards_history_store(out_dir: Path, oof_ml: pd.DataFrame,
                                slate: pd.DataFrame, date_c: str) -> str | None:
    """Append newly-decided games to the frozen card store (once).

    MLB parity (run_engine.update_totals_history_store): rows are priced at
    FIRST PUBLICATION and never mutated afterward. Returns the filename
    appended to the artifact manifest, or None on any failure.
    """
    store_path = out_dir / "nhl_production_cards_history.csv"
    meta_path = out_dir / "nhl_production_cards_history.meta.json"
    try:
        known: set[str] = set()
        if store_path.exists():
            store = pd.read_csv(store_path, dtype={"game_id": str}, low_memory=False)
            known = set(store["game_id"].astype(str))
        else:
            frames = []
            for art in sorted(out_dir.glob("nhl_predictions_history_*.csv")):
                try:
                    df = pd.read_csv(art, dtype={"game_id": str}, low_memory=False)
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
        added = 0
        # PUBLISHED LEDGER + OOF ERA GATE (NFL store parity: "the frozen-
        # price sources run FIRST … the OOF seed runs last, era-confined" —
        # the 2026-09-28 lesson: the old OOF-first order priced settle-
        # between-runs games at walk-forward re-prices instead of the
        # production prices the board had already published). The dated
        # ``nhl_moneyline_v1_*`` records ARE this pipeline's board ledger:
        # the serving horizon's own pre-game price per game (the newest
        # retained publication — exactly what the dashboard's dated board
        # serves). A decided game the ledger covers is priced FROM THE
        # LEDGER (the OOF re-price never touches the store row); a game it
        # never covered may enter via OOF only when the game PREDATES the
        # serving era — a post-era game with no publication never enters
        # the store.
        ledger: dict[str, tuple[float, str]] = {}
        for art in sorted(out_dir.glob("nhl_moneyline_v1_*.json"), reverse=True):
            try:
                rec = json.loads(art.read_text())
            except Exception:
                continue
            for g in (rec.get("games") if isinstance(rec, dict) else None) or []:
                if not isinstance(g, dict):
                    continue
                gid = str(g.get("game_id") or "")
                try:
                    lph = float(g.get("home_win_prob_model"))
                except (TypeError, ValueError):
                    continue
                if gid and gid not in ledger:
                    ledger[gid] = (lph, str(g.get("model_pick") or "").strip())
        if oof_ml is not None and len(oof_ml) and "game_id" in oof_ml.columns:
            dec = oof_ml[oof_ml["game_id"].astype(str).isin(known) == False].copy()  # noqa: E712
            dec = dec[dec[["home_score", "away_score"]].notna().all(axis=1)] \
                if {"home_score", "away_score"}.issubset(dec.columns) else dec
            if len(dec):
                gids = dec["game_id"].astype(str)
                pub_ph = gids.map({k: v[0] for k, v in ledger.items()})
                pub_pick = gids.map({k: v[1] for k, v in ledger.items()})
                oof_ph = pd.to_numeric(dec["p_ensemble_calibrated"], errors="coerce") \
                    if "p_ensemble_calibrated" in dec.columns \
                    else pd.to_numeric(dec["p_ensemble"], errors="coerce")
                gdates = pd.to_datetime(dec["gameday"], errors="coerce")
                post_era = ((gdates.dt.year * 10000 + gdates.dt.month * 100
                             + gdates.dt.day) >= NHL_SERVING_ERA_GAME_DATE)
                use_pub = pub_ph.notna()
                keep = (use_pub | ~post_era).to_numpy()
                dec = dec[keep]
                pub_ph, pub_pick = pub_ph[keep], pub_pick[keep]
                oof_ph, use_pub = oof_ph[keep], use_pub[keep]
                if len(dec):
                    # Published price first; the OOF walk-forward value only
                    # where the ledger has no row AND the game is pre-era.
                    ph = pub_ph.where(use_pub, oof_ph)
                    derived = np.where(ph >= 0.5, dec["home_team"], dec["away_team"])
                    _lp = pub_pick.fillna("").to_numpy()
                    pick = np.where(use_pub.to_numpy() & (_lp != ""), _lp, derived)
                    winner = np.where(dec["home_win"] > 0.5, dec["home_team"],
                                      np.where(dec["home_win"] < 0.5, dec["away_team"], "TIE"))
                    out = pd.DataFrame({
                        "game_id": dec["game_id"].astype(str),
                        "game_date": pd.to_datetime(dec["gameday"]).dt.strftime("%Y-%m-%d"),
                        "home_team": dec["home_team"],
                        "away_team": dec["away_team"],
                        "p_home_win": ph.round(6), "p_away_win": (1.0 - ph).round(6),
                        "model_pick": pick,
                        "correct": pick == winner,
                        "home_score": dec["home_score"], "away_score": dec["away_score"],
                        "actual_winner": winner,
                        "game_status": "Final",
                        "source_artifact_date": date_c,
                    })
                    out = out[~out["game_id"].isin(set(store["game_id"].astype(str)))] \
                        if len(store) else out
                    added += len(out)
                    store = pd.concat([store, out], ignore_index=True)
        if slate is not None and len(slate):
            dec_s = slate[slate[["home_score", "away_score"]].notna().all(axis=1)] \
                if {"home_score", "away_score"}.issubset(slate.columns) \
                else pd.DataFrame()
            if len(dec_s):
                dec_s = dec_s[~dec_s["game_id"].astype(str)
                              .isin(set(store["game_id"].astype(str)))] \
                    if len(store) else dec_s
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
        logger.info("cards history store: %d rows (%d added this run) -> %s",
                    len(store), added, store_path.name)
        return store_path.name
    except Exception as exc:  # noqa: BLE001 — the store must never fail the run
        logger.error("cards history store update FAILED (run continues): %s",
                     exc, exc_info=True)
        return None


def _prune_old_artifacts(out_dir: Path, date_c: str, seen: set | None = None,
                         anchor_iso: str | None = None) -> None:
    """Enforce the rolling-retention policy (retention_policy.py).

    MLB parity: blanket 10-day window anchor..anchor-10 (anchor = the run's
    end date — NHL_END_DATE when set, else today ET), never-delete masters
    and series readers untouched, backfill-safe anchor guard, board-backed
    safety net taken over TRACKED BOARDS (the serving
    nhl_run_engine_markets_<date>.csv slate — MLB's todays_games_<date>.csv),
    so a board-backed family ages out with the 10-day board window instead of
    being reprieved by the decided population. NHL SHAP files still age by
    their GAME date, which needs the game-date map because the official NHL
    numeric game id carries no date of its own.
    """
    import retention_policy as rp

    # `classify_artifact` matches `seen` against the path RELATIVE TO
    # out_dir.parent ("data_delivery/<name>"), but `artifacts` is a manifest
    # of BARE names (`p.name`), so `rel in seen` was False for every single
    # file and the "seen - staged by this run" verdict was unreachable. The
    # 10-day window is anchored on end_date, which operators push past today
    # (2026-09-29 on the 2026-09-25 run) and which a BACKFILL sets to a
    # horizon far beyond its own run date — so a backfill's freshly written
    # artifacts fell outside the window and were unlinked seconds after being
    # written, while the run log and the summary still listed them. Normalize
    # both sides to one posix shape here; the shared predicate stays the only
    # decision-maker.
    _seen_names = {str(s).replace("\\", "/").rsplit("/", 1)[-1]
                   for s in (seen or set())}
    _dd = out_dir.name.replace("\\", "/")
    seen = set(_seen_names) | {f"{_dd}/{n}" for n in _seen_names}
    anchor = (anchor_iso or date_c).replace("-", "")
    anchor_obj = datetime.strptime(anchor, "%Y%m%d").date()
    retention_dates = {(anchor_obj - timedelta(days=i)).strftime("%Y%m%d")
                       for i in range(11)}
    recent_dates = {(anchor_obj - timedelta(days=i)).strftime("%Y%m%d")
                    for i in range(3)}

    board_dates: set[str] = set()
    game_dates: dict[str, str] = {}
    # Board-backed retention, MLB structure (mlb-backend Phase 6): board_dates
    # is the set of dates that still have a tracked BOARD artifact. MLB's
    # board is todays_games_<date>.csv; the NHL's is the serving slate,
    # nhl_run_engine_markets_<date>.csv. Those boards ride the blanket window
    # themselves, so board_dates is a strict SUBSET of retention_dates and the
    # board-backed rule is the safety net MLB documents it as ("at the 10-day
    # blanket window the slate rule dominates; this stays a safety net").
    #
    # It used to be built from the GAME dates inside the moneyline record and
    # the predictions history. That made the rule total rather than a net: the
    # NHL plays on most days, so a run-dated nhl_predictions_history_<d>.csv or
    # nhl_run_engine_markets_<d>.csv whose OWN date happened to be a game day
    # was kept forever - measured 257 and 313 days past the anchor, where MLB
    # prunes at 10. Those game dates are still needed, but only to age SHAP
    # cards, which carry an official NHL numeric game id and no date at all.
    for board in out_dir.glob("nhl_run_engine_markets_*.csv"):
        board_day = rp.artifact_date(board.name)
        if board_day:
            board_dates.add(board_day)
    for rec in out_dir.glob("nhl_moneyline_v1_*.json"):
        try:
            for g in json.loads(rec.read_text(encoding="utf-8")).get("games", []):
                d = str(g.get("game_date", ""))[:10].replace("-", "")
                gid = str(g.get("game_id", ""))
                if len(d) == 8 and d.isdigit() and gid:
                    game_dates.setdefault(gid, d)
        except Exception:
            continue

    stale: list[Path] = []
    kept_protected = 0
    kept_current = 0
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("~$"):
            continue
        # posix, so the key matches `seen` on Windows as well as posix.
        rel = p.relative_to(out_dir.parent).as_posix()
        old_name = p.name
        art_date = rp.artifact_date(rel)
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
        if art_date is None and not old_name.startswith("nhl_shap_game_"):
            # Tripwire (2026-09-29 13:14 postmortem): a DATELESS file that is
            # neither seen-run, protected, nor windowed just classified "stale"
            # by having no parseable date. The leave ledger was one, and the
            # pruner erased it from disk right after Phases 3/11 had loaded it
            # — retention silently destroyed its own pipeline's input. Every
            # future dateless file must be announced loudly here so a master
            # that misses EXACT_MASTER_NAMES is surfaced the run it appears,
            # instead of vanishing quietly. Classifying stale is unchanged:
            # the fix for a dateless master is registering it, not guessing.
            # (SHAP files are excluded: official numeric game ids carry no
            # date token by design — they age through the game-date map.)
            logger.warning(
                "retention: STALE DATELESS file %s (no date token, not "
                "protected, not staged this run) — deleting it is correct "
                "only if this file is neither cumulative state nor a live "
                "pipeline source; otherwise register it in "
                "retention_policy.EXACT_MASTER_NAMES", old_name)
        stale.append(p)
    if kept_protected:
        logger.info("retention: kept %d protected file(s)", kept_protected)
    logger.info("retention: kept %d artifact(s) within the window (anchor %s "
                "-10d; the anchor is the DATA WINDOW END, which a backfill "
                "can push past today - files newer than it are never touched)",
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
