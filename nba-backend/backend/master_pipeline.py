"""The single authoritative NBA production pipeline.

Run from ``nba-backend/backend``.  Every artifact and delivery path is NBA-only;
no other sport backend is imported.

Data comes from three upstreams, each asked for the one thing it is good at, in
the same division of labour MLB already runs: ESPN's scoreboard supplies the
SCHEDULE (the only one of the three that can report a game nobody has played
yet), stats.nba.com's ``LeagueGameLog`` supplies the FEATURES (one request per
season returns every player line of that season), and stats.nba.com's
``playbyplayv3`` supplies the PLAY-BY-PLAY (one request per game, counted into a
per-team event rollup that the feature ladder reads).  There is no fallback
route between them: a missing source stops the run and says which one, because a
feature set quietly assembled from a different set of games each run is not a
feature set.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from backend import (calibration as calibration_mod, config,
                        distributions as dist_mod, evaluation,
                        feature_selection, feature_workbook, features as feat_mod,
                        folds as folds_mod, ingestion, monitoring,
                        market_rundown, moneyline as ml_mod, player_enrichment,
                        progress, retention_policy, serving,
                        market_offset_f0 as _f0_mod)
except ImportError:
    import config
    import distributions as dist_mod
    import evaluation
    import feature_selection
    import feature_workbook
    import features as feat_mod
    import folds as folds_mod
    import ingestion
    import market_rundown
    import monitoring
    import moneyline as ml_mod
    import market_offset_f0 as _f0_mod
    import player_enrichment
    import progress
    import retention_policy
    import serving

# Stats Insider model series (repo-root module, shared with the harness).
# The SI probability is an ADDITIONAL offset input -- the price stays at
# coefficient 1 inside F0. An absent module means the pipeline behaves
# exactly as it did before this adoption.
try:
    _ROOT_DIR = Path(__file__).resolve().parents[2]
    if str(_ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(_ROOT_DIR))
    import si_model_odds as _si_odds
except Exception:  # noqa: BLE001
    _si_odds = None

logger = logging.getLogger("nba_master_pipeline")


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
    disagree hard, and the mean is the one that flatters: the 2026-12-06 NBA
    run served ``b_SI`` = 0.0000 while 85 of 87 folds put positive weight on
    the vendor, because the coefficient decays with history -- +0.37 in early
    2024, ~+0.14 through 2025, +0.05 in spring 2026, 0.0000 in the last two
    windows -- and the unconstrained pooled fit lands at -0.051. Printing the
    row-weighted and last-fold numbers beside the mean is what stops "the
    folds earned weight" from being read as "the slate uses it".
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


def _distill_metrics(frame: pd.DataFrame, p_col: str) -> dict:
    """Hard-outcome metrics for one arm, pooled grading rows + last season."""
    out = {"pooled": {}, "last_season": {}}
    if frame is None or not len(frame) or p_col not in frame.columns:
        return out
    grades = (frame["grades_pooled"].astype(bool)
              if "grades_pooled" in frame.columns
              else pd.Series(True, index=frame.index))
    graded = frame[grades]
    out["pooled"] = evaluation.binary_metrics(
        pd.to_numeric(graded[p_col], errors="coerce").to_numpy(float),
        pd.to_numeric(graded["home_win"], errors="coerce").to_numpy(float))
    if "season" in graded.columns and graded["season"].notna().any():
        last = graded[graded["season"] == graded["season"].max()]
        out["last_season"] = evaluation.binary_metrics(
            pd.to_numeric(last[p_col], errors="coerce").to_numpy(float),
            pd.to_numeric(last["home_win"], errors="coerce").to_numpy(float))
    return out


def _run_distillation_backtest(ml_oof: pd.DataFrame, game_df: pd.DataFrame,
                               fold_list) -> dict:
    """Teacher-student backtest, graded on HARD outcomes only.

    Arms: incumbent standalone (re-walked here so the baseline shares the
    teacher's folds), teacher raw vs teacher Platt (adjustment 3), student
    at each alpha on the env grid, market price, and the served stack
    (offset + clean F0, i.e. ``p_ensemble`` as left by the F0 layer). The
    incumbent re-walk is skipped when a cached column is present - it is
    not, so the walk runs; alpha=0 in the grid doubles as its check.

    Gate (approved plan section 7): the best student must beat the
    incumbent on pooled grading logloss AND on the last season, with ECE
    no worse than incumbent + 0.005. Returns the info dict persisted to
    ``fold_info["distillation"]`` plus the chosen alpha and teacher map.
    """
    teacher_by_game = {}
    for gid, p in zip(ml_oof["game_id"].astype(str),
                      pd.to_numeric(ml_oof["p_teacher_oof"],
                                    errors="coerce")):
        if np.isfinite(p):
            teacher_by_game[gid] = float(p)
    arms: dict[str, dict] = {}
    arms["teacher_platt"] = _distill_metrics(ml_oof, "p_teacher_oof")
    arms["teacher_raw"] = _distill_metrics(ml_oof, "p_teacher_oof_raw")
    arms["served_stack_f0"] = _distill_metrics(ml_oof, "p_ensemble")
    if "market_p_home" in ml_oof.columns:
        arms["market"] = _distill_metrics(ml_oof, "market_p_home")
    # Incumbent baseline: standalone walk on the same folds.
    inc_frame = None
    try:
        inc = ml_mod.walk_forward_oof(game_df, fold_list=fold_list,
                                      arm="incumbent", progress_every=0)
        inc_frame = _merge_oof_metadata(inc["oof"], game_df)
        arms["incumbent"] = _distill_metrics(inc_frame,
                                             "p_ensemble_calibrated")
        arms["incumbent_raw"] = _distill_metrics(inc_frame, "p_ensemble")
    except Exception as exc:  # noqa: BLE001
        logger.warning("distillation: incumbent re-walk failed: %s", exc)
    alphas_env = os.environ.get("NBA_DISTILL_ALPHAS", "").strip()
    if alphas_env:
        try:
            alphas = [float(v) for v in alphas_env.split(",") if v.strip()]
        except ValueError:
            logger.warning("NBA_DISTILL_ALPHAS %r unparseable; using the "
                           "config grid", alphas_env)
            alphas = list(config.DISTILL_ALPHAS)
    else:
        alphas = list(config.DISTILL_ALPHAS)
    student_frames: dict[float, pd.DataFrame] = {}
    for alpha in alphas:
        try:
            stu = ml_mod.walk_forward_student(
                game_df, teacher_by_game, alpha,
                fold_list=fold_list, progress_every=0)
            stu_oof = _merge_oof_metadata(stu["oof"], game_df)
            student_frames[alpha] = stu_oof
            arms[f"student_alpha_{alpha:.2f}"] = _distill_metrics(
                stu_oof, "p_ensemble_calibrated")
            arms[f"student_alpha_{alpha:.2f}_raw"] = _distill_metrics(
                stu_oof, "p_ensemble")
        except Exception as exc:  # noqa: BLE001
            logger.warning("distillation: student alpha=%s failed: %s",
                           alpha, exc)
    # Plumbing check (adjustment 4): alpha=0 must reproduce the incumbent.
    plumbing_max_dev = None
    if inc_frame is not None and 0.0 in student_frames:
        merged = inc_frame[["game_id", "p_ensemble"]].merge(
            student_frames[0.0][["game_id", "p_ensemble"]],
            on="game_id", suffixes=("_incumbent", "_student0"))
        dev = (merged["p_ensemble_incumbent"]
               - merged["p_ensemble_student0"]).abs()
        plumbing_max_dev = _round_or_none(dev.max())
    inc_pool = arms.get("incumbent", {}).get("pooled", {})
    inc_ll = inc_pool.get("logloss", np.nan)
    inc_ece = inc_pool.get("ece", np.nan)
    inc_last_ll = arms.get("incumbent", {}).get("last_season", {}).get(
        "logloss", np.nan)
    best_alpha = None
    best_ll = np.inf
    for alpha in alphas:
        ll = arms.get(f"student_alpha_{alpha:.2f}", {}).get("pooled", {}).get(
            "logloss", np.nan)
        if np.isfinite(ll) and ll < best_ll:
            best_ll = ll
            best_alpha = alpha
    gate_pass = False
    gate_reasons = []
    if best_alpha is None:
        gate_reasons.append("no student alpha produced a walk")
    elif not np.isfinite(inc_ll):
        gate_reasons.append("incumbent baseline unavailable")
    else:
        best = arms[f"student_alpha_{best_alpha:.2f}"]
        pooled_ok = best["pooled"].get("logloss", np.nan) < inc_ll
        last_ok = best.get("last_season", {}).get("logloss", np.nan) < inc_last_ll
        ece_ok = best["pooled"].get("ece", np.nan) <= inc_ece + 0.005
        gate_reasons.append(f"pooled logloss {best['pooled'].get('logloss')} "
                            f"vs incumbent {inc_ll}: {'pass' if pooled_ok else 'fail'}")
        gate_reasons.append(f"last-season logloss "
                            f"{best.get('last_season', {}).get('logloss')} "
                            f"vs incumbent {inc_last_ll}: "
                            f"{'pass' if last_ok else 'fail'}")
        gate_reasons.append(f"pooled ECE {best['pooled'].get('ece')} "
                            f"vs incumbent {inc_ece} (+0.005 tol): "
                            f"{'pass' if ece_ok else 'fail'}")
        gate_pass = bool(pooled_ok and last_ok and ece_ok)
    info = {
        "enabled": True,
        "teacher": "offset_arm_ensemble_oof",
        "alphas": alphas,
        "arms": arms,
        "plumbing_alpha0_max_dev": plumbing_max_dev,
        "best_alpha": best_alpha,
        "gate_pass": gate_pass,
        "gate_reasons": gate_reasons,
        "teacher_rows": int(len(teacher_by_game)),
    }
    student_weights = None
    if gate_pass and best_alpha in student_frames:
        # Re-earn the serving blend on the chosen alpha's student OOF.
        stu_oof = student_frames[best_alpha]
        grades = (stu_oof["grades_pooled"].astype(bool)
                  if "grades_pooled" in stu_oof.columns
                  else pd.Series(True, index=stu_oof.index))
        members = {n: pd.to_numeric(stu_oof[f"p_{n}"], errors="coerce")
                   .to_numpy(float)[grades.to_numpy(bool)].tolist()
                   for n in config.ENSEMBLE_MEMBERS
                   if f"p_{n}" in stu_oof.columns}
        student_weights = ml_mod.compute_adaptive_weights(
            members,
            pd.to_numeric(stu_oof["home_win"], errors="coerce")
            .to_numpy(float)[grades.to_numpy(bool)])
    return {"info": info, "gate_pass": gate_pass,
            "alpha": best_alpha if gate_pass else None,
            "student_weights": student_weights,
            "teacher_by_game": teacher_by_game}


def _fit_serving_student(game_df: pd.DataFrame, teacher_by_game: dict,
                         alpha: float):
    """Fit the serving student on soft targets; refit its own Platt map.

    The final student trains on every labeled row: rows with a teacher
    score take the soft blend, the rest (no price / warm-up) take the
    hard outcome. Its Platt map is fitted on the student WALK's OOF
    scores vs hard outcomes - never carried over from the teacher.
    """
    frame = folds_mod.canonical_sort(game_df)
    y_hard = ml_mod._binary_labels(frame).to_numpy(float)
    p_teach = pd.to_numeric(frame["game_id"].astype(str).map(teacher_by_game),
                            errors="coerce").to_numpy(float)
    frame = frame.assign(
        y_student=ml_mod.blend_soft_targets(y_hard, p_teach, alpha))
    models, _ = ml_mod.fit_final_models(frame, student_target_col="y_student")
    oof = ml_mod.walk_forward_student(game_df, teacher_by_game, alpha,
                                      progress_every=0)["oof"]
    grades = (oof["grades_pooled"].astype(bool).to_numpy()
              if "grades_pooled" in oof.columns
              else np.ones(len(oof), bool))
    platt, _gate = ml_mod.gated_calibrator(
        oof["p_ensemble"].to_numpy(float),
        oof["home_win"].to_numpy(float), grades)
    return models, platt


def _attach_si(frame: pd.DataFrame, sport: str = "nba"):
    """``frame`` with the SI model probability attached, or None.

    ``attach_si_and_market`` joins on (away, home, ET-normalised date) and
    refuses ambiguous pairs, so the row count and order survive; a caller
    may therefore read ``si_p_home`` positionally. It also recomputes
    ``market_p_home``, which this pipeline already has -- only the SI column
    is consumed here.
    """
    if _si_odds is None or frame is None or not len(frame):
        return None
    date_col = next((c for c in ("gameday", "date", "target_date")
                     if c in frame.columns), None)
    if date_col is None or "game_id" not in frame.columns:
        return None
    try:
        out, _cov = _si_odds.attach_si_and_market(frame, sport,
                                                  date_col=date_col)
    except Exception as _exc:  # noqa: BLE001
        logger.warning("SI model: attach failed, continuing without it: %s",
                       _exc)
        return None
    if out is None or len(out) != len(frame) or "si_p_home" not in out.columns:
        return None
    logger.info("SI model: %d/%d game(s) carry an SI probability (%.1f%%)",
                int(pd.to_numeric(out["si_p_home"], errors="coerce").notna().sum()),
                len(out), 100 * float(_cov.get("si", 0.0)))
    return out
# ``stream=sys.stdout``, matching MLB's ``master_pipeline``. Not a style
# choice: a log stream a host may drop is how a run ends up silent while it
# works, and the run this was written for produced no visible output for ten
# minutes because nothing had said it had started.
logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s %(levelname)s %(message)s")

# Run-log tee (2026-10-01): capture the whole run into ONE rolling master
# file in data_delivery/ — the publish phase stages the whole delivery
# directory so the log ships like any artifact, and retention_policy
# protects the dateless name from eviction, so the latest run's full log
# is always reviewable from a plain git pull. A run that dies before the
# publish phase gets a crash-delivery push of just the log. Degrades to
# console-only on failure.
try:
    from backend.run_log_tee import (
        install_crash_log_pusher,
        install_run_log_tee,
        RUN_LOG_NAME,
    )
except ImportError:
    from run_log_tee import (
        install_crash_log_pusher,
        install_run_log_tee,
        RUN_LOG_NAME,
    )
# The tee installs when run() starts - never at import. An import-time
# install truncated the rolling log on every bare backend import, not
# just under pytest: the guard below covers the suite (collection
# imports this module at scope, and test files import it to reach its
# functions - measured 2026-10-04: one pytest batch left
# nba_pipeline_run_log.txt at 143 bytes), but a diagnostic
# `python -c "import master_pipeline"` has neither marker and overwrote
# data_delivery's log with its own two lines (2026-10-22: the
# working-tree log was found at 3 lines - tee banner plus the importer's
# own prints, the run's log destroyed). A production launch imports
# this module and then calls run(), so installing there captures the
# whole run exactly as before, including runs that die before publish.
_log_path = None


# The steps of a run, in order, for the phase bar.  Named once here so the bar
# and the log agree, and so a run that dies halfway says which half it reached.
# These are descriptions, not control flow: the order below is the order the
# calls in ``run`` already happen in, and adding a name changes no result.
PHASES = ("ingest schedule", "ingest features", "ingest play-by-play",
          "features", "walk-forward", "final fit", "serve",
          "feature report", "monitor", "publish")


def _ingest_phase_seconds(timing: dict[str, float]) -> dict[str, float | None]:
    """Map ``ingestion.ingest_timing()`` onto the three ingest phase labels.

    ``load_ingested`` fetches all three upstreams in one call and measures
    each stage; the phase bar can only measure between ``advance`` calls, so
    without this the first label absorbs the whole call and the other two
    read 0s. Normalisation (``contract``) belongs to the stats frames the
    "ingest features" label names, and the event-rollup absorption
    (``archive``) belongs to the play-by-play path. An absent stage returns
    ``None`` so the caller falls back to the measured gap instead of
    reporting a fabricated 0s.
    """
    stats = (timing.get("season_log") or 0.0) + (timing.get("contract") or 0.0)
    play = (timing.get("play_by_play") or 0.0) + (timing.get("archive") or 0.0)
    return {
        "ingest schedule": timing.get("schedule"),
        "ingest features": stats or None,
        "ingest play-by-play": play or None,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _flag(name: str) -> bool:
    return str(os.environ.get(name, "")).lower() in {"1", "true", "yes"}


def _config_meta(facts=None) -> dict:
    """The provenance block every published artifact carries.

    ``source`` is the route this run actually resolved, and ``player_rows`` the
    player lines behind it, so an artifact can be traced to the endpoint that
    answered rather than to a nominal upstream that may not have been read.
    """
    manifest = getattr(facts, "manifest", None) or {}
    source = manifest.get("source_route") or ingestion.SOURCE_ID
    tables = manifest.get("tables", {})
    frames = manifest.get("frame_sources", {})
    return {"sport": "nba", "feature_set_version": config.FEATURE_SET_VERSION,
            "seed": config.RANDOM_SEED, "warmup_days": config.WARMUP_DAYS,
            "cadence_days": config.RETRAIN_CADENCE_DAYS,
            "min_val_fold_games": config.MIN_VAL_FOLD_GAMES,
            "members": list(config.ENSEMBLE_MEMBERS), "market_free": True,
            "moneyline_evaluation": {
                "headline": "causal_rolling_blend",
                "retrospective": "diagnostic_only_not_oof",
                "calibration": "nested_prior_evidence_gate_at_every_origin",
                "xgb_round_policy": "train_tail_probe_then_all_train_refit"},
            "source": source,
            "player_rows": int(tables.get("player_stats", 0)),
            # Per-frame provenance, so an artifact says which upstream filled
            # each part of it rather than naming one vendor for everything.
            "frame_sources": dict(frames),
            "play_by_play_rows": int(tables.get("play_by_play", 0)),
            "event_rows": int(tables.get("team_events", 0))}


def _stamp_sealed_tail(oof_markets: pd.DataFrame) -> pd.DataFrame:
    """Stamp frame_view='sealed' on the last HOLDOUT_DAYS of OOF rows.

    Sealed-holdout tail (NHL 62d00fd / MLB derive_markets_v3 parity): the
    sealed window is never fitted on — the CRPS admission evidence in
    ``causal_distribution_frame`` sees prior origins only — so its market
    scores are the engine's honest recent-form evaluation instead of the
    window validating itself. Variance and whole-CDF calibration learning
    are frozen before the sealed tail, including admission evidence. An undated frame
    (or absent gameday column) is returned untouched.
    """
    if oof_markets is None or not len(oof_markets) \
            or "gameday" not in oof_markets.columns:
        return oof_markets
    dates = pd.to_datetime(oof_markets["gameday"], errors="coerce")
    if not dates.notna().any():
        return oof_markets
    cutoff = (dates.max().normalize()
              - pd.Timedelta(days=dist_mod.HOLDOUT_DAYS))
    out = oof_markets.copy()
    out.loc[dates >= cutoff, "frame_view"] = "sealed"
    return out


def _oof_block(frame: pd.DataFrame) -> dict:
    """Metrics for ONE scored population of the OOF frame.

    The walk-forward publishes four populations instead of one pooled number:
    ``oof_regular`` (regular-season rows from windows at or above
    ``MIN_VAL_FOLD_GAMES`` — the GRADING set that defines the headline
    metrics, the blend weights and the Platt map), ``oof_postseason`` (the
    held-out read on the regime every fold trains on — train is strictly
    prior with no season-type filter — but which none of them graded before
    2026-10-03), ``oof_provisional`` (rows in a window under the gate) and
    ``oof_all`` (everything, so the split hides nothing). ``sufficient``
    reports whether the block clears the same gate, so a thin block is
    disclosed as thin rather than mistaken for a verdict.
    """
    if frame is None or not len(frame):
        return {"n": 0, "sufficient": False}
    metrics = evaluation.binary_metrics(
        frame.p_ensemble_calibrated.to_numpy(float),
        frame.home_win.to_numpy(float))
    return {**metrics, "n": int(len(frame)),
            "sufficient": bool(len(frame) >= config.MIN_VAL_FOLD_GAMES)}


def _merge_oof_metadata(oof: pd.DataFrame, game_df: pd.DataFrame) -> pd.DataFrame:
    if oof is None or not len(oof):
        return pd.DataFrame() if oof is None else oof
    if "game_id" not in oof.columns:
        return pd.DataFrame()
    base = oof.copy()
    # Preserve the OOF identity key; only metadata columns that would collide
    # with the richer game frame are replaced during the merge. ``is_playoffs``
    # is listed because walk_forward_oof emits its own copy for the grading
    # split -- the game frame's version is the feature the model was fed, so
    # it wins and the OOF CSV carries exactly one column under that name.
    for col in ("home_win", "gameday", "season", "is_playoffs"):
        if col in base and col in game_df:
            base = base.drop(columns=[col])
    metadata = game_df.copy()
    metadata["game_id"] = metadata.game_id.astype(str)
    base["game_id"] = base.game_id.astype(str)
    return base.merge(metadata, on="game_id", how="left", suffixes=("", "_game"))


def _quote_age_minutes(frame: pd.DataFrame) -> pd.Series:
    """Minutes between now (UTC) and each row's provider quote stamp.

    ``price_utc`` is the FEED's own last-updated instant, so this is the age
    of the number a reader would see - not the age of our request. A run can
    fetch seconds ago and still serve a quarter-hour-old price.
    """
    if frame is None or not len(frame) or "price_utc" not in frame.columns:
        return pd.Series(dtype=float)
    stamp = pd.to_datetime(frame["price_utc"], errors="coerce", utc=True)
    now = pd.Timestamp.now(tz="UTC")
    return (now - stamp).dt.total_seconds() / 60.0


def _needs_quote_refresh(has_prices: bool, oldest_age_min: float,
                         max_age_min: float) -> bool:
    """Whether serving must re-pull prices before it publishes.

    A slate that was never priced, or whose price carries no usable stamp,
    is refreshed; so is one whose OLDEST quote is past the bar. The point is
    that the served number is the number at publish time, which the 2026-11-17
    evening run did not deliver: it attached prices before the scoring block,
    then served them ~13 minutes later while logging them as "live".
    """
    if not has_prices:
        return True
    try:
        oldest = float(oldest_age_min)
    except (TypeError, ValueError):
        return True
    return not np.isfinite(oldest) or oldest > float(max_age_min)


_QUOTE_COLUMNS = ("market_p_home", "market_logit", "overround", "price_utc",
                  "fetched_utc", "stale_minutes", "pregame_minutes",
                  "market_home_odds", "market_away_odds", "market_book",
                  "market_price_utc")


def _keep_prior_quotes(fresh: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    """Overlay a refresh on the prior quote, keeping any column it left empty.

    attach_live drops its own columns and refetches; a partial feed answer
    would otherwise blank a card that already had a price. A game the feed
    cannot re-price keeps its older number (and its older ``price_utc``, so
    the staleness stays visible instead of being disguised as fresh).
    """
    if fresh is None or not len(fresh) or prior is None or not len(prior):
        return fresh
    if "game_id" not in fresh.columns or "game_id" not in prior.columns:
        return fresh
    out = fresh.copy()
    prev = prior.drop_duplicates("game_id").set_index(
        prior.drop_duplicates("game_id").game_id.astype(str))
    gid = out.game_id.astype(str)
    for col in _QUOTE_COLUMNS:
        if col not in out.columns or col not in prev.columns:
            continue
        fill = gid.map(prev[col])
        out[col] = out[col].where(out[col].notna(), fill)
    return out


def _attach_serve_quotes(slate: pd.DataFrame, attach=None) -> pd.DataFrame:
    """Attach the live quote to the CARD frame, whatever the offset arm is doing.

    The published market pair is DISPLAY: the price a bettor can actually take
    (novig when that near-zero-margin book quotes the match, else TAB). It is
    not the offset. Gating this attach on ``_market_col`` meant any run with
    ``NBA_MARKET_OFFSET`` off - or below the coverage floor, which raises and
    never reaches here - published a card with every market field blank. That
    is the 2026-11-28 artefact: all five games ``market_book=None``,
    ``market_home_odds=None``, while the same night's NHL cards carried novig
    for all thirteen. The offset arm may be absent; the market caption may not.

    A feed outage prices nothing and must never fail the run: the columns stay
    NaN and the caller scores arm A exactly as it did before.
    """
    if slate is None or not len(slate):
        return slate
    attach = attach or market_rundown.attach_live
    try:
        fresh = attach(slate)
    except Exception as exc:  # noqa: BLE001 - a feed outage never fails a run
        logger.warning("serve quotes: live attach unavailable (%s) - "
                       "publishing no market price", exc)
        return slate
    if fresh is None or len(fresh) != len(slate):
        logger.warning("serve quotes: live attach returned %s row(s) for %d "
                       "game(s) - publishing no market price",
                       (0 if fresh is None else len(fresh)), len(slate))
        return slate
    priced = int(pd.to_numeric(
        fresh.get("market_p_home", pd.Series(dtype=float)),
        errors="coerce").notna().sum())
    shown = int(pd.to_numeric(
        fresh.get("market_home_odds", pd.Series(dtype=float)),
        errors="coerce").notna().sum())
    books = fresh.get("market_book", pd.Series(dtype=object)).dropna()
    book = (str(books.mode().iloc[0]) if len(books) else "none")
    logger.info("serve quotes: %d/%d game(s) priced, %d with a display pair "
                "(%s)", priced, len(fresh), shown, book)
    return fresh


def _refresh_serve_quotes(slate: pd.DataFrame, max_age: float,
                          attach=None) -> tuple[pd.DataFrame, bool]:
    """Re-pull the live TAB quote on the frame the CARD is written from.

    NHL twin (``nhl-backend/backend/master_pipeline._refresh_serve_quotes``).
    Phase 4 attaches prices, then scores, prices the strip and writes
    artifacts: the 2026-11-17 run attached MIN from a 00:03:39Z stamp and
    published at 00:20 while calling it "live". Past the bar this re-pulls
    once, keeps the prior number (and its stamp) where the feed is silent,
    and reports whether ``market_logit`` actually moved so the caller can
    re-score the offset arm against the price the card will show.

    The refresh targets the CARD frame, not a copy: a quote refreshed only
    into ``slate_markets`` leaves the moneyline card serving the older price
    and the probability computed from it.
    """
    if slate is None or not len(slate):
        return slate, False
    attach = attach or market_rundown.attach_live
    age = _quote_age_minutes(slate)
    oldest = float(age.max()) if len(age) else float("nan")
    priced = int(pd.to_numeric(
        slate.get("market_p_home", pd.Series(dtype=float)),
        errors="coerce").notna().sum())
    shown_age = "n/a" if not np.isfinite(oldest) else f"{oldest:.1f}"
    if not _needs_quote_refresh(priced > 0, oldest, max_age):
        logger.info("serve quotes: %d/%d game(s) priced (reused), oldest "
                    "quote %s min against a %g-min bar", priced, len(slate),
                    shown_age, max_age)
        return slate, False
    try:
        fresh = attach(slate)
    except Exception as exc:  # noqa: BLE001 - a feed outage never fails a run
        logger.warning("serve quotes: refresh unavailable (%s) - keeping "
                       "the attached quote", exc)
        return slate, False
    if (fresh is None or len(fresh) != len(slate)
            or "market_logit" not in fresh.columns):
        logger.warning("serve quotes: refresh returned %s row(s) for %d "
                       "game(s) - keeping the attached quote",
                       (0 if fresh is None else len(fresh)), len(slate))
        return slate, False
    before = pd.to_numeric(
        slate.get("market_logit", pd.Series([np.nan] * len(slate))),
        errors="coerce").to_numpy(float)
    merged = _keep_prior_quotes(fresh.reset_index(drop=True),
                                slate.reset_index(drop=True))
    for col in _QUOTE_COLUMNS:
        if col in merged.columns:
            slate[col] = merged[col].to_numpy()
    after = pd.to_numeric(slate["market_logit"], errors="coerce").to_numpy(float)
    moved = not np.allclose(before, after, equal_nan=True)
    age = _quote_age_minutes(slate)
    oldest = float(age.max()) if len(age) else float("nan")
    logger.info("serve quotes: %d/%d game(s) priced (refreshed%s), oldest "
                "quote %s min against a %g-min bar", priced, len(slate),
                ", price moved" if moved else "", 
                "n/a" if not np.isfinite(oldest) else f"{oldest:.1f}", max_age)
    if np.isfinite(oldest) and oldest > max_age:
        stale_ids = (slate.loc[_quote_age_minutes(slate) > max_age, "game_id"]
                     .astype(str).tolist())
        logger.warning(
            "serve quotes: %d game(s) still quote a price older than %g min "
            "after the refresh (%s) - the feed is lagging, so the card "
            "carries the last number it published, not a fresh one",
            len(stale_ids), max_age, ", ".join(stale_ids))
    return slate, moved


def _marketize(base: pd.DataFrame, dist: pd.DataFrame, kind: str,
                mc_meta_out: dict | None = None, expand: bool = True) -> pd.DataFrame:
    """Attach a complete NBA score/line distribution to a base game frame.

    The challenger samples its calibrated CDF; ``mc_meta_out`` records
    the draw count, seed and precision guard used by this grid expansion.

    ``expand`` prices the line grid with the challenger's identity maps.
    Both production callers reprice immediately after (OOF calibration,
    slate serving maps), which overwrites every price column, so they pass
    ``expand=False`` and skip a full Monte Carlo pass over discarded
    prices. The merge and bookkeeping columns are unaffected.
    """
    if base is None or not len(base) or dist is None or not len(dist):
        return pd.DataFrame()
    out = base.copy()
    dist_frame = dist.copy()
    if "game_id" in dist_frame:
        dist_frame["game_id"] = dist_frame.game_id.astype(str)
        out["game_id"] = out.game_id.astype(str)
        # Distribution frames already carry metadata in the normal pipeline;
        # retain only pricing columns for a stable merge.
        keep = [c for c in dist_frame.columns if c not in out.columns or c == "game_id"]
        dist_frame = dist_frame[keep]
        out = out.merge(dist_frame, on="game_id", how="inner", suffixes=("", "_dist"))
    # A distribution input may contain only OOF means (the normal path) or
    # be the slate frame itself.  In both cases expand it into the complete
    # line grid when no priced spread column is present yet.
    has_grid = any(str(c).startswith("p_home_cover_") for c in out.columns)
    if expand and ("mu_h" not in out or "mu_a" not in out or not has_grid):
        out = dist_mod.apply_distribution(out, meta_out=mc_meta_out)
    out["kind"] = kind
    out["decided"] = kind == "oof"
    out["frame_view"] = kind
    raw_ml = out.get("p_ensemble", out.get("p_home_win", np.nan))
    out["p_home_win"] = out.get("p_ensemble_calibrated", raw_ml)
    out["p_away_win"] = 1 - pd.to_numeric(out.p_home_win, errors="coerce")
    out["derived_ml"] = out.get("p_home_win_derived", np.nan)
    out["pred_home"] = out.get("mu_h", np.nan)
    out["pred_away"] = out.get("mu_a", np.nan)
    out["spread_line"] = np.nan
    out["total_line"] = np.nan
    out["has_offer"] = False
    for col in ("p_cover_offered", "p_push_offered", "p_over_offered",
                "p_under_offered", "p_push_total_offered"):
        out[col] = np.nan
    if "margin" in out:
        # The moneyline outcome label rides the merged base columns, never
        # the Monte Carlo pass, so it is written unconditionally.
        out["y_home_win"] = out.get("home_win", np.nan)
    # Settlement legs need priced fair lines; an unexpanded frame (expand=
    # False) has none yet and the repricing step below writes these legs
    # from its own prices. Gating on the columns keeps the pre-gridded
    # input path (grid present, expansion skipped) byte-identical.
    if "margin" in out and "fair_spread" in out and "fair_total" in out:
        out["y_cover_fair"] = (pd.to_numeric(out.margin, errors="coerce") >
                               pd.to_numeric(out.fair_spread, errors="coerce")).astype(float)
        out["y_push_spread_fair"] = (pd.to_numeric(out.margin, errors="coerce") ==
                                     pd.to_numeric(out.fair_spread, errors="coerce")).astype(float)
        out["y_over_fair"] = (pd.to_numeric(out.total, errors="coerce") >
                              pd.to_numeric(out.fair_total, errors="coerce")).astype(float)
        out["y_push_fair"] = (pd.to_numeric(out.total, errors="coerce") ==
                              pd.to_numeric(out.fair_total, errors="coerce")).astype(float)
        out["y_under_fair"] = 1 - out.y_over_fair - out.y_push_fair
    return out


def _score_means_stability(oof_markets: pd.DataFrame, out: Path,
                           date_c: str) -> dict[str, Any]:
    """Common-games stability of this run's score means vs the prior delivery.

    Answers "did the new mus break derived ML?" on every run without
    forensics: mean |Dmu| per side plus derived-ML AUC/logloss for the NEW
    vs PRIOR mus on the SAME decided games. A material mu move with a
    derived-ML loss is the signature the 2026-10-17 ensemble promotion left
    (-2.8 bps AUC / +6.9 bps logloss on 2,400 common games, inside noise -
    benign there, but the question deserved a standing answer, not a dig).
    Best-effort diagnostic only: {} with a logged reason when no prior
    delivery or no overlap exists. Never raises.
    """
    need = ("game_id", "mu_h", "mu_a", "p_home_win_derived", "y_home_win")
    try:
        if oof_markets is None or not len(oof_markets):
            return {"status": "no_current_oof"}
        if any(c not in oof_markets.columns for c in need):
            return {"status": "missing_columns"}
        prior = sorted(Path(out).glob("nba_run_engine_markets_*.csv"))
        prior = [p for p in prior if f"_{date_c}.csv" not in p.name]
        if not prior:
            return {"status": "no_prior_delivery"}
        prev = pd.read_csv(prior[-1],
                           usecols=lambda c: c in set(need))
        if any(c not in prev.columns for c in need):
            return {"status": "prior_missing_columns",
                    "file": prior[-1].name}
        cur = oof_markets.loc[oof_markets.y_home_win.notna(), list(need)].copy()
        cur["game_id"] = cur.game_id.astype(str)
        prev = prev.loc[prev.y_home_win.notna()].copy()
        prev["game_id"] = prev.game_id.astype(str)
        m = cur.merge(prev, on="game_id", suffixes=("", "_prior"))
        if len(m) < 100:
            return {"status": "insufficient_overlap", "n_common": int(len(m))}
        from sklearn.metrics import roc_auc_score, log_loss
        out_d: dict[str, Any] = {
            "status": "ok", "prior_file": prior[-1].name,
            "n_common": int(len(m)),
            "mean_abs_dmu_home": round(float(np.abs(
                m.mu_h - m.mu_h_prior).mean()), 4),
            "mean_abs_dmu_away": round(float(np.abs(
                m.mu_a - m.mu_a_prior).mean()), 4),
        }
        for tag, pcol, ycol in (("new", "p_home_win_derived", "y_home_win"),
                                ("prior", "p_home_win_derived_prior",
                                 "y_home_win_prior")):
            y = m[ycol].to_numpy(float)
            p = np.clip(m[pcol].to_numpy(float), 1e-12, 1 - 1e-12)
            out_d[f"derived_auc_{tag}"] = round(float(roc_auc_score(y, p)), 4)
            out_d[f"derived_logloss_{tag}"] = round(float(log_loss(y, p)), 5)
        out_d["derived_auc_delta_bps"] = round(
            10000 * (out_d["derived_auc_new"] - out_d["derived_auc_prior"]), 2)
        out_d["derived_logloss_delta_bps"] = round(
            10000 * (out_d["derived_logloss_new"]
                      - out_d["derived_logloss_prior"]), 2)
        return out_d
    except Exception as exc:  # noqa: BLE001 - diagnostic never fails a run
        logger.warning("score-means stability check skipped (%s)", exc)
        return {"status": "error", "reason": str(exc)[:200]}


def _build_injury_stints(facts, games: pd.DataFrame) -> pd.DataFrame | None:
    """Build the injury-stint table for the run, or None when it cannot bind.

    Mirrors MLB's arrangement: a dated record table collapsed into intervals,
    then reconciled against observed player-games. The reconciliation is the
    part that makes the rest safe - a player with a player-game row was in the
    game, so no absence may span it - and it can only SHORTEN an interval, so it
    can never release a real absence back into a projection.

    Returns None rather than an empty frame when the table cannot be built, and
    the caller degrades to the unfiltered pool. An injury filter that silently
    does not bind is indistinguishable from a league where nobody is hurt, so
    the two states must not be represented the same way.
    """
    import injury_stints as stints_mod
    teams = sorted(set(games.home_team.astype(str)) |
                   set(games.away_team.astype(str)))
    availability = ingestion.fetch_availability(teams)
    if availability is None or not len(availability):
        logger.warning("no availability records resolved; the projected "
                       "lineups fall back to the UNFILTERED player pool")
        return None
    rosters = [(date.today(), availability)]
    # Record BEFORE deriving stints. The history is the instrument: the roster
    # endpoint publishes current state only, so without an append-only store
    # every question about how a status behaved is permanently unanswerable.
    ingestion.record_injury_snapshot(availability, snapshot_date=date.today())
    records = stints_mod.records_from_rosters(rosters)
    if not len(records):
        # Everyone is healthy. That is a real state, not a missing one, and it
        # is reported as such rather than as a failure to fetch.
        logger.info("no active injury records for %d team(s); the projected "
                    "lineups are unfiltered by injury", len(teams))
        return None
    stints = stints_mod.build_stints(records)
    if not len(stints):
        return None

    # Reconcile against the observed player log. Without this a status that is
    # never cleared suppresses a player indefinitely, and the symptom is a
    # projection that is quietly missing a starter.
    appearances = facts.player_stats[["player_id", "gameday"]].copy() \
        if facts.player_stats is not None and len(facts.player_stats) \
        and {"player_id", "gameday"} <= set(facts.player_stats.columns) \
        else pd.DataFrame()
    if len(appearances):
        appearances["player_id"] = appearances.player_id.astype(str)
        appearances["gameday"] = pd.to_datetime(appearances.gameday,
                                                errors="coerce")
        before = len(stints)
        stints = stints_mod.reconcile_with_appearances(
            stints, appearances.dropna(subset=["gameday"]))
        if len(stints) != before:
            logger.info("appearance reconciliation closed %d stint(s) the "
                        "feed left open", before - len(stints))
    return stints


def _log_waterfall_redistribution(context: str, diagnostics: dict | None) -> None:
    """State the production waterfall outcome in the run log.

    The reweight mode is only a call argument, so without this line a review
    cannot distinguish waterfall pricing from legacy pricing. The call itself
    is behavior-tested; this log is its production receipt.
    """
    stats = diagnostics or {}
    logger.info(
        "waterfall minutes redistribution (%s): %d donor(s), %.1f minute(s) "
        "absorbed, %.1f vanished (%d no-survivor), %d spill(s)", context,
        int(stats.get("donors", 0)), float(stats.get("absorbed_weight", 0.0)),
        float(stats.get("vanished_weight", 0.0)),
        int(stats.get("vanished_no_survivor", 0)), int(stats.get("spills", 0)))


def _apply_rating_source(ratings: pd.DataFrame) -> pd.DataFrame:
    """Swap the rating value to DARKO DPM when config selects it.

    ``rapm`` leaves the incumbent frame untouched (the fall-back path).
    """
    if str(config.PLAYER_RATING_SOURCE).lower() != "darko":
        return ratings
    import player_rapm as rapm_mod
    import darko_source
    ids = rapm_mod._player_key(ratings["player_id"]).dropna()
    history = darko_source.fetch_darko_history(ids.unique())
    return rapm_mod.apply_darko_rating(ratings, history)


def _write_player_rapm(out: Path, date_c: str, facts, games: pd.DataFrame,
                      stints=None) -> str | None:
    """Build and write the player-level RAPM ratings, or report why not.

    Returns the artifact name, or None when the ratings could not be built at
    all. This never raises into the run: the ratings are published alongside
    the contract and feed nothing, so a failure to produce them is a missing
    artifact rather than a failed run. The failure is logged loudly anyway,
    because a silently-absent ratings file is indistinguishable from a league
    where nobody played.
    """
    import player_rapm as rapm_mod
    try:
        slate_dates = pd.to_datetime(games.gameday, errors="coerce").dropna()
        target = slate_dates.max() if len(slate_dates) else None
        if target is None:
            logger.warning("player RAPM skipped: the schedule has no usable date")
            return None
        seasons = sorted({ingestion.season_label(d.date())
                          for d in slate_dates})
        # refresh=True: the position table is reference data that moves inside
        # a season (call-ups, trades, first appearances), and a cache-first
        # read froze it at the season's opening night. One pull per process is
        # shared with the feature phase below.
        positions = pd.concat(
            [ingestion._fetch_positions(season, refresh=True)
             for season in seasons],
            ignore_index=True) if seasons else pd.DataFrame()
        if not len(positions):
            logger.warning("player RAPM skipped: no positions resolved for %s; "
                           "every rating would fall back to an unsegmented "
                           "prior", ", ".join(seasons) or "the window")
            return None
        teams = sorted(set(games.home_team.astype(str)) |
                       set(games.away_team.astype(str)))
        games_frame = rapm_mod.prepare_player_games(facts.player_stats, positions)
        if not len(games_frame):
            logger.warning("player RAPM skipped: the player log has no "
                           "rows to rate")
            return None
        roster_history = ingestion.load_roster_history()
        # Availability is ANNOTATED, not applied. The rating is computed for
        # every player regardless of injury, and the removal happens at pool
        # construction, where a replacement inherits the vacated slot.
        # Multiplying the rating here instead would leave the player in the
        # pool dragging the mean toward zero.
        if stints is not None:
            import injury_stints as stints_mod
            ratings = rapm_mod.build_player_rapm(
                games_frame, target_dates=pd.Series([target]),
                team_stats=facts.team_stats, roster_history=roster_history)
            ratings = stints_mod.annotate_availability(ratings, stints)
        else:
            ratings = rapm_mod.build_player_rapm(
                games_frame, target_dates=pd.Series([target]),
                team_stats=facts.team_stats, roster_history=roster_history)
            ratings["is_available"] = True
        if not len(ratings):
            logger.warning("player RAPM skipped: no player had strictly-prior "
                           "evidence as of %s", target.date())
            return None
        ratings = _apply_rating_source(ratings)
        # The rating row's own date doubles as the pool's gameday, so the
        # projected-lineup join and the artifact agree on one column. The
        # rename happens AFTER the artifact is written, because the CSV keeps
        # ``target_date`` as its label.
        path = out / config.PLAYER_RAPM_CSV.format(date=date_c)
        ratings.assign(target_date=pd.to_datetime(ratings.target_date)
                       .dt.strftime("%Y-%m-%d")).to_csv(path, index=False)

        ratings = ratings.rename(columns={"target_date": "gameday"})
        ratings["gameday"] = pd.to_datetime(ratings.gameday)
        if "team" not in ratings.columns:
            ratings["team"] = ""

        # The team-level aggregate: widen the pool, then filter, then rank.
        import lineup_projection as proj_mod
        # Cross-season membership evidence for the opening-week ramp: the
        # last-30 participated games per player, strictly before the target
        # (same PIT floor as the rating prior, no season partition). Lets
        # the pool tell veterans from rookies while the current season has
        # produced no evidence yet. Never fatal: an empty table simply
        # leaves the ramp's scaled floor as the only fallback.
        trailing = proj_mod.trailing_membership_minutes(games_frame, target)
        _waterfall = {}
        aggregates = proj_mod.projected_lineup(
            ratings, games=games, stints=stints, trailing_minutes=trailing,
            reweight="waterfall", diagnostics=_waterfall)
        _log_waterfall_redistribution("rating writer", _waterfall)
        if len(aggregates):
            agg_path = out / config.PLAYER_RAPM_AGG_CSV.format(date=date_c)
            aggregates.assign(gameday=pd.to_datetime(aggregates.gameday)
                              .dt.strftime("%Y-%m-%d")).to_csv(agg_path,
                                                              index=False)
            # 2026-10-09 log review: since the pool-eligibility mask
            # (62afdd8c) every REFUSED team-game emits its pool_size-0 mask
            # row, so whole-frame means read ~0.1 and the line looks like a
            # projection collapse on a healthy run (10-09: 6976 rows,
            # 0.1 vs 10-08's 22 slate rows at 19.5). Split the counts so the
            # line states what it measures.
            _priced_mask = aggregates.pool_size > 0
            _n_priced = int(_priced_mask.sum())
            logger.info(
                "projected lineups: %d team-game(s) (%d priced, %d "
                "pool-refusal mask rows), mean pool %.1f / healthy %.1f "
                "over priced rows", len(aggregates), _n_priced,
                len(aggregates) - _n_priced,
                float(aggregates.loc[_priced_mask, "pool_size"].mean())
                if _n_priced else 0.0,
                float(aggregates.loc[_priced_mask, "healthy_size"].mean())
                if _n_priced else 0.0)
            # The seven diff features are attached to a COPY of the slate for
            # Reporting only. They are NOT added to MONEYLINE_FEATURE_COLS:
            # that changes the model and needs its own holdout gate. The
            # family is SUPERSEDED by the nine pl_dpm_* features, which are the
            # same idea built across the whole decided frame the way MLB's
            # lineup_agg is - and this per-target-date version covers one row
            # per run, which is why it was never promoted. The verdict ships
            # INSIDE the monitor artifact so the decision is visible without
            # the run log, not scrawled on a console nobody archives.
            import lineup_projection as slate_proj
            coverage = slate_proj.feature_coverage(
                slate_proj.attach_to_slate(games, aggregates))
            for _, row in coverage.iterrows():
                logger.info("  %-32s %d/%d rows  distinct %d%s",
                            row["feature"], int(row["populated"]),
                            int(row["rows"]), int(row["distinct_values"]),
                            "  CONSTANT" if row["constant"] else "")
            populated = int(coverage.populated.max()) if len(coverage) else 0
            rows = int(coverage.rows.max()) if len(coverage) else 0
            _superseded_lineup_family = {
                "status": "SUPERSEDED",
                "note": ("per-target-date projected-lineup diffs; superseded "
                         "by the nine pl_dpm_* features built across the whole "
                         "decided frame. Never promoted to the serving "
                         "contract, so no model depends on it."),
                "populated_rows": populated,
                "frame_rows": rows,
                "features": [str(f) for f in coverage.feature]
                            if len(coverage) else [],
            }
            try:
                (out / "nba_projected_lineup_status.json").write_text(
                    json.dumps(_superseded_lineup_family, indent=1))
            except OSError as exc:
                logger.warning("projected-lineup status not written (%s)", exc)
        return path.name
    except Exception as exc:  # noqa: BLE001
        logger.warning("player RAPM ratings not written (%s); the run continues "
                       "without them", exc)
        return None


def _concat_frames(frames, what: str) -> pd.DataFrame:
    """``pd.concat`` that reads "no frames" as an empty frame, not a ValueError.

    ``pd.concat([])`` raises ``ValueError: No objects to concatenate``. That is
    a poor answer to the question being asked - "what is in the cache?" is a
    question with an empty answer on a cold cache, and it is the ONLY answer on
    a first run - and it arrives as an exception that unwinds a phase whose
    caller then degrades a whole promoted feature family to NaN. So the empty
    case is answered here, with the reason logged, and the caller gets a frame
    it can test.
    """
    kept = [f for f in frames if f is not None and len(f)]
    if not kept:
        logger.warning("%s: nothing to read", what)
        return pd.DataFrame()
    return pd.concat(kept, ignore_index=True)


def _cache_root(cache_dir: Path | None = None) -> Path:
    """The one cache root, resolved through ``ingestion``.

    This used to read ``ingestion.CACHE_DIR``, which ingestion does not
    define - it defines ``CACHE_DIR_ENV`` and resolves the root in
    ``_cache_dir()``. The attribute lookup raised, the except arm swallowed it
    to ``None``, and every cache read below quietly became a read of nothing.
    That is the shape of bug that hides: a misspelled accessor and a broad
    ``except ImportError`` in the same function, so a genuine miss is
    indistinguishable from a deliberately empty cache.
    """
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return Path(ingestion._cache_dir())


def _empty_contract_columns(frame: pd.DataFrame | None) -> list[str]:
    """Contract columns that no row in ``frame`` carries.

    ``n_features`` counts the CONTRACT, so a family that failed to build still
    reports its full width: the run in which all nine ``pl_epm`` columns went
    missing published "41 features" and a green tick, and the only trace of the
    loss was one WARNING line among four hundred. This is the counter-weight -
    a column that is in the contract and in no row is named in the summary the
    run publishes, so the fact travels with the artifact instead of scrolling
    past in a log.
    """
    if frame is None or not len(frame):
        return []
    return [col for col in config.active_moneyline_feature_cols()
            if col not in frame or not np.isfinite(
                pd.to_numeric(frame[col], errors="coerce")).any()]


def _refresh_designation_archive(games: pd.DataFrame, cache_dir=None,
                                 delivery_dir=None, today=None) -> dict:
    """Repopulate or top off the PIT designation archive inside the run.

    The training frame must never depend on a static committed archive:
    ``nba_designations.parquet`` in delivery is a seed for cold caches,
    not the source of record. Every run brings it up to date first -
    fully re-resolved when ``NBA_FULL_REPULL=1`` (every decided game day
    in the window is re-read through ``game_day_designations``, ignoring
    existing shards), otherwise incrementally topped off (only decided
    days the archive does not yet cover are fetched, then merged).

    Only strictly-past game days enter the archive; pending dates stay
    live-only via ``_slate_designations``. Shards remain the source of
    truth (rewritten from the merged frame, then ``consolidate`` rebuilds
    the cache archive and the shipped delivery copy), so a later manual
    backfill can neither clobber nor duplicate this run's rows.

    Never raises: a fetch failure keeps the existing archive under a loud
    warning, because an unfiltered pool is a degraded run, not a failed
    one. Returns a small stats dict for the run summary.
    """
    import backfill_injury_designations as bf_mod
    import nba_injury_report as ir_mod

    stats: dict = {"mode": None, "target_days": 0, "resolved_days": 0,
                    "rows": 0, "archive_rows": 0, "delivery": None,
                    "error": None, "http_403s": 0}
    # Wall clock for the phase's own summary (2026-10-25). The 2026-10-24
    # repull spent 40 of 81 minutes here and the log could not say whether
    # the time went to the host or to the parser; these figures answer that
    # for the next run. Readings only - nothing below branches on them.
    phase_started = time.perf_counter()
    try:
        delivery = Path(delivery_dir).expanduser() if delivery_dir \
            is not None else Path(config.DATA_DELIVERY_DIR)
        if games is None or not len(games) \
                or "gameday" not in games.columns:
            logger.info("designation refresh skipped: no game days in frame")
            return stats
        now_day = today or datetime.now(timezone.utc).date()
        gamedays = pd.to_datetime(games.gameday, errors="coerce").dt.date \
            .dropna()
        decided = sorted({d for d in gamedays if d < now_day})
        if not decided:
            logger.info("designation refresh skipped: no decided game days")
            return stats
        # Per-day schedule cards for the resolver (matchup + ET tipoff),
        # the same schedule the backfill hands it - never the filing-based
        # seed that drops games whose clubs had not filed yet.
        sched: dict = {}
        if "start_time_utc" in games.columns:
            for gd, away, home, stu in zip(
                    gamedays,
                    games.get("away_team", pd.Series(dtype=object)),
                    games.get("home_team", pd.Series(dtype=object)),
                    games["start_time_utc"]):
                try:
                    tip = (pd.Timestamp(stu, tz="UTC")
                           .tz_convert("America/New_York")
                           .tz_localize(None).to_pydatetime())
                    sched.setdefault(gd, []).append(
                        (f"{away}@{home}", tip))
                except Exception:  # noqa: BLE001 - that day resolves
                    continue  # via filing discovery instead
        # Current coverage from the cache archive, else the shipped copy.
        archive = pd.DataFrame()
        for cand in (bf_mod.ARCHIVE,
                     delivery / "nba_designations.parquet"):
            try:
                if Path(cand).exists():
                    cand_frame = pd.read_parquet(cand)
                    if len(cand_frame):
                        archive = cand_frame
                        break
            except Exception:  # noqa: BLE001 - try the next copy
                continue
        covered = set(pd.to_datetime(archive.gameday, errors="coerce")
                      .dt.date.dropna()) if len(archive) else set()
        full = _flag(ingestion.FULL_REPULL_ENV)
        if full:
            target = decided
            stats["mode"] = "full"
        else:
            target = [d for d in decided if d not in covered]
            stats["mode"] = "incremental"
            if not target:
                logger.info("designation archive top-off: %d decided day(s) "
                            "already covered (%d rows) - nothing to fetch",
                            len(decided), len(archive))
                stats["archive_rows"] = int(len(archive))
                return stats
        stats["target_days"] = len(target)
        logger.info("designation archive %s: resolving %d decided day(s) "
                    "%s..%s (archive covers %d day(s))",
                    "repopulate" if full else "top-off", len(target),
                    target[0], target[-1], len(covered))
        try:
            ir_mod.require_pdf_parser()
        except Exception as exc:  # noqa: BLE001 - keep the old archive
            logger.warning("designation refresh unavailable (%s); keeping "
                           "the existing archive (%d rows)", exc,
                           len(archive))
            stats["error"] = str(exc)
            stats["archive_rows"] = int(len(archive))
            return stats
        # Days resolve side by side on a bounded pool: the 2026-10-24 repull
        # spent ~50 minutes walking 629 days one at a time, ~80% of it
        # re-parsing filings its neighbours had already parsed. The pool
        # overlaps network latency and bookkeeping while the resolver's own
        # turnstile keeps the aggregate request rate exactly where the
        # serial walk had it (one number the resolver chooses, not the pool
        # size), so more workers can never ask the host for more requests
        # per second. One run-level parse cache means each distinct filing
        # is parsed once, not once per day that touches it; the aggregate
        # rate, the walks, and the merge below are unchanged, so the rows
        # are the serial run's rows in the serial run's order.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        workers = max(1, ingestion._int_env("NBA_DESIGNATION_WORKERS", 4))
        stats["workers"] = workers
        # Zero the display-only tallies so this phase's snapshot covers only
        # this phase; ``http_403_count`` stays cumulative and is differenced
        # exactly as before.
        ir_mod.reset_fetch_stats()
        resolve_started = time.perf_counter()
        refresh_403_before = ir_mod.http_403_count
        shared_parsed: dict = {}
        by_day: dict = {}

        def _resolve_one(day):
            try:
                return day, ir_mod.game_day_designations(
                    day, bf_mod.CACHE, games=sched.get(day) or None,
                    parsed=shared_parsed)
            except Exception as exc:  # noqa: BLE001 - one bad day skips
                logger.warning("designation refresh: %s unresolved (%s); "
                               "that day keeps its prior coverage", day, exc)
                return day, None

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_of = {pool.submit(_resolve_one, day): day
                         for day in target}
            for future in as_completed(future_of):
                day, frame = future.result()
                done += 1
                if frame is not None and len(frame):
                    by_day[day] = frame
                if done % 25 == 0 or done == len(target):
                    logger.info("designation archive %s: %d/%d day(s) "
                                "resolved (%d with rows)",
                                "repopulate" if full else "top-off", done,
                                len(target), len(by_day))
        resolve_seconds = time.perf_counter() - resolve_started
        frames = [by_day[day] for day in target if day in by_day]
        if not frames:
            logger.warning("designation refresh resolved nothing; keeping "
                           "the existing archive (%d rows)", len(archive))
            stats["error"] = "no days resolved"
            stats["archive_rows"] = int(len(archive))
            return stats
        new = pd.concat(frames, ignore_index=True)
        stats["resolved_days"] = len(frames)
        stats["rows"] = int(len(new))
        merged = new if full or not len(archive) else pd.concat(
            [archive, new], ignore_index=True)
        merged = merged.drop_duplicates().reset_index(drop=True)
        sort_cols = [c for c in ("gameday", "matchup", "player_report",
                                 "team") if c in merged.columns]
        if sort_cols:
            merged = merged.sort_values(sort_cols).reset_index(drop=True)
        merge_seconds = time.perf_counter() - resolve_started - resolve_seconds
        # Shards stay the source of truth: rewrite the touched windows from
        # the merged frame, then consolidate rebuilds the cache archive and
        # the shipped copy from them (a later manual backfill unions the
        # same shards, so nothing is clobbered or doubled).
        lo = pd.to_datetime(merged.gameday,
                            errors="coerce").dt.date.min()
        hi = pd.to_datetime(merged.gameday,
                            errors="coerce").dt.date.max()
        bf_mod.SHARD_DIR.mkdir(parents=True, exist_ok=True)
        if full:
            for stale in bf_mod.SHARD_DIR.glob(
                    "nba_designations_*.parquet"):
                try:
                    stale.unlink()
                except OSError:  # noqa: BLE001 - consolidate overwrites
                    pass  # what remains anyway
        mgd = pd.to_datetime(merged.gameday, errors="coerce").dt.date
        for a, b in bf_mod.chunks(lo, hi, bf_mod.CHUNK_DAYS):
            window = merged[(mgd >= a) & (mgd <= b)]
            if not len(window):
                continue
            window.to_parquet(bf_mod.shard_path(bf_mod.SHARD_DIR, a, b),
                              index=False)
        try:
            out = bf_mod.consolidate(delivery=delivery)
        except Exception as exc:  # noqa: BLE001 - shards are fresh, so
            logger.warning("designation consolidate failed (%s); writing "
                           "the archive directly from the merged frame", exc)
            out = merged
            out.to_parquet(bf_mod.ARCHIVE, index=False)
            delivery.mkdir(parents=True, exist_ok=True)
            out.to_parquet(delivery / "nba_designations.parquet",
                           index=False)
        write_seconds = (time.perf_counter() - resolve_started
                         - resolve_seconds - merge_seconds)
        stats["archive_rows"] = int(len(out))
        stats["delivery"] = str(delivery / "nba_designations.parquet")
        stats["http_403s"] = ir_mod.http_403_count - refresh_403_before
        logger.info("designation archive %s: %d day(s) resolved, %d new "
                    "row(s), archive now %d row(s) -> %s "
                    "(injury-report host answered %d 403(s) during refresh)",
                    stats["mode"], stats["resolved_days"], stats["rows"],
                    stats["archive_rows"], stats["delivery"],
                    stats["http_403s"])
        # Where the phase's wall clock went (2026-10-25, display only).
        # ``network_seconds`` and ``parse_seconds`` are WORKER-time sums, not
        # wall: fetching overlaps across the pool while parsing serializes
        # behind ``_FETCH_LOCK``, so the share each explains is read against
        # the segment figures beside it, never added to them.
        fs = ir_mod.fetch_stats()
        parsed_n = int(fs.get("parsed", 0))
        phase_seconds = time.perf_counter() - phase_started
        per_parse_ms = (1000.0 * fs.get("parse_seconds", 0.0) / parsed_n
                        if parsed_n else 0.0)
        stats["timing"] = {
            "phase_seconds": round(phase_seconds, 1),
            "resolve_seconds": round(resolve_seconds, 1),
            "merge_seconds": round(merge_seconds, 1),
            "write_seconds": round(write_seconds, 1),
            "parsed": parsed_n,
            "parse_seconds": round(float(fs.get("parse_seconds", 0.0)), 1),
            "per_parse_ms": round(per_parse_ms, 1),
            "parse_failures": int(fs.get("parse_failures", 0)),
            "disk_hits": int(fs.get("disk_hits", 0)),
            "fetched": int(fs.get("fetched", 0)),
            "requests": int(fs.get("requests", 0)),
            "network_seconds": round(float(fs.get("network_seconds", 0.0)), 1),
            "known_missing": int(fs.get("known_missing", 0)),
        }
        logger.info(
            "designation archive %s timing: %.0fs phase = resolve %.0fs + "
            "merge %.0fs + write %.0fs; filings %d parsed in %.0fs "
            "(%.0f ms each, %d unparseable), pdfs %d disk-hit / %d fetched; "
            "requests %d in %.0fs worker-time, %d 403(s), %d known-missing "
            "skip(s)",
            stats["mode"], phase_seconds, resolve_seconds, merge_seconds,
            write_seconds, parsed_n, float(fs.get("parse_seconds", 0.0)),
            per_parse_ms, int(fs.get("parse_failures", 0)),
            int(fs.get("disk_hits", 0)), int(fs.get("fetched", 0)),
            int(fs.get("requests", 0)),
            float(fs.get("network_seconds", 0.0)), stats["http_403s"],
            int(fs.get("known_missing", 0)))
        if stats["http_403s"]:
            logger.warning("injury-report host answered %d 403(s) resolving "
                           "the archive; days it throttled are uncovered, "
                           "not filled - a rate-limited refresh looks like "
                           "an empty archive", stats["http_403s"])
        return stats
    except Exception as exc:  # noqa: BLE001 - never fail the run here
        logger.warning("designation archive refresh failed (%s); training "
                       "uses the existing archive", exc)
        stats["error"] = str(exc)
        return stats


def _build_position_rapm_features(facts, games: pd.DataFrame,
                                 cache_dir: Path | None = None
                                 ) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """The eleven crossmatch, six ``star_out_*`` and six O-PTS features over the WHOLE
    decided frame, plus slate.

    This is MLB's ``lineup_agg`` construction, translated: ratings are built
    for EVERY decided game date (not one target date - the "1 of 2,779 rows"
    blocker), the position pools are projected per (game, team), and the nine
    position-segmented columns are attached with sides retained -
    ``pl_dpm_{c,f,g}_{away,home,diff}`` - the same shape as MLB's
    ``lineup_woba_mean_{home,away}`` family, segmented by position instead of
    averaged over one pool.

    POINT-IN-TIME, in both directions the contract requires:

    * every rating row is fitted over games STRICTLY BEFORE its target date
      (the guarantee ``player_rapm._prior_for`` and ``_SeasonDesign.advance``
      implement and the audit recomputes), so a player's rating for game G
      never includes game G;
    * a player designated Out/Doubtful/Recovery in the last pre-tipoff report
      is removed from THAT game's pool only. Every other game he appears in
      keeps his rating, so his absence does not erase the rolling lagged
      rating his prior games earned him - the removal is a fact about one
      game, the rating is a fact about the games he played.

    Returns ``(frame_features, slate_features)``: the seventeen columns attached
    to the decided frame and to the pending slate, or ``(None, None)`` when
    the inputs cannot support the build - a missing artifact family is a
    degraded run, not a failed one.
    """
    import lineup_projection as proj_mod
    import player_rapm as rapm_mod

    seasons = sorted({rapm_mod._season_of(d) for d in games.gameday.dropna()})
    seasons = [s for s in seasons if s]
    # Positions are FETCHED, not read out of the cache directory. The old glob
    # made this phase depend on a later phase having already written the table
    # (the ratings writer, which runs at serve time), so the first run after any
    # cache wipe - a full repull, a fresh Kaggle kernel - found nothing and
    # shipped all nine promoted features as NaN while reporting the contract's
    # full 41 columns. ``_fetch_positions`` is cache-first, so a warm cache
    # costs nothing, and it is the same accessor the ratings writer calls, so
    # the two paths cannot disagree about what a position is.
    positions = _concat_frames(
        [ingestion._fetch_positions(season, refresh=True)
         for season in seasons],
        f"positions for {', '.join(seasons) or 'the window'}")
    if not len(positions):
        logger.warning("pl_dpm features skipped: no position table; every "
                       "rating would fall back to an unsegmented prior")
        return None, None
    games_frame = rapm_mod.prepare_player_games(facts.player_stats, positions)
    if not len(games_frame):
        logger.warning("pl_dpm features skipped: the player log has no "
                       "rateable rows")
        return None, None

    # id -> "First Last", the form the injury report files players under.
    name_by_id: dict = {}
    log = facts.player_stats
    for pid, pname in zip(rapm_mod._player_id_str(log.player_id),
                          log.player_name.astype(str)):
        name_by_id.setdefault(str(pid), str(pname))

    # The PIT designations: the official report's last filing strictly before
    # each tipoff, refreshed in-pipeline BEFORE it is read (see
    # ``_refresh_designation_archive``) - the training frame must never
    # depend on a static committed archive. Every shard is read, never one
    # of them - see ``lineup_projection.load_designations`` for what picking
    # a single file did to the coverage. No artifact at all means no
    # removals, and that is logged rather than left to look like a healthy
    # league.
    try:
        _refresh_designation_archive(games)
    except Exception as exc:  # noqa: BLE001 - the refresh never raises;
        logger.warning("designation archive refresh failed (%s); training "
                       "uses the existing archive", exc)
    root = _cache_root(cache_dir)
    designations = proj_mod.load_designations(root)
    if designations is None:
        # The archive also ships IN the delivery directory (committed to the
        # repo, the way MLB ships il_stints.parquet), so a cloud run whose
        # machine cache is empty still binds the PIT removal. Delivery and
        # cache are different trees on Kaggle; checking both is what makes
        # the shipping archive more than a local convenience.
        delivery_root = Path(config.DATA_DELIVERY_DIR)
        designations = proj_mod.load_designations(delivery_root)
        if designations is not None:
            logger.info("PIT designations loaded from the delivery archive "
                        "at %s (machine cache had none)", delivery_root)
    if designations is None:
        logger.warning("no nba_designations_*.parquet in %s - the injury "
                       "removal CANNOT bind and the pools are UNFILTERED for "
                       "this run; run backfill_injury_designations.py to "
                       "restore it", root)

    decided_mask = games.home_score.notna() & games.away_score.notna()
    decided = games[decided_mask]
    pending = games[~decided_mask]

    # SLATE PARITY. Pending games resolve availability through the SAME
    # resolver history was built with: nba_injury_report.
    # game_day_designations reads the league game-day submission filing,
    # strictly before tipoff - never a late scratch, never the box
    # score. Two failure directions this closes: without it, a slate
    # date past the archive's last shard gets NO removal (the feature
    # silently off on exactly the games being bet); with a different
    # source it could read something a historical game never had.
    # Filings after this run's moment do not exist yet, so a
    # pre-submission run resolves the flagged pre-window fallback, and
    # re-running after the submission lands on the identical answer
    # history used.
    pending_dates = sorted({pd.Timestamp(d).date() for d in
                            pd.to_datetime(pending.gameday,
                                           errors="coerce").dropna().unique()})
    if pending_dates:
        designations = _slate_designations(designations, pending_dates,
                                           _pending_schedule(pending))

    dates = pd.Series(sorted(pd.to_datetime(decided.gameday).dropna().unique())
                      + sorted(pd.to_datetime(pending.gameday).dropna().unique()))
    roster_history = ingestion.fetch_roster_history(cache_dir=cache_dir)
    ratings = rapm_mod.build_player_rapm(games_frame,
                                        target_dates=pd.Series(dates),
                                        team_stats=facts.team_stats,
                                        roster_history=roster_history)
    ratings = _apply_rating_source(ratings)
    ratings = ratings.rename(columns={"target_date": "gameday"})
    ratings["gameday"] = pd.to_datetime(ratings.gameday)
    if "is_available" not in ratings.columns:
        ratings["is_available"] = True

    _waterfall = {}
    # The designations are applied INSIDE the shared builder (one path with
    # the harnesses), so they are not applied here first: the assignment is
    # idempotent, but it is a per-row Python loop over the whole rating frame
    # and paying for it twice to no effect is how a 52-minute phase becomes
    # 55. The nine, the star-out six and the O-PTS six are attached to the
    # WHOLE frame in one place,
    # then split, so the decided rows and the slate rows cannot be built by
    # two slightly different sequences.
    attached, aggregates = proj_mod.project_lineup_features(
        ratings, games, designations, name_by_id,
        reweight="waterfall", diagnostics=_waterfall)
    _log_waterfall_redistribution("position-feature build", _waterfall)
    if not len(aggregates):
        logger.warning("pl_dpm features skipped: no team-game aggregates")
        return None, None

    mask = attached.home_score.notna() & attached.away_score.notna()
    return (attached.loc[mask] if mask.any() else None,
            attached.loc[~mask] if (~mask).any() else None)


SLATE_PDF_CACHE = Path(os.path.expanduser(
    "~/.cache/sports_prediction_model/nba/injury_reports"))


def _pending_schedule(pending: pd.DataFrame) -> dict:
    """``{date: [(matchup, tipoff_ET), ...]}`` for the slate being served.

    The same schedule card the backfill hands its resolver: away@home with
    the tip converted from UTC to Eastern, so a pending game is resolved by
    its identity instead of by whichever filing happens to mention it -
    history and slate pass the resolver the same ``games`` argument.  A day
    missing a start time simply falls back to filing discovery inside the
    resolver.
    """
    schedule: dict = {}
    needed = ("gameday", "away_team", "home_team", "start_time_utc")
    if pending is None or not len(pending) or not all(
            c in pending.columns for c in needed):
        return schedule
    for gameday, away, home, start in zip(pending.gameday,
                                          pending.away_team,
                                          pending.home_team,
                                          pending.start_time_utc):
        day = pd.to_datetime(gameday, errors="coerce")
        if pd.isna(day):
            continue
        try:
            tip = (pd.Timestamp(start, tz="UTC")
                   .tz_convert("America/New_York")
                   .tz_localize(None).to_pydatetime())
        except Exception:  # noqa: BLE001 - no time: filing discovery
            continue
        schedule.setdefault(day.date(), []).append((f"{away}@{home}", tip))
    return schedule


def _slate_designations(designations, dates, schedule=None):
    """Resolve pending game days with the one resolver history used.

    ``nba_injury_report.game_day_designations`` - the game-day submission
    window, first filing at/after its close, strictly before tipoff - for
    each pending date, given the slate's own schedule card (``schedule``,
    the same ``games`` argument the backfill passes history), unioned with
    the backfilled archive. The archive is authoritative for the past;
    this is the same table extended to the present, so train and serve
    differ only in which days have happened.

    Never raises: a fetch failure or an empty result leaves the archive
    untouched and logs, because an unfiltered pool is a degraded run, not
    a failed one. A date with no slate (no games, no filings) contributes
    nothing by construction.
    """
    import nba_injury_report as ir_mod
    rows = []
    for day in dates:
        try:
            frame = ir_mod.game_day_designations(
                day, SLATE_PDF_CACHE,
                games=(schedule or {}).get(day) or None, timeout=10)
        except Exception as exc:  # noqa: BLE001 - degrade loudly, not fatal
            logger.warning("slate designations for %s not resolved (%s); "
                           "that date relies on the archive", day, exc)
            continue
        if len(frame):
            rows.append(frame)
    if ir_mod.http_403_count:
        # fetch_report's contract: a run whose counter ends high must not
        # be trusted as complete - a rate-limited filing answers exactly
        # like an empty archive, so say the count where the result is read.
        logger.warning("injury-report host answered %d 403(s) resolving "
                       "the slate; designation coverage may be incomplete",
                       ir_mod.http_403_count)
    if not rows:
        logger.info("no live slate designations for %s - archive only "
                    "(pre-submission run or no filings yet)",
                    ", ".join(str(d) for d in dates))
        return designations
    live = pd.concat(rows, ignore_index=True)
    filled = int((live.status.astype(str).str.strip() != "").sum())
    logger.info("slate designations resolved live: %d record(s) across "
                "%d date(s), %d with a submission status", len(live),
                len(rows), filled)
    if designations is None or not len(designations):
        return live
    # Live rows FIRST: for a pending date the run-time read of the
    # submission is the fresher authority, and dedupe keeps the first.
    combined = pd.concat([live, designations], ignore_index=True)
    subset = [c for c in ("gameday", "team", "player")
              if c in combined.columns]
    return combined.drop_duplicates(subset=subset or None)


def _power_state(game_df: pd.DataFrame):
    events = feat_mod.team_events(game_df)
    _, ratings = feat_mod._elo_apply(events)
    decided = events[events.team_win.notna()]
    records = {}
    for team, group in decided.groupby("team"):
        records[team] = (int((group.team_win >= 0.5).sum()),
                         int((group.team_win < 0.5).sum()))
    point_diff = decided.groupby("team").net_from_team.sum().to_dict()
    # Derived MLB-contract columns (l10, home/away win%% splits) computed off
    # the same decided rows. ``team_events`` is already sorted by
    # (gameday, game_id, team), so a transform("size") cumcount is
    # chronological within each team and _seq >= n-10 selects the team's
    # most recent 10 decided games.
    home_w = decided[decided.is_home].groupby("team").team_win.sum()
    home_n = decided[decided.is_home].groupby("team").size()
    away_w = decided[~decided.is_home].groupby("team").team_win.sum()
    away_n = decided[~decided.is_home].groupby("team").size()
    seq = decided.groupby("team").cumcount()
    nmax = seq.groupby(decided.team).transform("max")
    last10 = decided[seq >= nmax - 9]
    l10_agg = last10.groupby("team").team_win.agg(
        w=lambda s: float((s >= 0.5).sum()), n="size")
    teams = list(records)
    derived = pd.DataFrame({
        "l10": [f"{int(l10_agg.loc[t, 'w'])}-{int(l10_agg.loc[t, 'n'] - l10_agg.loc[t, 'w'])}"
                if t in l10_agg.index else "" for t in teams],
        "home_pct": [round(float(home_w.get(t, 0.0)) / max(int(home_n.get(t, 0)), 1), 3)
                     if int(home_n.get(t, 0)) else np.nan for t in teams],
        "away_pct": [round(float(away_w.get(t, 0.0)) / max(int(away_n.get(t, 0)), 1), 3)
                     if int(away_n.get(t, 0)) else np.nan for t in teams],
    }, index=teams)
    return ratings, records, point_diff, derived


def _validate_slate_contract(slate: pd.DataFrame,
                             slate_markets: pd.DataFrame) -> None:
    """Validate the two distinct pending-slate contracts before publication.

    The raw slate carries identity and model/score predictions.  Fair lines
    are produced by the distribution marketizer and therefore live on
    ``slate_markets``; ``away_win_prob_model`` is synthesized by the serving
    writer from the home probability rather than persisted on the slate.
    """
    if slate is None or not len(slate):
        return
    slate_required = {
        "game_id", "home_team", "away_team", "home_win_prob_model", "mu_h", "mu_a",
    }
    missing = slate_required - set(slate.columns)
    if missing:
        raise RuntimeError(f"NBA slate contract missing {sorted(missing)}")
    market_required = {"game_id", "fair_spread", "fair_total"}
    missing_markets = market_required - set(slate_markets.columns)
    if missing_markets:
        raise RuntimeError(
            f"NBA slate market contract missing {sorted(missing_markets)}")

    slate_ids = slate.game_id.astype(str)
    market_ids = slate_markets.game_id.astype(str)
    if slate_ids.duplicated().any() or market_ids.duplicated().any():
        raise RuntimeError("NBA slate contract contains duplicate game_id values")
    if set(slate_ids) != set(market_ids):
        raise RuntimeError("NBA slate and market contract game_id sets differ")
    for column in ("mu_h", "mu_a"):
        values = pd.to_numeric(slate[column], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            raise RuntimeError(f"NBA slate contract has non-finite {column}")
    # A game with no market price has no offset prediction: the offset arm
    # intentionally leaves it NaN rather than substituting another model's
    # probability under the offset's name (NHL's serving rule), and the card
    # writer publishes null there. The finite check therefore covers PRICED
    # rows only; an unpriced row is the documented feed-outage state. A NaN
    # on a priced row is still a broken model and must fail the contract.
    probs = pd.to_numeric(slate["home_win_prob_model"],
                          errors="coerce").to_numpy(float)
    if "market_logit" in slate.columns:
        priced = pd.to_numeric(slate["market_logit"],
                               errors="coerce").notna().to_numpy()
    else:
        priced = np.ones(len(slate), dtype=bool)
    if not np.isfinite(probs[priced]).all():
        raise RuntimeError("NBA slate contract has non-finite home_win_prob_model")
    for column in ("fair_spread", "fair_total"):
        values = pd.to_numeric(slate_markets[column], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            raise RuntimeError(f"NBA slate market contract has non-finite {column}")


def _prune(out_dir: Path, date_c: str, seen: set) -> None:
    anchor = datetime.strptime(date_c, "%Y%m%d").date()
    dates = {(anchor - pd.Timedelta(days=i).to_pytimedelta()).strftime("%Y%m%d")
             for i in range(10)}
    board = {date_c}
    for path in out_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        if retention_policy.classify_artifact(rel, seen, dates, dates, board,
                                               date_c, {}) == "stale":
            try:
                path.unlink()
            except OSError:
                pass


#: Delivery is on by default when a token is present, and off without one, so a
#: workstation run syncs nothing and says so while a Kaggle run - which has a
#: token - publishes. ``NBA_PUSH=0`` forces the skip; ``NBA_PUSH=1`` forces the
#: attempt even without a token, which then fails loudly rather than quietly.
PUSH_ENV = "NBA_PUSH"
REPO_URL_ENV = "GITHUB_REPO_URL"
TOKEN_ENV = "GITHUB_TOKEN"
BRANCH = "main"
DELIVERY_REL = "nba-backend/data_delivery"


def _push_enabled() -> tuple[bool, str]:
    """Whether to publish, and the honest reason if not."""
    raw = str(os.environ.get(PUSH_ENV, "")).strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False, f"{PUSH_ENV} is set to {raw!r}"
    if not str(os.environ.get(TOKEN_ENV, "")).strip():
        if raw in {"1", "true", "yes", "on"}:
            return True, ""  # asked for explicitly: let it fail loudly
        return False, (f"no {TOKEN_ENV} in the environment, so there is "
                       f"nothing to authenticate a push with")
    return True, ""


def _remote_url(repo_root: Path) -> str:
    """The push remote: an explicit override, else this checkout's origin.

    Read from the checkout rather than hardcoded, so the pipeline publishes to
    whatever it was cloned from - which on Kaggle is already the right repo.
    """
    override = str(os.environ.get(REPO_URL_ENV, "")).strip()
    if override:
        return override
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "remote", "get-url",
                              "origin"], capture_output=True, text=True,
                             timeout=30)
        url = out.stdout.strip()
        if out.returncode == 0 and url:
            return url
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not read the origin remote: %s", exc)
    return ""


def feature_importance_decomposition(
        final_models: dict[str, dict],
        weights: dict[str, float]) -> dict | None:
    """Blend-weighted feature importance, with the blend taken apart.

    The drift table's MODEL WEIGHT column used to publish an explicit
    ``{feature: 0.0}`` - a correct sum wearing a wrong answer, which every
    dashboard downstream reads as "no feature carries any of the model".
    Mirrors MLB's ``feature_importance_weights``: each member's importances
    are normalised internally, then averaged with the member's share of the
    ensemble blend.  Tree members contribute split-gain importance; the
    elastic-net member contributes its STANDARDISED |coefficient| (per-SD
    importance: ``coef_`` is fit on z-scored columns, so |coef| is the logit
    swing per 1 SD - scale-free units that sit alongside tree gain) scattered
    from its diff-sliced matrix back to active-column positions through the
    preprocessor's fitted column geometry.  Until 2026-10-04 that scatter
    multiplied by the preprocessor's stds as well, double-counting scale:
    elo_diff (std ~126.8) absorbed 68-94% of MODEL WEIGHT that way, while
    per-SD the shipped elastic net puts it at ~17%, in line with the trees'
    9-16%.

    The MODEL WEIGHT column is a blend-weighted average, so when one member
    holds ~all the weight the column IS that member's importance profile
    and the others are absent from it entirely - measured on 2026-10-01, the
    drift table published ``elo_diff`` at 78.627% while the elastic net held
    82.56% of the blend with 94.4% of its own mass on that column under the
    old coef*std reporting (per-SD: ~17%) and the trees' own profiles put it
    at 9-16%. A reader could only reconstruct
    that arithmetic by rerunning the pipeline, so the decomposition ships
    beside the column instead:

    * ``model_weight`` - the published column itself (percentages, sums
      to 100), exactly what ``feature_importance_weights`` returns;
    * ``member_shares`` - each contributing member's normalised share of
      the served blend (a member at share 0 IS recorded: being multiplied
      out of the column is the finding, not a reason to disappear);
    * ``member_profiles`` - each contributing member's OWN importance
      profile (percentages, sums to 100), so
      ``model_weight[f] = sum(member_shares[m] * member_profiles[m][f])``
      can be verified by hand.

    Returns None when no member exposes importances - the caller then omits
    the column rather than publishing a fabricated zero.
    """
    cols = config.active_moneyline_feature_cols()
    nfc = len(cols)
    agg = np.zeros(nfc)
    contributors: dict[str, float] = {}
    profiles: dict[str, dict[str, float]] = {}
    raw = {name: max(float(weights.get(name, 0.0)), 0.0) for name in final_models}
    total = sum(raw.values())
    slice_cols = feat_mod.linear_feature_columns()
    contributed = False
    for name, entry in final_models.items():
        model = entry.get("model") if isinstance(entry, dict) else entry
        pre = entry.get("pre") if isinstance(entry, dict) else None
        share = raw[name] / total if total > 0 else 1.0 / max(len(final_models), 1)
        try:
            if hasattr(model, "feature_importances_"):
                imp = np.asarray(model.feature_importances_, dtype=float).ravel()
            elif hasattr(model, "coef_"):
                coef = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
                imp = coef
                if name in ml_mod.LINEAR_MEMBERS:
                    # coef_ is slice-shaped (diff columns only, standardised),
                    # so |coef| already IS the per-SD importance: the slice
                    # only needs mapping back to its active column through
                    # the preprocessor's fitted geometry (stds present,
                    # finite and positive over the slice - a fittedness
                    # check, NOT a multiplier). Multiplying by std here
                    # double-counted scale and read elo_diff (std ~126.8)
                    # as 68-94% of MODEL WEIGHT on 2026-09/10; per-SD the
                    # shipped member puts it at ~17%.
                    if (pre is None or getattr(pre, "stds", None) is None
                            or len(coef) != len(slice_cols)):
                        continue
                    fitted_stds = (pd.to_numeric(pre.stds, errors="coerce")
                                   .reindex(slice_cols).to_numpy(dtype=float))
                    if (not np.all(np.isfinite(fitted_stds))
                            or (fitted_stds <= 0).any()):
                        continue
                    full = np.zeros(nfc)
                    index = {c: i for i, c in enumerate(cols)}
                    for col, importance in zip(slice_cols, coef):
                        if col in index:
                            full[index[col]] = importance
                    imp = full
            else:
                continue
            # Tree members trained with team-ID categoricals carry a longer
            # vector; the categoricals sit AFTER the numeric active columns,
            # so the trim keeps exactly the serving width.
            if len(imp) > nfc:
                imp = imp[:nfc]
            if len(imp) != nfc or imp.sum() <= 0 or not np.all(np.isfinite(imp)):
                continue
        except Exception:  # noqa: BLE001 - one opaque member cannot kill the report
            continue
        profile = imp / imp.sum()
        agg += share * profile
        contributed = True
        # Record which members actually reached the published column. A
        # member at share 0 is multiplied out before the sum, so when the
        # blend is concentrated the "MODEL WEIGHT" column is one member's
        # opinion wearing the model's name - measured on 2026-09-29, where
        # the monitor published elo_diff at 91% while xgboost's and
        # lightgbm's own importances put it at 13% and 16% respectively.
        # The zero-share member keeps its own profile in the disclosure:
        # the trees' 9-16% is precisely the evidence that the column is
        # the elastic net's opinion, not the ensemble's.
        contributors[name] = round(share, 4)
        profiles[name] = {c: round(float(v), 4)
                          for c, v in zip(cols, profile * 100.0)}
    if not contributed or agg.sum() <= 0:
        return None
    model_weight = {c: round(float(w), 4)
                    for c, w in zip(cols, agg / agg.sum() * 100.0)}
    return {"model_weight": model_weight,
            "member_shares": contributors,
            "member_profiles": profiles}


def feature_importance_weights(final_models: dict[str, dict],
                               weights: dict[str, float]) -> dict[str, float] | None:
    """The MODEL WEIGHT column: the blended view of the decomposition.

    Thin wrapper over :func:`feature_importance_decomposition` for callers
    that want only the published column; the drift table and every existing
    consumer keep this exact contract (percentages summing to 100, None when
    no member exposes importances).
    """
    decomp = feature_importance_decomposition(final_models, weights)
    return decomp["model_weight"] if decomp else None


def _sync_data_delivery(repo_root: Path, date_c: str | None = None,
                        seen: set | None = None) -> dict:
    """Publish this run's artifacts to ``nba-backend/data_delivery`` on main.

    Mirrors MLB's Phase 5: a throwaway clone, the run's artifacts copied in,
    one commit, a push that retries on rejection, and a verification of the
    remote tree before the run is allowed to call itself a success.

    This used to be a no-op returning ``staged_files: []``, which meant a
    Kaggle run wrote its 19 artifacts into an ephemeral working directory and
    lost them at session end while ``data_delivery`` on ``main`` stayed empty.
    NBA was the only sport not publishing.

    One deliberate difference from MLB: the whole delivery directory is staged,
    not just files whose mtime moved. MLB needs the mtime filter because it
    ships a directory that accumulates across runs; NBA's ``_prune`` runs
    immediately before this call and has already deleted every artifact the run
    did not regenerate, so the directory's contents *are* this run's set.
    """
    delivery = DELIVERY_REL
    enabled, reason = _push_enabled()
    if not enabled:
        return {"pushed": False, "staged_files": [], "delivery_scope": delivery,
                "skipped": reason}

    source = config.DATA_DELIVERY_DIR
    if not source.exists():
        return {"pushed": False, "staged_files": [], "delivery_scope": delivery,
                "skipped": f"{source} does not exist; nothing to publish"}

    repo_url = _remote_url(repo_root)
    if not repo_url:
        raise RuntimeError(
            "NBA artifact delivery needs a remote to push to. Set "
            f"{REPO_URL_ENV} or clone with an origin remote; refusing to "
            "report a successful run whose artifacts were not published.")

    token = str(os.environ.get(TOKEN_ENV, "")).strip()
    auth_url = (repo_url.replace("https://", f"https://{token}@")
                if token and repo_url.startswith("https://") else repo_url)

    import git
    from github_sync import (push_with_retry, sync_remote_tip,
                             verify_pushed_paths)

    artifacts = sorted(p for p in source.rglob("*") if p.is_file())
    if not artifacts:
        return {"pushed": False, "staged_files": [], "delivery_scope": delivery,
                "skipped": "this run produced no artifacts to publish"}

    tmp_dir = tempfile.mkdtemp(prefix="nba_sync_")
    try:
        repo = git.Repo.clone_from(auth_url, tmp_dir, branch=BRANCH, depth=1)
        dest_root = Path(tmp_dir) / DELIVERY_REL
        dest_root.mkdir(parents=True, exist_ok=True)
        staged: list[str] = []
        for artifact in artifacts:
            rel = artifact.relative_to(source).as_posix()
            dest = dest_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifact, dest)
            staged.append(f"{delivery}/{rel}")

        # Rolling-retention parity (2026-11-13 audit): the fresh clone still
        # carries every artifact ever published, so a file the local pruner
        # removed is resurrected here and re-committed - that is how the NBA
        # tree reached 45 boards / 1.37 GB across 45 days while the 10-day
        # window deleted them locally on every run. Run the same pruner over
        # the clone and let the commit carry its verdict, deletions included.
        removed: list[str] = []
        if date_c is not None and seen is not None:
            before = {p for p in dest_root.rglob("*") if p.is_file()}
            _prune(dest_root, date_c, set(seen))
            removed = sorted(f"{delivery}/{p.relative_to(dest_root).as_posix()}"
                             for p in before if not p.exists())
            if removed:
                print(f"retention: {len(removed)} stale artifact(s) deleted "
                      f"from the delivery and staged for removal")

        def _restage() -> None:
            for rel in staged:
                dest = Path(tmp_dir) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / rel[len(delivery) + 1:], dest)
            repo.index.add(staged)
            if removed:
                repo.index.remove(removed, working_tree=False)
            repo.index.commit(
                f"Update NBA features + predictions: "
                f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")

        repo.index.add(staged)
        if removed:
            repo.index.remove(removed, working_tree=False)
        repo.index.commit(f"Update NBA features + predictions: "
                          f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        push_with_retry(repo, BRANCH, restage=_restage, log=print)
        verify_pushed_paths(repo, BRANCH, staged)
        return {"pushed": True, "staged_files": staged,
                "removed_files": removed,
                "delivery_scope": delivery,
                "commit": repo.head.commit.hexsha}
    except Exception as exc:  # noqa: BLE001 - reported, then fatal below
        raise RuntimeError(
            f"NBA artifact delivery did not complete: {exc}. The artifacts are "
            f"intact under {source} on this machine; refusing to report a "
            f"successful run whose delivery failed.") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run(run_date: str | None = None, out_dir: str | Path | None = None,
        skip_pull: bool = False) -> dict:
    # PARSER PREFLIGHT, before any work: without pdfplumber not ONE
    # game-day filing parses, so every pending date silently falls back to
    # the archive and a slate date past the archive ships UNFILTERED while
    # the run still reports ok (2026-10-04 lost all 696 filings this way
    # and filed the run green). Fail at second zero with the install line
    # instead of after an hour of ingest and fit.
    import nba_injury_report as ir_mod
    ir_mod.require_pdf_parser()
    # One pull per season per RUN, not per process: the two position phases
    # share it, and a process that runs twice (or a long-lived server that
    # writes the ratings table) must not inherit the first run's table.
    ingestion.clear_positions_memo()
    global _log_path
    # PYTEST_CURRENT_TEST covers in-test run() calls, pytest being loaded
    # covers collection-time imports; a production launch has neither.
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        _log_path = None
    else:
        _log_path = install_run_log_tee(config.DATA_DELIVERY_DIR)
        install_crash_log_pusher(_log_path)
    started = time.time()
    out = Path(out_dir) if out_dir else config.DATA_DELIVERY_DIR
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    run_day = run_date or datetime.now().strftime("%Y-%m-%d")
    date_c = run_day.replace("-", "")
    # Display only.  If this never draws (no tty, no tqdm, NBA_PROGRESS=0) the
    # run below is byte-for-byte the run it was before it existed.
    prog = progress.phases(PHASES)

    def _step(name: str, done: str = "") -> None:
        """Banner a phase, tick the bar, and print MLB's ``✅`` result line.

        One call, so a phase cannot be announced without being counted and the
        banner cannot disagree with the bar about how far the run got.  The
        ``✅`` carries the numbers, which is what makes the log readable
        afterwards: a run that took ten minutes should leave behind ten minutes
        worth of evidence, not a single line at the end.
        """
        progress.banner(name)
        prog.advance(name)
        if done:
            progress.ok(done)

    progress.banner("PHASE 1-3  NBA data acquisition - ESPN schedule, "
                    "stats.nba.com features, play-by-play")
    facts = ingestion.load_ingested(
        use_cache=not skip_pull,
        allow_download=not skip_pull,
    )
    progress.ok(f"facts: {len(facts.games)} games, "
                f"{len(facts.player_stats)} player rows, "
                f"{len(facts.team_events)} event rows, "
                f"{len(facts.play_by_play)} play-by-play actions")
    # The three ingest phases are one call - ``load_ingested`` owns all three
    # upstreams - so the labels are ticked together here. They are separate
    # labels because the three upstreams fail independently, and a run that
    # died during the play-by-play sweep should say so rather than reporting
    # that feature-building failed. ``load_ingested`` measures the split, so
    # each label carries ITS upstream's seconds instead of the whole call
    # landing on the first one (2026-10-25 log review: "ingest schedule
    # 20m44s, ingest features 0s, ingest play-by-play 0s" while the sweep
    # alone was 16m50s of that 20m44s). Missing timing falls back to the
    # measured gap, which is exactly the old behavior.
    _ingest_seconds = _ingest_phase_seconds(ingestion.ingest_timing())
    for _name in PHASES[:3]:
        prog.advance(_name, elapsed=_ingest_seconds.get(_name))
    games = ingestion.eligible_games(facts.games)
    # Settled is not "has a score": it is "has a score AND player lines". A
    # finished game nobody in the season log played - a postponement, the NBA
    # Cup final, an all-star game - would otherwise be a training row whose
    # every feature is NaN, and a model fits NaN rather than rejecting it.
    settled = ingestion.trainable_games(games)
    pending = games[games.home_score.isna() | games.away_score.isna()].copy()
    # The slate is "games with no result yet", and a postponed game has no
    # result *because it is not being played*. Leaving it in makes the run
    # report games nobody is going to see, which is what put a January 2025
    # postponement on a board dated October 2026.  The same rule as
    # ``build_slate_features``, and deliberately so: the count this line
    # reports and the rows that get written have to agree.
    if "game_status_detail" in pending.columns and len(pending):
        postponed = pending.game_status_detail.astype(str).map(
            ingestion.sources.is_postponed_detail)
        if postponed.any():
            # The count and the id list have to agree: a head(5) here
            # once reported "11 postponed games" against five ids, which
            # reads as six games vanishing into a truncated log line.
            # Every id is listed, bounded so a pathological slate cannot
            # write an unbounded line.
            ids = sorted(pending.loc[postponed, "game_id"].astype(str))
            shown = ", ".join(ids[:25])
            if len(ids) > 25:
                shown += f" (+{len(ids) - 25} more)"
            logger.info("excluding %d postponed game(s) from the slate: %s",
                        len(ids), shown)
            pending = pending[~postponed].copy()
    # MLB parity (2026-10-31): a game already underway has no result *because
    # it is being played right now*, and it STAYS in the slate. The ingestion
    # door nulls running scores, so it prices from strictly pre-tip features;
    # serving labels it Live (never Scheduled); the card writer's tipoff lock
    # keeps the last pre-tip probabilities across re-runs; the state-keyed
    # outcome guards keep it out of the decided frame until it finishes.
    # (The 2026-10-22 exclusion this replaces deleted tipped games from the
    # board entirely - absence mistaken for honesty. Correct labeling keeps
    # the full slate visible without minting fake pre-game predictions.)
    if len(pending):
        _uw_state = (pending["game_state"]
                      if "game_state" in pending.columns else None)
        _uw_detail = (pending["game_status_detail"].astype(str)
                       if "game_status_detail" in pending.columns else None)
        if _uw_detail is not None:
            _uw_states = (_uw_state if _uw_state is not None
                           else [None] * len(pending))
            _underway = pd.Series(
                [ingestion.sources.is_underway(s, d)
                 for s, d in zip(_uw_states, _uw_detail)],
                index=pending.index)
            if _underway.any():
                _ids = sorted(pending.loc[_underway, "game_id"].astype(str))
                _shown = ", ".join(_ids[:25])
                if len(_ids) > 25:
                    _shown += f" (+{len(_ids) - 25} more)"
                logger.info("carrying %d underway game(s) as Live (frozen "
                            "pre-tip pricing): %s", len(_ids), _shown)
    if len(settled) < max(10, config.MIN_VAL_FOLD_GAMES):
        raise RuntimeError("NBA window has too few settled eligible games for walk-forward training")

    _features_started = time.perf_counter()
    game_df = feat_mod.build_game_features(settled, facts.team_stats,
                                           facts.team_events)
    logger.info("game feature build: %.0fs (%d decided game(s), %d column(s))",
                time.perf_counter() - _features_started, len(settled),
                len(game_df.columns))
    # The nine position-segmented lineup features, the six star-out
    # availability features and the six O-PTS expected-points features, built
    # across the WHOLE decided frame the way MLB's
    # lineup_agg is, and attached to the slate for scoring. Before the
    # walk-forward: the features are part of the contract
    # now, so the OOF metrics the run publishes are the metrics OF the
    # contract, not of a contract missing its newest columns. A build failure
    # degrades to NaN columns (imputed downstream) under a loud warning; it
    # never aborts the run, because a missing feature family is a worse
    # artifact, not a broken one.
    _pl_started = time.perf_counter()
    _projected_cols = [*config.PLAYER_RAPM_POSITION_FEATURE_COLS,
                       *config.STAR_OUT_FEATURE_COLS,
                       *config.O_PTS_FEATURE_COLS]
    try:
        _pl_frame, _pl_slate = _build_position_rapm_features(facts, games)
    except Exception as exc:  # noqa: BLE001
        logger.warning("projected-lineup feature build failed after %.0fs "
                       "(%s); the twenty-one columns will be NaN on this run",
                       time.perf_counter() - _pl_started, exc)
        _pl_frame = _pl_slate = None
    else:
        logger.info("projected-lineup feature build: %.0fs (%d row(s), "
                    "%d feature column(s))",
                    time.perf_counter() - _pl_started,
                    len(_pl_frame) if _pl_frame is not None else 0,
                    len(_projected_cols))
    if _pl_frame is not None and len(_pl_frame):
        # ``build_game_features`` pre-creates the twenty-one projected-lineup
        # columns (all-NaN, the always-create rule in _attach_contract). Drop
        # them first: merged on top of them the bare names would keep the NaN
        # versions and the real values would land in suffixed copies nobody
        # reads - the contract carrying empty features with no error, which is
        # the exact failure the first A/B run exhibited.
        game_df = game_df.drop(columns=[
            c for c in _projected_cols if c in game_df.columns])
        # The nine position features PLUS their eligibility mask (2026-10-08
        # coverage audit): ``_eligible_<feature>`` is what lets coverage() tell
        # a pool REFUSAL (minutes floor / 30-day recency / no listed centre -
        # source-supported, STRUCTURAL with a reason) from a build hole
        # (unexplained, keeps its alarm). Underscore provenance rides the merge
        # alongside the values, the same convention ``_measured_*`` uses, and
        # is never a model input: every feature view is spelled out in config.
        # The six star-out columns ride the same merge and have no mask: their
        # zero is a measured "nobody out", not a refusal.
        _pl_mask = [c for c in _pl_frame.columns
                    if c.startswith("_eligible_pl_dpm_")]
        game_df = game_df.drop(columns=[c for c in _pl_mask
                                        if c in game_df.columns])
        game_df = game_df.merge(
            _pl_frame[["game_id"] + _projected_cols + _pl_mask],
            on="game_id", how="left")
        _pl_attached = int(
            game_df[config.PLAYER_RAPM_POSITION_FEATURE_COLS[0]]
            .notna().sum())
        logger.info("pl_dpm features attached: %d/%d decided rows carry them",
                    _pl_attached, len(game_df))
        _star_attached = int(
            game_df[config.STAR_OUT_FEATURE_COLS[0]].notna().sum())
        logger.info("star-out features attached: %d/%d decided rows carry "
                    "them", _star_attached, len(game_df))
        _opts_attached = int(
            game_df[config.O_PTS_FEATURE_COLS[0]].notna().sum())
        logger.info("o-pts features attached: %d/%d decided rows carry "
                    "them", _opts_attached, len(game_df))
        if _pl_attached < len(game_df):
            # An unattached row is NaN on all nine position columns, and
            # a bare fraction does not say WHY. The pool gates
            # (PLAYER_EPM_POOL_LOOKBACK_DAYS / RECENCY_DAYS / MIN_MINUTES)
            # have no in-season evidence at the start of a season - a
            # player's last appearances live in the PRIOR season,
            # outside the lookback - so bucketing the gap by days into
            # its season separates that structural hole from a genuine
            # build regression.
            _gaps = game_df[game_df[
                config.PLAYER_RAPM_POSITION_FEATURE_COLS[0]].isna()]
            _gap_days = pd.to_datetime(_gaps.gameday, errors="coerce")
            _all_days = pd.to_datetime(game_df.gameday, errors="coerce")
            _labels = pd.Series(
                [ingestion.season_label(d.date()) if pd.notna(d) else "?"
                 for d in _all_days], index=game_df.index)
            _season_start = _all_days.groupby(_labels).min()
            _gap_age = (_gap_days - pd.to_datetime(
                _labels.loc[_gaps.index].map(_season_start),
                errors="coerce")).dt.days
            _lookback = int(config.PLAYER_EPM_POOL_LOOKBACK_DAYS)
            _recency = int(config.PLAYER_EPM_RECENCY_DAYS)
            _n_look = int((_gap_age < _lookback).sum())
            _n_rec = int(((_gap_age >= _lookback)
                          & (_gap_age < _recency)).sum())
            _n_rest = int(len(_gaps) - _n_look - _n_rec)
            logger.info(
                "pl_dpm coverage gap: %d/%d decided rows lack position-rapm "
                "features; by days into their season: %d within the "
                "%d-day pool lookback, %d more within the %d-day "
                "recency window, %d beyond it - early-season rows are "
                "structural, not a build failure",
                len(_gaps), len(game_df), _n_look, _lookback,
                _n_rec, _recency, _n_rest)
    # Odds history (NHL parity): Phase 2 maintains its own TAB/Novig price
    # history. TAB is the offset series, Novig the raw display price.
    # Never raises - a one-run-stale history is late, not broken.
    if os.environ.get("NBA_ODDS_REFRESH", "1").strip().lower() in ("0", "false", "no", "off"):
        logger.info("odds history: skipped (NBA_ODDS_REFRESH=0)")
    else:
        try:
            try:
                from backend import odds_history as _odds_hist
            except ImportError:
                import odds_history as _odds_hist
            _oh = _odds_hist.refresh()
            logger.info("odds history: %s rows (+%s new, %s moved) from %s request(s) in %ss",
                        _oh.get("rows"), _oh.get("added"), _oh.get("updated"),
                        _oh.get("fetched"), _oh.get("elapsed"))
        except Exception as _oh_exc:
            logger.warning("odds history: refresh failed, continuing: %s", _oh_exc)

    # Canonical (date_col, game_id) order: the one order every fold index is
    # valid for. See folds.canonical_sort for why a single-column sort is not
    # enough — fold labels are positional, and the tree members are
    # row-order sensitive under a fixed seed.
    game_df = folds_mod.canonical_sort(game_df, "gameday")
    fold_diag: dict = {}
    fold_list = folds_mod.make_folds(game_df, diagnostics=fold_diag)
    fold_info = folds_mod.fold_summary(fold_list)
    fold_info.update(fold_diag)
    for _block_key in ("oof_regular", "oof_postseason", "oof_provisional",
                       "oof_all"):
        fold_info.setdefault(_block_key, {"n": 0, "sufficient": False})
    if not fold_list:
        raise RuntimeError("NBA walk-forward produced no eligible folds after 30-day warm-up")
    _step("features", f"{len(game_df)} games, "
                      f"{len(config.active_moneyline_feature_cols())} features, "
                      f"{len(fold_list)} folds")

    # The slate frame is DATA, not model output - it needs only the schedule
    # and the stat ladders, so it is built before training and survives a
    # training failure. MLB's phase-4 shape: the model block is contained, a
    # failure inside it is recorded and the run still ships every artifact
    # the surviving phases can produce (power rankings, ratings, player RAPM,
    # the feature contract, drift/coverage) and exits with status "failed"
    # so the scheduler files it red. A crash here used to abort ``run``
    # outright, and a run that trains on Monday publishes nothing on Monday -
    # the board went stale even though the data side of the pipeline was
    # perfectly healthy.
    slate = (feat_mod.build_slate_features(games, facts.team_stats,
                                           facts.team_events)
             if len(pending) else pd.DataFrame())
    if len(slate) and _pl_slate is not None and len(_pl_slate):
        # The upcoming games get their own projections - including the PIT
        # injury removal, which binds hardest here: the slate is exactly the
        # "upcoming game" the designation names. Same pre-drop as game_df:
        # the slate's own NaN placeholders must not win the name collision.
        slate = slate.drop(columns=[
            c for c in _projected_cols if c in slate.columns])
        slate = slate.merge(
            _pl_slate[["game_id"] + _projected_cols],
            on="game_id", how="left")

    phase_error: Exception | None = None
    ml: dict | None = None
    ml_oof = platt = dist_oof = None
    f0_coef = None
    oof_markets = market_calibration = None
    _fit_check: dict | None = None
    _mc_meta: dict = {}
    final_models: dict = {}
    final_reg = None
    slate_markets = pd.DataFrame()
    leaders = pd.DataFrame()
    try:
        gaps = _empty_contract_columns(game_df)
        if gaps:
            raise ValueError(f"NBA training feature coverage failed: {gaps}")
        # ── market offset (NHL parity, 2026-11-17) ─────────────────────
        # TAB de-vigged PROPORTIONALLY is the offset series (coefficient
        # pinned at 1.0); Novig is the raw display price. FanDuel is
        # deliberately absent from this adoption.
        # Shipped FORM of the offset (adopted 2026-12-04). "clean" is the
        # market-anchored stack (market_offset_f0); "raw" restores the
        # pre-adoption raw-logit stack without a deploy.
        _offset_form = (os.environ.get("NBA_OFFSET_FORM", "clean")
                        .strip().lower() or "clean")
        _offset_on = os.environ.get("NBA_MARKET_OFFSET", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        _market_col = None
        if _offset_on:
            try:
                from backend import odds_history as _odds_hist2
            except ImportError:
                import odds_history as _odds_hist2
            game_df, _mkt_cov = _odds_hist2.attach_prices(game_df)
            _mkt_floor = float(os.environ.get(
                "NBA_MARKET_OFFSET_MIN_COVERAGE", "0.90"))
            if _mkt_cov < _mkt_floor:
                raise ValueError(
                    f"NBA market offset coverage {_mkt_cov:.1%} is below the "
                    f"{_mkt_floor:.0%} floor")
            _market_col = "market_p_home"
            logger.info("market offset: TAB priced %d/%d (%.1f%%)",
                        int(game_df["market_p_home"].notna().sum()),
                        len(game_df), 100 * _mkt_cov)
            # ── SI model refresh (2026-12-04) ───────────────────────────
            # Same clock as the price refresh above: one ``/pre`` per id
            # that is missing, model-less, or behind the production line,
            # merged keep-newest into the SI sidecar. Incremental by
            # construction, so a run with nothing to heal costs nothing. A
            # failure leaves the stored sidecar in place and never fails
            # the run.
            if (_si_odds is not None and not skip_pull
                    and os.environ.get("NBA_SI_REFRESH", "1").strip().lower()
                    not in ("0", "false", "no", "off")):
                try:
                    _si_sum = _si_odds.refresh_from_base("nba")
                    logger.info(
                        "SI model refresh: %d target(s), fetched %d, added "
                        "%d, updated %d (sidecar %d row(s))",
                        _si_sum["targets"], _si_sum["fetched"],
                        _si_sum["added"], _si_sum["updated"],
                        _si_sum["side_rows"])
                except Exception as _si_exc:  # noqa: BLE001
                    logger.warning("SI model refresh failed, keeping the "
                                   "stored sidecar: %s", _si_exc)
        # Materialise the series onto the history file's own columns (no
        # network): the price refresh appends rows with those columns blank,
        # and the file is what the analysis/parquet view reads.
        if (_si_odds is not None
                and os.environ.get("NBA_SI_MODEL", "1").strip().lower()
                not in ("0", "false", "no", "off")):
            try:
                _sy = _si_odds.sync_from_sidecar("nba")
                logger.info("SI model: history file carries the series on "
                            "%d row(s) (%d updated, %d newly filled)",
                            _sy["rows"], _sy["updated"], _sy["new"])
            except Exception as _sy_exc:  # noqa: BLE001
                logger.warning("SI model: history sync failed: %s", _sy_exc)
        ml = ml_mod.walk_forward_oof(
            game_df, fold_list=fold_list,
            arm="offset" if _market_col else "incumbent",
            # The arm takes a PROBABILITY and logits it internally; handing
            # it the logit makes its (0,1) gate discard every priced game
            # priced above 1:1.
            market_col="market_p_home")
        ml_oof = _merge_oof_metadata(ml["oof"], game_df)
        if not len(ml_oof):
            raise RuntimeError("NBA moneyline walk-forward produced no OOF rows")
        # ── Distillation teacher capture (approved 2026-12-09) ──────────
        # Candidate A: the offset-arm ensemble OOF (m + f(x), Platt applied
        # prequentially inside the walk), copied BEFORE the clean-F0 layer
        # overwrites p_ensemble below. p_teacher_oof_raw keeps the
        # pre-Platt blend so the backtest can score teacher-with-Platt vs
        # teacher-without (adjustment 3) and the student targets can be
        # built from either.
        ml_oof["p_teacher_oof"] = ml_oof["p_ensemble_calibrated"] \
            if "p_ensemble_calibrated" in ml_oof else ml_oof["p_ensemble"]
        ml_oof["p_teacher_oof_raw"] = ml_oof["p_ensemble"]
        _distill_on = os.environ.get("NBA_DISTILL", "0").strip().lower() \
            not in ("0", "false", "no", "off")
        _distill_result = None
        _student_models = None
        _student_platt = None
        if _distill_on and _market_col:
            _distill_result = _run_distillation_backtest(
                ml_oof, game_df, fold_list)
            fold_info["distillation"] = _distill_result["info"]
            logger.info("distillation backtest: %s", _distill_result["info"])
            if _distill_result["gate_pass"]:
                _student_models, _student_platt = _fit_serving_student(
                    game_df, _distill_result["teacher_by_game"],
                    _distill_result["alpha"])
                logger.info(
                    "distillation gate PASSED (alpha %.2f): the slate will "
                    "be served by the standalone student - no live price, "
                    "no F0, no SI at inference",
                    _distill_result["alpha"])
        # ── Clean F0 (adopted 2026-12-04) ────────────────────────────────
        # Runs BEFORE the Platt map so the calibrator is fitted on the model
        # that actually serves. The market enters at exactly 1 with no
        # intercept; the raw-logit stack this replaces ran an effective
        # market coefficient of (1+b1+b2) = 1.08 here and handed a >=1% edge
        # to 52% of the slate out of agreement alone.
        if _market_col and _offset_form != "raw" and \
                {"fold_id", "p_ensemble", "home_win"} <= set(ml_oof.columns):
            _mk = game_df[["game_id", "market_p_home"]].drop_duplicates("game_id")
            _pm = pd.to_numeric(
                ml_oof[["game_id"]].merge(_mk, on="game_id", how="left")
                ["market_p_home"], errors="coerce").to_numpy(float)
            _cov = float(np.isfinite(_pm).mean()) if len(_pm) else 0.0
            if _cov < 0.5:
                # A dtype/join mismatch here would otherwise fit the stack on
                # an all-NaN price column and silently publish p = market.
                raise RuntimeError(
                    f"clean F0: market join coverage {_cov:.1%} is below 50% "
                    "- refusing to fit the offset on unjoined prices")
            # ── SI model probability (Stats Insider) ────────────────────
            # Additional F0 input: b_SI is earned on top of a price held at
            # exactly 1. Below the coverage floor the term is dropped rather
            # than fitted on a partly-joined column -- F0 masks rows on the
            # SI series, so a thin join would fit and score on two
            # different populations. NBA_SI_MODEL=0 reproduces the
            # price-only fit.
            _psi = None
            _si_cov = 0.0
            if (_si_odds is not None
                    and os.environ.get("NBA_SI_MODEL", "1").strip().lower()
                    not in ("0", "false", "no", "off")):
                _sg = _attach_si(game_df)
                if _sg is not None:
                    _psi = pd.to_numeric(
                        ml_oof[["game_id"]].merge(
                            _sg[["game_id", "si_p_home"]].drop_duplicates(
                                "game_id"),
                            on="game_id", how="left")["si_p_home"],
                        errors="coerce").to_numpy(float)
                    _si_cov = (float(np.isfinite(_psi).mean())
                               if len(_psi) else 0.0)
                    _si_floor = float(os.environ.get(
                        "NBA_SI_MIN_COVERAGE", "0.90"))
                    if _si_cov < _si_floor:
                        logger.warning(
                            "SI model: %.1f%% of OOF rows joined an SI "
                            "probability (floor %.0f%%) - fitting b_A only",
                            100 * _si_cov, 100 * _si_floor)
                        _psi = None
                    else:
                        # F0's usable-row mask tests the price and the model,
                        # not the SI series, so a NaN would enter the design
                        # matrix and poison the fold fit. A game with no
                        # vendor number contributes EXACTLY zero disagreement
                        # (d_SI = 0) instead: the fit population stays the
                        # one the price-only run used, and the row cannot
                        # blank its own probability.
                        _miss_si = ~np.isfinite(_psi)
                        if _miss_si.any():
                            _psi[_miss_si] = _pm[_miss_si]
                        logger.info(
                            "SI model: %.1f%% of OOF rows joined an SI "
                            "probability (%d row(s) treated as zero "
                            "disagreement)", 100 * _si_cov, int(_miss_si.sum()))
            _p_f0, _f0_diag = _f0_mod.walk_forward(
                ml_oof["fold_id"].to_numpy(),
                ml_oof["home_win"].to_numpy(float),
                ml_oof["p_ensemble"].to_numpy(float), _pm, p_si=_psi)
            ml_oof["p_ensemble_raw_offset"] = ml_oof["p_ensemble"]
            ml_oof["p_ensemble"] = _p_f0
            f0_coef = _f0_mod.final_coefficients(
                ml_oof["home_win"].to_numpy(float),
                ml_oof["p_ensemble_raw_offset"].to_numpy(float), _pm,
                p_si=_psi)
            fold_info["market_offset_f0"] = {
                "form": "clean_f0", **f0_coef,
                "si_coverage": round(float(_si_cov), 4),
                "folds_scored": _f0_diag["folds_scored"],
                "fallback_folds": _f0_diag["fallback_folds"],
                "bA_mean": _f0_diag["bA_mean"],
                "bSI_mean": _f0_diag["bSI_mean"],
                # The served coefficient is a pooled fit; these say how far
                # the fold population that produced the mean actually sits
                # from it (NBA 2026-12-06: +0.1409 mean, +0.0999 weighted,
                # +0.0000 last fold, -0.051 unconstrained pooled).
                "bA_row_weighted": round(float(
                    _f0_diag.get("bA_row_weighted", 0.0)), 6),
                "bA_last_fold": round(float(
                    _f0_diag.get("bA_last_fold", 0.0)), 6),
                "bSI_row_weighted": round(float(
                    _f0_diag.get("bSI_row_weighted", 0.0)), 6),
                "bSI_last_fold": round(float(
                    _f0_diag.get("bSI_last_fold", 0.0)), 6),
                "si_folds_earning": int(_f0_diag.get("si_folds_earning", 0)),
                "served_card_is_price": bool(
                    f0_coef["bA"] <= 0.0
                    and (not f0_coef.get("si_used")
                         or f0_coef["bSI"] <= 0.0)),
                # Vendor scale against the price (1.0 = same spread) and the
                # folds where b_SI was pinned at 0 because the vendor
                # disagreement anti-predicted (NHL 2026-12-04 review).
                "si_scale": round(float(_f0_diag.get("si_scale_mean", 1.0)), 4),
                "si_pinned_folds": int(_f0_diag.get("si_pinned_folds", 0)),
                "a_scale": round(float(_f0_diag.get("a_level_mean", 1.0)), 4),
                "a_pinned_folds": int(_f0_diag.get("a_pinned_folds", 0)),
                "card_logloss": _round_or_none(_f0_diag.get("card_logloss")),
                "price_logloss": _round_or_none(_f0_diag.get("price_logloss")),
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
                "%d folds scored, %d fell back to the price; SI scale %.3f; "
                "OOF card %.5f vs price %.5f (%+.5f); raw stack kept as "
                "p_ensemble_raw_offset)",
                f0_coef["bA"],
                # Why the bound was hit is the FOLDS line's job, below. This
                # line used to say "anti-predicts" for both terms, which the
                # 2026-12-06 NBA run contradicted on the vendor side: 85 of
                # 87 folds put positive weight on SI while the pooled fit
                # served zero. State the mechanism, not the inference.
                " pinned at 0 (the non-negativity bound)"
                if f0_coef["bA"] <= 0.0 else "",
                f0_coef["bSI"],
                " pinned at 0 (the non-negativity bound)"
                if f0_coef.get("si_used") and f0_coef["bSI"] <= 0.0
                else ("" if f0_coef.get("si_used") else " (not identified)"),
                _f0_diag["folds_scored"], len(_f0_diag["fallback_folds"]),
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
        # The SHIPPED Platt map is fitted on the GRADING population only:
        # regular-season rows from windows at or above MIN_VAL_FOLD_GAMES.
        # Fitting it on every OOF row would let 169 postseason rows and 16
        # provisional windows move a calibrator that then serves regular
        # season — the exact train/score mismatch this split removes.
        _grades = (ml_oof["grades_pooled"].astype(bool)
                   if "grades_pooled" in ml_oof
                   else pd.Series(True, index=ml_oof.index))
        _grade = ml_oof[_grades]
        platt, final_gate = ml_mod.gated_calibrator(
            ml_oof.p_ensemble.to_numpy(float), ml_oof.home_win.to_numpy(float),
            _grades.to_numpy(bool))
        ml["calibration_gate"]["final_serving"] = final_gate
        fold_info["calibration_gate"] = ml["calibration_gate"]
        fold_info["moneyline_retrospective_not_oof"] = evaluation.binary_metrics(
            _grade.p_ensemble_retrospective.to_numpy(float),
            _grade.home_win.to_numpy(float))
        logger.info("moneyline retrospective final-weight replay (NOT OOF): %s",
                    fold_info["moneyline_retrospective_not_oof"])
        logger.info("final serving calibration gate: %s (%s)",
                    final_gate["decision"], final_gate["reason"])
        # The shipped map states itself (2026-10-06 NBA log review, MLB/
        # NHL parity): the delivered log carried no calibration line at
        # all — a reviewer could not tell a fitted map from an identity
        # fallback. fit_platt's capped WARNINGs cover WHY a fit fell
        # back; this line says which one actually ships.
        if platt is not None:
            logger.info(
                "final serving calibrator: a=%.4f b=%.4f n=%d method=%s",
                platt["a"], platt["b"], platt["n"], platt.get("method"))
        else:
            logger.info(
                "final serving calibrator: identity map "
                "(no fitted correction)")
        _post = (ml_oof[ml_oof.is_playoffs.astype(bool)]
                 if "is_playoffs" in ml_oof else ml_oof.iloc[:0])
        fold_info["oof_regular"] = _oof_block(_grade)
        fold_info["oof_postseason"] = _oof_block(_post)
        fold_info["oof_provisional"] = _oof_block(
            ml_oof[ml_oof.provisional.astype(bool)]
            if "provisional" in ml_oof else ml_oof.iloc[:0])
        fold_info["oof_all"] = _oof_block(ml_oof)
        if "p_ensemble_calibrated" not in ml_oof:
            ml_oof["p_ensemble_calibrated"] = ml_mod.moneyline_apply(
                ml_oof.p_ensemble.to_numpy(float), platt)
        ml_oof["p_ensemble_calibrated"] = ml_oof.p_ensemble_calibrated.fillna(
            ml_oof.p_ensemble)

        # Promoted 2026-10-17 (A/B/C verdict: C z=-3.18 clears the 2.5
        # gate, B z=-2.34 does not): the distribution walk IS the score
        # ensemble — earned Poisson-deviance blends with the full-view
        # elastic net — so mu_h/mu_a downstream (fit check, marketize,
        # calibration) are the promoted model's means, not the incumbent's.
        dist = dist_mod.walk_forward_oof_ensemble(game_df,
                                                  fold_list=fold_list)
        logger.info("score-ensemble serving weights (OOF-earned): %s",
                      {k: round(float(v), 4)
                       for k, v in dist["member_weights"].items()})
        dist_oof = _merge_oof_metadata(dist["oof"], game_df)
        # Score-mean adequacy diagnostics remain distinct from challenger pricing.
        _fit_check = dist_mod.run_line_fit_check(dist_oof)
        logger.info("run-line fit check: "
                    "home pearson %.4f dev %.5f (baseline %.5f) | away pearson %.4f "
                    "dev %.5f (baseline %.5f)",
                    _fit_check["home"]["pearson"], _fit_check["home"]["deviance_model"],
                    _fit_check["home"]["deviance_baseline"],
                    _fit_check["away"]["pearson"], _fit_check["away"]["deviance_model"],
                    _fit_check["away"]["deviance_baseline"])
        # Learn variance/skew and coherent calibration only from prior origins.
        # expand=False: calibrate_market_frame reprices every row below,
        # overwriting all price columns, so pricing here is discarded work.
        # Section timers (2026-10-22: the remote run spent ~35 min between
        # the run-line fit check and the phase-5 banner with zero log
        # output — marketize+calibrate must account for itself per run).
        _mk0 = time.time()
        oof_markets = _marketize(ml_oof, dist_oof, "oof", mc_meta_out=_mc_meta,
                                 expand=False)
        logger.info("marketize (expand=False merge): %.1fs over %d rows",
                    time.time() - _mk0, len(oof_markets))
        _cal0 = time.time()
        oof_markets, market_calibration = dist_mod.calibrate_market_frame(oof_markets)
        logger.info("calibrate_market_frame: %.1fs over %d rows (%d origins)",
                    time.time() - _cal0, len(oof_markets),
                    len((market_calibration or {}).get("origins", [])))
        # Delivery disclosure parity (NFL/NHL pipelines): the markets-meta
        # writer reads the lattice summary off this attrs bundle, so without
        # it every pipeline run ships "lattice": {} even though the columns
        # carry the transfer (the 2026-10-17 disclosure-strip recurrence).
        oof_markets.attrs["challenger_bundle"] = market_calibration
        _mc_meta = market_calibration["monte_carlo"]
        oof_markets = _stamp_sealed_tail(oof_markets)
        _step("walk-forward", f"{len(ml_oof)} out-of-fold rows over "
                              f"{len(fold_list)} folds")

        if _student_models is not None:
            # Distillation serving (gate passed): the standalone student
            # scores the slate from features alone. ``final_models`` below
            # is only the fallback the quote-refresh path would re-score
            # with; student mode never takes that path (guarded there).
            final_models, _ = ml_mod.fit_final_models(game_df)
        else:
            final_models, _ = ml_mod.fit_final_models(
                game_df, offset_col="market_logit" if _market_col else None)
        # The serving score means come from the promoted ensemble, fitted
        # on the full frame and blended with the walk's OOF-earned weights
        # — never equal priors, never an in-sample optimum (the
        # fit_final_models convention). ScoreEnsembleRegressor.predict
        # defaults to these weights, so the slate call below is unchanged.
        final_reg = dist_mod.ScoreEnsembleRegressor().fit(game_df)
        final_reg.set_weights(dist["member_weights"])
        if len(slate):
            gaps = _empty_contract_columns(slate)
            if gaps:
                raise ValueError(f"NBA slate feature coverage failed: {gaps}")
            # The offset rides the live price, so it must be attached
            # BEFORE scoring: a member fitted on the residual to the price
            # has no prediction without it. A feed outage leaves NaN and the
            # run continues - it must never substitute a 50% prior.
            #
            # Unconditional on purpose (2026-11-30): the same attach carries
            # the DISPLAY pair the card publishes, and that must exist whether
            # or not the offset arm is running. Only the scoring below is
            # gated on ``_market_col``.
            slate = _attach_serve_quotes(slate)
            # An absent price column must reach predict_slate as an ABSENT
            # OFFSET (all NaN, which yields NaN), never as None: None means
            # "no offset supplied" and would silently score arm A under the
            # offset arm's name (NHL's 2026-11-16 fix).
            _slate_bm = (pd.to_numeric(slate["market_logit"], errors="coerce")
                         .to_numpy(float)
                         if _market_col and "market_logit" in slate.columns
                         else (np.full(len(slate), np.nan)
                               if _market_col else None))
            if _market_col:
                _unpriced = slate.loc[
                    pd.Series(~np.isfinite(_slate_bm), index=slate.index),
                    "game_id"].astype(str).tolist()
                if _unpriced:
                    logger.warning(
                        "slate market offset: %d game(s) have no price and "
                        "will publish no model probability: %s",
                        len(_unpriced), ", ".join(_unpriced))
            if _student_models is not None:
                # STUDENT serving: no base_margin exists on this call.
                # The weights are the student walk's own (earned causally
                # on student OOF), not the offset arm's.
                _stu_weights = _distill_result["student_weights"]
                slate["home_win_prob_model"] = ml_mod.predict_student_slate(
                    _student_models, slate, _stu_weights)
                slate["home_win_prob_model"] = ml_mod.moneyline_apply(
                    slate["home_win_prob_model"].to_numpy(float),
                    _student_platt)
            else:
                slate["home_win_prob_model"] = ml_mod.predict_slate(
                    final_models, slate, ml["member_weights"],
                    base_margin=_slate_bm)
            if f0_coef is not None and _student_models is None:
                # Clean F0 (adopted 2026-12-04): the price is held at
                # coefficient 1 and only model-market disagreement moves it.
                slate["home_win_raw_offset"] = slate["home_win_prob_model"]
                _slate_pa = slate["home_win_prob_model"].to_numpy(float)
                _slate_p = _f0_mod.apply(_slate_bm, _slate_pa, f0_coef)
                if f0_coef.get("si_used"):
                    # The card needs the vendor's CURRENT number, so the SI
                    # series is attached to the slate rather than reused from
                    # training. A game without one keeps the price-only
                    # result: a NaN probability would blank the card.
                    _sg_slate = _attach_si(slate)
                    if _sg_slate is not None:
                        slate["si_p_home"] = pd.to_numeric(
                            _sg_slate["si_p_home"],
                            errors="coerce").to_numpy(float)
                        _slate_si = slate["si_p_home"].to_numpy(float)
                        _with_si = _f0_mod.apply(_slate_bm, _slate_pa, f0_coef,
                                                 p_si=_slate_si)
                        _slate_p = np.where(np.isfinite(_slate_si), _with_si,
                                            _slate_p)
                slate["home_win_prob_model"] = _slate_p
            slate["p_ensemble"] = slate.home_win_prob_model
            slate["p_ensemble_calibrated"] = ml_mod.moneyline_apply(
                slate.home_win_prob_model.to_numpy(float), platt)
            # Serving market odds (NHL parity, 2026-11-16): the feed's
            # CURRENT quote, fetched now rather than read from the archive,
            # so the published board carries the number a bettor can
            # actually take. A feed outage prices nothing and must never
            # fail the run - every market column stays NaN. This runs on
            # the CARD frame, and a price that moved re-scores the offset
            # arm: otherwise the card pairs a fresh quote with a probability
            # computed from the old one.
            slate, _quote_moved = _refresh_serve_quotes(
                slate, float(os.environ.get(
                    "NBA_SERVE_QUOTE_MAX_AGE_MIN", "10")))
            if _market_col and _student_models is None:
                if _quote_moved:
                    _bm_now = pd.to_numeric(
                        slate["market_logit"], errors="coerce").to_numpy(float)
                    _raw_now = ml_mod.predict_slate(
                        final_models, slate, ml["member_weights"],
                        base_margin=_bm_now)
                    if f0_coef is not None:
                        slate["home_win_raw_offset"] = _raw_now
                        _re_pa = _raw_now
                        _raw_now = _f0_mod.apply(_bm_now, _re_pa, f0_coef)
                        if (f0_coef.get("si_used")
                                and "si_p_home" in slate.columns):
                            # Same vendor number as the first score: only the
                            # price moved. Missing SI keeps the price-only
                            # result instead of blanking the row.
                            _re_si = pd.to_numeric(
                                slate["si_p_home"],
                                errors="coerce").to_numpy(float)
                            _re_with = _f0_mod.apply(
                                _bm_now, _re_pa, f0_coef, p_si=_re_si)
                            _raw_now = np.where(np.isfinite(_re_si), _re_with,
                                                _raw_now)
                    slate["home_win_prob_model"] = _raw_now
                    slate["p_ensemble"] = slate.home_win_prob_model
                    slate["p_ensemble_calibrated"] = ml_mod.moneyline_apply(
                        slate.home_win_prob_model.to_numpy(float), platt)
            # A started game has no in-play quote, so the offset re-score
            # above leaves its probability NaN. The card writer locks those
            # rows to their last pre-tip publication, and the slate must
            # carry the same values because the contract check, the markets
            # strip and the history CSV all read this frame. This runs AFTER
            # the refresh on purpose: the 2026-11-18 02:41 build froze first,
            # then the quote-moved re-score overwrote the locked numbers with
            # NaN and the slate contract aborted the entire board.
            slate = serving.freeze_started_frame(
                slate, out / config.MONEYLINE_JSON.format(date=date_c))
            slate["mu_h"], slate["mu_a"] = final_reg.predict(slate)
            # expand=False: apply_market_calibration reprices every row
            # below, so pricing here is discarded work.
            slate_markets = _marketize(slate, slate, "slate", expand=False)
            slate_markets = dist_mod.apply_market_calibration(slate_markets,
                                                               market_calibration)
            leaders = player_enrichment.build_player_leader(slate, facts.player_stats, games)
            slate = slate.merge(leaders[["game_id", *config.PLAYER_FIELDS]],
                                on="game_id", how="left", suffixes=("", "_leader"))
        _step("final fit", f"{len(final_models)} ensemble member(s), "
                           f"{len(slate)} upcoming game(s) scored")
    except Exception as exc:  # noqa: BLE001 - recorded, the run still ships
        phase_error = exc
        logger.error("phase 4 (training + prediction) failed: %s - the run "
                     "ships its remaining artifacts and exits failed", exc)
    if phase_error is None and not len(final_models):
        phase_error = RuntimeError("final fit produced no ensemble members")

    artifacts: list[str] = []
    cal_metrics: dict = {}
    raw_metrics: dict = {}
    if phase_error is None:
        # Everything from here to the monitor needs a trained model. On a
        # training failure these families are skipped under one loud line -
        # the same trade MLB's phase-4 containment makes - while the data
        # families below still ship.
        p_ml = out / config.MONEYLINE_JSON.format(date=date_c)
        serving.write_moneyline_json(
            p_ml, slate,
            slate.get("home_win_prob_model", pd.Series(dtype=float)),
            slate.get("p_ensemble_calibrated", pd.Series(dtype=float)),
            facts.team_names, _config_meta(facts), leaders)
        artifacts.append(p_ml.name)
        p_player = out / config.PLAYER_MATCHUP_JSON.format(date=date_c)
        serving.write_player_matchup_json(p_player, leaders)
        artifacts.append(p_player.name)

        # Headline pooled metrics describe the GRADING population. The full
        # frame (including postseason + provisional rows) is still written to
        # nba_oof_moneyline.csv / *_predictions_history and is reported
        # separately as oof_postseason — see _oof_season_split below.
        raw_metrics = evaluation.binary_metrics(_grade.p_ensemble.to_numpy(float),
                                                _grade.home_win.to_numpy(float))
        cal_metrics = evaluation.binary_metrics(_grade.p_ensemble_calibrated.to_numpy(float),
                                                _grade.home_win.to_numpy(float))
        buckets = evaluation.calibration_buckets(_grade.p_ensemble.to_numpy(float),
                                                  _grade.home_win.to_numpy(float))
        p_cal = out / config.CALIBRATION_JSON.format(date=date_c)
        serving.write_calibration_json(p_cal, raw_metrics, cal_metrics, buckets, [],
                                       _config_meta(facts), platt, run_day,
                                       len(_grade),
                                       market_calibration)
        artifacts.append(p_cal.name)
        p_hist = out / config.PREDICTIONS_HISTORY_CSV.format(date=date_c)
        serving.write_predictions_history_csv(p_hist, ml_oof,
                                              ml_oof.p_ensemble_calibrated.to_numpy(float))
        artifacts.append(p_hist.name)
        # Training/diagnostic residue is NOT delivery (NHL 2026-09-30
        # retention audit, NBA parity 2026-10-04): the OOF stores and the
        # fold table are model-training dumps nothing reads back, so they
        # write to the local gitignored run_diagnostics/ dir instead of
        # data_delivery/ — the delivery tree carries serving artifacts and
        # cumulative serving state only.
        config.RUN_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
        ml_oof.to_csv(config.RUN_DIAGNOSTICS_DIR / "nba_oof_moneyline.csv",
                      index=False)
        dist_oof.to_csv(config.RUN_DIAGNOSTICS_DIR / "nba_oof_distribution.csv",
                        index=False)
    config.RUN_DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    folds_mod.fold_table(game_df, fold_list).to_csv(
        config.RUN_DIAGNOSTICS_DIR / "nba_fold_table.csv", index=False)

    if phase_error is None:
        p_markets = out / config.MARKETS_CSV.format(date=date_c)
        serving.write_markets_csv(p_markets,
                                  out / config.MARKETS_META_JSON.format(date=date_c),
                                  oof_markets, slate_markets, _config_meta(facts),
                                  mc_meta=_mc_meta,
                                  run_line_fit_check=_fit_check)
        artifacts += [p_markets.name,
                      (out / config.MARKETS_META_JSON.format(date=date_c)).name]

    ratings, records, point_diff, derived = _power_state(settled)
    p_rank = out / config.POWER_RANKINGS_CSV.format(date=date_c)
    serving.write_power_rankings_csv(p_rank, ratings, records, facts.team_names,
                                     point_diff, derived=derived)
    artifacts.append(p_rank.name)

    # Player-level RAPM, shrunk toward a position-segmented prior.
    # Published ALONGSIDE the feature contract and deliberately not fed to the
    # ensemble, for the same reason NHL's player ratings are not: adding a
    # column to MONEYLINE_FEATURE_COLS changes the model and needs its own
    # holdout validation, which is a separate decision from building the
    # rating. The rating is PIT (strictly prior rows, season-partitioned), so
    # it is safe to publish now and to promote later behind a gate.
    rapm_name = _write_player_rapm(out, date_c, facts, games,
                                 stints=_build_injury_stints(facts, games))
    if rapm_name:
        artifacts.append(rapm_name)
    coverage = feat_mod.feature_coverage_report(game_df)
    p_feat = out / config.FEATURE_JSON.format(date=date_c)
    serving.write_feature_json(p_feat, coverage, _config_meta(facts), fold_info)
    artifacts.append(p_feat.name)

    # Per-game SHAP attributions for the current slate (display only).  NHL
    # ships these and its game cards render them; NBA's cards have an
    # expander wired to a file family this pipeline never produced.  Built
    # from the same fitted members the bundle persists, so a card's chart
    # explains the model that actually serves it.  Display-only and wrapped:
    # a SHAP failure degrades to cards without expanders, never a red run.
    try:
        from shap_explain import compute_nba_shap_per_game
        bundle_view = {
            "moneyline_models": {name: entry["model"] for name, entry in final_models.items()},
            "moneyline_preprocessors": {name: entry["pre"] for name, entry in final_models.items()},
            "ensemble_weights": ml["member_weights"] if ml else {},
        }
        if phase_error is None and len(slate):
            slate_serving = slate.copy()
            slate_serving["home_win_prob_model"] = slate.get("p_ensemble_calibrated")
            shap_keys = compute_nba_shap_per_game(bundle_view, slate_serving, out)
            if shap_keys:
                artifacts.extend(
                    f"{config.SHAP_GAME_PREFIX}_{key}.csv"
                    for key in shap_keys)
            logger.info("SHAP attributions written: %d", len(shap_keys))
    except Exception as exc:  # noqa: BLE001 - display-only, never fatal
        logger.warning("SHAP attribution pass skipped (non-fatal): %s", exc)

    _step("serve", f"{len(artifacts)} artifact(s) written to {out}")

    selection = feature_selection.run_rfe(game_df, out, date_c)
    selection_name = f"nba_feature_selection_{date_c}.json"
    # The decision workbook is training residue (run_diagnostics/, gitignored)
    # — written for whoever runs the RFE, never delivered.
    feature_workbook.write_feature_workbook(out, date_c, selection)
    artifacts.append(selection_name)
    # Drift on MLB's window pair: a recent tail against its like-for-like
    # prior, never the whole history against itself - comparing a
    # playoff-heavy 60-row tail to a full season paged eleven features whose
    # means had not moved.  Weights are the members' real blend-weighted
    # importances, not a table of zeros.
    imp_decomp = (feature_importance_decomposition(
        final_models, ml["member_weights"]) if ml else None)
    imp_weights = imp_decomp["model_weight"] if imp_decomp else None
    # Say out loud which members the MODEL WEIGHT column actually averages.
    # A concentrated blend means the column is one member's profile, and a
    # reader comparing it against per-member importances (elasticnet read
    # elo_diff at 94% under the old coef*std reporting while the trees put
    # it at 13%/16% on 2026-09-29; per-SD the member reads ~17%) would
    # otherwise have no way to tell a real concentration from a reporting
    # artifact. The per-member elo_diff importance rides the log line so
    # the decomposition is visible without opening the artifact.
    if ml and imp_decomp:
        _shares = imp_decomp["member_shares"]
        _profiles = imp_decomp["member_profiles"]
        _elo = {n: p.get("elo_diff") for n, p in _profiles.items()}
        logger.info("feature importance weights are blend-weighted across "
                    "%d member(s) with shares %s; each member's own "
                    "elo_diff importance %s - a concentrated share means "
                    "the MODEL WEIGHT column is that member's profile",
                    len(_shares), _shares, _elo)
    drift_baseline, drift_current = monitoring.drift_windows(game_df)
    # The run-engine (Totals & Run Lines) drift/coverage artifacts report the
    # DISTRIBUTION model: its own pooled per-side Poisson LightGBM importances
    # and its input view — never the binary moneyline blend (2026-10-08 totals
    # page parity with MLB, whose run line ships pooled split-gain weights).
    # The moneyline monitor JSON written below keeps imp_weights and the
    # binary contract, so that dashboard is untouched.
    dist_weights = dist_mod.distribution_feature_weights(final_reg)
    dist_feature_cols = dist_mod.run_engine_feature_cols(final_reg)
    drift_names = monitoring.write_run_engine_feature_artifacts(
        out, date_c, drift_baseline, drift_current, dist_weights,
        feature_cols=dist_feature_cols)
    artifacts.extend(drift_names)
    if dist_weights:
        logger.info(
            "run-engine drift/coverage view: DISTRIBUTION model - pooled "
            "per-side Poisson importances over %d feature(s) summing to "
            "%.4f%%; %d input(s) in the monitoring view",
            len(dist_weights), sum(dist_weights.values()),
            len(dist_feature_cols))
    else:
        logger.warning(
            "run-engine drift weights unavailable from the distribution "
            "model (unfitted or ridge fallback) - MODEL WEIGHT stays empty "
            "rather than borrowing the moneyline blend")
    _step("feature report", f"selection {selection_name}, "
                            f"{len(drift_names)} drift/coverage file(s)")

    import joblib
    if phase_error is None:
        # The persisted bundle IS the serving model. A failed fit must never
        # overwrite yesterday's good bundle with an empty-member dict - the
        # board would keep "working" against a model that predicts nothing.
        bundle = {
            "moneyline_models": {name: entry["model"] for name, entry in final_models.items()},
            "moneyline_preprocessors": {name: entry["pre"] for name, entry in final_models.items()},
            "ensemble_weights": ml["member_weights"], "platt": platt,
            "score_regressor": final_reg,
            "market_calibration": market_calibration,
            "feature_set_version": config.FEATURE_SET_VERSION,
            "feature_columns": config.active_moneyline_feature_cols(),
            "trained_utc": _now(), "config": _config_meta(facts),
        }
        model_path = model_dir / "nba_ensemble_latest.joblib"
        joblib.dump(bundle, model_path)
        artifacts.append(str(model_path.relative_to(out)))
    else:
        logger.warning("model bundle NOT rewritten: the previously served "
                       "ensemble stays in place for serving")

    members = (monitoring.ensemble_table(ml_oof, ml["member_weights"])
               if ml_oof is not None and ml else [])
    drift = monitoring.feature_drift(drift_baseline, drift_current, imp_weights)
    cov = monitoring.coverage(drift_baseline, drift_current)
    brier = monitoring.rolling_brier(ml_oof) if ml_oof is not None else []
    # The old line printed the LAST DAY's Brier under an aggregate-sounding
    # label; the two 2026-09-29 runs read 0.2589 -> 0.2713 and looked like a
    # regression while both numbers were ONE game and the same-window
    # games-weighted mean had IMPROVED. brier_headline names the last day
    # separately and leads with the games-weighted mean so the log stops
    # inviting that false alarm.
    brier_head = monitoring.brier_headline(brier)
    latest_brier = brier_head["summary"] if brier else "n/a"
    # A probability-score baseline, not the error rate of an always-home
    # hard pick. Fixed configured Elo home advantage is available before
    # every game; no evaluation outcomes are used to fit the probability.
    baseline_brier = (float(np.mean((ml_oof.home_win.to_numpy(float)
                      - 1.0 / (1.0 + 10.0 ** (-config.ELO_HOME_ADV
                                               / config.ELO_SCALE))) ** 2))
                      if ml_oof is not None and len(ml_oof) else None)
    monitoring.write_monitor_json(
        out / config.MODEL_MONITOR_JSON.format(date=date_c), date_c, drift, cov,
        members, brier,
        baseline_brier, _config_meta(facts), fold_info,
        cal_metrics, platt, feature_importance=imp_decomp,
        raw_metrics=raw_metrics)
    artifacts.append(config.MODEL_MONITOR_JSON.format(date=date_c))
    # Distribution scorer — the same run-line/totals OOF summary NHL and
    # NFL log every run (it is a diagnostic, not the monitor's schema: the
    # monitor's winner_cards/market_metrics are MLB's per-card / per-line
    # structures computed from the persisted market frame, 2026-10-11).
    dist_metrics = (market_calibration or {}).get("oof_metrics", {})
    if dist_metrics:
        logger.info("run-line OOF:  %s", json.dumps(dist_metrics.get("run_line", {})))
        logger.info("totals OOF:    %s", json.dumps(dist_metrics.get("totals", {})))
    # The derived-ML card's comparison anchor (MLB/NHL/NFL parity): the
    # shared moneyline ensemble's pooled pick win rate, so the run engine's
    # own moneyline is read as a coherence report beside it.
    ml_ref: dict = {}
    _ml_src = ("p_ensemble" if ml_oof is not None and "p_ensemble" in ml_oof.columns
               else "p_ensemble_calibrated" if ml_oof is not None
               and "p_ensemble_calibrated" in ml_oof.columns else None)
    if _ml_src and ml_oof is not None and "home_win" in ml_oof.columns:
        prob = pd.to_numeric(ml_oof[_ml_src], errors="coerce")
        yv = pd.to_numeric(ml_oof["home_win"], errors="coerce")
        ok = prob.notna() & yv.isin([0, 1])
        prob, yv = prob[ok], yv[ok].astype(int)
        if len(prob):
            pick_home = prob > 0.5
            win = float(((pick_home & (yv == 1))
                         | (~pick_home & (yv == 0))).mean())
            ml_ref = {"source": "ml_win_prob", "n": int(len(prob)),
                      "win_rate": round(win, 4),
                      "predicted_mean": round(float(prob.mean()), 4)}
    # The markets CSV is written only on a clean phase — the flag the page
    # renders as the "Markets CSV was NOT persisted" banner.
    _markets_path = out / config.MARKETS_CSV.format(date=date_c)
    monitoring.write_run_engine_monitor(
        out / config.MARKETS_MONITOR_JSON.format(date=date_c), date_c,
        markets=oof_markets if oof_markets is not None else {},
        calibration=market_calibration, config_meta=_config_meta(facts),
        ml_reference=ml_ref,
        markets_persisted=bool(phase_error is None and _markets_path.exists()))
    artifacts.append(config.MARKETS_MONITOR_JSON.format(date=date_c))

    if len(slate):
        cards = slate.copy()
        cards["p_home_win"] = pd.to_numeric(cards.get("p_ensemble_calibrated"), errors="coerce")
        cards["p_away_win"] = 1 - cards.p_home_win
        serving.write_production_cards_history(
            out / "nba_production_cards_history.csv", cards)
        artifacts.append("nba_production_cards_history.csv")

    if len(slate) and len(slate_markets):
        _validate_slate_contract(slate, slate_markets)
    _step("monitor", f"rolling Brier: {latest_brier}, "
                     f"{len(members)} ensemble member(s)")

    empty_frame = _empty_contract_columns(game_df)
    empty_slate = _empty_contract_columns(slate)
    if empty_frame or empty_slate:
        logger.error(
            "contract features carrying no value: frame %s | slate %s - "
            "anything listed is in the published contract and in no row, so "
            "the model was fitted (and the slate scored) without it",
            ", ".join(empty_frame) or "none", ", ".join(empty_slate) or "none")
    stability = _score_means_stability(
        oof_markets if phase_error is None else None, out, date_c)
    logger.info("score-means stability vs prior delivery: %s", stability)
    summary = {"status": "failed" if phase_error else "ok",
               "errors": [str(phase_error)] if phase_error else [],
               "run_date": run_day, "artifacts": artifacts,
               "score_means_stability": stability,
               "weights": ml["member_weights"] if ml else {}, "folds": fold_info,
               "n_settled": len(settled), "n_slate": len(slate),
               "n_features": len(config.active_moneyline_feature_cols()),
               "features_empty": {"frame": empty_frame, "slate": empty_slate},
               "play_by_play": {
                   "actions": int(len(facts.play_by_play)),
                   "event_rows": int(len(facts.team_events)),
                   "games_covered": int(facts.team_events.game_id.nunique())
                   if len(facts.team_events) else 0,
                   "cross_check": facts.manifest.get("play_by_play", {}),
               },
               "elapsed_seconds": round(time.time() - started, 2),
               "source_manifest": facts.manifest}
    # The PIT designation archive travels with the repo, the way MLB ships
    # ``il_stints.parquet``: a fresh Kaggle clone starts from an EMPTY machine
    # cache, and a designation archive that exists only there means every
    # cloud run projects UNFILTERED lineups - the injury removal silently off
    # for the run that most needs it. The delivery directory is the one
    # artifact sink the sync phase already publishes, so the consolidated
    # table lives here too, rewritten each run and never pruned.
    try:
        import lineup_projection as designation_mod
        archive_root = _cache_root()
        designations = designation_mod.load_designations(archive_root)
        if designations is None:
            # This run itself may have loaded from the delivery copy; the
            # archive to publish is whatever the shards or that copy hold.
            designations = designation_mod.load_designations(
                Path(config.DATA_DELIVERY_DIR))
        if designations is not None and len(designations):
            designations.drop_duplicates(
                subset=[c for c in ("gameday", "team", "player")
                        if c in designations.columns]).to_parquet(
                out / "nba_designations.parquet", index=False)
            logger.info("designation archive published: %d record(s)",
                       len(designations))
    except Exception as exc:  # noqa: BLE001 - publication is best-effort
        logger.warning("designation archive not published (%s); the PIT "
                       "removal falls back to the machine cache only", exc)
    # Preserve the roster ledger on ephemeral hosts, just like designations.
    try:
        roster_history = ingestion.load_roster_history()
        if len(roster_history):
            roster_history.to_parquet(out / ingestion.ROSTER_HISTORY_ARCHIVE, index=False)
            artifacts.append(ingestion.ROSTER_HISTORY_ARCHIVE)
    except Exception as exc:  # noqa: BLE001 - reported publication degradation
        logger.warning("roster history not published (%s); local ledger only", exc)
    # The event rollup archive: the union of every team-game rollup this run
    # produced plus whatever earlier runs shipped, republished into the
    # delivery so the next run - on this machine or an ephemeral cloud one -
    # starts its event features from measurements instead of a cold cache.
    # Same pattern as the designation archive above, which is what made the
    # PIT injury removal survive cloud runs. The per-game parquet cache is
    # machine-local; the sweep budget's work should compound, not evaporate
    # with the host - which is exactly what the 2026-09-29 runs showed (every
    # cloud run re-fetched the same 1,500 newest games and the 2024 band
    # stayed forward-filled forever).
    try:
        archive = ingestion.read_event_rollup_archive(
            Path(config.DATA_DELIVERY_DIR))
        fresh = facts.team_events
        base = archive if archive is not None and len(archive) else pd.DataFrame()
        if fresh is not None and len(fresh):
            fresh = fresh.copy()
            fresh["game_id"] = fresh.game_id.astype(str)
            fresh["team"] = fresh.team.astype(str)
            if not base.empty:
                keep = ~fresh.game_id.str.cat(fresh.team, sep="|").isin(
                    set(base.game_id.str.cat(base.team, sep="|")))
                fresh = fresh[keep]
            union = (pd.concat([base, fresh], ignore_index=True)
                     if not base.empty else fresh)
        else:
            union = base
        if len(union):
            union.to_parquet(out / ingestion.EVENT_ROLLUP_ARCHIVE, index=False)
            logger.info("event rollup archive published: %d team-game(s)",
                        len(union))
    except Exception as rollup_exc:  # noqa: BLE001 - publication is best-effort
        logger.warning("event rollup archive not published (%s); the next "
                       "run's event coverage falls back to this machine's "
                       "cache alone", rollup_exc)
    _prune(out, date_c, set(artifacts))
    # Write the summary BEFORE the sync, the order NFL and NHL already use.
    # _prune has just deleted every artifact this run did not regenerate -
    # the previous run's summary with it - so a summary written after the
    # sync never ships: the ephemeral Kaggle session drops it at session end
    # and main keeps serving the stale copy from the last run whose summary
    # happened to be committed (the 2026-10-01 run exposed main frozen at
    # 2026-09-27 while five later runs pushed fresh artifacts around it).
    # Written here, the summary ships with this run's own delivery; the sync
    # result is attached to the in-memory summary for stdout only.
    (out / "nba_pipeline_summary.json").write_text(
        json.dumps(summary, indent=1, default=str))
    # The publish step prints BEFORE the sync stages the delivery, because
    # the sync commits the log file itself: anything printed after it exists
    # only on this machine, which is why every delivered log ended mid-bar at
    # "monitor 9/10" with no completion line (both 2026-10-02 runs - the
    # banner, the final tick, and this result line all landed after the
    # staged snapshot). The sync's own prints still land only in the
    # working copy at that point — the final run-log delivery below
    # re-stages the complete log afterwards so they ship anyway; the
    # summary's "sync" key remains the machine-readable record.
    _step("publish", f"status {summary['status']}, "
                     f"{summary['elapsed_seconds']}s")
    sync = _sync_data_delivery(config.ROOT_DIR.parent, date_c, set(artifacts))
    summary["sync"] = sync
    prog.close()

    # ── Delivery record (2026-11-12 remote log review) ──
    # The run log is copied into a throwaway clone, so it can never contain the
    # result of its own push: every delivered copy on main ended on the
    # announcement below, with "status ok" as the last fact and nothing saying
    # whether the artifacts actually landed. Everything needed is already
    # known here, so write it into the log BEFORE it is staged and let the
    # remote file close with the run's outcome instead of a promise. A log
    # line must never fail a delivered run, hence the guard.
    try:
        _pushed = bool(sync.get("pushed"))
        _n_files = len(sync.get("staged_files") or [])
        _sha = str(sync.get("commit") or "")[:10]
        progress.banner("run delivery")
        print(f"  status {summary['status']}, {summary['elapsed_seconds']}s")
        if _pushed:
            print(f"  artifacts — {_n_files} file(s) committed to {BRANCH} "
                  f"at {_sha}, remotely verified")
        else:
            print("  artifacts — not pushed: "
                  f"{sync.get('skipped') or 'sync did not run'}")
        print("  run log — this file, re-delivered after the sync so the "
              "run's final state ships with it")
    except Exception:  # noqa: BLE001 - a log record must never fail a run
        pass

    # ── Final run-log delivery (2026-10-06 NBA log review, MLB/NHL/NFL
    # parity) ──
    # _sync_data_delivery copies the run log into a throwaway clone — a
    # SNAPSHOT taken before the push confirmation, prog.close()'s last
    # frame and every later line ever reached the file, so every pushed
    # log ends at the publish ✅ (the 2026-10-06 review found exactly
    # that on remote: 5,654 lines ending there, the sync prints and the
    # summary absent). Re-stage the now-complete log from this checkout
    # and push it as the run's LAST delivery: prog.close() above is
    # already flushed and the tees' partials are committed first, so the
    # staged file carries the whole run up to this announcement — the
    # file cannot contain its own push (git output after the copy lands
    # in the throwaway clone only). Never fatal: the artifacts are
    # already remotely verified, and a failed log push must not fail a
    # delivered run.
    if _log_path and _push_enabled()[0]:
        _token = str(os.environ.get(TOKEN_ENV, "")).strip()
        try:
            print("  📝 Final run-log delivery — pushing the complete log "
                  "(the sync staged a snapshot before sync finished)")
            # A harness re-binding stdout/stderr after the tee installed
            # would leave a half-written line unlanded; commit whatever
            # the tees still hold before the file is copied.
            for _s in (sys.stdout, sys.stderr):
                _commit = getattr(_s, "_commit_partial", None)
                if callable(_commit):
                    _commit()
            _repo_root = config.ROOT_DIR.parent
            _url = _remote_url(_repo_root)
            if not _token or not _url.startswith("https://"):
                raise RuntimeError("no https remote + token for the log push")
            # Same token-inlined clone URL _sync_data_delivery pushes
            # with; the working checkout's origin stays the plain URL.
            _auth_url = _url.replace("https://", f"https://{_token}@", 1)
            import git
            from github_sync import push_with_retry
            _tmp = tempfile.mkdtemp(prefix="nba_log_final_")
            try:
                _repo = git.Repo.clone_from(_auth_url, _tmp, branch=BRANCH,
                                            depth=1)
                _rel = f"{DELIVERY_REL}/{RUN_LOG_NAME}"
                _dest = Path(_tmp) / _rel

                def _stage() -> None:
                    _dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(_log_path, _dest)
                    _repo.index.add([_rel])
                    _repo.index.commit(
                        "NBA pipeline run log (final delivery, "
                        f"{datetime.now().strftime('%Y-%m-%d %H:%M')})")

                _stage()
                push_with_retry(_repo, BRANCH, restage=_stage, log=print)
            finally:
                shutil.rmtree(_tmp, ignore_errors=True)
            print("  ✅ Run log pushed and remotely verified — sync output "
                  "included")
        except Exception as _log_exc:  # noqa: BLE001 - never fatal
            _msg = str(_log_exc)
            if _token:
                _msg = _msg.replace(_token, "***")  # a token never reaches the log
            print(f"  ⚠️  Final run-log delivery did not complete: {_msg}")
    return summary


def main(argv=None):
    """CLI entry: run, print the summary, and exit non-zero on failure.

    The summary JSON carries ``status: "failed"`` for a machine reader; the
    non-zero exit is for the scheduler wrapper, which must not file a red run
    as a green one.
    """
    parser = argparse.ArgumentParser(description="NBA production pipeline")
    parser.add_argument("--run-date", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--skip-pull", action="store_true")
    args = parser.parse_args(argv)
    summary = run(args.run_date, args.out_dir, args.skip_pull)
    print(json.dumps(summary, indent=1, default=str))
    return 0 if summary.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
