"""Production monitoring / diagnostics.

Structural mirror of the NFL monitoring.py. Emits the
``nhl_model_monitor_<date>.json`` record the shared frontend monitor page
renders (MLB-shaped schema): feature drift (PSI), coverage, ensemble member
diagnostics, rolling OOF Brier, and version history — plus the run-engine
counterpart ``nhl_run_engine_monitor_<date>.json`` (winner cards, fit block,
per-line market metrics, slate history).

All statistics derive from OOF predictions and point-in-time features —
never from full-history target relationships used for selection.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

try:
    from backend import config
    from backend import features as feat_mod
except ImportError:
    import config
    import features as feat_mod

try:
    from backend import manifest as manifest_mod
except ImportError:
    import manifest as manifest_mod

logger = logging.getLogger(__name__)

PSI_WARN = 0.10
PSI_ALERT = 0.25


def feature_status(psi: float) -> str:
    """The module's PSI status rule (the same thresholds feature_drift
    applies): ALERT >= 0.25, WARN >= 0.10, else OK. A PSI that cannot be
    computed is INSUFFICIENT, never OK -- "cannot judge" is not "no drift"."""
    if not np.isfinite(psi):
        return "INSUFFICIENT"
    if psi >= PSI_ALERT:
        return "ALERT"
    if psi >= PSI_WARN:
        return "WARN"
    return "OK"


def drift_windows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice the drift comparison's two windows from one canonical frame.

    The structural twin of MLB's pipeline slice (mlb-backend pipeline.py:
    ``baseline = prior.tail(max(3 * len(current), 250))``): "current" is the
    trailing :attr:`config.DRIFT_CURRENT_GAMES` decided games and
    "baseline" is the tail of the history that immediately precedes them —
    ``max(3x the current window, :attr:`config.DRIFT_BASELINE_MIN_GAMES`)
    games`` — never the full pool. A baseline drawn from the same recent era
    as the current window makes a PSI row answer "did the recent game
    change?"; a full-history baseline mixes whole seasons in, which is what
    lit the monitor up with season-boundary effects every early-season run.

    MONITORING ONLY: nothing in the fit or serve path reads these windows —
    training is expanding walk-forward over the full pool regardless.

    Returns ``(baseline, current)`` in the same order callers pass them to
    :func:`feature_drift`. Falls back to the whole-pool tail when the frame
    is too small to slice both windows disjointly.
    """
    n_cur = min(int(config.DRIFT_CURRENT_GAMES), max(len(df) // 2, 1))
    current = df.tail(n_cur)
    prior = df.head(len(df) - n_cur)
    n_base = min(max(3 * n_cur, int(config.DRIFT_BASELINE_MIN_GAMES)),
                 len(prior))
    baseline = prior.tail(n_base)
    return baseline, current


def psi_noise_floor(n_baseline: int, n_current: int, n_bins: int = 10) -> float:
    """Expected PSI from sampling noise alone when both samples are drawn
    from the SAME distribution (MLB's psi_noise_floor).

    For two independent samples the per-bin proportion error is O(1/sqrt(n)),
    giving E[PSI] ~ (k-1)/2 * (1/n_baseline + 1/n_current). At the drift
    window's sizes (~2,800 baseline vs ~60 current games) this is ~0.08 —
    most of the way to the WARN threshold — so raw PSI between
    same-distribution samples of this size routinely crosses 0.10 on its own
    and statuses must be assigned on the NOISE-ADJUSTED PSI, or identical
    distributions page constantly.
    """
    if n_baseline <= 0 or n_current <= 0:
        return 0.0
    return (n_bins - 1) / 2.0 * (1.0 / n_baseline + 1.0 / n_current)


def _psi(current: np.ndarray, baseline: np.ndarray, n_bins: int = 10) -> float:
    """Population stability index between the current-window and baseline
    distributions of a feature (quantile-binned on the baseline)."""
    c = pd.Series(current).dropna()
    b = pd.Series(baseline).dropna()
    if len(c) < 10 or len(b) < 10:
        return np.nan
    try:
        qs = np.unique(np.quantile(b, np.linspace(0, 1, n_bins + 1)))
    except Exception:
        return np.nan
    if len(qs) < 3:
        # A baseline that quantile-bins into a single effective bin (binary or
        # near-constant features: is_playoffs, is_home) cannot support a PSI
        # verdict — every distribution maps to that one bin and PSI is 0 by
        # construction, which read as "OK" on a FULL regime shift (a current
        # window entirely inside the playoffs vs a 6%-playoffs baseline
        # measured PSI 0.000). NaN routes the row to INSUFFICIENT; the
        # mean_shift / location_shift columns carry the signal instead.
        return np.nan
    qb = np.clip(np.searchsorted(qs, b, side="right") - 1, 0, len(qs) - 2)
    qc = np.clip(np.searchsorted(qs, c, side="right") - 1, 0, len(qs) - 2)
    pb = np.bincount(qb, minlength=len(qs) - 1) / len(b)
    pc = np.bincount(qc, minlength=len(qs) - 1) / len(c)
    pb, pc = np.clip(pb, 1e-6, None), np.clip(pc, 1e-6, None)
    return float(np.sum((pc - pb) * np.log(pc / pb)))


def feature_importance_weights(models: dict,
                               member_weights: dict[str, float],
                               feature_frame: pd.DataFrame | None = None) -> dict[str, float]:
    """Return blend-weighted importance for each served feature."""
    importance = {f: 0.0 for f in config.active_moneyline_feature_cols()}
    for name, entry in (models or {}).items():
        model = entry.get("model") if isinstance(entry, dict) else entry
        if model is None:
            continue
        raw = getattr(model, "feature_importances_", None)
        if raw is not None:
            values = np.asarray(raw, dtype=float)
            # Scenario E (2026-12-16): XGBoost fits the raw-side view and
            # LightGBM fits the full tree view, so each importance vector
            # aligns with its own member view.
            frame = feature_frame if feature_frame is not None else pd.DataFrame()
            if (name == "lightgbm"
                    and getattr(config, "MONEYLINE_LGB_FULL_TREE", False)):
                columns = feat_mod.tree_view(frame).columns.tolist()
            else:
                columns = feat_mod.moneyline_tree_view(frame).columns.tolist()
        else:
            coef = getattr(model, "coef_", None)
            if coef is None:
                continue
            values = np.abs(np.asarray(coef, dtype=float).reshape(-1))
            columns = feat_mod.linear_feature_columns()
        if len(values) != len(columns):
            continue
        total = float(np.nansum(values))
        if not np.isfinite(total) or total <= 0:
            continue
        model_weight = float(member_weights.get(name, 0.0))
        for column, value in zip(columns, values):
            if column in importance and np.isfinite(value):
                importance[column] += model_weight * float(value) / total
    total = sum(importance.values())
    if total <= 0:
        return {f: 0.0 for f in config.active_moneyline_feature_cols()}
    return {f: float(v / total) for f, v in importance.items()}


def run_engine_feature_cols() -> list[str]:
    """The run engine's OWN monitoring feature view (MLB parity:
    ``explainability.run_engine_feature_cols``).

    Resolved from the DISTRIBUTION model's declared contract
    (``distributions.feature_contract`` — the moneyline member_matrix the
    per-side Poisson fits actually consume), never from the binary
    moneyline monitor directly. Both resolve to the same active width
    today because the run line deliberately shares the moneyline feature
    contract (``mode: strict_active_moneyline``), but going through the
    run line's own contract makes that a structural property of this view
    instead of a convention two callers happen to agree on — the run-line
    drift/coverage tables follow the run line even if its contract ever
    diverges. Falls back to the active moneyline width when the contract
    cannot be resolved (diagnostic view — never fatal)."""
    try:
        from distributions import feature_contract
        cols = list(feature_contract().get("feature_cols") or [])
        if cols:
            return cols
    except Exception as exc:  # noqa: BLE001 — diagnostic view, never fatal
        logger.debug("run-engine feature view fell back to the active "
                     "moneyline width: %s", exc)
    return list(config.active_moneyline_feature_cols())


def run_line_feature_weights(score_regressor,
                             feature_frame: pd.DataFrame | None = None
                             ) -> dict[str, float]:
    """The RUN LINE (distribution) model's own per-feature weights: pooled,
    blend-weighted importances across the served score ensemble's per-side
    fits (split-gain for tree members, |coef| for the linear member),
    normalized to sum to 1.0 over the served features (legacy single-pair
    ``ScoreRegressor``: pooled, n-weighted LightGBM split GAIN across the
    two per-side Poisson fits).

    MLB parity (mlb ``distributions.run_line_feature_weights``): the Totals &
    Run Lines drift table's MODEL WEIGHT column reports the run line model
    itself — never the binary moneyline blend's weights, which is what the
    run-engine drift CSV used to carry. The variance layer itself has no per-feature
    parameters (it shapes dispersion/MC only), so feature usage lives entirely
    in the two per-side Poisson fits; their pooled, n-weighted split GAIN is
    the run line's honest importance.

    READ-ONLY over the SHIPPED fits (the ``ScoreEnsembleRegressor`` the
    pipeline just persisted): no refit, no second training — the weights
    describe exactly the distribution model that priced this run's artifact.
    The team-ID categorical columns are the trees' encoding, not served
    features: their gain is dropped and the rest renormalized (weight_pct
    sums to 100 across the served list). Diagnostic only — a failure
    returns {} so the caller passes None and the frontend omits the column
    rather than rendering moneyline weights or zeros.
    """
    if score_regressor is None:
        return {}
    try:
        # Score-ensemble path (NBA distribution_feature_weights parity):
        # the served distribution model is the per-side score ensemble, so
        # the honest MODEL WEIGHT is the blend-weighted pooled importance
        # across its members — each member's normalized vector (split-gain
        # for the trees, |coef| on the standardized linear view for the
        # elastic net) pooled over sides and scaled by the regressor's own
        # earned weights. Team-ID categoricals are excluded (they carry no
        # drift row). Fractions summing to 1.0 — the drift writer scales to
        # weight_pct, never the moneyline blend's map.
        members = getattr(score_regressor, "members", None)
        if isinstance(members, dict) and members:
            member_weights = dict(
                getattr(score_regressor, "weights", None) or {})
            member_columns = getattr(score_regressor, "columns", None) or {}
            member_names = list(getattr(config, "SCORE_ENSEMBLE_MEMBERS",
                                        None) or member_weights.keys())
            # The drift table reports the SERVED contract (the run line
            # consumes exactly the moneyline feature contract): member-only
            # extras (the elastic-net full-view raw per-side columns) are
            # dropped and the rest renormalized — the MLB team-ID rule
            # generalized, so the displayed MODEL WEIGHT sums to 100%.
            served = set(config.active_moneyline_feature_cols())
            acc: dict[str, float] = {}
            for name in member_names:
                try:
                    w = float(member_weights.get(name, 0.0))
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(w) or w <= 0:
                    continue
                cols = list(member_columns.get(name) or [])
                if not cols:
                    continue
                for side in members:
                    try:
                        model, _ = members[side][name]
                    except (KeyError, TypeError):
                        continue
                    try:
                        booster = getattr(model, "booster_", None)
                        if booster is not None:
                            g = np.asarray(
                                booster.feature_importance(
                                    importance_type="gain"), dtype=float)
                            names = list(booster.feature_name())
                            if len(g) == len(names) and np.isfinite(g).any():
                                total_g = float(np.nansum(g))
                                if total_g > 0:
                                    normed = {n: float(v) / total_g
                                              for n, v in zip(names, g)
                                              if np.isfinite(v)}
                                    for col, val in normed.items():
                                        if col not in served:
                                            continue
                                        acc[col] = acc.get(col, 0.0) + w * val
                                    continue
                        if hasattr(model, "feature_importances_"):
                            raw = [float(v)
                                   for v in model.feature_importances_]
                        elif hasattr(model, "coef_"):
                            raw = [float(abs(v)) for v in np.ravel(
                                np.asarray(model.coef_, dtype=float))]
                        else:
                            continue
                    except Exception:  # noqa: BLE001 — one bad member skips
                        continue
                    if len(raw) != len(cols) or sum(raw) <= 0:
                        continue
                    total_r = float(sum(raw))
                    for col, v in zip(cols, raw):
                        if col not in served:
                            continue
                        acc[col] = acc.get(col, 0.0) + w * v / total_r
            total = sum(acc.values())
            if not acc or not np.isfinite(total) or total <= 0:
                return {}
            return {k: v / total for k, v in acc.items()}
        n_rows = float(len(feature_frame)) if feature_frame is not None \
            and len(feature_frame) else 1.0
        gain: dict[str, float] = {}
        for side in ("home", "away"):
            model = getattr(score_regressor, f"{side}_model", None)
            if model is None or not hasattr(model, "booster_"):
                return {}
            g = np.asarray(model.booster_.feature_importance(
                importance_type="gain"), dtype=float)
            names = list(model.booster_.feature_name())
            for f, v in zip(names, g):
                if np.isfinite(v):
                    gain[f] = gain.get(f, 0.0) + float(v) * n_rows
        total = sum(gain.values())
        if not np.isfinite(total) or total <= 0:
            return {}
        weight = {k: v / total for k, v in gain.items()}
        id_share = sum(weight.pop(c, 0.0)
                       for c in config.TREE_CATEGORICAL_COLS)
        if id_share > 0 and weight:
            kept = sum(weight.values())
            if kept > 0:
                weight = {k: v / kept for k, v in weight.items()}
        return weight
    except Exception as exc:  # noqa: BLE001 — diagnostic only, never block a run
        logger.warning("run_line_feature_weights: unavailable (%s)", exc)
        return {}


def _phase_matched_baseline(bgames: pd.DataFrame, cgames: pd.DataFrame,
                            col: str, months_back: tuple[int, ...]) -> list:
    """Prior-season same-calendar-phase values for one feature.

    MLB ``explainability._phase_matched_baseline`` port (2026-09-30
    season-seam guard). Current window's span = [min gameday, max gameday]
    of ``cgames`` padded ±7 calendar days (a one-week phase tolerance: the
    exact-span window can dip under the judge floor and flip borderline
    seasonal features back to ALERT). For each k in ``months_back``
    (negative ints), take bgames rows whose gameday falls in the padded
    same-phase window shifted k years — the season seam moves WITH the
    calendar instead of across it.    Only rows already present in the frame
    qualify (no new data is fetched). Missing or unparsable gameday
    columns yield [] — callers keep the plain baseline verdict.

    Season-anchored alignment (2026-10-18 remote-log remediation): when
    both frames carry a usable ``season`` column and the current window
    sits inside a single season, the phase windows are anchored to
    days-since-season-start instead of raw calendar dates. Same calendar
    dates are NOT the same season phase when opening nights move —
    2026-27 opened 2026-09-29, nine days before 2025-26 (2025-10-07) —
    so the calendar proxy compared the current window (season-days 9-17,
    goalie starts ~3.7) against prior-year rows reaching back to opening
    night (mean ~2.7), and a benign ~1-start ramp misalignment failed the
    2-SE re-check at psi_adj ~11. Offset anchoring compares like with
    like; any frame without season information (including every pinned
    synthetic test) keeps the exact calendar behavior below.
    """
    if "gameday" not in bgames.columns or "gameday" not in cgames.columns:
        return []
    cd = pd.to_datetime(cgames["gameday"], errors="coerce")
    if cd.notna().sum() == 0:
        return []
    lo, hi = cd.min(), cd.max()
    bd = pd.to_datetime(bgames["gameday"], errors="coerce")
    anchored = _season_anchored_phase_values(bgames, cgames, col,
                                             months_back, cd, bd, lo, hi)
    if anchored is not None:
        return anchored
    out: list = []
    for k in months_back:
        lo2 = lo + pd.DateOffset(years=k) - pd.Timedelta(days=7)
        hi2 = hi + pd.DateOffset(years=k) + pd.Timedelta(days=7)
        win = bgames.loc[(bd >= lo2) & (bd <= hi2), col].dropna()
        out.extend(win.tolist())
    return out


def _season_anchored_phase_values(bgames: pd.DataFrame,
                                  cgames: pd.DataFrame, col: str,
                                  months_back: tuple[int, ...],
                                  cd: pd.Series, bd: pd.Series,
                                  lo, hi) -> list | None:
    """Same-phase prior-season values anchored to days-since-opening-night.

    Returns None when season anchoring cannot engage — missing/unparsable
    ``season`` columns, a current window straddling two seasons (the
    Cup-final-tail-plus-opening shape keeps calendar behavior), or none
    of the mapped prior seasons present in ``bgames`` — so callers always
    fall back to the calendar windows, never to an empty verdict.
    """
    if "season" not in bgames.columns or "season" not in cgames.columns:
        return None
    cszn = pd.to_numeric(cgames["season"], errors="coerce")
    bszn = pd.to_numeric(bgames["season"], errors="coerce")
    cur_seasons = {int(s) for s in cszn.dropna().tolist()}
    if len(cur_seasons) != 1 or not len(bszn.dropna()):
        return None
    cur_season = next(iter(cur_seasons))
    targets = [cur_season + k for k in months_back]
    if not any((bszn == t).any() for t in targets):
        return None
    cur_starts = pd.concat([cd[cszn == cur_season],
                            bd[bszn == cur_season]]).dropna()
    if cur_starts.empty:
        return None
    cstart = cur_starts.min()
    o_lo = (lo - cstart).days
    o_hi = (hi - cstart).days
    out: list = []
    for tgt in targets:
        tmask = bszn == tgt
        if not tmask.any():
            continue
        tstart = bd[tmask].dropna().min()
        if pd.isna(tstart):
            continue
        off = (bd - tstart).dt.days
        sel = tmask & off.ge(o_lo - 7) & off.le(o_hi + 7)
        out.extend(bgames.loc[sel, col].dropna().tolist())
    return out


def feature_drift(full_df: pd.DataFrame, recent_df: pd.DataFrame,
                  weights: dict[str, float] | None = None,
                  feature_cols: list[str] | None = None,
                  phase_frame: pd.DataFrame | None = None,
                  view: str = "moneyline") -> list[dict]:
    """PSI per served feature: current window vs its preceding-era baseline.

    The frames come from :func:`drift_windows` (MLB's trailing-tail geometry:
    the baseline is the era immediately before the current window, not the
    full pool — a full-history baseline mixes whole seasons in and flags
    season-boundary effects every early-season run).

    MLB-shaped rows (mlb-backend/backend/explainability.py
    ``compute_feature_drift``): the status keys on the NOISE-ADJUSTED PSI and
    escalates only when the mean ALSO moved beyond its sampling noise. Raw
    PSI between same-distribution samples of this size already averages
    ~0.07, so near-equal means with raw PSI 0.10-0.30 are binning wiggle,
    not regime change; the raw PSI stays in the row for transparency. A
    window too small to judge (n_baseline < 100 or n_current < 30), or a
    feature whose PSI cannot be binned, is INSUFFICIENT: informational only,
    it never pages anyone.

    ``phase_frame`` (season-seam guard, MLB 2026-09-30 parity): the frame
    the prior-season phase windows are pulled from. MUST be the full
    decided pool — the trailing baseline only covers the recent era and
    holds no prior-season rows, so without it the same-calendar-phase
    re-check can never fire. A location shift that survives the baseline
    is re-measured against the same calendar phase of prior years; a clean
    re-check relabels the row OK-SEASONAL (an every-year season-start
    seam — goalie starts resetting, rest days carrying the off-season gap
    — is not a regime break). Callers that omit it get the old
    baseline-only behavior.

    ``view`` labels which monitoring surface produced these rows (MLB's
    2026-10-05 log review): the moneyline monitor and the run-engine CSV
    writer run this same function on the same windows, and the summary
    line emitted here — ``Feature drift [view]: ...`` — is how a run-log
    reader tells them apart and can see that drift happened at all (the
    2026-10-08 NHL log review read a fully clean log while the drift CSV
    beside it carried six alerts).
    """
    wmap = weights or {}
    has_weight_map = weights is not None
    cols = (feature_cols if feature_cols is not None
            else config.active_moneyline_feature_cols())
    rows = []
    for f in cols:
        if f not in full_df.columns:
            continue
        base_vals = pd.Series(full_df[f]).dropna().to_numpy(float)
        cur_vals = (pd.Series(recent_df[f]).dropna().to_numpy(float)
                    if len(recent_df) else np.empty(0, dtype=float))
        n_b, n_c = int(len(base_vals)), int(len(cur_vals))
        psi = _psi(cur_vals, base_vals)
        noise = psi_noise_floor(n_b, n_c)
        psi_adjusted = max(psi - noise, 0.0) if np.isfinite(psi) else 0.0
        mean_shift = (float(cur_vals.mean() - base_vals.mean())
                      if n_b and n_c else 0.0)
        if n_b > 1 and n_c > 1:
            pooled_sd = float(np.sqrt(
                ((n_b - 1) * base_vals.var(ddof=1)
                 + (n_c - 1) * cur_vals.var(ddof=1)) / (n_b + n_c - 2)))
        else:
            pooled_sd = 0.0
        if pooled_sd > 0:
            # The 1.5 factor is MLB's clustering inflation: a drift window
            # shares teams across consecutive games, so the naive SE
            # understates true variance.
            shift_se = float(pooled_sd * np.sqrt(1.0 / n_b + 1.0 / n_c) * 1.5)
            location_shift = bool(abs(mean_shift) > 2.0 * shift_se)
        else:
            shift_se = 0.0
            location_shift = bool(psi_adjusted > 0)  # degenerate: fall back
        if n_b < 100 or n_c < 30 or not np.isfinite(psi):
            status = "INSUFFICIENT"
        else:
            status = feature_status(psi_adjusted) if location_shift else "OK"

        # Season-seam guard (MLB 2026-09-30): the trailing baseline sits
        # at the end of the previous season, so the first window of a new
        # season regularly flags REGULAR seasonal movement (goalie_starts
        # resets to ~0, rest_days carries the off-season gap) as drift.
        # When a location shift survives the trailing baseline, re-check
        # the same mean shift against the SAME calendar phase of prior
        # years. A clean re-check means the shift is seasonal, not a
        # regime break — the 2026-10-08 run's six alerts were exactly
        # this seam (Cup-final tail + season opening in one window).
        if status in ("WARN", "ALERT") and n_b >= 100 and n_c >= 30:
            phase_vals = _phase_matched_baseline(
                phase_frame if phase_frame is not None else full_df,
                recent_df, f, tuple(config.DRIFT_PHASE_EXTENSION_MONTHS))
            # Reachable floor (2026-10-08 remote-log remediation): the MLB
            # port's fixed ``>= 100`` can NEVER fire at the NHL season seam.
            # The phase windows are late Sep .. mid Oct of the prior years,
            # and the league has barely started by then: on the 2026-10-08
            # frame they held only 76-95 rows per feature, so the re-check
            # silently skipped and all six seam alerts (rest_days 42.5 vs
            # 2.3, goalie_starts 6.0 vs 45.7 - values verified against the
            # official feed) stayed ALERT while every one of them re-checks
            # clean at z 0.31-1.68. Require a phase sample at least as large
            # as the current window it judges (n_c >= 30 is already guaranteed
            # by the guard above). The 2-SE test below widens as the phase
            # sample shrinks, so the smaller floor makes the re-check HARDER
            # to pass, never easier — the 100-floor was suppressing the test,
            # not protecting it.
            if len(phase_vals) >= max(30, n_c):
                pv = np.asarray(phase_vals, dtype=float)
                pooled2 = float(np.sqrt(
                    ((len(pv) - 1) * pv.var(ddof=1)
                     + (n_c - 1) * cur_vals.var(ddof=1))
                    / (len(pv) + n_c - 2))) if len(pv) + n_c > 2 else 0.0
                shift2 = float(cur_vals.mean() - pv.mean())
                se2 = (pooled2 * np.sqrt(1.0 / len(pv) + 1.0 / n_c) * 1.5
                       if pooled2 > 0 else 0.0)
                if se2 > 0 and abs(shift2) <= 2.0 * se2:
                    status = "OK-SEASONAL"

        rows.append({
            "feature": f,
            "current_mean": (round(float(cur_vals.mean()), 4)
                             if n_c else np.nan),
            "baseline_mean": (round(float(base_vals.mean()), 4)
                              if n_b else np.nan),
            "psi": psi,
            "psi_adjusted": round(psi_adjusted, 6),
            "noise_floor": round(noise, 6),
            "mean_shift": round(mean_shift, 6),
            "shift_se": round(shift_se, 6),
            "location_shift": location_shift,
            "status": status,
            "weight_pct": (round(100.0 * float(wmap.get(f, 0.0)), 2)
                           if has_weight_map else None),
            "n_baseline": n_b,
            "n_current": n_c,
        })

    if rows:
        # MLB's view-labeled summary line (explainability
        # compute_feature_drift): without an emitter the run log never
        # says drift happened — the 2026-10-08 review read an all-PASS
        # log while the drift CSV beside it carried six alerts.
        #
        # 2026-10-11 log review (MLB T15 parity): the line advertised
        # "68 features, 0 warnings, 0 alerts, 8 seasonal" while the
        # drift CSV beside it held 3 INSUFFICIENT rows (is_playoffs,
        # back_to_back_away, is_home) — the status enum left them
        # invisible, so a reader reconciling 0+0+8 against 68 silently
        # assumed the other 60 were OK. Publish evaluated/INSUFFICIENT
        # counts so the line always sums to the CSV, and say so at
        # WARNING when NOTHING was judged: an inert monitor must never
        # read as a healthy one. INSUFFICIENT itself still never pages
        # (a window-size statement, not a defect) — only the
        # all-unevaluated case does.
        n_insufficient = sum(r["status"] == "INSUFFICIENT" for r in rows)
        n_evaluated = len(rows) - n_insufficient
        logger.info(
            "Feature drift [%s]: %d features, %d evaluated, %d INSUFFICIENT, "
            "%d warnings, %d alerts, %d seasonal (statuses on noise-adjusted "
            "PSI; mean noise floor %.3f)",
            view, len(rows), n_evaluated, n_insufficient,
            sum(r["status"] == "WARN" for r in rows),
            sum(r["status"] == "ALERT" for r in rows),
            sum(r["status"] == "OK-SEASONAL" for r in rows),
            float(np.mean([r["noise_floor"] for r in rows])),
        )
        if n_evaluated == 0:
            logger.warning(
                "Feature drift [%s]: 0 of %d features evaluable this run "
                "(every row INSUFFICIENT — current/baseline windows under the "
                "PSI sample floor) — drift is UNMEASURED, not clean",
                view, len(rows),
            )
        # 2026-10-15 log review: the summary counted "2 alerts" without
        # naming them — the delivered CSV held goalie_starts_home/away at
        # psi_adjusted ~11 vs a 0.09 noise floor, and a reader reconciling
        # the line against the CSV had to open the file to learn which
        # rows paged (the coverage ledger in the same phase names its
        # features). Name paged rows so the line reconciles on its own.
        # Thresholds untouched; INSUFFICIENT still never pages. Capped so
        # a mass shift cannot flood the pushed log.
        paged = [r for r in rows if r["status"] in ("WARN", "ALERT")]
        if paged:
            shown = paged[:20]
            desc = ", ".join(
                f"{r['feature']}:{r['status']} "
                f"(psi_adj {r['psi_adjusted']:.3f} vs floor "
                f"{r['noise_floor']:.3f})" for r in shown)
            if len(paged) > len(shown):
                desc += f", +{len(paged) - len(shown)} more"
            logger.info(
                "Feature drift [%s]: %d paged row(s) — %s",
                view, len(paged), desc,
            )
    return rows


def write_run_engine_feature_artifacts(out_dir, date_c: str,
                                       full_df: pd.DataFrame,
                                       recent_df: pd.DataFrame,
                                       weights: dict[str, float] | None = None,
                                       slate_df: pd.DataFrame | None = None,
                                       phase_frame: pd.DataFrame | None = None
                                       ) -> tuple[str, str]:
    """Emit MLB-shaped run-engine drift/coverage CSVs for the NHL page.

    Both tables describe the RUN ENGINE's own contract, not the binary
    moneyline monitor's: the feature view resolves through
    :func:`run_engine_feature_cols` (the DISTRIBUTION model's declared
    feature contract), and ``weights`` is the run line's own per-feature
    importance — pooled split-gain from
    :func:`run_line_feature_weights` (MLB's
    ``explainability.compute_run_engine_feature_drift(model_weights=...)``
    contract) — never the moneyline blend's shared map. An empty/failed
    weight map (``{}``) is treated as absent so the MODEL WEIGHT column is
    omitted instead of rendering all zeros (MLB's ``if model_weights:``).

    The drift CSV and the coverage CSV describe the SAME two frames — one
    call receives them once, so the tables beside each other on the monitor
    page cannot answer different windows (MLB's 08-28 incident guard).
    Coverage also carries the serving slate as a third window, which MLB
    does not measure but the NHL must (the goalie-family outage)."""
    cols = run_engine_feature_cols()
    drift = feature_drift(full_df, recent_df, weights=weights or None,
                          feature_cols=cols, phase_frame=phase_frame,
                          view="run-engine")
    cov = coverage(full_df, slate_df=slate_df, current_df=recent_df,
                   feature_cols=cols)
    drift_path = out_dir / f"run_engine_feature_drift_{date_c}.csv"
    cov_path = out_dir / f"run_engine_feature_coverage_{date_c}.csv"
    pd.DataFrame(drift).to_csv(drift_path, index=False)
    pd.DataFrame(cov).to_csv(cov_path, index=False)
    return drift_path.name, cov_path.name


def _warmup_mask(df: pd.DataFrame) -> pd.Series | None:
    """True where an observation was IMPOSSIBLE: a team's own first game.

    A trailing feature is null on a team's debut because there is no prior
    history anywhere — that is the designed warm-up, not a defect. Knowing
    which rows those are is what lets the coverage report tell a cold start
    apart from a feature that silently stopped being produced. Returns None
    when the frame cannot support the classification (no team columns), in
    which case callers fall back to the plain threshold rule.
    """
    cols = set(df.columns)
    if not {"home_team", "away_team", "gameday"} <= cols:
        return None
    order = df.copy()
    order["gameday"] = pd.to_datetime(order["gameday"], errors="coerce")
    order = order.sort_values(["gameday"], kind="stable")
    seen: set[str] = set()
    cold = []
    for r in order.itertuples(index=False):
        h, a = str(r.home_team), str(r.away_team)
        cold.append(h not in seen or a not in seen)
        seen.add(h)
        seen.add(a)
    mask = pd.Series(cold, index=order.index)
    return mask.reindex(df.index).fillna(False).astype(bool)


def _season_open_mask(full_df: pd.DataFrame, rows_df: pd.DataFrame) -> pd.Series | None:
    """True on rows where a team has NOT yet played a same-season game.

    The goalie family's evidence is SEASON-scoped: ``goalie_state``'s
    workload vote counts only starts within the game's own season, and a
    team with no start this season resolves honest NaN — the manifest's
    "opening-night unknown starter", never last season's workhorse
    (the 2026-10-06 input-semantics fix). When the trailing drift window
    spans the off-season gap those opener rows are not window-debuts
    either — both clubs already played in the window LAST spring — so the
    window-only warmup mask filed a designed NaN as a WARM defect: the
    2026-10-07 run log's "9 feature(s) with WARM nulls" over two
    season-opening rematches between spring playoff clubs. An opener is
    exactly as impossible as a debut for a season-scoped feature: cold by
    design. Classifying it warm makes the warning cry wolf, which is how a
    real goalie outage stops reading as one.

    Firsts are looked up in ``full_df`` (the whole decided pool) so a
    window that starts mid-season does not mistake a team's third game for
    an opener. Rows the frame cannot classify (unparsable gameday) stay
    False — never excused. Returns None when the needed columns are absent,
    in which case callers keep the plain window-debut mask.
    """
    if not {"home_team", "away_team", "gameday"} <= set(rows_df.columns):
        return None
    full = full_df if full_df is not None and len(full_df) else rows_df
    if not {"home_team", "away_team", "gameday"} <= set(full.columns):
        return None

    def _seasons(frame: pd.DataFrame) -> pd.Series:
        derived = pd.to_datetime(frame["gameday"], errors="coerce")
        # Season = START-year, July boundary (features._nhl_season_of).
        out = derived.dt.year - (derived.dt.month < 7).astype("float64")
        if "season" in frame.columns:
            own = pd.to_numeric(frame["season"], errors="coerce")
            out = own.astype(float).fillna(out)
        return out

    f_season = _seasons(full)
    f_day = pd.to_datetime(full["gameday"], errors="coerce")
    f_home = full["home_team"].astype(str).tolist()
    f_away = full["away_team"].astype(str).tolist()
    first: dict[tuple, pd.Timestamp] = {}
    for s, h, a, g in zip(f_season.tolist(), f_home, f_away, f_day.tolist()):
        if pd.isna(s) or not isinstance(g, pd.Timestamp):
            continue
        for team in (h, a):
            key = (s, team)
            prior = first.get(key)
            if prior is None or g < prior:
                first[key] = g

    r_season = _seasons(rows_df)
    r_day = pd.to_datetime(rows_df["gameday"], errors="coerce")
    r_home = rows_df["home_team"].astype(str).tolist()
    r_away = rows_df["away_team"].astype(str).tolist()
    out = []
    for s, h, a, g in zip(r_season.tolist(), r_home, r_away, r_day.tolist()):
        if pd.isna(s) or not isinstance(g, pd.Timestamp):
            out.append(False)  # unclassifiable — keep the warm verdict
            continue
        f_home_first = first.get((s, h))
        f_away_first = first.get((s, a))
        out.append(bool(
            f_home_first is None or g <= f_home_first
            or f_away_first is None or g <= f_away_first))
    return pd.Series(out, index=rows_df.index)


def _pool_default_mask(df: pd.DataFrame, feature: str) -> pd.Series | None:
    """True where a ``pl_*`` value is a documented DEFAULT, not an observation.

    The candidate pool serves a side with no pool row from the position prior
    (``features._POSITION_PRIOR`` — "the prior is the measured default", never
    NaN and never 0), so every ``pl_*`` column is non-null however little
    evidence stands behind it. That is the 2026-10-06 audit's warning taken
    literally: *non-null ``pl_*`` is NOT proof of measured coverage — defaults
    can yield 100% non-null output*, and the shipped coverage CSV reported
    those rows as 100% measured with ``n_default_zero`` hardcoded to 0.

    The prior is written verbatim, so a value that still reads it carries no
    pool observation: home/away default on exact prior equality, and a diff
    defaults when EITHER side used the prior for that metric/position group
    (the subtraction is contaminated either way). The rolled production XPM
    columns carry a ``*_default`` fallback fraction instead, because the
    three-column contract cannot recover which position defaulted. Returns
    None for anything this cannot judge — a non-pool feature, an unknown
    metric/position, a rolled column without its receipt, or a frame without
    the side columns — so callers keep the null-only arithmetic rather than
    guessing.
    """
    name = str(feature)
    if not name.startswith("pl_"):
        return None
    parts = name.split("_")
    if len(parts) == 3 and parts[1] == "xpm":
        # Rolled position-free column: the feature builder emits a companion
        # fallback fraction (0 = fully measured, >0 = at least one position
        # prior). Read it rather than guessing from the aggregate value.
        companion = f"{name}_default"
        if companion not in df.columns:
            return None
        frac = pd.to_numeric(df[companion], errors="coerce")
        return frac.fillna(1.0) > 0
    if len(parts) != 4:
        return None
    _, metric, pos, rep = parts
    # Read the prior through the module-level ``feat_mod`` binding — features
    # is imported once at the top in BOTH run contexts (backend-dir script and
    # package import). The earlier bare ``from features import _POSITION_PRIOR``
    # resolved only in the script context: imported as ``backend.monitoring``
    # (frontend tooling, audit replays, any package consumer) it raised
    # ImportError, the guard swallowed it, and the mask silently returned
    # None — reverting the report to the very defect this function exists to
    # prevent (defaults counted as measured, 2026-10-06 audit §E).
    by_pos = getattr(feat_mod, "_POSITION_PRIOR", {}).get(metric.upper())
    if not by_pos or pos.upper() not in by_pos:
        return None
    prior = float(by_pos[pos.upper()])
    sides: dict[str, np.ndarray] = {}
    for side in ("home", "away"):
        col = f"pl_{metric}_{pos}_{side}"
        if col not in df.columns:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        sides[side] = np.isclose(vals, prior, rtol=0.0, atol=1e-12)
    if rep in sides:
        return pd.Series(sides[rep], index=df.index)
    if rep == "diff":
        return pd.Series(sides["home"] | sides["away"], index=df.index)
    return None


def _coverage_row(f: str, df: pd.DataFrame, window: str,
                  warmup: pd.Series | None) -> dict:
    n_games = int(len(df))
    if f not in df.columns:
        # The contract names a feature the frame never produced. That is a
        # wiring defect, and it must not be reported as merely unmeasured.
        return {
            "feature": f, "window": window, "n_games": n_games,
            "pct_measured": 0.0, "pct_nonnull": 0.0, "n_default_zero": 0,
            "status": "STARVED", "n_measured": 0, "n_null": n_games,
            "n_cold_null": 0, "n_warm_null": n_games,
            "n_cold_default": 0, "n_warm_default": 0,
            "pct_measured_eligible": 0.0,
            "first_warm_null_game": "",
            "cause": "absent_column",
        }
    v = pd.to_numeric(df[f], errors="coerce")
    null = v.isna()
    n_null = int(null.sum())
    n_nonnull = n_games - n_null
    default = _pool_default_mask(df, f)
    if default is None:
        default = pd.Series(False, index=df.index)
    default = default.reindex(df.index).fillna(False).astype(bool) & ~null
    n_default = int(default.sum())
    n_measured = n_nonnull - n_default
    pct_nonnull = round(100.0 * n_nonnull / n_games, 2) if n_games else 0.0
    # MEASURED counts real observations only — default-filled values are
    # excluded (the contract the monitor page prints under this table).
    pct = round(100.0 * n_measured / n_games, 2) if n_games else 0.0
    n_warm_default_postseason = 0
    first_warm_game = ""
    if warmup is not None and (n_null or n_default):
        warm = ~warmup.reindex(df.index).fillna(False).astype(bool)
        n_warm_null = int((null & warm).sum())
        n_warm_default = int((default & warm).sum())
        if n_warm_null and "game_id" in df.columns:
            # NAME the row a warm null sits on. A bare count ("1 defect") is
            # unremediable from the log: the 2026-11-16 baseline reported six
            # goalie features with one warm null each and no way to find the
            # game without rebuilding the whole feature frame, which needs
            # boxscores that are not shipped with the artifacts.
            _hit = df.loc[null & warm, "game_id"]
            first_warm_game = str(_hit.iloc[0]) if len(_hit) else ""
        n_cold_null = n_null - n_warm_null
        n_cold_default = n_default - n_warm_default
        if n_warm_default and "is_playoffs" in df.columns:
            # Postseason source boundary, not a warm gap: MoneyPuck's
            # player-game archives are regular-season-only, so past the
            # pool's serve window (injury_stints.POOL_LOOKBACK_DAYS = 45
            # days) every Cup-Final side is served the documented position
            # prior. When EVERY warm-defaulted game in the window is a
            # playoff game, the fallback is that boundary and the verdict
            # must say so; a single regular-season default keeps the true
            # "warm gap" cause the 2026-10-05 outage trained us to page on.
            po = (pd.to_numeric(df["is_playoffs"], errors="coerce")
                  .fillna(0).to_numpy() > 0.5)
            n_warm_default_postseason = int(
                (default & warm).to_numpy()[po].sum())
    else:
        n_warm_null, n_cold_null = n_null, 0
        n_warm_default = n_cold_default = 0
    n_eligible = max(n_games - n_cold_null - n_cold_default, 0)
    pct_eligible = round(
        100.0 * (n_eligible - n_warm_null - n_warm_default) / n_eligible, 2
    ) if n_eligible else 0.0
    if n_games and not n_eligible:
        # Nothing was measurable: either the whole frame is warm-up, or the
        # feature is null on every game it could have been measured on.
        status = "STARVED" if pct == 0.0 else "OK"
    elif n_warm_null:
        status = "STARVED" if n_measured == 0 else "LOW_COVERAGE"
    elif n_default and pct_eligible < 80.0:
        # A fabricated value is excluded from MEASURED exactly like MLB's
        # closed-roof policy zeros: it moves the pill only through the
        # published thresholds (<80% LOW_COVERAGE, <25% STARVED), never by
        # its presence alone. A pool that silently served priors everywhere
        # reads 0% measured and STARVED — the Jan-Mar prior freeze must not
        # look like a season of full coverage again.
        status = "STARVED" if pct_eligible < 25.0 else "LOW_COVERAGE"
    else:
        status = "OK"
    return {
        "feature": f, "window": window, "n_games": n_games,
        "pct_measured": pct, "pct_nonnull": pct_nonnull,
        "n_default_zero": n_default,
        "status": status,
        "n_measured": n_measured, "n_null": n_null,
        "n_cold_null": n_cold_null, "n_warm_null": n_warm_null,
        "n_cold_default": n_cold_default, "n_warm_default": n_warm_default,
        "pct_measured_eligible": pct_eligible,
        "first_warm_null_game": first_warm_game,
        "cause": ("defect" if n_warm_null
                  else "position_prior_postseason_boundary"
                  if n_warm_default
                  and n_warm_default_postseason == n_warm_default
                  else "position_prior_default" if n_warm_default
                  else "cold_start" if (n_cold_null or n_cold_default)
                  else "complete"),
    }


def coverage(full_df: pd.DataFrame,
             slate_df: pd.DataFrame | None = None,
             current_df: pd.DataFrame | None = None,
             feature_cols: list[str] | None = None) -> list[dict]:
    """Per-feature coverage over the drift windows: ``baseline`` (+ ``current``).

    MLB-aligned structurally (mlb explainability.compute_feature_coverage):
    the windows are the SAME two frames the drift table compares, carrying
    the SAME labels, so a drift row and its coverage rows describe identical
    populations and the coverage CSV can never silently answer a different
    question than the drift CSV next to it. Pass ``current_df`` (the drift
    step's trailing window) to emit both drift windows — ``full_df`` is then
    labeled ``baseline``. ``slate_df`` adds the serving slate as a third
    window — a decisive addition over MLB, because the goalie family once
    read 96-98% on the decided pool while EVERY published prediction carried
    a null: the decided builder can resolve an expected starter from the
    game's own boxscore and the slate builder cannot. A report that only
    looks at the decided pool is structurally blind to the worst case, so
    the slate the pipeline actually ships is measured too.

    Within a window, nulls are split into cold-start (a team's first game —
    no prior history exists, by design — or, for the season-scoped goalie
    family, a team's first game OF THE SEASON: the opening-night honest NaN)
    and warm (a real defect). Default-filled values are split the same way
    (``_pool_default_mask``): a position prior served on a cold row is the
    documented warm-up default, on a warm row it is an observation that never
    happened, and it is excluded from ``pct_measured`` either way — the panel
    prints "real observations only" and the report has to mean it. Only warm
    nulls and warm defaults drive the status, so the starved/low counters mean
    "something is broken" rather than "the season started".
    """
    warmup = _warmup_mask(full_df)
    # Season-opener classification is a property of the POOL, not of one
    # window: firsts must be looked up in full_df so a mid-season window
    # start never passes a team's third game off as an opener.
    openers = _season_open_mask(full_df, full_df)

    def _mask(feature: str, rows: pd.DataFrame,
              window_warmup: pd.Series | None,
              window_open: pd.Series | None) -> pd.Series | None:
        """Window-debut mask, extended by season-opener for the goalie
        family — the only active features whose evidence resets each
        season (features.goalie_state's season-scoped workload vote)."""
        if not str(feature).startswith("goalie_"):
            return window_warmup
        if window_warmup is None:
            return window_open
        if window_open is None:
            return window_warmup
        return (window_warmup.reindex(rows.index).fillna(False)
                | window_open.reindex(rows.index).fillna(False))

    cols = (feature_cols if feature_cols is not None
            else config.active_moneyline_feature_cols())
    rows = [_coverage_row(f, full_df, "baseline",
                          _mask(f, full_df, warmup, openers))
            for f in cols]
    if current_df is not None and len(current_df):
        cur_warmup = _warmup_mask(current_df)
        cur_open = _season_open_mask(full_df, current_df)
        rows.extend(_coverage_row(f, current_df, "current",
                                  _mask(f, current_df, cur_warmup, cur_open))
                    for f in cols)
    if slate_df is not None and len(slate_df):
        slate_warmup = pd.Series(False, index=slate_df.index)
        slate_open = _season_open_mask(full_df, slate_df)
        rows.extend(_coverage_row(f, slate_df, "serving slate",
                                  _mask(f, slate_df, slate_warmup, slate_open))
                    for f in cols)
    return rows


def coverage_for_drift_windows(baseline_df: pd.DataFrame,
                               current_df: pd.DataFrame) -> list[dict]:
    """Coverage over the drift comparison's OWN two frames, MLB-shaped.

    Thin shape-shifter over :func:`coverage`: same two frames in, ``current``
    and ``baseline`` labels out — baseline first. The pipeline hands BOTH
    the drift step and the coverage step the same frames (the guaranteed
    shared-frames property MLB enforced after its 08-28 incident, when the
    coverage CSV answered a different window than the drift CSV beside it).
    Cold-start classification uses each window's own timeline (a team's
    debut inside the current window is genuinely unmeasurable history-wise,
    not a defect). The serving slate keeps its own dedicated window via
    ``coverage(slate_df=...)`` — a population MLB does not measure but the
    NHL must (the goalie-family outage)."""
    return coverage(baseline_df, current_df=current_df)


def ensemble_table(oof: pd.DataFrame, weights: dict[str, float],
                   cal_p: np.ndarray | None = None) -> list[dict]:
    """Per-member OOF diagnostics + earned adaptive weights.

    Scored on the GRADING population — the same rows as the causal
    rolling blend — so blend-vs-strongest-member reads apples-to-apples.
    Weights shown are final future-serving weights, not per-row weights.
    Frames without a
    grades_pooled column fall back to the full frame.
    """
    grade = (oof["grades_pooled"].astype(bool).to_numpy()
             if "grades_pooled" in oof.columns
             else np.ones(len(oof), dtype=bool))
    y = oof["home_win"].to_numpy(float)[grade]
    rows = []
    for name in config.ENSEMBLE_MEMBERS:
        col = f"p_{name}"
        if col not in oof.columns:
            continue
        from evaluation import binary_metrics  # local import avoids cycles
        m = binary_metrics(oof[col].to_numpy(float)[grade], y)
        rows.append({
            "name": name, "weight": round(float(weights.get(name, 0.0)), 4),
            "auc": m.get("auc"), "brier": m.get("brier"),
            "logloss": m.get("logloss"), "n_eval": m.get("n"),
        })
    return rows


def rolling_brier(oof: pd.DataFrame, p_col: str = "p_ensemble_calibrated",
                  window_days: int = 30) -> list[dict]:
    """Per-game rolling Brier over the OOF timeline (MLB-shaped rows)."""
    if p_col not in oof.columns:
        return []
    df = oof.dropna(subset=[p_col]).copy()
    df["gameday"] = pd.to_datetime(df["gameday"])
    df = df.sort_values("gameday")
    df["brier"] = (df[p_col] - df["home_win"]) ** 2
    out = []
    for day, grp in df.groupby(df["gameday"].dt.date):
        out.append({"date": str(day), "brier": float(grp["brier"].mean()),
                    "games": int(len(grp))})
    return out


def _dump_json(path, record: dict) -> None:
    """JSON-strict dump: NaN/Inf -> None (serving parity with serving.py)."""
    def _safe(o):
        if isinstance(o, dict):
            return {k: _safe(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_safe(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o):
            return None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    path.write_text(json.dumps(_safe(record), indent=1, allow_nan=False,
                               default=str))


# ---------------------------------------------------------------------------
# Run-Line & Totals Monitor (run-engine counterpart of the moneyline
# monitor artifact — MLB ``run_engine_monitor_*.json`` shape, NHL data)
# ---------------------------------------------------------------------------

def _grid_col(base: str, x: float) -> str:
    """Artifact grid column tag: '-' -> 'm', '.' -> '_', integral line drops
    its trailing '.0'. ``p_push_total_5`` = P(total == 5); the tag is shared
    by the totals namespace (``p_push_total_{U}``) and the spread namespace
    (``p_push_{L}``)."""
    s = str(float(x))
    if s.endswith(".0"):
        s = s[:-2]
    return f"{base}_{s.replace('-', 'm').replace('.', '_')}"


def _reliability_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Decile reliability ECE over finite (y, p) pairs (frontend mirror)."""
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 20:
        return float("nan")
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0 + 1e-12
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    errs = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        errs.append(abs(float(p[m].mean()) - float(y[m].mean())))
    return float(np.mean(errs)) if errs else float("nan")


def _rank_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """Rank-based AUC (Mann-Whitney U); None for a single-class pool."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def _markets_card_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """MLB winner-card metric shape (push-excluded 2-way populations)."""
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], np.clip(p[ok], 1e-6, 1 - 1e-6)
    out: dict = {"n": int(len(y)), "actual_win_rate": None, "win_rate": None,
                 "predicted_mean": None, "auc": None, "ece_raw": None,
                 "ece_calibrated": None, "brier": None, "logloss": None}
    if len(y) == 0:
        return out
    rate = round(float(y.mean()), 4)
    out["actual_win_rate"] = rate
    out["win_rate"] = rate
    out["predicted_mean"] = round(float(p.mean()), 4)
    out["brier"] = round(float(((p - y) ** 2).mean()), 4)
    ece = _reliability_ece(y, p)
    out["ece_raw"] = round(ece, 4)
    out["ece_calibrated"] = round(ece, 4)
    out["logloss"] = _markets_logloss(y, p)
    auc = _rank_auc(y, p)
    out["auc"] = round(auc, 4) if auc is not None else None
    return out


def _markets_logloss(y: np.ndarray, p: np.ndarray) -> float | None:
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], np.clip(p[ok], 1e-6, 1 - 1e-6)
    if len(y) < 2:
        return None
    return round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4)


def _attach_full_pool_auc(card: dict, full: pd.DataFrame,
                          full_sealed: pd.DataFrame | None = None) -> None:
    """Re-point a winner card's AUC at the FULL graded population.

    2026-10-13: the run_line / derived_ml cards grade only home-lean rows
    (P > 50%) so their calibration metrics describe the population a bet
    would actually be placed on. But AUC is a RANKING metric: gating it to
    P > 0.5 range-restricts the score to (0.5, 1] and throws away every
    pair spanning the 50/50 line — exactly where the discrimination lives.
    On NBA's 2026-10-13 artifact that collapsed derived-ML AUC from 0.7304
    (full non-tie pool) to 0.6435 (lean-gated), and 0.6435 is also the
    PICK-SIDE number — which is why it read as "still using the pick side".
    The column was always home-oriented; only the reporting population was
    wrong. AUC is therefore recomputed over every graded row and ``auc_n``
    states that population. No-op when the card or pool is empty.
    """
    if not card or full is None or not len(full):
        return
    pooled = _markets_card_metrics(full["y"].to_numpy(float),
                                  full["p"].to_numpy(float))
    card["auc"] = pooled.get("auc")
    card["auc_n"] = pooled.get("n")
    if full_sealed is not None and len(full_sealed):
        hold_card = _markets_card_metrics(full_sealed["y"].to_numpy(float),
                                          full_sealed["p"].to_numpy(float))
        card.setdefault("holdout", {})
        if card["holdout"]:
            card["holdout"]["auc"] = hold_card.get("auc")
            card["holdout"]["auc_n"] = hold_card.get("n")




def _pooled_grid_crps(df: pd.DataFrame, outcome_col: str,
                      prob_base: str, grid,
                      mask=None) -> float | None:
    """Mean grid CRPS over pooled OOF rows (the "Pooled CRPS" cell).

    CRPS = step * mean_rows(sum_lines((P(Y > line) - 1{y > line})^2)) over
    the sport's integer unit grid (raw cover/over legs — no 2-way rescale;
    push mass belongs to the CDF). Population: ALL pooled OOF rows with a
    finite outcome and complete grid legs — deliberately NOT lean-gated
    (gating a distribution metric to P > 50% would range-restrict it, the
    same reason AUC is re-pointed at the full pool); pass mask to restrict
    (e.g. sealed holdout). Returns None when the grid is absent or no row
    qualifies. Tails beyond the grid are truncated (documented, identical
    every run — comparable across runs).
    """
    import pandas as pd  # noqa: F811 (module already imports numpy/pandas)
    grid = np.asarray(grid, dtype=float)
    if grid.size < 2:
        return None
    step = float(grid[1] - grid[0])
    n = len(df)
    y = pd.to_numeric(df.get(outcome_col), errors="coerce").to_numpy(float)         if df.get(outcome_col) is not None else np.full(n, np.nan)
    cols = [_grid_col(prob_base, float(x)) for x in grid]
    if any(c not in df.columns for c in cols):
        return None
    P = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if mask is None:
        use = np.ones(n, bool)
    else:
        use = np.asarray(mask, bool)
    ok = use & np.isfinite(y) & np.isfinite(P).all(axis=1)
    if not ok.any():
        return None
    gap = P[ok] - (y[ok][:, None] > grid[None, :]).astype(float)
    return round(float(step * (gap ** 2).sum(axis=1).mean()), 4)


def markets_winner_cards(oof_rows: pd.DataFrame) -> dict[str, dict]:
    """The three binary winner cards computed from the decided OOF market    rows — the same basis the frontend recomputes for rendering:
    2-way no-push rescale, whole-number pushes excluded, HOME-side framing
    for run_line and derived_ml (2026-10-12: only home-lean rows are
    graded). Cards: over_under (P(over) at each game's own fair total),
    run_line (HOME cover at the game's own fair spread), derived_ml (the
    run engine's own HOME win probability at the +-0.5 dead cut).
    """
    def _pairs(kind: str, df: pd.DataFrame,
               graded: bool = True) -> pd.DataFrame:
        """One (p, y) row per graded game. ``graded=False`` skips the
        home-lean gate and returns the FULL population — the pool AUC must
        be ranked over (see ``_attach_full_pool_auc``); calibration
        metrics keep using the gated default.

        Vectorized over the frame (2026-10-22 run-log review): the
        per-row ``iterrows`` loop re-ran ~4k Python iterations per call
        and is invoked up to 4x per card (full + sealed + full-pool
        re-points). Same predicates and same float expressions, grouped
        by the row's own fair line so each grid column is read once —
        the emitted (p, y) pairs are identical, only the loop is gone.
        """
        _empty = pd.DataFrame({"p": [], "y": []})
        if df is None or not len(df):
            return _empty

        def _num(col: str) -> np.ndarray | None:
            if col not in df.columns:
                return None
            return pd.to_numeric(df[col], errors="coerce").to_numpy(float)

        if kind == "over_under":
            po = _num("p_over_fair")
            U = _num("fair_total")
            tot = _num("total")
            if po is None or U is None or tot is None:
                return _empty
            ok = np.isfinite(U) & np.isfinite(tot)
            # Row's own fair line, clipped to the grid (banker's round on
            # both sides, matching the loop's ``round()``).
            with np.errstate(invalid="ignore"):
                u_int = np.clip(np.round(U),
                                float(config.TOTAL_GRID[0]),
                                float(config.TOTAL_GRID[-1])).astype(int)
            po_fix = np.full(len(df), np.nan)
            for _u in np.unique(u_int[ok]):
                col = _grid_col("p_over", int(_u))
                if col not in df.columns:
                    continue
                _m = ok & (u_int == _u)
                po_fix[_m] = pd.to_numeric(df[col],
                                           errors="coerce").to_numpy(float)[_m]
            use_fix = ok & ~np.isfinite(po)
            po = np.where(use_fix, po_fix, po)
            ok &= np.isfinite(po)
            # Half-line fair (the NHL median ladder): no push can exist —
            # the frontend prices Push = 0.0 here
            # (nhl_slate_view.price_total), so the card quotes the model's
            # own P(over). (2026-10-19: 56.2% predicted vs 50.8% actual.)
            integral = U == np.floor(U)
            pp = np.zeros(len(df))
            for _u in np.unique(u_int[ok & integral]):
                col = _grid_col("p_push_total", int(_u))
                if col not in df.columns:
                    # Missing/non-numeric push reads as NaN -> 0.0 below,
                    # exactly like the loop's ``except: pp = nan``.
                    continue
                _m = ok & integral & (u_int == _u)
                pp[_m] = pd.to_numeric(df[col],
                                        errors="coerce").to_numpy(float)[_m]
            pp = np.where(integral & np.isfinite(pp), pp, 0.0)
            pu = 1.0 - po - pp
            ok &= (po + pu) > 0
            ok &= tot != U          # whole-line push — 2-way excluded
            return pd.DataFrame({"p": po[ok] / (po[ok] + pu[ok]),
                                 "y": (tot[ok] > U[ok]).astype(float)})
        if kind == "run_line":
            # HOME-side (2026-10-12): the HOME cover at the game's own
            # fair spread. Only home-lean rows (2-way P > 50%) are graded.
            fs, margin = _num("fair_spread"), _num("margin")
            if fs is None or margin is None:
                return _empty
            ok = np.isfinite(fs) & np.isfinite(margin)
            with np.errstate(invalid="ignore"):
                mag = np.maximum(np.abs(fs), 0.5).astype(int)
            m = np.where(fs < 0, -mag, mag)
            cov = np.full(len(df), np.nan)
            push = np.full(len(df), np.nan)
            for _m in np.unique(m[ok]):
                cc, pc = (_grid_col("p_home_cover", int(_m)),
                          _grid_col("p_push", int(_m)))
                if cc not in df.columns or pc not in df.columns:
                    # A missing grid leg skipped the row (``float(None)``).
                    continue
                _sel = ok & (m == _m)
                cov[_sel] = pd.to_numeric(
                    df[cc], errors="coerce").to_numpy(float)[_sel]
                push[_sel] = pd.to_numeric(
                    df[pc], errors="coerce").to_numpy(float)[_sel]
            ok &= (np.isfinite(cov) & np.isfinite(push)
                     & (cov >= 0) & (cov <= 1) & (push >= 0))
            away = 1.0 - cov - push
            with np.errstate(divide="ignore", invalid="ignore"):
                p2 = cov / (cov + away)
            ok &= (cov + away) > 0
            ok &= margin != m        # whole-line push (home orientation)
            if graded:
                ok &= p2 > 0.5       # no home lean -> no pick
            return pd.DataFrame({"p": p2[ok],
                                 "y": (margin[ok] > m[ok]).astype(float)})
        # derived_ml — HOME-side: the run engine's own HOME win
        # probability at the +-0.5 dead cut (ties excluded). Only
        # home-lean rows (P > 50%) are counted — no pick is made
        # on the away side.
        ml, margin = _num("derived_ml"), _num("margin")
        if ml is None or margin is None:
            return _empty
        ok = np.isfinite(ml) & np.isfinite(margin) & (margin != 0)
        if graded:
            ok &= ml > 0.5           # no home lean -> no pick
        return pd.DataFrame({"p": ml[ok],
                             "y": (margin[ok] > 0).astype(float)})

    def _build(kind: str, df: pd.DataFrame) -> dict:
        view = _pairs(kind, df)
        if not len(view):
            return {}
        card = _markets_card_metrics(view["y"].to_numpy(float),
                                     view["p"].to_numpy(float))
        hold: dict = {}
        if "frame_view" in df.columns and (df["frame_view"] == "sealed").any():
            hv = _pairs(kind, df.loc[df["frame_view"] == "sealed"])
            if len(hv):
                hold = _markets_card_metrics(hv["y"].to_numpy(float),
                                             hv["p"].to_numpy(float))
        card["holdout"] = hold
        card["source"] = "oof_decided_store"
        if kind != "over_under":
            # over_under is already pick-side over the full non-push pool;
            # the two HOME-side cards are lean-gated and need re-pointing.
            full_hold = pd.DataFrame()
            if "frame_view" in df.columns \
                    and (df["frame_view"] == "sealed").any():
                full_hold = _pairs(
                    kind, df.loc[df["frame_view"] == "sealed"], graded=False)
            _attach_full_pool_auc(card, _pairs(kind, df, graded=False),
                                  full_hold)
        return card

    if oof_rows is None or not len(oof_rows):
        return {}
    cards = {"over_under": _build("over_under", oof_rows),
             "run_line": _build("run_line", oof_rows),
             "derived_ml": _build("derived_ml", oof_rows)}
    # Pooled CRPS (the whole-OOF distribution cell): totals CRPS on the
    # O/U card, margin CRPS on the run-line + derived-ML cards.
    _t = _pooled_grid_crps(oof_rows, "total", "p_over", config.TOTAL_GRID)
    _m = _pooled_grid_crps(oof_rows, "margin", "p_home_cover", config.SPREAD_GRID)
    if _t is not None and isinstance(cards.get("over_under"), dict):
        cards["over_under"]["crps"] = _t
    for _k in ("run_line", "derived_ml"):
        if _m is not None and isinstance(cards.get(_k), dict):
            cards[_k]["crps"] = _m
    return cards


def _run_engine_fit_block(oof_market_rows: pd.DataFrame) -> dict:
    """Run-engine fit diagnostics computed from the artifact's OWN rows."""
    out: dict = {}
    df = oof_market_rows
    if df is None or not len(df):
        return out
    total = pd.to_numeric(df.get("total"), errors="coerce")
    margin = pd.to_numeric(df.get("margin"), errors="coerce")

    def _col_mean(base: str, line: float) -> float:
        col = _grid_col(base, line)
        if col not in df.columns:
            return float("nan")
        return float(pd.to_numeric(df[col], errors="coerce").mean())

    # Total tail: NHL-sized cutpoints (P(total >= 9) / P(total <= 5)).
    if total.notna().any():
        mod_ge = _col_mean("p_over", 8.0)           # P(total >= 9)
        mod_le = 1.0 - _col_mean("p_over", 4.0)     # P(total <= 4)
        obs_ge = float((total >= 9).mean())
        obs_le = float((total <= 4).mean())
        if all(np.isfinite(v) for v in (mod_ge, mod_le, obs_ge, obs_le)):
            out["total_tail"] = {
                "k_ge": 9, "obs_ge": round(obs_ge, 4),
                "mod_ge": round(mod_ge, 4),
                "k_le": 4, "obs_le": round(obs_le, 4),
                "mod_le": round(mod_le, 4),
            }
    # Margin tail: home-win / tie band observed vs the joint's pooled legs.
    if margin.notna().any():
        ml_col = "derived_ml"
        ml_mean = (float(pd.to_numeric(df[ml_col], errors="coerce").mean())
                   if ml_col in df.columns else float("nan"))
        push_mean = _col_mean("p_push", 0.0) if "p_push_0" in df.columns \
            else _col_mean("p_push_total", 0.0)      # P(margin == 0)
        obs_home = float((margin > 0).mean())
        obs_push = float((margin == 0).mean())
        if all(np.isfinite(v) for v in (ml_mean, push_mean,
                                        obs_home, obs_push)):
            out["margin_tail"] = {
                "obs_home_win": round(obs_home, 4),
                "mod_home_win": round(ml_mean, 4),
                "obs_push": round(obs_push, 4),
                "mod_push": round(push_mean, 4),
            }
        mu_h = pd.to_numeric(df.get("mu_h"), errors="coerce")
        mu_a = pd.to_numeric(df.get("mu_a"), errors="coerce")
        hs = pd.to_numeric(df.get("home_score"), errors="coerce")
        as_ = pd.to_numeric(df.get("away_score"), errors="coerce")
        res_h = hs - mu_h
        res_a = as_ - mu_a
        ok_h = res_h.notna()
        ok_a = res_a.notna()
        out["variance_obs"] = {
            "home": (round(float(res_h[ok_h].std(ddof=1)), 2)
                     if ok_h.sum() > 1 else None),
            "away": (round(float(res_a[ok_a].std(ddof=1)), 2)
                     if ok_a.sum() > 1 else None),
        }
    return out


def _run_engine_line_pairs(df: pd.DataFrame, line_kind: str,
                           line: float) -> tuple[np.ndarray, np.ndarray]:
    """(y, p) for one market line, 2-way push-excluded — outcomes first,
    probabilities second (the caller contract; see the return-order note
    at the bottom of this function).

    Vectorized over the frame (2026-10-22 run-log review): the per-row
    ``iterrows`` + ``float()`` + per-row ``_grid_col`` loop re-ran ~5k
    Python iterations per line (~100k across the full + holdout card set)
    on the 4151-row OOF. Same predicates and same float expressions, so
    the emitted (y, p) pairs are identical — only the loop is gone.
    """
    _empty = (np.empty(0, dtype=float), np.empty(0, dtype=float))
    if df is None or not len(df):
        return _empty

    def _num(col: str) -> np.ndarray | None:
        # ``float(x)`` on a missing/non-numeric cell raised and skipped the
        # row; ``to_numeric(..., coerce)`` lands those cells on NaN, which
        # the same finiteness gates below then exclude. A wholly absent
        # column skipped EVERY row (``float(None)`` always raises), so it
        # maps to None -> empty, exactly like the old loop.
        if col not in df.columns:
            return None
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    if line_kind == "over":
        tot, po = _num("total"), _num(_grid_col("p_over", line))
        pp = _num(_grid_col("p_push_total", line))
        if tot is None or po is None or pp is None:
            return _empty
        ok = np.isfinite(tot) & np.isfinite(po)
        pu = np.where(np.isfinite(pp), 1.0 - po - pp, 1.0 - po)
        ok &= (po + pu) > 0
        ok &= tot != line
        denom = po + pu
        return (tot[ok] > line).astype(float), (po[ok] / denom[ok])
    if line_kind == "spread":
        margin, ph = _num("margin"), _num(_grid_col("p_home_cover", line))
        pp = _num(_grid_col("p_push", line))
        if margin is None or ph is None or pp is None:
            return _empty
        ok = np.isfinite(margin) & np.isfinite(ph)
        pa = np.where(np.isfinite(pp), 1.0 - ph - pp, 1.0 - ph)
        ok &= (ph + pa) > 0
        ok &= margin != line
        denom = ph + pa
        return (margin[ok] > line).astype(float), (ph[ok] / denom[ok])
    # derived moneyline — ties excluded, 2-way re-scaled
    margin, ml = _num("margin"), _num("derived_ml")
    if margin is None or ml is None:
        return _empty
    ok = np.isfinite(margin) & np.isfinite(ml) & (margin != 0)
    # The re-scale is the identity up to 1ulp; keep the exact expression
    # so the served probabilities are bit-identical to the loop version.
    return (margin[ok] > 0).astype(float), (ml[ok] / (ml[ok] + (1.0 - ml[ok])))
    # Return order is (y, p) — outcomes first, model probabilities second —
    # the contract every _run_engine_market_metrics / write_markets_monitor
    # call site unpacks (NFL monitoring.py carries the same note for its
    # 2026-09-24 fix). Until 2026-10-11 this returned (p, y), so the
    # Run-Engine Model card scored logloss/ECE with labels and predictions
    # swapped: Brier survived (it is symmetric) while logloss exploded to
    # ~5-7 and ECE sat near 0.5 — the "engine_logloss 6.79" artifact.
    return np.asarray(ys, dtype=float), np.asarray(ps, dtype=float)


def _run_engine_market_metrics(oof_market_rows: pd.DataFrame) -> dict:
    """Per-line OOF metrics for the Run-Engine Model card."""
    df = oof_market_rows
    if df is None or not len(df):
        return {}
    out: dict = {}

    def _add(key: str, y: np.ndarray, p: np.ndarray) -> None:
        if not len(y):
            return
        m = _markets_card_metrics(y, p)
        out[key] = {
            "engine_ece_raw": m.get("ece_raw"),
            "engine_auc": m.get("auc"),
            "engine_ece_calibrated": m.get("ece_calibrated"),
            "engine_brier": m.get("brier"),
            "engine_logloss": m.get("logloss"),
            "n": m.get("n"),
        }

    for u in config.RUN_ENGINE_FIXED_TOTALS:
        y, p = _run_engine_line_pairs(df, "over", float(u))
        _add(f"over_{u}", y, p)
    for l in config.RUN_ENGINE_CANONICAL_SPREADS:
        y, p = _run_engine_line_pairs(df, "spread", float(l))
        _add(f"home_cover_{str(l).replace('.', '_')}", y, p)
    y, p = _run_engine_line_pairs(df, "ml", 0.0)
    _add("derived_moneyline", y, p)
    return out


def write_markets_monitor_json(path, run_date: str,
                               oof_market_rows: pd.DataFrame,
                               config_meta: dict | None = None,
                               ml_reference: dict | None = None) -> dict:
    """``Run-Line & Totals Monitor`` artifact (MLB run-engine-monitor/v2
    shape, NHL data)."""
    # Lazy import: distributions pulls the model stack, and this function is
    # the only consumer of its sealed-holdout constant.
    try:
        from backend import distributions as _dist
    except ImportError:
        import distributions as _dist
    HOLDOUT_DAYS = _dist.HOLDOUT_DAYS
    iso_date = (f"{run_date[:4]}-{run_date[4:6]}-{run_date[6:8]}"
                if len(str(run_date)) == 8 and str(run_date).isdigit()
                else str(run_date))
    cards = markets_winner_cards(oof_market_rows)
    slate_history: list[dict] = []
    for card_key in ("over_under", "run_line", "derived_ml"):
        c = cards.get(card_key) or {}
        if not c.get("n"):
            continue
        slate_history.append({
            "card": card_key,
            "date": iso_date,
            "ece_calibrated": c.get("ece_calibrated"),
            "brier": c.get("brier"),
            "logloss": c.get("logloss"),
            "predicted_mean": c.get("predicted_mean"),
            "n": c.get("n"),
        })
    if ml_reference and cards.get("derived_ml"):
        cards["derived_ml"]["ml_reference"] = dict(ml_reference)
    record = {
        "schema": "run-engine-monitor/v2",
        "date": iso_date,
        "markets_persisted": True,
        "markets_persist_error": None,
        "winner_cards": cards,
        "slate_history": slate_history,
        "fit": {**_run_engine_fit_block(oof_market_rows),
                "distribution": "causal_split_skew_crps_mc",
                "family": "two_sided_asymmetric_gaussian_split_skew",
                "variance": oof_market_rows.attrs.get("challenger_bundle", {}).get("maps", {}).get("variance", {}),
                # Integer-lattice correction disclosure (totals + margin fit
                # independently; magnitude and gate verdict, no delta vectors).
                "lattice": oof_market_rows.attrs.get("challenger_bundle", {}).get("lattice_summary", {}),
                "monte_carlo": oof_market_rows.attrs.get("challenger_bundle", {}).get("monte_carlo", {}),
                "holdout": oof_market_rows.attrs.get("challenger_bundle", {}).get("holdout", {})},
        "market_metrics": _run_engine_market_metrics(oof_market_rows),
        "config": config_meta or {},
    }
    # Sealed-holdout per-line metrics (MLB v3 parity): the last HOLDOUT_DAYS
    # of OOF rows — stamped frame_view='sealed' — scored at the canonical
    # lines against the same prequentially calibrated grids. The sealed
    # window never fit the variance layer nor the CDF calibrators, so
    # this is the engine's honest recent-form evaluation, nested per line
    # under each metric's "holdout" key exactly like MLB's card shape.
    hold_rows = None
    if oof_market_rows is not None and len(oof_market_rows) \
            and "frame_view" in oof_market_rows.columns \
            and (oof_market_rows["frame_view"] == "sealed").any():
        hold_rows = oof_market_rows.loc[
            oof_market_rows["frame_view"] == "sealed"]
    if hold_rows is not None:
        for u in config.RUN_ENGINE_FIXED_TOTALS:
            y, p = _run_engine_line_pairs(hold_rows, "over", float(u))
            if len(y):
                out = record["market_metrics"].get(f"over_{u}") or {}
                out["holdout"] = _markets_card_metrics(y, p)
                record["market_metrics"][f"over_{u}"] = out
        for l in config.RUN_ENGINE_CANONICAL_SPREADS:
            y, p = _run_engine_line_pairs(hold_rows, "spread", float(l))
            if len(y):
                key = f"home_cover_{str(l).replace('.', '_')}"
                out = record["market_metrics"].get(key) or {}
                out["holdout"] = _markets_card_metrics(y, p)
                record["market_metrics"][key] = out
        y, p = _run_engine_line_pairs(hold_rows, "ml", 0.0)
        if len(y):
            out = record["market_metrics"].get("derived_moneyline") or {}
            out["holdout"] = _markets_card_metrics(y, p)
            record["market_metrics"]["derived_moneyline"] = out
        record["holdout_gate"] = {
            "n_holdout": int(len(hold_rows)),
            "note": (f"last {HOLDOUT_DAYS} days of OOF rows; sealed from "
                     "the variance fit and the CDF calibrators"),
        }
    _dump_json(path, record)
    return record


# ---------------------------------------------------------------------------
# Model Monitor report contract (MLB parity)
# ---------------------------------------------------------------------------
# The shared Model Monitor page renders the SAME tables for every sport, so
# the monitor artifact's report blocks must carry MLB's row structure
# verbatim (mlb-backend/master_pipeline._model_monitor_json +
# training.update_model_version_history are the reference):
#
#   * feature_drift -- already MLB's 13-key row in this builder (psi = raw
#     PSI, psi_adjusted = the judged excess); passed through unchanged.
#   * feature_coverage -- MLB's 9-key row. The builder's richer cold/warm
#     null split (``cause`` / ``n_cold_null`` / ``n_warm_null`` /
#     ``pct_measured_eligible``) stays in the run-log verdict and the
#     run-engine CSVs; MLB ships no such keys in the report block and the
#     page renders no such columns.
#   * version_history -- MLB's model_version_history.json snapshot row
#     (version vYYYY.MM.DD, ISO date, roster weights at 4 decimals, pooled
#     raw + calibrated metrics, the deployed map's {a, b, n, method, floor}),
#     accumulated into MLB's rolling-20 window by folding the dated artifact
#     family (merge by version, THIS run's row wins, never a later run's
#     record), plus MLB's top-level date/version stamps.
#
# Reporting-only: no training, serving, or prediction value changes.

VERSION_HISTORY_CAP = 20  # MLB training.VERSION_HISTORY_CAP parity


def _mlb_coverage_report_row(r: dict) -> dict:
    """One Feature Coverage report row in MLB's exact 9-key structure.

    ``n_nonnull`` is exact from the builder's null count and recovered from
    the published percentage otherwise (the percentage is
    round(100 * n / n_games, 2), so the reverse map is exact at these window
    sizes). The builder's cold/warm diagnostics stay out of the report block.
    """
    n_games = int(r.get("n_games") or 0)
    if isinstance(r.get("n_null"), (int, float)):
        n_nonnull = n_games - int(r["n_null"])
    else:
        try:
            n_nonnull = int(round(float(r.get("pct_nonnull")) * n_games / 100.0))
        except (TypeError, ValueError):
            n_nonnull = 0
    out = {
        "feature": r.get("feature"),
        "window": r.get("window"),
        "n_games": n_games,
        "n_nonnull": max(n_nonnull, 0),
        "pct_nonnull": r.get("pct_nonnull"),
        "n_measured": int(r.get("n_measured") or 0),
        "pct_measured": r.get("pct_measured"),
        "n_default_zero": r.get("n_default_zero", 0),
        "status": r.get("status", "OK"),
    }
    if r.get("structural_reason"):
        out["structural_reason"] = r["structural_reason"]
    return out


def _version_history_row(iso_date: str, ensemble: list[dict],
                         m: dict, cal: dict | None) -> dict:
    """One Model Version History snapshot row in MLB's exact structure
    (``training.update_model_version_history``'s row contract): the version
    stamp, the ISO date, the roster weights at 4 decimals, the pooled metric
    keys MLB ships, and the deployed map's {a, b, n, method, floor}. Values
    missing from this run stay ABSENT -- never fabricated (MLB writes no
    partial snapshots; the shared page renders an absent cell as '—')."""
    row: dict = {
        "version": "v" + iso_date.replace("-", "."),
        "date": iso_date,
        "weights": {str(r.get("name")): round(float(r.get("weight") or 0.0), 4)
                    for r in ensemble
                    if isinstance(r, dict) and r.get("name") is not None},
    }
    for k in ("auc", "brier", "logloss", "ece",
              "brier_calibrated", "logloss_calibrated", "ece_calibrated"):
        v = m.get(k)
        if isinstance(v, (int, float)) and np.isfinite(v):
            row[k] = v
    if (isinstance(cal, dict) and cal.get("a") is not None
            and cal.get("b") is not None):
        row["calibration"] = {
            "a": cal["a"], "b": cal["b"],
            **({"n": int(cal["n"])}
               if isinstance(cal.get("n"), (int, float)) else {}),
            **({"method": str(cal["method"])} if cal.get("method") else {}),
            **({"floor": float(cal["floor"])}
               if cal.get("floor") is not None else {}),
        }
    return row


def _rolling_version_history(path, current_row: dict) -> list[dict]:
    """The rolling Model Version History -- MLB's model_version_history.json
    semantics with the dated monitor family as the store (NHL ships no
    separate master file).

    Every dated ``nhl_model_monitor_*.json`` beside ``path`` carries the rows
    it knew, so folding them preserves every record that ever shipped: merge
    by ``version`` (this run's row always wins), never pull a record dated
    after this run (a fold over a mixed-age dir must not leak a later run
    into an earlier report), order oldest-first, keep the last
    VERSION_HISTORY_CAP rows. Records survive retention because each new
    artifact embeds the rows this fold recovered."""
    prefix = str(config.MODEL_MONITOR_JSON).split("{")[0]
    cur_date = str(current_row.get("date") or "")

    def _key(row: dict):
        return str(row.get("version") or
                   (row.get("date"), str(row.get("weights"))))

    rows: dict = {}
    try:
        files = sorted(path.parent.glob(f"{prefix}*.json"),
                       key=lambda p: p.name, reverse=True)[:60]
    except OSError:  # pragma: no cover - unreadable artifact dir
        files = []
    for f in files:
        if f.name == path.name:
            continue  # the file being written now; its row comes from the caller
        try:
            prior = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for row in (prior.get("version_history") or []):
            if not isinstance(row, dict):
                continue
            rd = str(row.get("date") or "")
            if cur_date and (not rd or rd > cur_date):
                continue  # no date / future date: not this report's history
            rows.setdefault(_key(row), row)
    rows[_key(current_row)] = current_row  # this run's row wins its version
    ordered = sorted(rows.values(),
                     key=lambda r: (str(r.get("date") or ""),
                                    str(r.get("version") or "")))
    return ordered[-VERSION_HISTORY_CAP:]


def write_monitor_json(path, run_date: str, drift: list[dict],
                       cov: list[dict], ensemble: list[dict],
                       rb: list[dict], baseline: float,
                       config_meta: dict, fold_info: dict,
                       metrics: dict | None = None,
                       platt: dict | None = None) -> dict:
    """MLB-shaped monitor artifact (frontend presentation contract)."""
    iso_date = f"{run_date[:4]}-{run_date[4:6]}-{run_date[6:8]}" \
        if len(str(run_date)) == 8 and str(run_date).isdigit() else str(run_date)
    next_date = iso_date  # retrains every run — next run is tonight's run
    baseline_label = "Constant home-edge" if np.isfinite(baseline) else "n/a"
    m = metrics or {}
    cal = (platt if isinstance(platt, dict) and platt.get("a") is not None
           and platt.get("b") is not None else None)
    # One snapshot row for THIS run in MLB's schema, accumulated with the
    # rows the dated family already carries (MLB's rolling-20 presentation).
    version_row = _version_history_row(iso_date, ensemble or [], m, cal)
    # The monitor's feature tooltips come from the manifest, which documents
    # every served feature (definition / source / lookback / PIT rule). This
    # block used to emit "see backend/manifest.py" for all of them -- a
    # placeholder pointing at the data that was already in this repo and one
    # import away (NFL monitoring parity).
    try:
        _tool_names = [r["feature"] for r in cov
                       if isinstance(r, dict) and r.get("feature")]
        features_meta = manifest_mod.feature_tooltips(_tool_names)
    except Exception:  # pragma: no cover - metadata only
        features_meta = {}
    record = {
        "date": run_date,
        "version": version_row["version"],
        "last_retrained": iso_date,
        "last_retrained_note": None,
        "next_retrain": next_date,
        "next_retrain_note": None,
        "upset_note": None,
        "feature_drift": drift,
        "features_metadata": features_meta,
        "feature_coverage": [_mlb_coverage_report_row(r) for r in cov
                             if isinstance(r, dict)],
        "ensemble": ensemble,
        "rolling_brier": rb,
        "brier_baseline": baseline,
        "brier_baseline_label": baseline_label,
        "rolling_brier_meta": {
            "window_days": 30,
            "min_games_per_day": 1,
            "excluded_sparse_days": 0,
            "calibrator_is_identity": False,
            # The series is p_ensemble_calibrated: the PREQUENTIAL per-fold
            # layer (fold k's map fitted on folds < k) — the same strictly
            # prior series the OOF metrics score. The pooled all-OOF Platt
            # map is the serving layer and never prices this series.
            "map_scope_note": ("Points use the prequential per-fold "
                               "calibration layer (fit on prior OOF folds "
                               "only); the pooled all-OOF Platt map is the "
                               "serving layer and is not in this series."),
        },
        # Headline block = the deployed blend's OWN pooled OOF scores (the
        # same numbers the Calibration KPI cards show — the caller passes the
        # calibration artifact's metrics block verbatim). The shared Model
        # Monitor page's TOTAL row reads it for the blend-vs-strongest-member
        # comparison; MLB/NBA emit this key and NHL/NFL omitted it, so that
        # row rendered em-dashes against perfectly good member rows.
        "metrics": m,
        "version_history": _rolling_version_history(path, version_row),
        "fold_geometry": fold_info,
        "config": config_meta,
    }
    _dump_json(path, record)
    return record
