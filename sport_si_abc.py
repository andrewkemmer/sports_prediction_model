"""Six-arm moneyline trial: incumbent vs Stats Insider model vs market offsets.

Arms
----
A  incumbent production binary moneyline (active contract, no market input).
B  Stats Insider model odds (``PreData`` Pythag, ``si_p_home``) -- no fit.
C  per-fold fitted blend of A and SI (free coefficients + intercept, refit
   causally: the stacker scoring fold k sees only folds < k).
D  incumbent with the market offset held at 1: ``logit = market_logit +
   a + b * logit(p_A)`` -- the market coefficient is pinned, the residual
   on the incumbent is learned per fold, causally.
E  SI with the market offset held at 1: ``market_logit + a + b*logit(p_SI)``.
F  both models with the market offset held at 1:
   ``market_logit + a + b1*logit(p_A) + b2*logit(p_SI)``.

Guardrails: the ONLY market series is TAB decimals from Stats Insider,
proportionally de-vigged behind the production [1.0, 1.10] overround gate.
The ONLY SI model series is ``PreData`` Pythag. Novig / FanDuel / any other
book never reaches any arm.

Metrics: pooled AUC / Brier / logloss per arm, plus ROI at 1 unit: bet the
side whose edge vs the de-vigged market clears the band, profit ``odds-1``
on a win else ``-1``. Reported pooled (every priced graded game), per
edge band, and per probability band (the arm's own probability on the side
it bets, with the edge kept as a column).

ROI is settled TWO ways from the same TAB quote, because the edge is
defined on the de-vigged probability and must not be paid out at a
vig-bearing price:

* ``roi``      payout at the TAB decimal actually offered -- the money a
                bettor would have lost/won, which carries the book's margin.
* ``roi_fair`` payout at the same quote's de-vigged fair price
                (``odds * overround`` == ``1 / p_market``), i.e. the arm's
                edge over the closing line with the vig removed. This is the
                like-for-like companion to the edge bands: a calibrated arm
                betting at zero edge breaks even here, not at ``-margin``.

Runs on Kaggle (the frame is built there from the cloned repo; nothing
large is pulled into the local session)::

    python sport_si_abc.py --sport nba --out sport_si_abc/nba
    python sport_si_abc.py --sport nhl --out sport_si_abc/nhl --refresh-si
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import si_model_odds as si_odds
import sport_abc as abc

ARMS = ("A", "B", "C", "D", "E", "F")
EPS = 1e-6
#: Edge bands (absolute probability points vs the de-vigged market).
EDGE_BANDS = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 2.0)]
EDGE_THRESHOLDS = [0.0, 0.02, 0.05, 0.10]
#: Probability bands on the arm's own pick (the side it would bet). Full
#: 0-100% coverage, because a value bet can sit on a side the model rates
#: BELOW 50% (a longshot the market rates even lower), so a 50%+ cut would
#: silently drop those bets instead of banding them.
PROB_BANDS = [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
              (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80),
              (0.80, 0.90), (0.90, 1.01)]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_free(Z: np.ndarray, y: np.ndarray):
    """Free-coefficient logistic stacker (arm C): deterministic LBFGS."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    clf.fit(Z, y)
    return clf


def _fit_offset(Z: np.ndarray, y: np.ndarray, off: np.ndarray):
    """Offset-1 logistic stacker (arms D/E/F): market logit pinned at 1.

    Minimizes mean log-loss at ``sigmoid(off + b0 + Z @ b)`` plus the same
    L2 penalty sklearn's ``LogisticRegression(C=1.0)`` applies to its
    coefficients (intercept unpenalised). Deterministic LBFGS -- no seed,
    no threads -- so every fold reproduces bit-identically.
    """
    from scipy.optimize import minimize
    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y, dtype=float)
    off = np.asarray(off, dtype=float)
    n, p = Z.shape
    C = 1.0
    lam = 0.5 * (1.0 / (C * n))  # sklearn l2: (1/(2*C*n)) * ||b||^2

    def obj(v):
        b0 = v[0]
        b = v[1:]
        z = off + b0 + Z @ b
        pr = 1.0 / (1.0 + np.exp(-z))
        pr = np.clip(pr, 1e-12, 1 - 1e-12)
        ll = -(y * np.log(pr) + (1 - y) * np.log(1 - pr)).mean()
        return ll + lam * float(b @ b)

    v0 = np.zeros(p + 1)
    res = minimize(obj, v0, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
    v = res.x if res.success and np.all(np.isfinite(res.x)) else v0
    return {"b0": float(v[0]), "b": np.asarray(v[1:], dtype=float)}


def _predict_free(clf, Z: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(clf.predict_proba(Z)[:, 1], dtype=float),
                   EPS, 1 - EPS)


def _predict_offset(fit: dict, Z: np.ndarray, off: np.ndarray) -> np.ndarray:
    return np.clip(_sigmoid(off + fit["b0"] + Z @ fit["b"]),
                   EPS, 1 - EPS)


def _score(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if not len(y):
        return {"n": 0, "auc": np.nan, "brier": np.nan,
                "logloss": np.nan, "accuracy": np.nan}
    out = {"n": int(len(y)),
           "brier": float(np.mean((p - y) ** 2)),
           "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
           "accuracy": float(np.mean((p >= 0.5) == (y >= 0.5))),
           "auc": np.nan}
    if len(np.unique(y)) == 2:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(y, p))
    return out


def run_stackers(merged: pd.DataFrame, folds) -> pd.DataFrame:
    """Causal per-fold C/D/E/F predictions on the priced graded population.

    ``merged`` carries ``p_A`` (incumbent OOF), ``si_p_home``, the market
    ``market_p_home``/``market_logit`` and ``home_win``. Fits for fold k use
    only folds < k; fold 0 rides a no-outcome prior (C: mean of the two
    logits; D/E/F: the market alone), so every fold is scored causally.
    """
    out = merged.copy()
    for arm in ("C", "D", "E", "F"):
        out[f"p_{arm}"] = np.nan
    # Fold membership comes from the walk's own fold_id column (causal by
    # construction: every OOF row was scored by a model that never saw it).
    fold_ids = sorted({f.fold_id for f in folds})
    for k, fid in enumerate(fold_ids):
        # Rows of this fold present in merged (priced graded only).
        # folds index the FULL frame; merged is its priced graded subset, so
        # match on game_id through the frame order recorded at merge time.
        mask_te = (out["fold_id"].to_numpy() == fid)
        if k == 0:
            z_a = _logit(out.loc[mask_te, "p_A"].to_numpy(float))
            out.loc[mask_te, "p_C"] = _sigmoid((z_a + _logit(
                out.loc[mask_te, "si_p_home"].to_numpy(float))) / 2.0)
            out.loc[mask_te, "p_D"] = out.loc[mask_te, "market_p_home"]
            out.loc[mask_te, "p_E"] = out.loc[mask_te, "market_p_home"]
            out.loc[mask_te, "p_F"] = out.loc[mask_te, "market_p_home"]
            continue
        prior = out["fold_id"].isin(fold_ids[:k])
        tr = prior & out["grades_pooled"].to_numpy(bool)
        te = mask_te
        y_tr = out.loc[tr, "home_win"].to_numpy(float)
        zA_tr = _logit(out.loc[tr, "p_A"].to_numpy(float))
        zS_tr = _logit(out.loc[tr, "si_p_home"].to_numpy(float))
        m_tr = _logit(out.loc[tr, "market_p_home"].to_numpy(float))
        ok_tr = (np.isfinite(y_tr) & np.isfinite(zA_tr) & np.isfinite(zS_tr)
                 & np.isfinite(m_tr))
        zA_te = _logit(out.loc[te, "p_A"].to_numpy(float))
        zS_te = _logit(out.loc[te, "si_p_home"].to_numpy(float))
        m_te = _logit(out.loc[te, "market_p_home"].to_numpy(float))
        ok_te = np.isfinite(zA_te) & np.isfinite(zS_te) & np.isfinite(m_te)
        # Arm C: free blend of incumbent + SI.
        try:
            clf = _fit_free(np.column_stack([zA_tr[ok_tr], zS_tr[ok_tr]]),
                            y_tr[ok_tr])
            pv = np.full(int(te.sum()), np.nan)
            pv[ok_te] = _predict_free(
                clf, np.column_stack([zA_te[ok_te], zS_te[ok_te]]))
            out.loc[te, "p_C"] = pv
        except Exception as exc:  # noqa: BLE001 - a failed fold stays NaN
            print(f"stacker C fold {fid} failed: {exc}", flush=True)
        # Arms D/E/F: market offset pinned at 1.
        for arm, cols_tr, cols_te in (
                ("D", [zA_tr], [zA_te]),
                ("E", [zS_tr], [zS_te]),
                ("F", [zA_tr, zS_tr], [zA_te, zS_te])):
            try:
                fit = _fit_offset(np.column_stack([c[ok_tr] for c in cols_tr]),
                                  y_tr[ok_tr], m_tr[ok_tr])
                pv = np.full(int(te.sum()), np.nan)
                pv[ok_te] = _predict_offset(
                    fit, np.column_stack([c[ok_te] for c in cols_te]),
                    m_te[ok_te])
                out.loc[te, f"p_{arm}"] = pv
            except Exception as exc:  # noqa: BLE001
                print(f"stacker {arm} fold {fid} failed: {exc}", flush=True)
        # A fold whose stacker has no usable test rows keeps the prior:
        # market alone for D/E/F, mean blend for C.
        for arm in ("C", "D", "E", "F"):
            missing = te & out[f"p_{arm}"].isna()
            if missing.any():
                if arm == "C":
                    out.loc[missing, "p_C"] = _sigmoid(
                        (_logit(out.loc[missing, "p_A"].to_numpy(float))
                         + _logit(out.loc[missing, "si_p_home"].to_numpy(float))) / 2.0)
                else:
                    out.loc[missing, f"p_{arm}"] = out.loc[missing, "market_p_home"]
    return out


def roi_table(merged: pd.DataFrame, arm: str) -> tuple[list[dict], list[dict]]:
    """Threshold ROI (>= t) and edge-band ROI for one arm at TAB decimals."""
    p = pd.to_numeric(merged[f"p_{arm}"], errors="coerce").to_numpy(float)
    m = pd.to_numeric(merged["market_p_home"], errors="coerce").to_numpy(float)
    ho = pd.to_numeric(merged["tab_homeodds"], errors="coerce").to_numpy(float)
    ao = pd.to_numeric(merged["tab_awayodds"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(merged["home_win"], errors="coerce").to_numpy(float)
    ok = (np.isfinite(p) & np.isfinite(m) & np.isfinite(ho) & np.isfinite(ao)
          & np.isfinite(y) & (ho > 1) & (ao > 1))
    p, m, ho, ao, y = p[ok], m[ok], ho[ok], ao[ok], y[ok]
    # De-vigged fair price of the same quote.  Proportional de-vig scales the
    # implied probabilities by 1/overround, so the fair decimal is the offered
    # decimal times the overround (shared by both sides): 1/p_market_home.
    ov = 1.0 / ho + 1.0 / ao
    fair_h, fair_a = ho * ov, ao * ov
    eh = p - m          # edge on home
    ea = (1 - p) - (1 - m)  # edge on away (= -eh)
    by_thresh: list[dict] = []
    for t in EDGE_THRESHOLDS:
        pick_h = eh >= t
        pick_a = ea >= t
        # A game bets at most one side (ties broken to the larger edge).
        both = pick_h & pick_a
        pick_a = pick_a & ~both
        n = int(pick_h.sum() + pick_a.sum())
        if not n:
            by_thresh.append({"arm": arm, "threshold": t, "n": 0,
                              "profit": 0.0, "roi": np.nan,
                              "profit_fair": 0.0, "roi_fair": np.nan,
                              "win_rate": np.nan})
            continue
        profit = np.where(pick_h, np.where(y == 1, ho - 1, -1.0), 0.0) \
            + np.where(pick_a, np.where(y == 0, ao - 1, -1.0), 0.0)
        profit_fair = np.where(
            pick_h, np.where(y == 1, fair_h - 1, -1.0), 0.0) \
            + np.where(pick_a, np.where(y == 0, fair_a - 1, -1.0), 0.0)
        staked = pick_h | pick_a
        by_thresh.append({"arm": arm, "threshold": t, "n": n,
                          "profit": float(profit[staked].sum()),
                          "roi": float(profit[staked].mean()),
                          "profit_fair": float(profit_fair[staked].sum()),
                          "roi_fair": float(profit_fair[staked].mean()),
                          "win_rate": float(((pick_h & (y == 1))
                                             | (pick_a & (y == 0))).sum() / n)})
    by_band: list[dict] = []
    ae = np.abs(eh)
    for lo, hi in EDGE_BANDS:
        sel = (ae >= lo) & (ae < hi)
        n = int(sel.sum())
        if not n:
            by_band.append({"arm": arm, "band": f"{lo:.0%}-{hi:.0%}" if hi < 2 else f"{lo:.0%}+",
                            "n": 0, "profit": 0.0, "roi": np.nan,
                            "profit_fair": 0.0, "roi_fair": np.nan,
                            "win_rate": np.nan, "auc": np.nan, "logloss": np.nan})
            continue
        side_h = eh[sel] >= 0
        bet_odds = np.where(side_h, ho[sel], ao[sel])
        bet_fair = np.where(side_h, fair_h[sel], fair_a[sel])
        won = np.where(side_h, y[sel] == 1, y[sel] == 0)
        profit = np.where(won, bet_odds - 1, -1.0)
        profit_fair = np.where(won, bet_fair - 1, -1.0)
        sc = _score(p[sel], y[sel])
        by_band.append({"arm": arm,
                        "band": f"{lo:.0%}-{hi:.0%}" if hi < 2 else f"{lo:.0%}+",
                        "n": n, "profit": float(profit.sum()),
                        "roi": float(profit.mean()),
                        "profit_fair": float(profit_fair.sum()),
                        "roi_fair": float(profit_fair.mean()),
                        "win_rate": float(won.mean()),
                        "auc": sc["auc"], "logloss": sc["logloss"]})
    return by_thresh, by_band


def prob_table(merged: pd.DataFrame, arm: str) -> list[dict]:
    """ROI by the arm's own probability on the side it bets.

    The edge bands group by ``|model - market|``, so a 52% pick with a 3-point
    edge and a 70% pick with a 3-point edge land in the same row. This cut keeps
    the edge as a reported column and bands the PROBABILITY instead, so the two
    picks are no longer averaged together: same bets, same settlement, different
    grouping.
    """
    p = pd.to_numeric(merged[f"p_{arm}"], errors="coerce").to_numpy(float)
    m = pd.to_numeric(merged["market_p_home"], errors="coerce").to_numpy(float)
    ho = pd.to_numeric(merged["tab_homeodds"], errors="coerce").to_numpy(float)
    ao = pd.to_numeric(merged["tab_awayodds"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(merged["home_win"], errors="coerce").to_numpy(float)
    ok = (np.isfinite(p) & np.isfinite(m) & np.isfinite(ho) & np.isfinite(ao)
          & np.isfinite(y) & (ho > 1) & (ao > 1))
    p, m, ho, ao, y = p[ok], m[ok], ho[ok], ao[ok], y[ok]
    ov = 1.0 / ho + 1.0 / ao
    fair_h, fair_a = ho * ov, ao * ov
    side_h = (p - m) >= 0                      # the side with the larger edge
    prob_pick = np.where(side_h, p, 1.0 - p)   # probability of that side
    edge_pick = np.where(side_h, p - m, m - p)
    rows: list[dict] = []
    for lo, hi in PROB_BANDS:
        sel = (prob_pick >= lo) & (prob_pick < hi)
        n = int(sel.sum())
        label = f"{lo:.0%}-{hi:.0%}" if hi <= 0.90 else f"{lo:.0%}+"
        if not n:
            rows.append({"arm": arm, "prob_band": label, "n": 0,
                         "mean_prob": np.nan, "mean_edge": np.nan,
                         "profit": 0.0, "roi": np.nan, "profit_fair": 0.0,
                         "roi_fair": np.nan, "win_rate": np.nan})
            continue
        bet_odds = np.where(side_h[sel], ho[sel], ao[sel])
        bet_fair = np.where(side_h[sel], fair_h[sel], fair_a[sel])
        won = np.where(side_h[sel], y[sel] == 1, y[sel] == 0)
        profit = np.where(won, bet_odds - 1, -1.0)
        profit_fair = np.where(won, bet_fair - 1, -1.0)
        rows.append({"arm": arm, "prob_band": label, "n": n,
                     "mean_prob": float(prob_pick[sel].mean()),
                     "mean_edge": float(edge_pick[sel].mean()),
                     "profit": float(profit.sum()),
                     "roi": float(profit.mean()),
                     "profit_fair": float(profit_fair.sum()),
                     "roi_fair": float(profit_fair.mean()),
                     "win_rate": float(won.mean())})
    return rows


def evaluate(sport: str, mods, frame: pd.DataFrame, out_dir: Path,
             max_folds: int = 0) -> dict:
    if sport not in ("nba", "nhl"):
        raise SystemExit("this harness runs NBA and NHL only")
    folds = mods.folds.make_folds(frame, "gameday")
    if max_folds:
        folds = folds[:max_folds]
    print(f"{sport}: {len(frame)} games, {len(folds)} folds", flush=True)

    # Arm A: the production incumbent walk (no market input at all).
    arms = {"A": list(mods.contract.active_moneyline_feature_cols())}
    from sport_abc import _set_arm, _walk
    _set_arm(mods, arms["A"])
    try:
        oof = _walk(sport, mods, frame, folds, max_folds=max_folds)
    finally:
        _set_arm(mods, None)
    oof = oof.rename(columns={"p": "p_A", "p_calibrated": "p_A_cal",
                              "grades_pooled": "grades_A"})
    oof["game_id"] = oof["game_id"].astype(str)

    # SI model + TAB market from the single ingestion (same vintage).
    priced, cov = si_odds.attach_si_and_market(frame, sport)
    print(f"coverage market {cov['market']:.1%} si {cov['si']:.1%} "
          f"both {cov['both']:.1%} "
          f"(ambiguous games {cov.get('ambiguous_games', 0)})", flush=True)
    if cov["both"] < 0.5:
        raise SystemExit("SI+market overlap below 50%: the comparison would "
                         "grade a biased subset")
    keep = priced[["game_id", "market_p_home", "si_p_home",
                   "tab_homeodds", "tab_awayodds"]].copy()
    keep["game_id"] = keep["game_id"].astype(str)
    merged = oof.merge(keep, on="game_id", how="left")
    merged["market_logit"] = _logit(
        pd.to_numeric(merged["market_p_home"], errors="coerce").to_numpy(float))
    # Graded + priced population: the ONE population every arm is compared on.
    merged["priced"] = (merged["market_p_home"].between(0, 1, inclusive="neither")
                        & merged["si_p_home"].between(0, 1, inclusive="neither"))
    merged["grades_pooled"] = (merged["grades_A"].fillna(False).astype(bool)
                               & merged["priced"].fillna(False).astype(bool))
    merged["p_B"] = pd.to_numeric(merged["si_p_home"], errors="coerce")
    merged = run_stackers(merged, folds)
    merged.to_csv(out_dir / "oof_merged.csv", index=False)
    # Slim per-game selections: enough to reconstruct which side every arm bets
    # and at what edge (so overlap between arms can be measured off the branch),
    # without dragging the full oof_merged frame along.
    slim_cols = (["game_id", "gameday", "home_win", "market_p_home",
                  "tab_homeodds", "tab_awayodds", "grades_pooled"]
                 + [f"p_{arm}" for arm in ARMS])
    merged[[c for c in slim_cols if c in merged.columns]].to_csv(
        out_dir / "oof_selections.csv", index=False)

    rows, thresh_rows, band_rows = [], [], []
    masks = {"pooled": merged["grades_pooled"].to_numpy(bool)}
    edge = (merged.loc[merged["grades_pooled"], "p_A"].to_numpy(float)
            - merged.loc[merged["grades_pooled"], "market_p_home"].to_numpy(float))
    ae = np.abs(edge)
    masks["edge_0_2"] = np.zeros(len(merged), bool)
    masks["edge_2_5"] = np.zeros(len(merged), bool)
    masks["edge_5_10"] = np.zeros(len(merged), bool)
    masks["edge_10p"] = np.zeros(len(merged), bool)
    gi = np.flatnonzero(merged["grades_pooled"].to_numpy(bool))
    masks["edge_0_2"][gi[ae < 0.02]] = True
    masks["edge_2_5"][gi[(ae >= 0.02) & (ae < 0.05)]] = True
    masks["edge_5_10"][gi[(ae >= 0.05) & (ae < 0.10)]] = True
    masks["edge_10p"][gi[ae >= 0.10]] = True
    # NOTE: the edge bands are cut on ARM A's edge so every arm shares one
    # grouping; arm-specific bands would re-sort the population per arm.
    for subset, mask in masks.items():
        for arm in ARMS:
            sc = _score(merged.loc[mask, f"p_{arm}"].to_numpy(float),
                        merged.loc[mask, "home_win"].to_numpy(float))
            rows.append({"subset": subset, "arm": arm, **sc})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    for arm in ARMS:
        bt, bb = roi_table(merged[merged["grades_pooled"]], arm)
        thresh_rows.extend(bt)
        band_rows.extend(bb)
    pd.DataFrame(thresh_rows).to_csv(out_dir / "roi_threshold.csv", index=False)
    pd.DataFrame(band_rows).to_csv(out_dir / "roi_bands.csv", index=False)
    prob_rows: list[dict] = []
    for arm in ARMS:
        prob_rows.extend(prob_table(merged[merged["grades_pooled"]], arm))
    pd.DataFrame(prob_rows).to_csv(out_dir / "roi_prob_bands.csv", index=False)

    summary = {
        "sport": sport,
        "arms": ("A incumbent", "B SI model", "C A+SI fit",
                 "D A + market offset=1", "E SI + market offset=1",
                 "F A+SI + market offset=1"),
        "frame": {"games": int(len(frame)),
                  "first": str(frame["gameday"].min().date()),
                  "last": str(frame["gameday"].max().date()),
                  "folds": int(len(folds))},
        "coverage": cov,
        "metrics": metrics.to_dict(orient="records"),
        "roi_threshold": thresh_rows,
        "roi_bands": band_rows,
        "roi_prob_bands": prob_rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items()
                      if k in ("sport", "frame", "coverage")}, indent=2),
          flush=True)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(metrics.to_string(index=False), flush=True)
        print(pd.DataFrame(thresh_rows).to_string(index=False), flush=True)
        print(pd.DataFrame(prob_rows).to_string(index=False), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True, choices=("nba", "nhl"))
    ap.add_argument("--out", default="")
    ap.add_argument("--frame", default="")
    ap.add_argument("--save-frame", action="store_true")
    ap.add_argument("--refresh-si", action="store_true",
                    help="fill the SI sidecar from the production history "
                         "before attaching (the Kaggle path)")
    ap.add_argument("--max-folds", type=int, default=0)
    args = ap.parse_args(argv)

    warnings.filterwarnings("ignore", category=UserWarning)
    out_dir = Path(args.out or f"sport_si_abc/{args.sport}")
    out_dir.mkdir(parents=True, exist_ok=True)
    mods = abc.load_modules(args.sport)

    # Refresh the SI/market sidecar FIRST: it is one GET per match, so a
    # network or feed problem surfaces before the multi-minute frame build.
    if args.refresh_si:
        print(si_odds.refresh_from_base(args.sport), flush=True)

    if args.frame and Path(args.frame).exists():
        frame = pd.read_parquet(args.frame)
        print(f"loaded frame cache {args.frame}: {frame.shape}", flush=True)
    else:
        t0 = time.time()
        frame = abc.build_frame(mods, args.sport)
        print(f"frame built in {(time.time() - t0) / 60:.1f} min: "
              f"{frame.shape}", flush=True)
        if args.save_frame:
            frame.to_parquet(Path(args.frame or out_dir / "frame.parquet"),
                             index=False)

    evaluate(args.sport, mods, frame, out_dir, max_folds=args.max_folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
