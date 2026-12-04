"""Clean F0 market offset: ``logit p = m + b_A*(z_A - m) + b_SI*(z_SI - m)``.

The de-vigged market logit ``m`` is a fixed offset with coefficient 1 and
there is NO intercept, so the implied market weight is exactly
``1 - b_A - b_SI`` and an all-zero coefficient vector reproduces the price
``p = market`` identically. That is the whole point of the form: the fitted
coefficients can only respond to model-market DISAGREEMENT.

Why this replaces the raw-logit stack (adopted 2026-12-04)
----------------------------------------------------------
The shipped shape ``logit p = m + b0 + b1*z_A + b2*z_SI`` is algebraically

    (1 + b1 + b2)*m + b0 + b1*d_A + b2*d_SI

so b1/b2 double as a rescaling of the market level. The pooled fit put that
effective coefficient at 1.10 (NHL) and 1.08 (NBA) - far larger than the real
disagreement signal - which handed a >=1% "edge" to 60% of the NHL slate and
52% of the NBA slate out of nothing but model-market agreement. Centring the
features on m leaves the level at exactly 1.

Fit
---
Expanding-window folds: fold k is scored with coefficients fitted on folds
< k only, ridge ``lam_scale / n`` on every coefficient, L-BFGS-B from zero.
Fold 0 (and any fold with less than ``MIN_TRAIN`` usable rows) publishes the
market unchanged, so the null is reachable by construction rather than by a
solver accident.

Rows without a usable price are NaN, never a substituted model number: the
offset arm already publishes NaN for an unpriced game and this layer keeps
that contract.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

#: Lambda is expressed per game (lam = LAM_SCALE / n_train). 2.0 is the
#: pre-registered value: all of {0.5, 2, 5}/n tie within 0.0002 log-loss, and
#: the larger penalty was chosen for coefficient stability, not backtest ROI.
LAM_SCALE = 2.0
MIN_TRAIN = 200
CLIP = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1.0 - CLIP)
    return np.log(p / (1.0 - p))


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _usable_columns(d_a, d_si, mask):
    """Which disagreement features carry any information in ``mask``.

    A feature with no variation cannot be identified and is dropped rather
    than shrunk; this is how an absent SI column degrades to clean D0 without
    a separate code path.
    """
    def _spread(x):
        v = np.asarray(x, float)[mask]
        v = v[np.isfinite(v)]
        return float(np.std(v)) if v.size else 0.0

    cols = []
    if _spread(d_a) > 1e-9:
        cols.append(np.asarray(d_a, float))
    if d_si is not None and _spread(d_si) > 1e-9:
        cols.append(np.asarray(d_si, float))
    return cols


def fit(X, y, m, lam_scale: float = LAM_SCALE) -> np.ndarray:
    """Ridge-penalised logistic residual with a fixed offset and no intercept."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.asarray(m, dtype=float)
    n, p = X.shape
    if p == 0 or n < 10:
        return np.zeros(p)
    lam = float(lam_scale) / n

    def obj(v):
        pr = np.clip(_sigmoid(m + X @ v), 1e-12, 1.0 - 1e-12)
        return (-float(np.mean(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr)))
                + lam * float(v @ v))

    opts = {"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-8}
    res = minimize(obj, np.zeros(p), method="L-BFGS-B", options=opts)
    # L-BFGS-B can report success=False after a line search that still ended
    # lower than its start; retrying from the returned point is cheaper than
    # treating the fold as unpriced (the zero-fallback bug found in
    # resid_models.fit on NBA fold 43).
    if not res.success:
        res2 = minimize(obj, np.asarray(res.x, float), method="L-BFGS-B",
                        options=opts)
        if float(res2.fun) <= float(res.fun):
            res = res2
    if not np.all(np.isfinite(res.x)):
        return np.zeros(p)
    return np.asarray(res.x, dtype=float)


def _coef(v, use_si: bool, lam_scale: float, n: int) -> dict:
    return {"bA": float(v[0]) if len(v) > 0 else 0.0,
            "bSI": float(v[1]) if len(v) > 1 else 0.0,
            "si_used": bool(use_si),
            "lam_scale": float(lam_scale),
            "n": int(n)}


def walk_forward(fold_id, y, p_a, p_market, *, p_si=None,
                 lam_scale: float = LAM_SCALE,
                 min_train: int = MIN_TRAIN) -> tuple[np.ndarray, dict]:
    """Causal OOF probabilities for the clean-F0 stack.

    ``p_a`` is the incumbent (the arm currently served), ``p_market`` the
    de-vigged price and ``p_si`` the optional vendor model. Returns
    ``(p_f0, diagnostics)`` with ``p_f0`` aligned to the input rows.
    """
    fold_id = np.asarray(fold_id)
    y = np.asarray(y, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    p_a = np.asarray(p_a, dtype=float)
    if p_si is not None:
        p_si = np.asarray(p_si, dtype=float)
    n = len(y)
    for name, arr in (("fold_id", fold_id), ("p_market", p_market),
                      ("p_a", p_a)):
        if len(arr) != n:
            raise ValueError(f"{name} has {len(arr)} rows, expected {n}")

    m = _logit(p_market)
    d_a = _logit(p_a) - m
    d_si = None if p_si is None else (_logit(p_si) - m)
    ok = (np.isfinite(m) & np.isfinite(d_a)
          & np.isfinite(p_market) & np.isfinite(p_a))

    # Default everywhere: the market, exactly. Rows that are never scored
    # keep this value, which is the published null rather than a guess.
    p_out = np.where(ok, p_market, np.nan)

    by_fold: dict[int, dict] = {}
    fallback: list[int] = []
    for k in sorted({int(v) for v in fold_id}):
        te = (fold_id == k) & ok
        if not te.any():
            continue
        tr = ok & (fold_id < k) & np.isfinite(y)
        if int(tr.sum()) < int(min_train) or np.unique(y[tr]).size < 2:
            fallback.append(int(k))
            continue
        cols = _usable_columns(d_a, d_si, tr)
        if not cols:
            fallback.append(int(k))
            continue
        Xtr = np.column_stack([c[tr] for c in cols])
        Xte = np.column_stack([c[te] for c in cols])
        v = fit(Xtr, y[tr], m[tr], lam_scale)
        p_out[te] = _sigmoid(m[te] + Xte @ v)
        by_fold[int(k)] = _coef(v, len(cols) > 1, lam_scale, int(tr.sum()))

    diag = {
        "form": "clean_f0",
        "lam_scale": float(lam_scale),
        "min_train": int(min_train),
        "folds_scored": len(by_fold),
        "fallback_folds": fallback,
        "bA_mean": float(np.mean([c["bA"] for c in by_fold.values()])) if by_fold else 0.0,
        "bSI_mean": float(np.mean([c["bSI"] for c in by_fold.values()])) if by_fold else 0.0,
        "si_used": bool(any(c["si_used"] for c in by_fold.values())),
    }
    return p_out, diag


def final_coefficients(y, p_a, p_market, *, p_si=None,
                       lam_scale: float = LAM_SCALE) -> dict:
    """Coefficients for an unpriced future slate: every usable row is history."""
    y = np.asarray(y, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    p_a = np.asarray(p_a, dtype=float)
    m = _logit(p_market)
    d_a = _logit(p_a) - m
    d_si = None if p_si is None else (_logit(p_si) - m)
    ok = (np.isfinite(m) & np.isfinite(d_a) & np.isfinite(y)
          & np.isfinite(p_market) & np.isfinite(p_a))
    if int(ok.sum()) < 10:
        return _coef(np.zeros(2), False, lam_scale, int(ok.sum()))
    cols = _usable_columns(d_a, d_si, ok)
    if not cols:
        return _coef(np.zeros(2), False, lam_scale, int(ok.sum()))
    X = np.column_stack([c[ok] for c in cols])
    v = fit(X, y[ok], m[ok], lam_scale)
    return _coef(v, len(cols) > 1, lam_scale, int(ok.sum()))


def apply(m_logit, p_a, coef: dict, p_si=None) -> np.ndarray:
    """Score the stack on new rows. ``m_logit`` is the de-vigged logit."""
    m = np.asarray(m_logit, dtype=float)
    p_a = np.asarray(p_a, dtype=float)
    d_a = _logit(p_a) - m
    z = m + float(coef.get("bA", 0.0)) * d_a
    if coef.get("si_used") and p_si is not None:
        z = z + float(coef.get("bSI", 0.0)) * (_logit(p_si) - m)
    p = _sigmoid(z)
    bad = ~(np.isfinite(m) & np.isfinite(p_a))
    p = np.asarray(p, dtype=float)
    p[bad] = np.nan
    return p
