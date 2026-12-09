"""Clean D0 market offset: ``logit p = m + b_A*(z_A - m)``.

The de-vigged market logit ``m`` is a fixed offset with coefficient 1 and
there is NO intercept, so an all-zero coefficient reproduces the price
``p = market`` identically. The fitted coefficient can only respond to
model-market DISAGREEMENT.

Fit
---
Expanding-window folds: fold k is scored with coefficients fitted on folds
< k only, ridge ``lam_scale / n``, L-BFGS-B from zero. Fold 0 (and any fold
with less than ``MIN_TRAIN`` usable rows) publishes the market unchanged.
The disagreement feature is level-neutralised (``d_A`` projected off the
market level on the fold's TRAINING rows) and the coefficient is
constrained to be non-negative.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

LAM_SCALE = 2.0
MIN_TRAIN = 200
CLIP = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1.0 - CLIP)
    return np.log(p / (1.0 - p))


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _usable_columns(d_a, mask):
    """Single disagreement feature; dropped when it carries no variation."""
    v = np.asarray(d_a, float)[np.asarray(mask, bool)]
    v = v[np.isfinite(v)]
    if v.size and float(np.std(v)) > 1e-9:
        return [("A", np.asarray(d_a, float))]
    return []


LEVEL_MIN_ROWS = 30


def _bounds(names) -> list[tuple[float | None, float | None]]:
    """A feature may add to the price, never fade it."""
    return [(0.0, None) for _ in names]


def _level_fit(m, d, mask) -> tuple[float, float]:
    """Least-squares ``d ~ a + b*m`` on ``mask`` -- no outcome involved."""
    if d is None:
        return 0.0, 0.0
    m = np.asarray(m, float)
    d = np.asarray(d, float)
    sel = np.asarray(mask, bool) & np.isfinite(m) & np.isfinite(d)
    n = int(sel.sum())
    if n < LEVEL_MIN_ROWS:
        return 0.0, 0.0
    x = m[sel]
    if float(np.std(x)) <= 1e-12:
        return float(np.mean(d[sel])), 0.0
    A = np.column_stack([np.ones(n), x])
    a, b = np.linalg.lstsq(A, d[sel], rcond=None)[0]
    return float(a), float(b)


def _level_resid(m, d, a: float, b: float) -> np.ndarray:
    """``d`` with its market-level component removed."""
    return np.asarray(d, float) - (float(a) + float(b) * np.asarray(m, float))


def fit(X, y, m, lam_scale: float = LAM_SCALE,
        bounds: "list[tuple[float | None, float | None]] | None" = None
        ) -> np.ndarray:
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
    res = minimize(obj, np.zeros(p), method="L-BFGS-B", options=opts,
                   bounds=bounds)
    if not res.success:
        res2 = minimize(obj, np.asarray(res.x, float), method="L-BFGS-B",
                        options=opts, bounds=bounds)
        if float(res2.fun) <= float(res.fun):
            res = res2
    if not np.all(np.isfinite(res.x)):
        return np.zeros(p)
    return np.asarray(res.x, dtype=float)


def _fold_trend(by_fold: dict, key: str, prefix: str) -> dict:
    pairs = [(int(c.get("n", 0)), float(c.get(key, 0.0)))
             for c in by_fold.values()]
    total = sum(n for n, _ in pairs)
    weighted = (sum(n * v for n, v in pairs) / total) if total else 0.0
    return {f"{prefix}_row_weighted": float(weighted),
            f"{prefix}_last_fold": float(pairs[-1][1]) if pairs else 0.0}


def _coef(v, names, lam_scale: float, n: int,
          levels: "dict | None" = None) -> dict:
    by = {name: float(x) for name, x in zip(names, np.asarray(v, float))}
    levels = levels or {}
    a_a, a_b = levels.get("A", (0.0, 0.0))
    return {"bA": by.get("A", 0.0),
            "lam_scale": float(lam_scale),
            "n": int(n),
            "a_level_a": float(a_a),
            "a_level_b": float(a_b)}


def walk_forward(fold_id, y, p_a, p_market,
                 lam_scale: float = LAM_SCALE,
                 min_train: int = MIN_TRAIN) -> tuple[np.ndarray, dict]:
    """Causal OOF probabilities for the clean-D0 stack."""
    fold_id = np.asarray(fold_id)
    y = np.asarray(y, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    p_a = np.asarray(p_a, dtype=float)
    n = len(y)
    for name, arr in (("fold_id", fold_id), ("p_market", p_market),
                      ("p_a", p_a)):
        if len(arr) != n:
            raise ValueError(f"{name} has {len(arr)} rows, expected {n}")

    m = _logit(p_market)
    d_a = _logit(p_a) - m
    ok = (np.isfinite(m) & np.isfinite(d_a)
          & np.isfinite(p_market) & np.isfinite(p_a))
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
        _la = _level_fit(m, d_a, tr)
        d_a_f = _level_resid(m, d_a, *_la)
        cols = _usable_columns(d_a_f, tr)
        if not cols:
            fallback.append(int(k))
            continue
        names = [name for name, _ in cols]
        Xtr = np.column_stack([c[tr] for _, c in cols])
        Xte = np.column_stack([c[te] for _, c in cols])
        v = fit(Xtr, y[tr], m[tr], lam_scale, bounds=_bounds(names))
        p_out[te] = _sigmoid(m[te] + Xte @ v)
        by_fold[int(k)] = _coef(v, names, lam_scale, int(tr.sum()),
                                {"A": _la})

    diag = {
        "form": "clean_f0",
        "lam_scale": float(lam_scale),
        "min_train": int(min_train),
        "folds_scored": len(by_fold),
        "fallback_folds": fallback,
        "bA_mean": float(np.mean([c["bA"] for c in by_fold.values()])) if by_fold else 0.0,
        **_fold_trend(by_fold, "bA", "bA"),
        "a_level_mean": (float(np.mean([1.0 + c["a_level_b"]
                                        for c in by_fold.values()]))
                         if by_fold else 1.0),
        "a_pinned_folds": int(sum(1 for c in by_fold.values() if c["bA"] <= 0.0)),
    }
    _eval = np.isfinite(y) & np.isfinite(p_out)
    if int(_eval.sum()) >= 2 and np.unique(y[_eval]).size > 1:
        _ye = y[_eval]
        _pc = np.clip(p_out[_eval], 1e-12, 1.0 - 1e-12)
        _pp = np.clip(_sigmoid(m[_eval]), 1e-12, 1.0 - 1e-12)
        _ll = lambda q: float(-np.mean(_ye * np.log(q) + (1.0 - _ye) * np.log(1.0 - q)))
        diag["card_logloss"] = _ll(_pc)
        diag["price_logloss"] = _ll(_pp)
        diag["vs_price"] = diag["card_logloss"] - diag["price_logloss"]
    else:
        diag["card_logloss"] = float("nan")
        diag["price_logloss"] = float("nan")
        diag["vs_price"] = float("nan")
    return p_out, diag


def final_coefficients(y, p_a, p_market,
                       lam_scale: float = LAM_SCALE) -> dict:
    """Coefficients for an unpriced future slate: every usable row is history."""
    y = np.asarray(y, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    p_a = np.asarray(p_a, dtype=float)
    m = _logit(p_market)
    d_a = _logit(p_a) - m
    ok = (np.isfinite(m) & np.isfinite(d_a) & np.isfinite(y)
          & np.isfinite(p_market) & np.isfinite(p_a))
    _la = _level_fit(m, d_a, ok)
    _levels = {"A": _la}
    if int(ok.sum()) < 10:
        return _coef(np.zeros(0), [], lam_scale, int(ok.sum()), _levels)
    d_a_f = _level_resid(m, d_a, *_la)
    cols = _usable_columns(d_a_f, ok)
    if not cols:
        return _coef(np.zeros(0), [], lam_scale, int(ok.sum()), _levels)
    names = [name for name, _ in cols]
    X = np.column_stack([c[ok] for _, c in cols])
    v = fit(X, y[ok], m[ok], lam_scale, bounds=_bounds(names))
    return _coef(v, names, lam_scale, int(ok.sum()), _levels)


def apply(m_logit, p_a, coef: dict) -> np.ndarray:
    """Score the stack on new rows. ``m_logit`` is the de-vigged logit."""
    m = np.asarray(m_logit, dtype=float)
    p_a = np.asarray(p_a, dtype=float)
    d_a = _level_resid(m, _logit(p_a) - m,
                       float(coef.get("a_level_a", 0.0) or 0.0),
                       float(coef.get("a_level_b", 0.0) or 0.0))
    z = m + float(coef.get("bA", 0.0)) * d_a
    p = _sigmoid(z)
    bad = ~(np.isfinite(m) & np.isfinite(p_a))
    p = np.asarray(p, dtype=float)
    p[bad] = np.nan
    return p
