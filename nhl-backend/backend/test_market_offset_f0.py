"""Tests for the clean-F0 market offset (``market_offset_f0``).

The properties that make this form shippable are all structural, so they are
tested directly rather than through a pipeline run:

  * an all-zero coefficient vector reproduces the de-vigged price exactly
    (the null is reachable, which is what "market offset = 1" means);
  * fold k is scored from folds < k only (no label leaks into its own score);
  * an unpriced row publishes NaN, never a substituted model number;
  * an absent vendor column degrades to the single-feature stack;
  * a known injected weight is recovered.
"""
from __future__ import annotations

import numpy as np
import pytest

try:  # pipeline layout
    from backend import market_offset_f0 as f0
except ImportError:  # pragma: no cover - flat layout used by some runners
    import market_offset_f0 as f0


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def _synth(n=1200, seed=3, signal=0.6, fold_size=150):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.9, n)
    p_mkt = _sig(m)
    z_a = m + rng.normal(0, 0.35, n)
    z_si = m + rng.normal(0, 0.35, n)
    y = (rng.random(n) < _sig(m + signal * (z_a - m))).astype(float)
    fold = np.arange(n) // fold_size
    return fold, y, _sig(z_a), p_mkt, _sig(z_si)


def test_zero_coefficients_reproduce_the_market_exactly():
    p_mkt = np.array([0.2, 0.5, 0.83])
    p_a = np.array([0.31, 0.42, 0.77])
    got = f0.apply(_logit(p_mkt), p_a, {"bA": 0.0, "bSI": 0.0, "si_used": False})
    np.testing.assert_allclose(got, p_mkt, atol=1e-15, rtol=0)


def test_fold_zero_publishes_the_market_unchanged():
    fold, y, p_a, p_mkt, _ = _synth()
    p, diag = f0.walk_forward(fold, y, p_a, p_mkt)
    np.testing.assert_array_equal(p[fold == 0], p_mkt[fold == 0])
    assert 0 in diag["fallback_folds"]


def test_scored_fold_is_never_in_its_own_training_set():
    fold, y, p_a, p_mkt, _ = _synth()
    base, _ = f0.walk_forward(fold, y, p_a, p_mkt)
    mid = 4
    y2 = y.copy()
    y2[fold == mid] = 1.0 - y2[fold == mid]
    flipped, _ = f0.walk_forward(fold, y2, p_a, p_mkt)
    # The flipped fold's own predictions must not move at all ...
    np.testing.assert_array_equal(base[fold == mid], flipped[fold == mid])
    # ... while later folds, which train on it, must.
    assert not np.allclose(base[fold > mid], flipped[fold > mid])


def test_unpriced_rows_publish_nan():
    fold, y, p_a, p_mkt, _ = _synth()
    pm = p_mkt.copy()
    pm[7] = np.nan
    p, _ = f0.walk_forward(fold, y, p_a, pm)
    assert np.isnan(p[7])
    assert np.isfinite(p[fold == 0]).sum() == int((fold == 0).sum()) - 1


def test_absent_vendor_column_degrades_to_single_feature():
    fold, y, p_a, p_mkt, p_si = _synth()
    p_none, d_none = f0.walk_forward(fold, y, p_a, p_mkt)
    p_nan, d_nan = f0.walk_forward(fold, y, p_a, p_mkt,
                                   p_si=np.full(len(y), np.nan))
    np.testing.assert_allclose(p_none, p_nan, equal_nan=True)
    assert not d_none["si_used"] and not d_nan["si_used"]


def test_known_weight_is_recovered():
    fold, y, p_a, p_mkt, p_si = _synth(n=6000, seed=11, signal=0.8)
    coef = f0.final_coefficients(y, p_a, p_mkt, p_si=p_si)
    assert coef["si_used"] is True
    assert 0.6 < coef["bA"] < 1.0, coef
    assert abs(coef["bSI"]) < 0.25, coef


def test_deterministic():
    fold, y, p_a, p_mkt, _ = _synth()
    a, _ = f0.walk_forward(fold, y, p_a, p_mkt)
    b, _ = f0.walk_forward(fold, y, p_a, p_mkt)
    np.testing.assert_array_equal(a, b)


def test_thin_history_falls_back_to_the_market():
    fold, y, p_a, p_mkt, _ = _synth(n=260, fold_size=130)
    p, diag = f0.walk_forward(fold, y, p_a, p_mkt, min_train=200)
    # fold 0: no history; fold 1: only 130 rows < 200 -> both publish the price
    np.testing.assert_array_equal(p, p_mkt)
    assert diag["folds_scored"] == 0
