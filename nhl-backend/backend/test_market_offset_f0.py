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
    assert 0.0 <= coef["bSI"] < 0.25, coef


def _shrunken_vendor(n=4000, seed=5):
    """A vendor series that is a shrunken copy of the price, and anti-predicts.

    This is the 2026-12-04 NHL shape: logit(p_si) ~ 0.82*logit(m), so
    corr(m, d_SI) = -0.78 and a free b_SI mostly buys a market-LEVEL
    correction -- the rescaling clean F0 exists to remove.
    """
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0, 0.9, n)
    eps = rng.normal(0.0, 0.06, n)
    p_mkt = _sig(m)
    p_si = _sig(0.82 * m + eps)
    p_a = _sig(m + rng.normal(0.0, 0.35, n))
    y = (rng.random(n) < _sig(m - 2.0 * eps)).astype(float)
    return m, y, p_a, p_mkt, p_si


def test_shrunken_anti_predictive_vendor_is_pinned_at_zero():
    m, y, p_a, p_mkt, p_si = _shrunken_vendor()
    coef = f0.final_coefficients(y, p_a, p_mkt, p_si=p_si)
    assert coef["si_used"] is True      # the column is present ...
    assert 0.0 <= coef["bSI"] <= 1e-12  # ... and adds nothing
    assert coef["si_level_b"] < -0.05   # ... because the shrinkage is removed
    got = f0.apply(_logit(p_mkt), p_a, coef, p_si=p_si)
    ref = f0.apply(_logit(p_mkt), p_a, coef)
    np.testing.assert_allclose(got, ref, atol=1e-9)


def test_vendor_signal_that_predicts_is_still_recovered():
    rng = np.random.default_rng(9)
    n = 8000
    m = rng.normal(0.0, 0.8, n)
    eps = rng.normal(0.0, 0.5, n)
    p_mkt = _sig(m)
    p_si = _sig(0.85 * m + eps)  # shrunken, but genuinely informative
    p_a = _sig(m + rng.normal(0.0, 0.4, n))
    y = (rng.random(n) < _sig(m + 0.7 * eps)).astype(float)
    coef = f0.final_coefficients(y, p_a, p_mkt, p_si=p_si)
    assert coef["si_used"] is True
    assert 0.4 < coef["bSI"] < 1.2, coef


def test_shrunken_incumbent_is_pinned_and_the_card_stays_the_price():
    """NBA 2026-12-04: logit(p_a) tracked the price at ~0.9 and b_A = -0.10.

    A shrunken incumbent carries no disagreement of its own, so a free
    coefficient buys market level through it (the delivered card ran at
    1.049*logit(price)). With the level removed and the coefficient pinned at
    zero the card is the price exactly -- the null the form exists to reach.
    """
    rng = np.random.default_rng(13)
    n = 3000
    m = rng.normal(0.0, 0.9, n)
    eps = rng.normal(0.0, 0.05, n)
    p_mkt = _sig(m)
    p_a = _sig(0.9 * m + eps)                       # shrunken, no signal
    y = (rng.random(n) < _sig(m - 2.0 * eps)).astype(float)  # anti-predicts
    coef = f0.final_coefficients(y, p_a, p_mkt)
    assert coef["si_used"] is False
    assert 0.0 <= coef["bA"] <= 1e-12
    got = f0.apply(_logit(p_mkt), p_a, coef)
    np.testing.assert_allclose(got, p_mkt, atol=1e-9)


def test_card_level_is_the_prices_even_when_the_features_are_shrunken():
    rng = np.random.default_rng(21)
    n = 6000
    m = rng.normal(0.0, 1.0, n)
    eps = rng.normal(0.0, 0.5, n)
    p_mkt = _sig(m)
    p_a = _sig(0.8 * m + eps)            # shrunken, but genuinely informative
    y = (rng.random(n) < _sig(m + 0.8 * eps)).astype(float)
    coef = f0.final_coefficients(y, p_a, p_mkt)
    assert coef["bA"] > 0.3, coef
    p = f0.apply(_logit(p_mkt), p_a, coef)
    d = _logit(p) - m
    assert abs(np.corrcoef(d, m)[0, 1]) < 1e-6   # no level smuggled through
    assert abs(np.polyfit(m, _logit(p), 1)[0] - 1.0) < 1e-6


def test_walk_forward_reports_the_card_against_the_price():
    fold, y, p_a, p_mkt, p_si = _synth(n=900, seed=4, signal=0.8)
    _, diag = f0.walk_forward(fold, y, p_a, p_mkt, p_si=p_si)
    assert np.isfinite(diag["card_logloss"])
    assert np.isfinite(diag["price_logloss"])
    assert diag["vs_price"] == pytest.approx(
        diag["card_logloss"] - diag["price_logloss"])


def test_walk_forward_reports_the_vendor_scale_and_pin_count():
    m, y, p_a, p_mkt, p_si = _shrunken_vendor()
    fold = np.arange(len(y)) // 150
    _, diag = f0.walk_forward(fold, y, p_a, p_mkt, p_si=p_si)
    assert diag["si_pinned_folds"] >= 1
    assert 0.75 < diag["si_scale_mean"] < 0.90


def test_the_fold_mean_is_not_the_served_fit():
    """NHL 2026-12-06: served b_SI 0.0000, unweighted fold mean +0.0411.

    The mean is carried by the earliest windows, which train on a few hundred
    rows; the fits closest to serving earn nothing. The row-weighted and
    last-fold companions have to show that, or the mean reads as earned
    weight the slate never uses.
    """
    by_fold = {
        4: {"n": 250, "bA": 0.0, "bSI": 0.60, "si_used": True},
        5: {"n": 1000, "bA": 0.0, "bSI": 0.10, "si_used": True},
        6: {"n": 3000, "bA": 0.10, "bSI": 0.0, "si_used": True},
    }
    got = f0._fold_trend(by_fold, "bSI", "bSI")
    assert got["bSI_row_weighted"] == pytest.approx(
        (250 * 0.60 + 1000 * 0.10 + 3000 * 0.0) / 4250)
    assert got["bSI_last_fold"] == 0.0
    assert got["bSI_row_weighted"] < 0.10  # a quarter of the 0.233 mean
    a = f0._fold_trend(by_fold, "bA", "bA")
    assert a["bA_row_weighted"] == pytest.approx(300.0 / 4250)
    assert a["bA_last_fold"] == 0.10


def test_walk_forward_publishes_the_served_fit_companions():
    fold, y, p_a, p_mkt, p_si = _synth(n=900, seed=4, signal=0.8)
    _, diag = f0.walk_forward(fold, y, p_a, p_mkt, p_si=p_si)
    for key in ("bA_row_weighted", "bA_last_fold", "bSI_row_weighted",
                "bSI_last_fold"):
        assert np.isfinite(diag[key])
    assert 0 <= diag["si_folds_earning"] <= diag["folds_scored"]


def test_every_scored_fold_earns_or_pins_the_vendor():
    m, y, p_a, p_mkt, p_si = _shrunken_vendor()
    fold = np.arange(len(y)) // 150
    _, diag = f0.walk_forward(fold, y, p_a, p_mkt, p_si=p_si)
    assert diag["si_folds_earning"] + diag["si_pinned_folds"] \
        == diag["folds_scored"]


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
