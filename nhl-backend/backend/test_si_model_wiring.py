"""The SI model series as a live clean-F0 input (2026-12-04).

Covers the wiring without a network or a pipeline run: the env switch, the
join's NaN filling (a game the vendor did not price must contribute exactly
zero to the SI term), the coverage floor, and that the fit really does
identify ``b_SI`` once the series is present.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

try:  # pipeline layout
    from backend import master_pipeline as mp
except ImportError:  # pragma: no cover - flat layout used by some runners
    import master_pipeline as mp  # type: ignore[no-redef]


class _StubSI:
    """Stand-in for si_model_odds: one game priced, one without a model row."""

    @classmethod
    def attach_si_and_market(cls, game_df, sport, history=None,
                             date_col="gameday"):
        out = game_df.copy()
        out["market_p_home"] = 0.5
        out["si_p_home"] = np.where(out["game_id"].to_numpy() == "g2",
                                    np.nan, 0.60)
        return out, {"si": 0.5, "market": 1.0, "both": 0.5, "n": len(out)}


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "game_id": ["g1", "g2"],
        "gameday": pd.to_datetime(["2026-12-04", "2026-12-04"]),
        "home_team": ["CGY", "CAR"],
        "away_team": ["CAR", "CGY"],
    })


def test_switch_defaults_on_and_can_be_switched_off(monkeypatch):
    monkeypatch.delenv("NHL_SI_MODEL", raising=False)
    assert mp._env_on("NHL_SI_MODEL") is True
    for off in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("NHL_SI_MODEL", off)
        assert mp._env_on("NHL_SI_MODEL") is False


def test_missing_si_row_contributes_exactly_zero(monkeypatch):
    monkeypatch.setattr(mp, "_si_odds", _StubSI())
    monkeypatch.setenv("NHL_SI_MIN_COVERAGE", "0.40")
    m = np.array([0.0, np.log(0.25 / 0.75)])
    p, cov = mp._si_prob_vector(_frame(), _frame(), m)
    assert cov == pytest.approx(0.5)
    assert p[0] == pytest.approx(0.60)
    # Filled with sigmoid(m): logit(p_si) - m == 0, so a priced game with no
    # vendor row keeps the price-only card instead of turning into NaN.
    assert p[1] == pytest.approx(0.25)
    assert np.isfinite(p).all()


def test_thin_join_falls_back_to_d0(monkeypatch):
    monkeypatch.setattr(mp, "_si_odds", _StubSI())
    monkeypatch.delenv("NHL_SI_MIN_COVERAGE", raising=False)
    p, cov = mp._si_prob_vector(_frame(), _frame(), np.zeros(2))
    assert p is None
    assert cov == pytest.approx(0.5)


def test_unavailable_module_is_not_fatal(monkeypatch):
    monkeypatch.setattr(mp, "_si_odds", None)
    assert mp._si_prob_vector(_frame(), _frame(), np.zeros(2)) == (None, 0.0)


def _panel(n: int = 600, seed: int = 7):
    """A panel where the incumbent differs from the price (d_a has spread)."""
    rng = np.random.default_rng(seed)
    m_logit = rng.normal(0.0, 0.6, n)
    p_market = 1.0 / (1.0 + np.exp(-m_logit))
    p_a = 1.0 / (1.0 + np.exp(-(m_logit + rng.normal(0.0, 0.4, n))))
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(m_logit + 0.5)))).astype(float)
    # The SI series must DISAGREE variably with the price: a constant offset
    # (logit(p_si) - m == const) has zero spread and is dropped by design.
    p_si = 1.0 / (1.0 + np.exp(-(m_logit + 0.8 + rng.normal(0.0, 0.5, n))))
    fold = np.arange(n) // 100
    return fold, y, p_a, p_market, p_si


def test_fit_identifies_b_si_when_the_series_is_present():
    fold, y, p_a, p_market, p_si = _panel()
    _, diag = mp._f0_mod.walk_forward(fold, y, p_a, p_market, p_si=p_si)
    assert diag["si_used"] is True
    coef = mp._f0_mod.final_coefficients(y, p_a, p_market, p_si=p_si)
    assert coef["si_used"] is True
    assert np.isfinite(coef["bSI"])


def test_fit_without_p_si_stays_d0():
    fold, y, p_a, p_market, _ = _panel()
    _, diag = mp._f0_mod.walk_forward(fold, y, p_a, p_market)
    assert diag["si_used"] is False
    assert mp._f0_mod.final_coefficients(y, p_a, p_market)["si_used"] is False

def test_si_sidecar_is_protected_from_stale_eviction():
    """2026-12-04: the sidecar is dateless and cumulative, and retention ate it.

    Unregistered, it classified "stale" and Phase 14 deleted it from the
    delivery tree, so main lost the SI series and the next run's
    ``_refresh_targets`` would have asked for all 4,676 ids again.
    """
    import retention_policy as rp
    assert rp.classify_artifact(
        "nhl-backend/data_delivery/nhl_odds_si_model.csv",
        set(), set(), set(), set()) == "protected"
