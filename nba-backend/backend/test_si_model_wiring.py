"""The Stats Insider model probability as a live NBA pipeline input (2026-12-04).

Three things have to stay true, because the vendor series is now an optional
term inside clean F0 rather than a column nobody reads:

* ``_attach_si`` never changes the row count or order (the slate reads the
  column positionally), and degrades to ``None`` instead of raising when the
  module, the sidecar or the join is unavailable.
* A slate game with no SI number keeps its PRICE-ONLY probability. ``apply``
  returns NaN for a NaN ``p_si`` by construction, so the caller has to pick
  the fallback per row -- an unguarded call blanks a card that had a number.
* The price-only call signature still works: ``walk_forward`` and
  ``final_coefficients`` must run exactly as before when ``p_si`` is absent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

try:  # run from nba-backend/backend, as the pipeline's own docstring says
    import market_offset_f0 as f0
    import master_pipeline as mp
except ImportError:  # pragma: no cover
    pytest.skip("run from nba-backend/backend", allow_module_level=True)


def _frame(n: int = 6) -> pd.DataFrame:
    return pd.DataFrame({
        "game_id": [f"g{i}" for i in range(n)],
        "gameday": pd.date_range("2026-12-04", periods=n, freq="D"),
    })


# ---------------------------------------------------------------------------
# attachment
# ---------------------------------------------------------------------------

def test_attach_si_returns_none_without_the_module(monkeypatch):
    monkeypatch.setattr(mp, "_si_odds", None)
    assert mp._attach_si(_frame()) is None


def test_attach_si_returns_none_for_an_empty_frame():
    assert mp._attach_si(pd.DataFrame()) is None


def test_attach_si_returns_none_without_a_date_column():
    assert mp._attach_si(pd.DataFrame({"game_id": ["g0"]})) is None


def test_attach_si_keeps_every_row_and_fills_the_series():
    """The real sidecar, read through the production join."""
    if mp._si_odds is None:
        pytest.skip("si_model_odds unavailable")
    side_p = mp._si_odds.si_history_path("nba")
    if not side_p.exists():
        pytest.skip("no SI sidecar in this checkout")
    side = pd.read_csv(side_p).tail(25)
    tip = pd.to_datetime(side["date"], errors="coerce", utc=True)
    games = pd.DataFrame({
        "game_id": side["match_id"].astype(str).to_numpy(),
        "gameday": (tip.dt.tz_convert("America/New_York")
                    .dt.normalize().dt.tz_localize(None)),
        "home_team": side["home"].to_numpy(),
        "away_team": side["away"].to_numpy(),
    })
    out = mp._attach_si(games)
    assert out is not None
    assert len(out) == len(games)
    assert list(out["game_id"]) == list(games["game_id"])
    assert pd.to_numeric(out["si_p_home"], errors="coerce").notna().any()


# ---------------------------------------------------------------------------
# scoring: a missing SI probability is not a missing probability
# ---------------------------------------------------------------------------

def test_nan_si_keeps_the_price_only_probability():
    coef = {"bA": 0.20, "bSI": 0.50, "si_used": True}
    m = np.array([0.30, -0.20])
    pa = np.array([0.60, 0.45])
    psi = np.array([0.58, np.nan])          # the second game has no SI number

    with_si = f0.apply(m, pa, coef, p_si=psi)
    price_only = f0.apply(m, pa, coef)
    picked = np.where(np.isfinite(psi), with_si, price_only)

    # A missing vendor number carries exactly zero disagreement (2026-12-04
    # review), so the row keeps the price-only probability itself: there is
    # nothing to fall back for, and no NaN can reach the board either way.
    assert with_si[1] == pytest.approx(price_only[1])
    assert np.isfinite(with_si).all()
    assert picked[0] != pytest.approx(price_only[0])   # SI moved this game
    assert picked[1] == pytest.approx(price_only[1])   # fallback kept this one


def test_apply_ignores_p_si_when_the_coefficient_did_not_use_it():
    coef = {"bA": 0.20, "bSI": 0.50, "si_used": False}
    m = np.array([0.30, -0.20])
    pa = np.array([0.60, 0.45])
    psi = np.array([0.58, 0.40])
    assert np.allclose(f0.apply(m, pa, coef, p_si=psi),
                       f0.apply(m, pa, coef))


# ---------------------------------------------------------------------------
# the fit: absent SI reproduces the pre-adoption call
# ---------------------------------------------------------------------------

def _fit_inputs():
    # ``final_coefficients`` needs >= 10 usable rows to leave its all-zero
    # fallback; these are the smallest inputs that actually fit.
    fold = np.array([0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4])
    y = np.array([1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1], float)
    pa = np.array([.60, .40, .55, .70, .45, .50, .62, .39, .58, .44,
                   .66, .47])
    pm = np.array([.58, .42, .52, .68, .48, .53, .59, .41, .55, .46,
                   .63, .49])
    psi = np.array([.62, .38, .60, .66, .40, .47, .64, .36, .61, .43,
                    .69, .45])
    return fold, y, pa, pm, psi


def test_walk_forward_price_only_signature_is_unchanged():
    fold, y, pa, pm, _psi = _fit_inputs()
    p, diag = f0.walk_forward(fold, y, pa, pm, min_train=2)
    assert len(p) == len(y)
    assert diag["si_used"] is False


def test_walk_forward_picks_up_si_when_supplied():
    fold, y, pa, pm, psi = _fit_inputs()
    p, diag = f0.walk_forward(fold, y, pa, pm, p_si=psi, min_train=2)
    assert len(p) == len(y)
    assert diag["si_used"] is True


def test_a_missing_si_row_filled_with_the_price_keeps_the_fit_finite():
    """F0's mask does not test the SI series, so the caller must fill it."""
    _fold, y, pa, pm, psi = _fit_inputs()
    filled = psi.copy()
    filled[3] = np.nan
    filled[3] = pm[3]                      # zero disagreement, the pipeline fill
    c = f0.final_coefficients(y, pa, pm, p_si=filled)
    assert np.isfinite(c["bA"]) and np.isfinite(c["bSI"])
    assert c["si_used"] is True


def test_final_coefficients_reports_the_si_term():
    _fold, y, pa, pm, psi = _fit_inputs()
    plain = f0.final_coefficients(y, pa, pm)
    with_si = f0.final_coefficients(y, pa, pm, p_si=psi)
    assert plain["si_used"] is False
    assert with_si["si_used"] is True
    assert "bSI" in with_si


def test_si_sidecar_is_protected_from_stale_eviction():
    """2026-12-04: the sidecar is dateless and cumulative, and retention ate it.

    Unregistered, it classifies "stale" and Phase 14 deletes it from the
    delivery tree, so main loses the SI series and the next run's
    ``_refresh_targets`` asks for every id again.
    """
    import retention_policy as rp
    assert rp.classify_artifact(
        "nba-backend/data_delivery/nba_odds_si_model.csv",
        set(), set(), set(), set()) == "protected"
