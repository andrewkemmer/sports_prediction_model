"""Serve-time quote freshness (2026-11-18).

The 2026-11-17 NHL run attached BOS/LAK at 23:21:03 and published the board at
23:34:13 - thirteen minutes of drift behind a card that said "priced live" and
carried no age (the NBA board had the same hole the same night). The feed's
own stamp is what ``market_price_utc`` records (the display book's), so a run can
fetch seconds ago and still serve a quarter-hour-old number.

These pin the three pieces that make that impossible to hide:

* ``quote_age_minutes`` measures the age of the TAB quote that FEEDS THE
  OFFSET (``price_utc``), not the no-vig display stamp and not the age of
  our request - TAB is the training series, so ``market_logit`` is TAB's
  de-vig and that is the number whose staleness matters.
* ``needs_quote_refresh`` re-pulls an unpriced slate, a slate with no usable
  stamp, and one whose OLDEST quote is past the bar.
* ``keep_prior_quotes`` keeps the prior number (and its stale stamp) for any
  game the refresh cannot price, instead of blanking a card that had a price.
"""
from __future__ import annotations

import logging

import pandas as pd
import pytest

from market_offset import (
    keep_prior_quotes,
    needs_quote_refresh,
    quote_age_minutes,
)


def _frame():
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame(
        {
            "game_id": ["2026020333", "2026020334"],
            "market_p_home": [0.576, 0.45],
            "market_logit": [0.306, -0.2],
            # TAB is the offset book and the gate's clock; a priced frame
            # always carries its stamp (attach_live always sets the column).
            "price_utc": [
                (now - pd.Timedelta(minutes=13.2)).isoformat(),
                (now - pd.Timedelta(minutes=2)).isoformat(),
            ],
            "market_price_utc": [
                (now - pd.Timedelta(minutes=13.2)).isoformat(),
                (now - pd.Timedelta(minutes=2)).isoformat(),
            ],
            "market_home_odds": [1.65289, 2.2],
            "market_away_odds": [2.5, 1.72],
            "market_book": ["novig", "novig"],
        }
    )


def test_quote_age_reads_the_feed_stamp_not_our_request():
    age = quote_age_minutes(_frame())
    assert age.iloc[0] == pytest.approx(13.2, abs=0.5)
    assert age.iloc[1] == pytest.approx(2.0, abs=0.5)


def test_quote_age_reads_price_utc_when_it_is_the_only_stamp():
    now = pd.Timestamp.now(tz="UTC")
    frame = pd.DataFrame({"price_utc": [(now - pd.Timedelta(minutes=4)).isoformat()]})
    assert quote_age_minutes(frame).iloc[0] == pytest.approx(4.0, abs=0.5)


def test_the_tab_offset_stamp_wins_over_the_novig_display_stamp():
    # TAB feeds market_logit (the offset input); novig is display only and
    # moves on its own clock. Gating on the display stamp would refresh on
    # the wrong book - or miss a stale offset input entirely.
    now = pd.Timestamp.now(tz="UTC")
    frame = pd.DataFrame({
        "price_utc": [(now - pd.Timedelta(minutes=14)).isoformat()],
        "market_price_utc": [(now - pd.Timedelta(minutes=1)).isoformat()],
    })
    assert quote_age_minutes(frame).iloc[0] == pytest.approx(14.0, abs=0.5)


def test_quote_age_is_empty_without_a_stamp():
    assert quote_age_minutes(pd.DataFrame({"game_id": ["x"]})).empty
    assert quote_age_minutes(None).empty


def test_untouched_quotes_are_reused():
    assert needs_quote_refresh(True, 2.0, 10.0) is False


def test_a_stale_oldest_quote_forces_a_refresh():
    # The 2026-11-17 case: 13.2 minutes old at serve, bar of 10.
    assert needs_quote_refresh(True, 13.2, 10.0) is True


def test_an_unpriced_or_unstamped_slate_is_refreshed():
    assert needs_quote_refresh(False, 2.0, 10.0) is True
    assert needs_quote_refresh(True, float("nan"), 10.0) is True


def test_refresh_keeps_the_prior_number_where_the_feed_is_silent():
    prior = _frame()
    fresh = pd.DataFrame(
        {
            "game_id": ["2026020333", "2026020334"],
            "market_p_home": [0.60, float("nan")],
            "price_utc": [pd.Timestamp.now(tz="UTC").isoformat(), None],
            "market_price_utc": [pd.Timestamp.now(tz="UTC").isoformat(), None],
            "market_book": ["novig", None],
        }
    )
    merged = keep_prior_quotes(fresh, prior).set_index("game_id")

    # Re-priced game takes the new number.
    assert merged.loc["2026020333", "market_p_home"] == pytest.approx(0.60)
    # Game the feed dropped keeps its price AND its old stamp, so the
    # staleness stays visible instead of being disguised as fresh.
    assert merged.loc["2026020334", "market_p_home"] == pytest.approx(0.45)
    assert merged.loc["2026020334", "market_book"] == "novig"
    age = quote_age_minutes(merged.reset_index())
    assert age.iloc[1] == pytest.approx(2.0, abs=0.5)



# ── two books, two clocks (2026-11-18) ───────────────────────────────────
def test_the_card_stamps_and_ages_each_book_at_publish(tmp_path):
    import numpy as np
    import serving

    now = pd.Timestamp.now(tz="UTC")
    tab = (now - pd.Timedelta(minutes=20)).isoformat()
    nov = (now - pd.Timedelta(minutes=4)).isoformat()
    slate = pd.DataFrame([{
        "game_id": "g1", "gameday": pd.Timestamp("2026-10-30"),
        "home_team": "BOS", "away_team": "LAK",
        "game_state": "pre", "game_status_detail": "7:30 PM ET",
        "start_time_utc": "2099-01-01T00:00:00Z",
        "home_win_prob_model": 0.6,
        "market_home_odds": 1.8, "market_away_odds": 2.1,
        "market_book": "novig", "price_utc": tab, "market_price_utc": nov}])
    rec = serving.write_moneyline_json(
        tmp_path / "c.json", slate, np.array([0.6]), np.array([0.6]),
        {"BOS": "Bruins", "LAK": "Kings"}, {}, run_date="2026-10-30")
    g = rec["games"][0]
    assert g["market_price_utc"].startswith(nov[:19])
    assert g["offset_price_utc"].startswith(tab[:19])
    assert g["market_stale_minutes"] == pytest.approx(4.0, abs=0.5)
    assert g["offset_stale_minutes"] == pytest.approx(20.0, abs=0.5)


# ── the attach names the display book (2026-12-14 board review) ──────────
def test_the_attach_says_which_book_filled_the_display_pair(caplog):
    """The 2026-12-13/14 boards published on TAB: Stats Insider quoted no
    no-vig price, so `market_book` said "tab". The NHL log never stated that,
    so a board with no no-vig quote read like one that ignored the book. The
    NBA log has always printed the count and the book; this pins the pair.
    """
    import master_pipeline

    slate = _frame()
    fresh = _frame().assign(market_book=["tab", "tab"])

    with caplog.at_level(logging.INFO):
        out = master_pipeline._attach_serve_quotes(
            slate, attach=lambda base: fresh)

    assert out is fresh
    info = [r.getMessage() for r in caplog.records
            if r.levelno == logging.INFO]
    assert len(info) == 1
    assert "2/2 game(s) priced, 2 with a display pair (tab)" in info[0]


def test_a_failed_attach_prices_nothing_and_keeps_the_run_alive(caplog):
    import master_pipeline

    slate = _frame()

    with caplog.at_level(logging.WARNING):
        out = master_pipeline._attach_serve_quotes(
            slate, attach=lambda base: None)

    assert out is slate
    assert "publishing no market price" in caplog.records[-1].getMessage()


def test_the_refresh_states_the_book_the_card_is_published_on(
        monkeypatch, caplog):
    # The refresh replaces the pair the attach logged, so the book is stated
    # again: novig attached, TAB on the fresh pull -> the last line says tab.
    import master_pipeline

    slate = _frame()
    fresh = _frame().assign(market_book=["tab", "tab"])
    monkeypatch.setattr(master_pipeline._market, "attach_live",
                        lambda base: fresh)
    p = slate["market_p_home"].to_numpy()

    with caplog.at_level(logging.INFO):
        master_pipeline._refresh_serve_quotes(slate, p, p, None, None, None)

    info = [r.getMessage() for r in caplog.records
            if r.levelno == logging.INFO]
    assert any("2 with a display pair (tab)" in m for m in info), info


# ── the refresh path resolves the market module (2026-11-18 crash) ───────
def test_the_pipeline_refresh_path_reads_the_market_module(monkeypatch):
    """``_refresh_serve_quotes`` referenced ``_market`` as a global while the
    module was imported only inside ``main()``, so any run whose oldest quote
    passed the bar died in Phase 12 with ``NameError: name '_market' is not
    defined`` - after eleven phases of work, on a slate that was already
    priced. The binding is module-level now; this test walks the crash path
    and fails with the same NameError if the import regresses.
    """
    import master_pipeline

    slate = _frame()                     # oldest quote 13.2 min > 10-min bar
    p = slate["market_p_home"].to_numpy()
    # The feed drops both games: the refresh must keep the prior board.
    monkeypatch.setattr(master_pipeline._market, "attach_live",
                        lambda base: None)

    out, p_out, cal_out = master_pipeline._refresh_serve_quotes(
        slate, p, p, None, None, None)

    assert out is slate
    assert p_out is p
    assert cal_out is p


# ── the moved-price re-score keeps the shipped form (2026-12-04 review) ──
def test_a_moved_price_re_scores_in_the_clean_f0_form(monkeypatch):
    """Phase 11 serves ``market_offset_f0.apply(...)``; the Phase-12 re-score
    on a refreshed price ran ``predict_slate`` + ``moneyline_apply`` alone, so a
    moved quote silently republished the RAW logit stack - effective market
    coefficient 1.10 on the 2026-12-04 card, the level-manufactured edge this
    adoption exists to remove - and dropped the SI term with it.
    """
    import numpy as np

    import master_pipeline

    slate = _frame()
    slate["home_team"] = ["BOS", "LAK"]
    slate["away_team"] = ["TOR", "SEA"]
    p = slate["market_p_home"].to_numpy()
    fresh = _frame().assign(
        market_p_home=[0.62, 0.48],
        market_logit=[np.log(0.62 / 0.38), np.log(0.48 / 0.52)])
    monkeypatch.setattr(master_pipeline._market, "attach_live",
                        lambda base: fresh)
    seen = {}

    def _predict(models, frame, weights, base_margin=None):
        seen["margin"] = np.asarray(base_margin, float)
        seen["weights"] = weights
        return 1.0 / (1.0 + np.exp(-seen["margin"]))

    def _apply(m_logit, raw_p, coef):
        seen["f0"] = coef
        return np.clip(np.asarray(raw_p, float) + 0.01, 0.0, 1.0)

    monkeypatch.setattr(master_pipeline.ml_mod, "predict_slate", _predict)
    monkeypatch.setattr(master_pipeline._f0_mod, "apply", _apply)

    coef = {"bA": 0.2}
    _, p_out, cal_out = master_pipeline._refresh_serve_quotes(
        slate, p, p, {"elasticnet": {}}, {"elasticnet": 0.65}, None, coef)

    # The re-score ran on the REFRESHED price, in the clean F0 form.
    np.testing.assert_allclose(seen["margin"], fresh["market_logit"].to_numpy())
    assert seen["f0"] is coef
    # ... and the served probability is the F0 output, not the raw member blend.
    raw = 1.0 / (1.0 + np.exp(-seen["margin"]))
    np.testing.assert_allclose(p_out, np.clip(raw + 0.01, 0.0, 1.0))
    assert not np.allclose(p_out, raw)


# ── the stale warning names the card and both clocks (2026-12-06 review) ──
def _stale_slate():
    """Three cards, one past the bar; TAB anchor and no-vig display disagree.

    Mirrors the 2026-12-06 board: six cards served, TAB's offset input 20.1
    minutes old against a 10-minute bar while the no-vig display book was
    2.5 minutes old, and a warning that named neither the game nor the gap.
    """
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "game_id": ["g1", "g2", "g3"],
        "home_team": ["BOS", "LAK", "TOR"],
        "away_team": ["NYR", "SEA", "MTL"],
        "market_p_home": [0.60, 0.45, 0.52],
        "market_logit": [0.405, -0.2, 0.08],
        "price_utc": [(now - pd.Timedelta(minutes=24)).isoformat(),
                      (now - pd.Timedelta(minutes=3)).isoformat(),
                      (now - pd.Timedelta(minutes=1)).isoformat()],
        "market_price_utc": [(now - pd.Timedelta(minutes=2)).isoformat()] * 3,
        "market_home_odds": [1.62, 2.2, 1.9],
        "market_away_odds": [2.5, 1.72, 2.0],
        "market_book": ["novig", "novig", "novig"],
    })


def test_the_stale_detail_counts_the_games_and_names_the_oldest():
    import master_pipeline
    from market_offset import quote_age_minutes

    slate = _stale_slate()
    n, detail = master_pipeline._stale_quote_detail(
        slate, quote_age_minutes(slate), 10.0)

    # One of three games is past the bar, and the reader learns WHICH one.
    assert n == 1
    assert "BOS vs NYR" in detail
    assert "24.0 min" in detail
    assert "LAK" not in detail


def test_the_stale_detail_reports_the_display_clock_and_the_anchor_gap():
    import master_pipeline
    from market_offset import quote_age_minutes

    slate = _stale_slate()
    _, detail = master_pipeline._stale_quote_detail(
        slate, quote_age_minutes(slate), 10.0)

    # The no-vig book was minutes old, not hours: the TAB anchor is the old
    # number, and its distance from the price the card publishes is quoted.
    assert "no-vig display book 2.0 min old" in detail
    assert "0.7 pt from the display price" in detail


def test_a_display_pair_stamped_by_tab_quotes_no_gap():
    # When novig did not price the game the card is published on TAB's own
    # pair, so anchor == display by construction and the gap must not be
    # reported as evidence of anything.
    import master_pipeline
    from market_offset import quote_age_minutes

    slate = _stale_slate()
    slate["market_book"] = "tab"
    _, detail = master_pipeline._stale_quote_detail(
        slate, quote_age_minutes(slate), 10.0)

    assert "display price" not in detail
    assert "BOS vs NYR" in detail


def test_the_refresh_logs_the_named_stale_warning(monkeypatch, caplog):
    import master_pipeline

    slate = _stale_slate()
    monkeypatch.setattr(master_pipeline._market, "attach_live",
                        lambda base: _stale_slate())
    p = slate["market_p_home"].to_numpy()

    with caplog.at_level(logging.WARNING):
        master_pipeline._refresh_serve_quotes(slate, p, p, None, None, None)

    warning = [r.getMessage() for r in caplog.records
               if r.levelno == logging.WARNING]
    assert len(warning) == 1
    assert "1/3 game(s) sit past the 10-min bar" in warning[0]
    assert "BOS vs NYR" in warning[0]
    assert "no-vig display book" in warning[0]
