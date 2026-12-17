"""Current-slate serving — writes the exact artifact families the existing
NHL frontend consumes (contract in frontend/sports_config.py artifacts map
+ frontend/utils.py adapters). The frontend never reconstructs model
internals; every field it reads is emitted here.

Families (per run date):
  nhl_moneyline_v1_<date>.json        games[] card contract
  nhl_calibration_<date>.json         metrics/daily/today_record contract
  nhl_predictions_history_<date>.csv  decided-game prediction history
  nhl_power_rankings_<date>.csv       rank/team/elo/record board
  nhl_run_engine_markets_<date>.csv   + .meta.json  mu/grids/oof contract
  nhl_goalie_matchup_<date>.json      goalie enrichment contract
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    from backend import config
except ImportError:
    import config

logger = logging.getLogger(__name__)


def _clean(v):
    """JSON-safe scalar: NaN/None -> None, numpy -> python."""
    if v is None:
        return None
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _row_clean(d: dict) -> dict:
    return {k: _clean(v) for k, v in d.items()}


def _json_safe(obj):
    """Recursively make a structure JSON-strict (NaN/Inf -> None)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _dump_json(path, record: dict) -> None:
    path.write_text(json.dumps(_json_safe(record), indent=1, allow_nan=False))


def _date_str(v) -> str:
    """Calendar date as ``YYYY-MM-DD`` from any gameday representation."""
    ts = pd.to_datetime(v, errors="coerce")
    return "" if pd.isna(ts) else ts.strftime("%Y-%m-%d")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _date_compact(run_date: str) -> str:
    return run_date.replace("-", "")


# ---------------------------------------------------------------------------
# Board date — which night a dated board file publishes
# ---------------------------------------------------------------------------
def _kickoff_instant(g):
    """The row's kickoff as a tz-aware UTC Timestamp, or None when unknown.

    Missing/unparseable starts stay None rather than being guessed: an absent
    kickoff is not evidence that a game has begun.
    """
    # Accepts a dict OR a DataFrame row (iterrows yields a Series).
    raw = str((g.get("start_time_utc", "") if hasattr(g, "get") else "") or "").strip()
    if not raw or ("T" not in raw and " " not in raw):
        return None
    try:
        ts = pd.Timestamp(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


#: Schedule states that mean "this game has not started". Everything else the
#: feed reports (LIVE, CRIT, OFF, FINAL, and any state not listed here) counts
#: as started, so an unrecognised state freezes a card rather than repricing
#: one that may already be under way. PPD belongs here: a postponed game is
#: not live, and its card should keep taking the newest pre-game price.
_NOT_STARTED_STATES = frozenset({"FUT", "PRE", "PPD"})


def _state_says_started(row):
    """The schedule's own start verdict: True/False, or None when it is silent.

    The clock cannot tell a delayed start from a started game: a slipped puck
    drop is past ``start_time_utc`` while still pre-game, and an early one can
    be under way before it. ``gameState`` is what the league updates at the
    actual start, so it answers the question the clock can only guess.
    """
    raw = row.get("game_state") if hasattr(row, "get") else ""
    state = str(raw or "").strip().upper()
    if not state:
        return None
    return state not in _NOT_STARTED_STATES


def board_date(slate_df, run_date: str = "") -> str:
    """The ONE game date a dated board file publishes (YYYY-MM-DD, "" if none).

    Board rule: the FIRST game date at or after ``run_date`` (the run's own
    Eastern date) that still has a game to bet — a night whose games have ALL
    started is no longer a board. Falling back to the earliest upcoming date
    when every such night is closed, and to the slate's earliest date when the
    whole slate is carry-over.

    Why the pre-game test matters: the 2026-11-16 04:49Z Kaggle start is 23:49
    ET on 11-15, i.e. AFTER that evening's puck drops. ``>= run_date`` alone
    therefore picked the finished 11-15 night, published its last pre-game
    numbers as the live board, and dropped the three 11-16 games the run had
    just priced — the dashboard showed no Nov 16 slate while the prices sat in
    the markets artifact. A genuinely pre-game run is unaffected: its own
    night is still open, so it wins exactly as before.
    """
    if slate_df is None or not len(slate_df) or "gameday" not in slate_df.columns:
        return ""
    dates: list[str] = []
    kicks: list = []
    states: list = []
    for _, g in slate_df.iterrows():
        dates.append(_date_str(g.get("gameday")))
        kicks.append(_kickoff_instant(g))
        states.append(_state_says_started(g))
    run_iso = str(run_date or "").strip()
    if not (len(run_iso) == 10 and run_iso[4] == "-"):
        return min((d for d in dates if d), default="")
    upcoming = [d for d in dates if d and d >= run_iso]
    if not upcoming:
        return min((d for d in dates if d), default="")
    now = pd.Timestamp.now(tz="UTC")
    for day in sorted(set(upcoming)):
        for d, k, st in zip(dates, kicks, states):
            if d != day:
                continue
            if st is False:               # the feed says it has not started yet
                return day
            if st is True:                # the feed says it has started
                continue
            if k is None or k > now:      # silent feed: clock decides
                return day
    return min(upcoming)


# ---------------------------------------------------------------------------
# Moneyline JSON — the games[] card contract
# ---------------------------------------------------------------------------
def _utc_timestamp(value):
    """A feed stamp as a UTC ``Timestamp``, or None when absent/unparseable."""
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(ts):
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _first_stamp(*values):
    """First parseable stamp among ``values`` (NaN/None skipped)."""
    for value in values:
        ts = _utc_timestamp(value)
        if ts is not None:
            return ts
    return None


def _iso_stamp(ts):
    return None if ts is None else ts.isoformat().replace("+00:00", "Z")


def _age_at_publish(ts, now):
    """Minutes from a feed stamp to THIS write, or None.

    Cards used to restate the age ``fetch_live`` computed, so a card written
    minutes later understated it. The stamp is fixed; the age is not
    (2026-11-18).
    """
    if ts is None:
        return None
    return max(0.0, (now - ts).total_seconds() / 60.0)


def write_moneyline_json(path, slate_df: pd.DataFrame, p_home: np.ndarray,
                         p_home_cal: np.ndarray, team_names: dict[str, str],
                         config_meta: dict, run_date: str = "") -> dict:
    """Publish the current-slate record — ONE exact board date.

    The strict current-slate resolver (frontend utils._nhl_current_slate_record)
    accepts a record only when every game's ``game_date`` equals the published
    ``slate_date`` and that date is not already past in ET: "a multi-day
    pending frame is not a live slate artifact".  The 2026-10-07 run's slate
    still carried the previous evening's carry-over games (published for the
    first time in the 20261007 file), so ``slate_date = min(gameday)`` was
    2026-10-06 while three real 2026-10-07 games sat in the same record — the
    resolver rejected the whole file, the date never entered the navigable
    rail, and Today's Games showed no Oct 7 board at all.

    Board rule (reporting/serving only — pricing and markets are untouched):
    see ``board_date`` — the FIRST game date at or after ``run_date`` (the
    run's own Eastern date; a lookahead slate's first night) that still has a
    pre-game game, falling back to the slate's earliest date when the whole
    slate is carry-over.  Only that date's games publish; later-dated preview
    games publish with their own day's run.
    Same-date preservation then keeps prior rows ONLY for this board date, so
    a same-day re-run can never re-introduce another date's rows.
    """
    # Align the probability arrays to whatever rows survive the board filter.
    slate_df = slate_df if slate_df is not None else pd.DataFrame()
    board = ""
    if len(slate_df):
        dates = [_date_str(v) for v in slate_df["gameday"]]
        board = board_date(slate_df, run_date)
        keep = np.array([bool(d) and d == board for d in dates])
        slate_df = slate_df[keep]
        p_home = np.asarray(p_home)[keep]
        p_home_cal = np.asarray(p_home_cal)[keep]
    now = datetime.now(timezone.utc)
    games = []
    for i, (_, g) in enumerate(slate_df.reset_index(drop=True).iterrows()):
        ph = _clean(p_home[i]) if i < len(p_home) else None
        phc = _clean(p_home_cal[i]) if i < len(p_home_cal) else None
        pick = None
        if ph is not None:
            pick = g["home_team"] if ph >= 0.5 else g["away_team"]
        _market_ts = _first_stamp(g.get("market_price_utc"),
                                  g.get("price_utc"))
        _offset_ts = _utc_timestamp(g.get("price_utc"))
        games.append(_row_clean({
            "game_id": g["game_id"],
            "game_date": _date_str(g["gameday"]),
            "start_time_utc": _start_time_utc(g),
            "game_state": str(g.get("game_state") or "").strip().upper() or None,
            "home_team": g["home_team"],
            "away_team": g["away_team"],
            "home_team_name": team_names.get(g["home_team"], g["home_team"]),
            "away_team_name": team_names.get(g["away_team"], g["away_team"]),
            "home_record": g.get("home_record") or None,
            "away_record": g.get("away_record") or None,
            "venue": g.get("venue") or None,
            "game_status": "pre",
            "home_score": None,
            "away_score": None,
            # The market the model priced against, for the card caption:
            # the novig book quote, or the de-vigged TAB pair when that book
            # does not quote the match (same NoVig caption as NBA).
            "market_home_odds": _clean(g.get("market_home_odds")),
            "market_away_odds": _clean(g.get("market_away_odds")),
            "market_book": g.get("market_book") or None,
            "market_price_utc": _iso_stamp(_market_ts),
            # How old the feed's number already was when this run published
            # it (2026-11-18). The 2026-11-17 board shipped a 13-minute-old
            # quote with no age on the card, so a reader could not tell a
            # fresh price from a lagging feed.
            "market_stale_minutes": _age_at_publish(_market_ts, now),
            # The offset's own input is TAB; its clock is published apart
            # from the display pair's so the two can never be conflated.
            "offset_price_utc": _iso_stamp(_offset_ts),
            "offset_stale_minutes": _age_at_publish(_offset_ts, now),
            "home_win_prob_model": phc if phc is not None else ph,
            "away_win_prob_model": (1.0 - phc) if phc is not None else ((1.0 - ph) if ph is not None else None),
            "model_pick": pick,
            # Which arm produced this number. Written since 2026-11-16 so a
            # later re-run can tell an offset price from an arm-A one and
            # never inherit the wrong model across the same-date preservation
            # path (see the model_arm guard below).
            "model_arm": "market_offset_f0",
            "model_correct": None,
        }))
    # SAME-DATE PRESERVATION (the 2026-10-03 overwrite defect): a re-run on
    # the same date publishes its OWN narrower horizon slate and used to
    # replace the file outright, dropping games earlier runs had already
    # published (11 of the 13 Oct-3 games vanished from the record, leaving
    # their cards no published source — only the OOF history). Existing rows
    # for game ids this slate does not carry are PRESERVED (their
    # publication stands); ids this run prices take the new row (the latest
    # pre-game price). Never mutates ids outside this slate's window.
    try:
        if path.exists():
            prior = json.loads(path.read_text())
            new_ids = {str(x.get("game_id") or "") for x in games}
            prior_by_id = {str(g.get("game_id") or ""): g
                           for g in (prior.get("games") or [])
                           if isinstance(g, dict)}
            # LATEST PRE-GAME PRICE WINS (2026-11-16). The models are fitted
            # on CLOSING lines, so a same-day re-run must move the card
            # toward the close instead of freezing the first publication:
            # the offset is priced live at Phase 11, and a stale card would
            # serve a probability the training data never targets. The lock
            # now keys on the kickoff instant rather than on "a prior row
            # exists" — a game that has started keeps its last pre-game row
            # (repricing a live game is the failure the old rule guarded
            # against), while a game still pre-game takes this run's price.
            _now_ts = pd.Timestamp.now(tz="UTC")
            for g in games:
                if not isinstance(g, dict):
                    continue
                if board and str(g.get("game_date") or "") != board:
                    continue
                pg = prior_by_id.get(str(g.get("game_id") or ""))
                if not pg or str(pg.get("game_date") or "") != str(g.get("game_date") or ""):
                    continue
                try:
                    shown = float(pg["home_win_prob_model"])
                except (KeyError, TypeError, ValueError):
                    continue
                if shown != shown:
                    continue
                fresh = g.get("home_win_prob_model")
                try:
                    fresh_ok = fresh is not None and float(fresh) == float(fresh)
                except (TypeError, ValueError):
                    fresh_ok = False
                locked = _kickoff_passed(g, pg, _now_ts)
                if not locked and not str(pg.get("model_arm") or "").startswith(
                        "market_offset"):
                    # PRE-GAME ONLY: a number from another arm — or from an
                    # untagged legacy board (every pre-2026-11-16 board) — may
                    # never stand in for a live offset price. Publish this
                    # run's value: the offset probability, or NaN.
                    #
                    # A STARTED game is different. Its published number is the
                    # frozen record of what the board said before puck drop, so
                    # it is preserved below whatever arm produced it — re-
                    # blanking settled history is not the goal, never pricing
                    # arm A on a live card is.
                    continue
                # Keep this run's price while the game is pre-game; fall back
                # to the locked row once it has started, or when this run has
                # no usable probability of its own.
                if not fresh_ok or locked:
                    g["home_win_prob_model"] = shown
                    g["away_win_prob_model"] = 1.0 - shown
                    g["model_pick"] = (g.get("home_team") if shown >= 0.5
                                        else g.get("away_team"))
            preserved = [g for g in (prior.get("games") or [])
                         if isinstance(g, dict)
                         and str(g.get("game_id") or "") not in new_ids
                         and (not board
                              or str(g.get("game_date") or "") == board)]
            if preserved:
                games = preserved + games
    except Exception:
        pass
    record = {
        "created_utc": _now_utc(),
        "config": config_meta,
        "slate_date": _date_str(slate_df["gameday"].min()) if len(slate_df) else None,
        "n_games": len(games),
        "games": games,
    }
    _dump_json(path, record)
    return record


def _kickoff_passed(row, prior, now) -> bool:
    """True when the game's kickoff is known and has already passed.

    Drives the card re-pricing rule: a pre-game card takes the newest price,
    a started card is frozen at its last pre-game value.

    The schedule's own ``gameState`` decides whenever it is present: a delayed
    game is still FUT/PRE past its scheduled time and keeps re-pricing, while a
    game already LIVE freezes on the state rather than on the clock. Without a
    state the scheduled instant decides, and with neither the row counts as
    STARTED — repricing a live game is the failure this guard exists to prevent.
    """
    for src in (row, prior):
        if not isinstance(src, dict):
            continue
        started = _state_says_started(src)
        if started is not None:
            return bool(started)
    for src in (row, prior):
        if not isinstance(src, dict):
            continue
        raw = str(src.get("start_time_utc") or "").strip()
        if not raw:
            continue
        try:
            ts = pd.Timestamp(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return bool(ts <= now)
    return True


def _start_time_utc(g) -> str | None:
    """Return the official UTC kickoff, or null when it is unavailable.

    ``gameday`` is an Eastern board date, so fabricating midnight UTC for a
    missing start would place the instant on the prior Eastern evening and
    make a real board date look valid.  The NHL API publishes an ISO UTC
    instant when the time is known; preserve that instant and leave the
    observation null otherwise.
    """
    raw = str(g.get("start_time_utc", "") or "").strip()
    if not raw or ("T" not in raw and " " not in raw):
        return None
    try:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# Calibration JSON — metrics/daily contract the shared page renders
# ---------------------------------------------------------------------------
def _r4(v):
    """Round a metric to 4 decimals (None/NaN passthrough)."""
    try:
        f = float(v)
        return round(f, 4) if f == f else None  # NaN -> None
    except (TypeError, ValueError):
        return v


def _r6(v):
    """Round a Platt parameter to 6 decimals — MLB's fit_platt precision."""
    try:
        f = float(v)
        return round(f, 6) if f == f else None
    except (TypeError, ValueError):
        return v


def write_calibration_json(path, moneyline_metrics: dict,
                           calibrated_metrics: dict,
                           buckets: list[dict], daily: list[dict],
                           config_meta: dict, platt: dict | None = None,
                           run_date: str = "", n_games: int = 0,
                           calibrated_buckets: list[dict] | None = None,
                           distribution_calibration: dict | None = None,
                           prequential_gate: dict | None = None) -> dict:
    """MLB-shaped calibration artifact (frontend presentation contract).

    Carries the MLB schema keys the shared Calibration page renders: the
    ``calibration`` section with the Platt ``params`` + ``metrics_raw`` /
    ``metrics_calibrated`` for the recalibration banner and green deployed
    curve, and ``calibration.calibration_buckets_calibrated`` — the
    prequential calibrated twin per bucket (the reliability table's
    CALIBRATED column renders '—' without it).

    Provenance is written on EVERY run, including gated ones. The 2026-10-07
    gated run (``platt=None``, ``gated_no_gain``) persisted ``{}`` here, which
    dropped the banner state AND the calibrated bucket twins — the NHL
    reliability table's CALIBRATED win rates vanished beside MLB's. MLB
    parity records ``method="identity"`` with ``params`` null when the gate
    ships the raw blend (the NFL 2026-10-03 gated-run fix, same contract).
    """
    _has_platt = (isinstance(platt, dict) and platt.get("a") is not None
                  and platt.get("b") is not None)
    cal_sec = {
        "method": "favored_platt_floor" if _has_platt else "identity",
        "params": ({"a": _r6(platt.get("a")), "b": _r6(platt.get("b")),
                    "n": int(platt.get("n") or n_games or 0)}
                   if _has_platt else None),
        "metrics_raw": {
            "brier": _r4(moneyline_metrics.get("brier")),
            "logloss": _r4(moneyline_metrics.get("logloss")),
            "ece": _r4(moneyline_metrics.get("ece")),
        },
        "metrics_calibrated": {
            "brier": _r4(calibrated_metrics.get("brier")),
            "logloss": _r4(calibrated_metrics.get("logloss")),
            "ece": _r4(calibrated_metrics.get("ece")),
        },
    }
    if calibrated_buckets:
        cal_sec["calibration_buckets_calibrated"] = calibrated_buckets
    record = {
        "date": run_date,
        "trained_at": _now_utc(),
        "n_games": int(n_games),
        "created_utc": _now_utc(),
        "config": config_meta,
        "metrics": {
            "auc": _r4(moneyline_metrics.get("auc")),
            "brier": _r4(moneyline_metrics.get("brier")),
            "logloss": _r4(moneyline_metrics.get("logloss")),
            "ece": _r4(moneyline_metrics.get("ece")),
            "ece_calibrated": _r4(calibrated_metrics.get("ece")),
            "auc_calibrated": _r4(calibrated_metrics.get("auc")),
            "brier_calibrated": _r4(calibrated_metrics.get("brier")),
            "logloss_calibrated": _r4(calibrated_metrics.get("logloss")),
            # Deployed-calibrator gate decision (MLB/NFL parity): True = the
            # nested prior-evidence gate declined the pooled map, so this run
            # serves the raw blend (identity). The calibration block records
            # the same verdict as method="identity".
            "calibrator_gated_out": bool(
                moneyline_metrics.get("calibrator_gated_out", False)),
        },
        "calibration": cal_sec,
        "distribution_calibration": distribution_calibration or {},
        "prequential_gate": prequential_gate or {},
        "calibration_buckets": buckets,
        "daily": [
            {**row, "metrics": {k: _r4(v)
                                for k, v in (row.get("metrics") or {}).items()}}
            for row in daily
        ],
    }
    _dump_json(path, record)
    return record


# ---------------------------------------------------------------------------
# Predictions history CSV — decided-game predicted-vs-actual
# ---------------------------------------------------------------------------
def write_predictions_history_csv(path, oof: pd.DataFrame,
                                  p_cal: np.ndarray | None) -> pd.DataFrame:
    # Attach the caller's per-game calibrated array to the frame BEFORE any
    # reordering: a positional numpy array must never be inserted after a
    # sort (the row-scramble defect this guards against — MLB's writer
    # carries the column on the frame for the same reason).
    if p_cal is not None:
        oof = oof.copy()
        if len(p_cal) != len(oof):
            raise ValueError(
                f"p_cal length {len(p_cal)} != oof length {len(oof)}")
        oof["_p_cal_input"] = np.asarray(p_cal, dtype=float)
    df = oof.sort_values("gameday", kind="stable").reset_index(drop=True)
    out = pd.DataFrame({
        "game_id": df["game_id"],
        "game_date": pd.to_datetime(df["gameday"]).dt.strftime("%Y-%m-%d"),
        "home_team": df["home_team"],
        "away_team": df["away_team"],
        "home_score": df["home_score"].astype(float),
        "away_score": df["away_score"].astype(float),
        "home_win": df["home_win"].astype(float),
        "home_win_prob_model": df["p_ensemble"].astype(float),
        "home_win_prob_model_calibrated": (df["_p_cal_input"].astype(float)
                                           if "_p_cal_input" in df.columns
                                           else df["p_ensemble"].astype(float)),
        "model_pick": np.where(df["p_ensemble"] >= 0.5, df["home_team"], df["away_team"]),
        "actual_winner": np.where(df["home_win"] > 0.5, df["home_team"],
                                  np.where(df["home_win"] < 0.5, df["away_team"], "TIE")),
        "correct": (np.where(df["p_ensemble"] >= 0.5, df["home_team"], df["away_team"])
                    == np.where(df["home_win"] > 0.5, df["home_team"],
                                np.where(df["home_win"] < 0.5, df["away_team"], "TIE"))),
    })
    out.to_csv(path, index=False)
    return out


# ---------------------------------------------------------------------------
# Power rankings CSV — shared page shape (rank/team/team_name/elo/record)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Run-engine markets CSV (+ meta) — the mu/grids/OOF contract
# ---------------------------------------------------------------------------
MARKETS_BASE_COLS = [
    "kind", "game_id", "gameday", "season", "home_team", "away_team",
    "venue", "start_time_utc", "home_record", "away_record",
    "p_home_win", "p_away_win", "p_tie",
    "derived_ml", "p_home_win_derived", "p_away_win_derived",
    "mu_h", "mu_a", "mu_margin", "mu_total",
    "fair_spread", "fair_total",
    "spread_line", "total_line", "has_offer",
    "p_cover_offered", "p_push_offered",
    "p_over_offered", "p_under_offered", "p_push_total_offered",
    "home_score", "away_score", "total", "margin",
    "p_over_fair", "p_cover_fair",
    "y_over_fair", "y_under_fair", "y_push_fair",
    "y_cover_fair", "y_push_spread_fair",
    "y_over_offered", "y_under_offered", "y_push_total_offered",
    "y_cover_offered", "y_push_spread_offered",
    "y_home_win", "decided", "frame_view",
    "pred_home", "pred_away", "fold_id",
    "distribution_fit_n", "distribution_fit_end",
        "distribution_mean_total", "distribution_mean_margin",
        "distribution_sd_total", "distribution_sd_margin",
]


def write_markets_csv(path, meta_path, oof_rows: pd.DataFrame,
                      slate_rows: pd.DataFrame, config_meta: dict,
                      mc_meta: dict | None = None,
                      run_line_fit_check: dict | None = None) -> pd.DataFrame:
    """Combine decided OOF rows (kind='oof') + current slate rows
    (kind='slate') into the markets artifact the diagnostics page reads.

    ``mc_meta`` (MLB parity) records the derivation's simulation resolution
    and whether the SE-guard bumped it; ``run_line_fit_check`` records the
    pooled Poisson-adequacy/deviance/RMSE diagnostics alongside."""
    cols = MARKETS_BASE_COLS[:]
    # add every grid column (spread -8..8 + half stops, totals 4..12)
    for L in config.SPREAD_GRID:
        label = f"m{-L}" if L < 0 else str(L)
        cols += [f"p_home_cover_{label}", f"p_push_{label}"]
    for L in config.HALF_STOP_LINES:
        cols.append(f"p_home_cover_{str(L).replace('.', '_').replace('-', 'm')}")
    for U in config.TOTAL_GRID:
        # Totals pushes ride their own namespace (p_push_total_{U}) — the
        # NHL spread grid (-8..+8) overlaps the totals grid (4..12), so a
        # shared p_push_{U} column would collide with the margin push.
        cols += [f"p_over_{U}", f"p_under_{U}", f"p_push_total_{U}"]

    # Additive half-point prices and separate totals push namespace. Existing
    # integer columns remain available to older frontend readers.
    for L in [x + .5 for x in config.SPREAD_GRID]:
        label = str(L).replace('.', '_').replace('-', 'm')
        cols += [f"p_home_cover_{label}", f"p_away_cover_{label}", f"p_push_{label}"]
    for U in [x + .5 for x in config.TOTAL_GRID]:
        label = str(U).replace('.', '_')
        cols += [f"p_over_{label}", f"p_under_{label}", f"p_push_total_{label}"]
    cols += [f"p_push_total_{U}" for U in config.TOTAL_GRID]
    cols = list(dict.fromkeys(cols))

    out = pd.concat([oof_rows, slate_rows], ignore_index=True)
    # SAME-DATE PRESERVATION (the 2026-10-03 overwrite defect): a re-run's
    # narrower horizon slate used to replace the file, dropping the
    # kind='slate' rows earlier runs had published for game ids this run no
    # longer prices (an archive card for those games then had NO published
    # distribution to render — the quiet 'unavailable' strip at best, an OOF
    # re-price at worst). Preserve prior kind='slate' rows for ids this
    # slate does not carry; ids this run prices take the new row.
    try:
        if path.exists():
            # ``low_memory=False``: the frame carries contract columns an
            # unpriced game leaves empty, so a chunked read infers int then
            # float and raises DtypeWarning (columns (24) on 2026-11-16,
            # here after the same fix in the markets gate).
            prior = pd.read_csv(path, low_memory=False)
            if len(prior) and "kind" in prior.columns and "game_id" in prior.columns:
                prior = prior[prior["kind"].astype(str) == "slate"]
                new_ids = set()
                if "game_id" in slate_rows.columns and len(slate_rows):
                    new_ids = set(slate_rows["game_id"].astype(str))
                preserved = prior[~prior["game_id"].astype(str).isin(new_ids)]
                if len(preserved):
                    out = pd.concat([preserved, out], ignore_index=True)
                # First-published wins for OVERLAPPING ids (NFL parity,
                # 2026-10-31): a same-day re-run must not re-price a live
                # game's legs mid-game. Prior kind='slate' rows for the same
                # gameday contribute their model-output columns; identifiers,
                # scores/frame flags, fit stats and live market-line columns
                # always come from the fresh row.
                try:
                    _leg_prefixes = ("mu_", "fair_", "p_", "pred_", "derived_")
                    _live_cols = {"spread_line", "total_line", "has_offer"}
                    _leg_cols = [c for c in out.columns
                                 if c.startswith(_leg_prefixes)
                                 and c in prior.columns
                                 and c not in _live_cols
                                 and not c.endswith("_offered")]
                    if _leg_cols and "gameday" in prior.columns \
                            and "gameday" in out.columns:
                        _pgd = pd.to_datetime(prior["gameday"],
                                             errors="coerce").dt.strftime("%Y-%m-%d")
                        _ogd = pd.to_datetime(out["gameday"],
                                             errors="coerce").dt.strftime("%Y-%m-%d")
                        _okind = (out["kind"].astype(str) == "slate"
                                  if "kind" in out.columns
                                  else pd.Series([True] * len(out),
                                                 index=out.index))
                        _prior_rows = {}
                        for _pi, _prow in prior.iterrows():
                            _gid = str(_prow["game_id"])
                            if _gid not in new_ids or _gid in _prior_rows:
                                continue
                            _prior_rows[_gid] = (_pgd.loc[_pi], _prow)
                        _frozen_n = 0
                        for _oi in out.index[_okind]:
                            _gid = str(out.at[_oi, "game_id"])
                            _hit = _prior_rows.get(_gid)
                            if _hit is None or _hit[0] != _ogd.loc[_oi]:
                                continue
                            for _c in _leg_cols:
                                try:
                                    _v = float(_hit[1][_c])
                                except (TypeError, ValueError):
                                    continue
                                if _v == _v:
                                    out.at[_oi, _c] = _v
                            _frozen_n += 1
                except Exception:
                    pass
    except Exception:
        pass
    # Normalize legacy in-memory spellings before selecting the published
    # contract (the same guard the NFL writer applies). Totals pushes ride
    # p_push_total_{U}; any legacy p_push_{U} totals column (and the spread
    # grid's own label spellings) is back-compat mapped.
    for U in config.TOTAL_GRID:
        tot_push = f"p_push_total_{U}"
        legacy = f"p_push_{U}"
        if legacy in out.columns:
            if tot_push not in out.columns:
                out[tot_push] = out[legacy]
            else:
                out[tot_push] = out[tot_push].where(out[tot_push].notna(), out[legacy])
    for L in config.SPREAD_GRID:
        label = f"m{-L}" if L < 0 else str(L)
        canonical = f"p_home_cover_{label}"
        legacy = [f"p_home_cover_{L}",
                  f"p_home_cover_{str(float(L)).replace('.', '_').replace('-', 'm')}"]
        for source in legacy:
            if source in out.columns:
                if canonical not in out.columns:
                    out[canonical] = out[source]
                else:
                    out[canonical] = out[canonical].where(out[canonical].notna(), out[source])
            if source.replace("p_home_cover", "p_push") in out.columns:
                push_c = f"p_push_{label}"
                push_s = source.replace("p_home_cover", "p_push")
                if push_c not in out.columns:
                    out[push_c] = out[push_s]
                else:
                    out[push_c] = out[push_c].where(out[push_c].notna(), out[push_s])
    # Full-support totals PMF (2026-10-14): the emitter prices the integer
    # totals-push family over the ENTIRE priced support (distributions'
    # p_push_total_<k> setdefault pass — same sampled CDF the grid columns
    # come from), because the diagnostics distribution chart draws
    # P(total = k) only where the artifact ships that family. The grid-only
    # list above would silently drop the off-grid mass and leave the modeled
    # line a NaN gap outside 4…12 (NHL finals <= 3 are 13.3% of the store —
    # the missing 'early distribution' the dashboard review flagged). Publish
    # every integer totals-push column the rows carry, k-sorted, appended
    # after the priced grid; the margin/spread push namespace is untouched.
    off_grid_pmf = sorted(
        (c for c in out.columns
         if c.startswith("p_push_total_") and c[len("p_push_total_"):].isdigit()),
        key=lambda c: int(c[len("p_push_total_"):]))
    cols = cols + [c for c in off_grid_pmf if c not in cols]

    # Missing grid columns materialize in ONE bulk concat.
    missing = [c for c in cols if c not in out.columns]
    if missing:
        out = pd.concat(
            [out, pd.DataFrame(np.nan, columns=missing, index=out.index)],
            axis=1)
    out = out[cols]
    # lineterminator: delivery artifacts are LF-pinned (see .gitattributes);
    # never let a platform/csv default rewrite every line ending.
    out.to_csv(path, index=False, lineterminator="\n")
    meta = {
        "distribution_method": "causal_split_skew_crps_mc",
        "distribution_objective": "discrete_crps",
        "distribution_metrics": oof_rows.attrs.get("distribution_metrics", {}),
        # Integer-lattice fit disclosure: totals and margin corrections are
        # fit independently (magnitude + gate verdict; no delta vectors).
        "lattice": (oof_rows.attrs.get("challenger_bundle") or {}).get("lattice_summary", {}),
        "settlement": 'final_score_no_tie',

        "record": "nhl_run_engine_markets",
        "written_utc": _now_utc(),
        "config": config_meta,
        "columns": len(cols),
        "n_rows": int(len(out)),
        "n_oof": int((out["kind"] == "oof").sum()),
        "n_slate": int((out["kind"] == "slate").sum()),
        "grids": {"spread": [config.SPREAD_GRID[0], config.SPREAD_GRID[-1]],
                  "total": [config.TOTAL_GRID[0], config.TOTAL_GRID[-1]],
                  "half_stops": config.HALF_STOP_LINES},
    }
    # The span actually shipped (k min..max across every integer
    # totals-push column), not just the priced grid — the diagnostics
    # caption renders it so the reader can see the line's true extent.
    if off_grid_pmf:
        meta["grids"]["total_pmf"] = [int(off_grid_pmf[0][len("p_push_total_"):]),
                                       int(off_grid_pmf[-1][len("p_push_total_"):])]
    if mc_meta is not None:
        meta["mc_meta"] = mc_meta
    if run_line_fit_check is not None:
        meta["run_line_fit_check"] = run_line_fit_check
    meta_path.write_text(json.dumps(meta, indent=1))
    return out


# ---------------------------------------------------------------------------
# Goalie matchup JSON — enrichment contract (the QB-matchup analog)
# ---------------------------------------------------------------------------
def write_goalie_matchup_json(path, goalie_df: pd.DataFrame,
                              slate_df: pd.DataFrame, run_date: str = "") -> dict:
    """Publish the dated goalie matchup — ONE exact board date.

    Same board rule as ``write_moneyline_json``: the board is the first
    game date at or after ``run_date`` (fallback: the slate's earliest
    date), so a lookahead slate's carry-over games never leak into the
    run's own dated file. The 2026-10-07 run's slate carried two
    2026-10-06 carry-over games; publishing them in the 20261007 file made
    that file disagree with the one-file-one-date contract every other
    dated NHL artifact holds (and broke the dated loader's exact-date
    expectations downstream). Pricing is untouched — this filters the
    published rows only, positionally aligned with ``goalie_df``.
    """
    slate_df = slate_df if slate_df is not None else pd.DataFrame()
    if len(slate_df) and "gameday" in slate_df.columns:
        dates = [_date_str(v) for v in slate_df["gameday"]]
        board = board_date(slate_df, run_date)
        keep = np.array([bool(d) and d == board for d in dates])
        slate_df = slate_df[keep]
        if isinstance(goalie_df, pd.DataFrame) and len(goalie_df) == len(keep):
            goalie_df = goalie_df[keep]
    gdf = (goalie_df.reset_index(drop=True)
           if isinstance(goalie_df, pd.DataFrame) else pd.DataFrame())
    base = slate_df.reset_index(drop=True)
    games = []
    for i, row in base.iterrows():
        rec = {
            "game_id": row["game_id"],
            "gameday": _date_str(row.get("gameday", row.get("game_date", ""))),
            "home_team": str(row.get("home_team", "") or ""),
            "away_team": str(row.get("away_team", "") or ""),
        }
        for f in config.GOALIE_FIELDS:
            rec[f] = (_clean(gdf.iloc[i][f])
                      if i < len(gdf) and f in gdf.columns else None)
        games.append(rec)
    record = {
        "created_utc": _now_utc(),
        "n_games": len(games),
        "games": games,
    }
    _dump_json(path, record)
    return record
