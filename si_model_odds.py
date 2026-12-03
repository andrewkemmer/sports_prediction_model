"""Stats Insider single-ingestion pull: market odds + SI model win probability.

Structurally mirrors the production odds pulls
(``nba-backend/backend/odds_history.py`` /
``nhl-backend/backend/odds_history.py``) so the two series share one
vintage per game:

* one GET per match to ``/pre/{match_id}`` with
  ``bookmakers=novig,tab`` (the same query the production pulls use),
* the market series is ``BettingData.tab`` ``HomeOdds``/``AwayOdds``
  (TAB ONLY -- guardrail: no other book ever reaches the model),
* the SI model series is ``PreData.PythagHome`` / ``PythagAway``
  (the same payload, a different block -- no extra round scan, no second
  sweep),
* closing-line rule inherited unchanged: Stats Insider keeps serving the
  LAST PRE-GAME quote after tip-off, so a differing quote is always a
  later pre-game line and the newest stamp wins for every match.

SI model semantics
------------------
``PythagHome`` is the model win probability for the HOME side in the SAME
sense as the moneyline target:

* NBA: ``PythagDraw`` is 0, so ``PythagHome`` is the win probability.
* NHL: there is no ``PythagDraw``; ``RegularTimeDraw`` is the 60-minute
  draw rate, while ``PythagHome``/``PythagAway`` already include overtime
  and the shootout (they sum to ~1.0), i.e. the moneyline probability.

The stored column is ``si_p_home`` = ``PythagHome`` normalized by
``PythagHome + PythagAway``. Normalization is a no-op when the pair sums
to 1 (the common case) and keeps a malformed pair inside [0, 1] instead
of leaking it into the evaluation.

Vintage stamps
--------------
Each row carries both stamps from its single capture:

* ``tab_last_updated`` -- the book's own stamp for the MARKET quote
  (the closing-line clock; the merge keeps the newest),
* ``si_last_updated`` -- ``PreData.LastUpdated``, the SI MODEL vintage
  (kept alongside so a reviewer can see the model's age),
* ``fetched_utc`` -- when this ingestion captured the row.

Merge rule (same as ``merge_keep_newest``): the book stamp decides first
for the market series and the capture time breaks ties, so a replayed run
from a stale clone can never regress a row that already holds the closing
line. The SI model travels with its row: a row is replaced only when the
incoming capture is at least as recent as the stored one by the same
(book-stamp, capture-time) ordering, so the closing MODEL odds arrive in
the same ingestion as the closing MARKET odds.

Guardrails (enforced, not documented-and-hoped):
* market: TAB decimals only, proportional de-vig, overround gate
  [1.0, 1.10] -- the same gate as ``market_rundown.de_vig`` /
  ``market_offset.de_vig``. A placeholder pair never reaches the model.
* SI model: ``PreData`` Pythag fields only. ``novig``, FanDuel and every
  other book are never read for either series.
* rows without a usable TAB quote stay NaN for the market series (never a
  filled-in 50%); rows without finite Pythag stay NaN for the SI series.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://levy-edge.statsinsider.com.au"
ROOT = Path(__file__).resolve().parent

#: Overround gate shared with the production de-vig paths.
MIN_OVERROUND = 1.000
MAX_OVERROUND = 1.100

SPORTS = ("nba", "nhl")
_SPORT_PARAM = {"nba": "NBA", "nhl": "NHL"}

TIMEOUT = 20.0
WORKERS = 8


# ---------------------------------------------------------------------------
# Single-match fetch: one GET, both series
# ---------------------------------------------------------------------------

def _get(url: str, tries: int = 2, timeout: float = TIMEOUT):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0",
                              "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception:  # noqa: BLE001 - unreachable feed prices nothing
            if attempt == tries - 1:
                return None
            time.sleep(0.5 + attempt)
    return None


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _book_blob(payload: dict, name: str) -> dict:
    bd = payload.get("BettingData") or {}
    b = bd.get(name) if isinstance(bd, dict) else None
    if isinstance(b, str):
        try:
            b = json.loads(b.replace("'", '"'))
        except Exception:  # noqa: BLE001
            return {}
    return b if isinstance(b, dict) else {}


def si_model_prob(pre: dict) -> float | None:
    """SI model home-win probability from a ``PreData`` block, or None."""
    if not isinstance(pre, dict):
        return None
    h = _num(pre.get("PythagHome"))
    a = _num(pre.get("PythagAway"))
    if h is None or a is None:
        return None
    s = h + a
    if not np.isfinite(s) or s <= 0:
        return None
    p = h / s
    if not np.isfinite(p) or p <= 0 or p >= 1:
        # A 0/1 Pythag is a placeholder, not a probability.
        if p in (0.0, 1.0):
            return None
        return None
    return float(p)


def fetch_one(match_id: str, sport: str) -> dict | None:
    """One ``/pre`` GET capturing the market quote AND the SI model prob.

    Returns the history row, or None when the payload is unreachable or
    carries no usable identity. A missing book quote or a missing model
    prob yields NaN for THAT series only -- the row is still stored so the
    other series is not lost.
    """
    sparam = _SPORT_PARAM[sport]
    p = _get(f"{BASE}/pre/{match_id}?Sport={sparam}"
             f"&best_bets=true&bookmakers=novig,tab")
    if not p:
        return None
    md = p.get("MatchData") or {}
    mid = md.get("SIMatchID") or match_id

    def team(key):
        t = md.get(key)
        if isinstance(t, dict):
            return t.get("Abv") or t.get("DisplayName")
        return t

    tab = _book_blob(p, "tab")
    pre = p.get("PreData") or {}
    rec = {
        "match_id": mid,
        "date": md.get("Date"),
        "home": team("HomeTeam"),
        "away": team("AwayTeam"),
        "home_score": md.get("HomeScore"),
        "away_score": md.get("AwayScore"),
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        # Market series (TAB only -- guardrail).
        "tab_homeodds": _num(tab.get("HomeOdds")),
        "tab_awayodds": _num(tab.get("AwayOdds")),
        "tab_last_updated": tab.get("LastUpdated"),
        # SI model series (PreData Pythag only -- guardrail).
        "si_p_home": si_model_prob(pre) if isinstance(pre, dict) else None,
        "si_pred_home": _num(pre.get("PredHomeScore")) if isinstance(pre, dict) else None,
        "si_pred_away": _num(pre.get("PredAwayScore")) if isinstance(pre, dict) else None,
        "si_last_updated": pre.get("LastUpdated") if isinstance(pre, dict) else None,
    }
    if not rec["match_id"] or not rec["home"] or not rec["away"]:
        return None
    return rec


# ---------------------------------------------------------------------------
# History I/O: the same base-state file the production pulls maintain
# ---------------------------------------------------------------------------

def history_path(sport: str) -> Path:
    return ROOT / f"{sport}-backend" / "data_delivery" / f"{sport}_odds_history.csv"


def si_history_path(sport: str) -> Path:
    """Sidecar carrying the SI model series next to the production history."""
    return (ROOT / f"{sport}-backend" / "data_delivery"
            / f"{sport}_odds_si_model.csv")


def merge_keep_newest(base: pd.DataFrame, new: pd.DataFrame):
    """Overlay ``new`` on ``base``; a stale capture never wins.

    Ordering is the production rule: the book's own stamp first
    (``tab_last_updated``), the capture time (``fetched_utc``) second.
    The SI model travels with its row, so the closing model odds land in
    the same ingestion as the closing market odds.
    """
    if not len(new):
        return base, 0, 0
    new = new.copy()
    new["match_id"] = new["match_id"].astype(str)
    if not len(base) or "match_id" not in base:
        return new.reset_index(drop=True), len(new), 0
    base = base.copy()
    base["match_id"] = base["match_id"].astype(str)
    for col in ("tab_last_updated", "fetched_utc"):
        for frame in (base, new):
            if col not in frame.columns:
                frame[col] = pd.NaT
    b_lu = pd.to_datetime(base["tab_last_updated"], errors="coerce", utc=True)
    b_fu = pd.to_datetime(base["fetched_utc"], errors="coerce", utc=True)
    n_lu = pd.to_datetime(new["tab_last_updated"], errors="coerce", utc=True)
    n_fu = pd.to_datetime(new["fetched_utc"], errors="coerce", utc=True)
    prior = dict(zip(base["match_id"], zip(b_lu, b_fu)))
    keep = []
    for i, mid in enumerate(new["match_id"]):
        cur = (n_lu.iloc[i], n_fu.iloc[i])
        prv = prior.get(mid)
        if prv is None:
            keep.append(True)
            continue
        # Incoming wins ties or newer; a strictly older capture loses.
        keep.append(not (
            pd.notna(prv[0]) and pd.notna(cur[0]) and cur[0] < prv[0]
            or (pd.isna(cur[0]) and pd.notna(prv[0]))
            or ((cur[0] == prv[0] or (pd.isna(cur[0]) and pd.isna(prv[0])))
                and pd.notna(prv[1]) and pd.notna(cur[1]) and cur[1] < prv[1])))
    new_kept = new[keep]
    added = int((~new_kept["match_id"].isin(base["match_id"])).sum())
    updated = int(len(new_kept) - added)
    merged = pd.concat([base[~base["match_id"].isin(new_kept["match_id"])],
                        new_kept], ignore_index=True)
    if "date" in merged:
        merged = merged.sort_values("date", kind="stable")
    return merged.reset_index(drop=True), added, updated


def de_vig(home_odds, away_odds):
    """Proportional TAB de-vig; NaN where the quote fails the gate."""
    h = np.asarray(home_odds, dtype=float)
    a = np.asarray(away_odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ih, ia = 1.0 / h, 1.0 / a
        ov = ih + ia
    ok = (np.isfinite(ih) & np.isfinite(ia) & (h > 1.0) & (a > 1.0)
          & (ov >= MIN_OVERROUND) & (ov <= MAX_OVERROUND))
    ph = np.where(ok, ih / np.where(ok, ov, np.nan), np.nan)
    if np.ndim(home_odds) == 0:
        return float(ph)
    return ph


def attach_si_and_market(game_df: pd.DataFrame, sport: str,
                         history: pd.DataFrame | None = None,
                         date_col: str = "gameday") -> tuple[pd.DataFrame, dict]:
    """Attach ``market_p_home`` (TAB de-vig) and ``si_p_home`` (SI model).

    Same join contract as the production attach paths: the tip-off instant
    (Eastern date + team pair), ambiguity refused (a game with two
    candidate prices, or a price claiming two games, is dropped -- never
    resolved by a tiebreak), market overround gate [1.0, 1.10], SI prob
    gated only to (0, 1). Unpriced rows stay NaN -- never a filled-in 50%.
    """
    from zoneinfo import ZoneInfo

    if history is None:
        src = si_history_path(sport)
        if not src.exists():
            # Fall back to the production history's match list: it carries
            # the market series but no SI column, so SI stays NaN until the
            # combined ingestion runs on Kaggle.
            src = history_path(sport)
        history = pd.read_csv(src) if src.exists() else pd.DataFrame()
    si = history.copy()
    cov = {"market": 0.0, "si": 0.0, "both": 0.0, "n": int(len(game_df))}
    if not len(si):
        out = game_df.copy()
        out["market_p_home"] = np.nan
        out["si_p_home"] = np.nan
        return out, cov

    tip = pd.to_datetime(si.get("date"), errors="coerce", utc=True)
    si["_et"] = tip.dt.tz_convert(ZoneInfo("America/New_York")).dt.normalize().dt.tz_localize(None)
    if sport == "nhl":
        # SI writes LA/NJ/SJ/TB; the model board writes LAK/NJD/SJS/TBL.
        alias = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL"}
        si["home"] = si["home"].replace(alias)
        si["away"] = si["away"].replace(alias)
    si = si[si["_et"].notna()].copy()
    # Market series: TAB only, gated exactly like production.
    si["market_p_home"] = de_vig(
        pd.to_numeric(si.get("tab_homeodds"), errors="coerce"),
        pd.to_numeric(si.get("tab_awayodds"), errors="coerce"))
    # SI series: finite Pythag inside (0, 1) only.
    si["si_p_home"] = pd.to_numeric(si.get("si_p_home"), errors="coerce")
    si.loc[~si["si_p_home"].between(0, 1, inclusive="neither"), "si_p_home"] = np.nan
    # Closing-line vintage: newest book stamp wins per match (production rule).
    si["_lu"] = pd.to_datetime(si.get("tab_last_updated"), errors="coerce", utc=True)
    si["_fu"] = pd.to_datetime(si.get("fetched_utc"), errors="coerce", utc=True)
    si = si.sort_values(["_lu", "_fu"]).drop_duplicates("match_id", keep="last")

    g = game_df.copy()
    g["_d"] = pd.to_datetime(g[date_col]).dt.normalize()
    key = ["away_team", "home_team", "_d"]
    right = si[["away", "home", "_et", "market_p_home", "si_p_home",
                "tab_homeodds", "tab_awayodds"]].rename(
        columns={"away": "away_team", "home": "home_team", "_et": "_d"})
    cand = g[key + ["game_id"]].merge(right, on=key, how="inner")
    per_game = cand.groupby("game_id").size()
    per_price = cand.groupby(["away_team", "home_team", "_d"]).size()
    bad_games = set(per_game[per_game > 1].index)
    bad_keys = set(per_price[per_price > 1].index)
    cand = cand[~cand.game_id.isin(bad_games)]
    cand = cand[[not (a, h, d) in bad_keys
                 for a, h, d in zip(cand.away_team, cand.home_team, cand._d)]]
    price = (cand.reindex(columns=["game_id", "market_p_home", "si_p_home",
                                   "tab_homeodds", "tab_awayodds"])
             .dropna(subset=["game_id"]).drop_duplicates("game_id"))
    out = g.merge(price, on="game_id", how="left").drop(columns=["_d"])
    cov = {"market": float(out["market_p_home"].notna().mean()) if len(out) else 0.0,
           "si": float(out["si_p_home"].notna().mean()) if len(out) else 0.0,
           "both": float((out["market_p_home"].notna()
                          & out["si_p_home"].notna()).mean()) if len(out) else 0.0,
           "n": int(len(out)),
           "ambiguous_games": int(len(bad_games)),
           "ambiguous_prices": int(len(bad_keys))}
    return out, cov


def refresh_from_base(sport: str, max_fetch: int = 20000,
                      workers: int = 20) -> dict:
    """Fill the SI sidecar for every match id the production history knows.

    The Kaggle path: clone the repo (the committed ``*_odds_history.csv``
    travels with it), fetch one ``/pre`` per match id missing from the
    sidecar, and merge keep-newest. One GET per match captures BOTH series,
    so the closing model odds land in the same ingestion as production's
    closing market odds. Resumable: re-running heals only the missing ids.
    """
    if sport not in SPORTS:
        raise SystemExit(f"unknown sport {sport!r}")
    base_p = history_path(sport)
    if not base_p.exists():
        raise SystemExit(f"production history not found: {base_p}")
    base = pd.read_csv(base_p)
    mid_col = "match_id" if "match_id" in base.columns else None
    if mid_col is None:
        raise SystemExit(f"{base_p} has no match_id column")
    side_p = si_history_path(sport)
    side = pd.read_csv(side_p) if side_p.exists() else pd.DataFrame()
    known = set(side["match_id"].astype(str)) if len(side) and "match_id" in side else set()
    targets = [m for m in base[mid_col].astype(str).unique().tolist()
               if m not in known][:max_fetch]
    summary = {"sport": sport, "base_rows": int(len(base)),
               "side_rows": int(len(side)), "targets": int(len(targets)),
               "fetched": 0, "kept": 0, "added": 0, "updated": 0}
    if not targets:
        summary["side_rows"] = int(len(side))
        return summary
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(lambda m: fetch_one(m, sport), targets):
            if rec:
                rows.append(rec)
    summary["fetched"] = int(len(rows))
    if rows:
        merged, added, updated = merge_keep_newest(side, pd.DataFrame(rows))
        side_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = side_p.with_suffix(side_p.suffix + ".tmp")
        merged.to_csv(tmp, index=False)
        os.replace(tmp, side_p)
        summary["added"] = int(added)
        summary["updated"] = int(updated)
        summary["side_rows"] = int(len(merged))
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True, choices=SPORTS)
    ap.add_argument("--max-fetch", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args(argv)
    print(refresh_from_base(args.sport, args.max_fetch, args.workers),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
