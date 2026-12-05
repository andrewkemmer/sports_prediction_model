"""Stats Insider single-ingestion pull: market odds + SI model win probability.

Structurally mirrors the production odds pulls
(``nba-backend/backend/odds_history.py`` /
``nhl-backend/backend/odds_history.py``) so the two series share one
vintage per game:

* one GET per match to ``/pre/{match_id}`` with ``bookmakers=tab`` --
  TAB is the only book requested, so no other price is even on the wire
  (the production pulls ask for ``novig,tab``; the extra book is never
  read here and is not asked for),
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
of leaking it into the evaluation. Verified against the live feed: NBA
``PythagHome + PythagAway == 1.000000`` (``PythagDraw`` is 0), NHL sums to
0.99984 with ``RegularTimeDraw`` reported separately, i.e. the pair is the
post-overtime moneyline the same way ``tab``'s ``HomeOdds``/``AwayOdds``
are.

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
(book-stamp, capture-time) ordering.

Closing the model series
------------------------
Storing both series in one row is not by itself enough to get the CLOSING
model odds: a sidecar that only ever fills missing match ids would freeze
the model probability at its first capture. ``_refresh_targets`` therefore
treats the production history as the clock -- an id is re-fetched when the
sidecar has no row, when its stored ``si_p_home`` is unusable, or when the
production market stamp (``tab_last_updated``) has advanced past the stamp
captured with the model row. The ingestion that picks up the closing TAB
quote picks up the closing model probability in the same pass.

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
             f"&best_bets=true&bookmakers=tab")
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
    left = base[~base["match_id"].isin(new_kept["match_id"])].copy()
    right = new_kept.copy()
    union = list(dict.fromkeys(list(base.columns) + list(new_kept.columns)))
    # A column that is all-NA on one side used to be left out of the concat's
    # dtype inference; pandas 2 warns that this stops (the 2026-12-04 NBA run
    # logged it from here on every refresh) and pandas 3 keeps whichever
    # dtype it lands on. Settle the dtype first, on the side that holds
    # values, so an integer id column stays an integer instead of becoming a
    # float the next reader writes back as "2026.0".
    for col in union:
        if col not in left.columns or col not in right.columns:
            continue
        left_na = bool(left[col].isna().all())
        right_na = bool(right[col].isna().all())
        if left_na == right_na:
            continue
        target = right[col].dtype if left_na else left[col].dtype
        try:
            if left_na:
                left[col] = left[col].astype(target)
            else:
                right[col] = right[col].astype(target)
        except (TypeError, ValueError):
            # No shared dtype that can hold both: object, as pandas 2 chose.
            left[col] = left[col].astype(object)
            right[col] = right[col].astype(object)
    if not len(right) or not len(left):
        merged = (right if not len(left) else left).reindex(columns=union)
    else:
        merged = pd.concat([left, right], ignore_index=True).reindex(
            columns=union)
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
    # The fit frame arrives with the production Phase-5 ``market_p_home``
    # already on it (and a re-attach can carry ``si_p_home``). Leaving either
    # in place suffixes the price block to _x/_y and the coverage read below
    # raises KeyError -- the 2026-12-04 NHL run logged "attach failed" and
    # fitted clean F0 at b_SI=0 for the whole run because of exactly that.
    # The sidecar's closing quote is the one that must win here.
    g = g.drop(columns=[c for c in ("market_p_home", "si_p_home")
                        if c in g.columns])
    # ``gameday`` is a naive date in production but a tz-aware stamp from the
    # history files; the SI side is normalised to naive ET, so a tz-aware
    # input must drop its offset or the merge refuses on the key dtype.
    # The side normalises to naive ET, so a tz-aware input is expressed in ET
    # first, then stripped -- dropping the offset instead would shift a UTC
    # midnight stamp onto the previous day and silently miss every row.
    _gd = pd.to_datetime(g[date_col], errors="coerce")
    if getattr(_gd.dt, "tz", None) is not None:
        _gd = _gd.dt.tz_convert(ZoneInfo("America/New_York")).dt.tz_localize(None)
    g["_d"] = _gd.dt.normalize()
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


def _refresh_targets(base: pd.DataFrame, side: pd.DataFrame,
                     max_fetch: int) -> list[str]:
    """Ids whose stored snapshot is missing, unusable, or behind the market.

    The production history is the clock: its per-match ``tab_last_updated``
    is the market series' vintage.  An id is re-fetched when the sidecar
    has no row for it, when the stored ``si_p_home`` is unusable, or when
    the production stamp has advanced past the stamp captured with the
    model row -- which is what carries the closing MODEL odds in the same
    ingestion as the closing MARKET odds instead of freezing at the first
    capture of a freshly listed game.
    """
    b = base.copy()
    b["match_id"] = b["match_id"].astype(str)
    b["_lu"] = pd.to_datetime(b.get("tab_last_updated"), errors="coerce",
                              utc=True)
    b = b.sort_values("_lu", na_position="first").drop_duplicates(
        "match_id", keep="last")
    stamps: dict[str, tuple] = {}
    if len(side) and "match_id" in side.columns:
        s = side.copy()
        s["match_id"] = s["match_id"].astype(str)
        s["_lu"] = pd.to_datetime(s.get("tab_last_updated"), errors="coerce",
                                  utc=True)
        s["_ok"] = pd.to_numeric(s.get("si_p_home"), errors="coerce").between(
            0, 1, inclusive="neither")
        for mid, grp in s.groupby("match_id", sort=False):
            stamps[mid] = (grp["_lu"].max(), bool(grp["_ok"].any()))
    out: list[str] = []
    for mid, lu in zip(b["match_id"], b["_lu"]):
        prev = stamps.get(mid)
        if prev is None or not prev[1]:
            out.append(mid)          # absent, or captured without a model p
        elif pd.notna(lu) and (pd.isna(prev[0]) or lu > prev[0]):
            out.append(mid)          # market line moved: follow it to closing
    return out[:max_fetch]


def refresh_from_base(sport: str, max_fetch: int = 20000,
                      workers: int = 20) -> dict:
    """Bring the SI sidecar level with the production history's market clock.

    The Kaggle path: clone the repo (the committed ``*_odds_history.csv``
    travels with it), fetch one ``/pre`` per id that is missing, model-less
    or behind the production line, and merge keep-newest. One GET per match
    captures BOTH series, so the closing model odds land in the same
    ingestion as production's closing market odds. Resumable: re-running
    heals only what is behind, so a mid-week run and a closing re-run are
    the same command.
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
    clock = pd.DataFrame({"match_id": base[mid_col].astype(str)})
    clock["tab_last_updated"] = base.get(
        "tab_last_updated", pd.Series(pd.NaT, index=base.index))
    targets = _refresh_targets(clock, side, max_fetch)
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


def sync_from_sidecar(sport: str) -> dict:
    """Materialise the sidecar's SI series onto the production history file.

    The sidecar is the store a run maintains; the history file carries the
    same series beside its prices so the price base-state and the model
    series travel together. A price refresh appends rows with the SI columns
    blank, so this refills them from the sidecar -- no network. A row whose
    id is not in the sidecar keeps whatever it already had, and a closing
    line that moved is followed (the sidecar is keep-newest).
    """
    base_p = history_path(sport)
    side_p = si_history_path(sport)
    out = {"sport": sport, "rows": 0, "updated": 0, "new": 0, "missing": 0}
    if not base_p.exists() or not side_p.exists():
        return out
    d = pd.read_csv(base_p, dtype=str, keep_default_na=False)
    s = pd.read_csv(side_p)
    s["match_id"] = s["match_id"].astype(str)
    s["_fu"] = pd.to_datetime(s.get("fetched_utc"), errors="coerce", utc=True)
    s = s.sort_values("_fu").drop_duplicates("match_id", keep="last")
    cols = [c for c in ("si_p_home", "si_pred_home", "si_pred_away",
                        "si_last_updated", "si_fetched_utc") if c in s.columns]
    if not cols:
        return out
    lut = {mid: rec for mid, rec in s.set_index("match_id")[cols].iterrows()}
    sp = _SPORT_PARAM[sport]
    for c in ["si_mid", *cols]:
        if c not in d.columns:
            d[c] = ""
    changed = 0
    for i, row in d.iterrows():
        mid = str(row.get("si_mid") or "")
        if not mid:
            try:
                mid = (f"{sp}_{int(float(row['season']))}_{int(float(row['round']))}"
                       f"_{row['home']}_{row['away']}")
            except (KeyError, TypeError, ValueError):
                out["missing"] += 1
                continue
            d.at[i, "si_mid"] = mid
        rec = lut.get(mid)
        if rec is None:
            out["missing"] += 1
            continue
        for c in cols:
            v = rec.get(c, "")
            if v is None or (isinstance(v, float) and v != v):
                continue
            if isinstance(v, float):
                v = f"{v:.10g}"
            v = str(v)
            if v and str(row.get(c, "")) != v:
                if str(row.get(c, "")) == "":
                    out["new"] += 1
                changed += 1
                d.at[i, c] = v
    out["rows"] = int(len(d))
    out["updated"] = changed
    if changed:
        tmp = base_p.with_suffix(".csv.tmp")
        d.to_csv(tmp, index=False)
        os.replace(tmp, base_p)
    return out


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
