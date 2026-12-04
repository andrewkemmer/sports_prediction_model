"""Attach the Stats Insider model series to both moneyline price histories.

Enriches, in place, the two production base-state files::

    nhl-backend/data_delivery/nhl_odds_history.csv
    nba-backend/data_delivery/nba_odds_history.csv

with the SI model columns the clean F0 offset needs — ``si_p_home`` above all —
plus the raw Pythag pair, the regular-time triple (NHL), the predicted score
lines and both stamps. It also fills ``home_score``/``away_score`` from the
SI payload for completed games, because both files ship those columns empty.

No price repull is required. The SI match id is derivable from columns both
files already carry at 100% coverage::

    {SPORT}_{season}_{round}_{home}_{away}

which reproduces the stored id on 4,328/4,328 NHL ``mid`` values and on
5,596/5,596 NBA ``match_id`` values, and resolves for the 347 NHL rows that
have no stored id (the forward slates). ``SIMatchID`` is null in every
payload, so the derived string is also the only id the endpoint accepts.

Every response is cached under ``si_abc_out/si_cache/``, so the script is
resumable: a second run only fetches what is still missing, and ``--budget``
lets a long pull be split across invocations without losing work.

    python si_enhance.py --dry-run --limit 25       # sample, no write
    python si_enhance.py --workers 8 --budget 240   # one 4-minute chunk
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = "https://levy-edge.statsinsider.com.au"
CACHE = ROOT / "si_abc_out" / "si_cache"
SPORT_PARAM = {"nhl": "NHL", "nba": "NBA"}

SI_COLS = [
    "si_mid", "si_status", "si_p_home",
    "si_pythag_home", "si_pythag_away", "si_pythag_draw",
    "si_rt_home", "si_rt_draw", "si_rt_away",
    "si_pred_home", "si_pred_away", "si_pred_margin", "si_pred_total",
    "si_last_updated", "si_fetched_utc",
]


def history_path(sport: str) -> Path:
    return ROOT / f"{sport}-backend" / "data_delivery" / f"{sport}_odds_history.csv"


def derive_mid(row, sport: str) -> str | None:
    """``{SPORT}_{season}_{round}_{home}_{away}`` — the id SI itself uses."""
    try:
        return (f"{SPORT_PARAM[sport]}_{int(float(row['season']))}_"
                f"{int(float(row['round']))}_{row['home']}_{row['away']}")
    except (TypeError, ValueError, KeyError):
        return None


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _fmt(v) -> str:
    """String cell, matching the files' own formatting (no float noise)."""
    f = _num(v)
    if f is None:
        return ""
    return f"{f:.10g}"


def _get(url: str, timeout: float = 20.0, tries: int = 3) -> dict:
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.loads(f.read())
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return {"__status__": e.code}
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(0.5 * (i + 1))
    return {"__status__": f"err:{type(last).__name__}"}


def _live_scores(live: dict) -> tuple[str, str, str]:
    """Completed-game score from ``LiveData``; blanks unless the game is over."""
    if not isinstance(live, dict) or live.get("error"):
        return "", "", ""
    h = _num(live.get("homeScore"))
    a = _num(live.get("awayScore"))
    if h is None or a is None:
        return "", "", ""
    status = str(live.get("matchStatus") or live.get("status") or
                 (live.get("clock") if isinstance(live.get("clock"), str) else "") or "")
    return _fmt(h), _fmt(a), status[:40]


def fetch_one(mid: str, sport: str) -> dict:
    """One ``/pre`` GET, flattened to the columns this script stores."""
    now = datetime.now(timezone.utc).isoformat()
    p = _get(f"{BASE}/pre/{mid}?Sport={SPORT_PARAM[sport]}&bookmakers=tab")
    if "__status__" in p:
        return {"si_mid": mid, "si_status": str(p["__status__"]), "si_fetched_utc": now}

    pre = p.get("PreData") or {}
    live = p.get("LiveData") or {}
    ph, pa = _num(pre.get("PythagHome")), _num(pre.get("PythagAway"))
    p_home = ""
    if ph is not None and pa is not None and ph + pa > 0:
        q = ph / (ph + pa)
        p_home = _fmt(q) if 0.0 < q < 1.0 else ""     # a 0/1 Pythag is a placeholder
    h_score, a_score, live_status = _live_scores(live)
    rec = {
        "si_mid": mid,
        "si_status": "ok" if p_home else "no_pythag",
        "si_p_home": p_home,
        "si_pythag_home": _fmt(ph),
        "si_pythag_away": _fmt(pa),
        "si_pythag_draw": _fmt(pre.get("PythagDraw")),
        "si_rt_home": _fmt(pre.get("RegularTimeHomeWin")),
        "si_rt_draw": _fmt(pre.get("RegularTimeDraw")),
        "si_rt_away": _fmt(pre.get("RegularTimeAwayWin")),
        "si_pred_home": _fmt(pre.get("PredHomeScore")),
        "si_pred_away": _fmt(pre.get("PredAwayScore")),
        "si_pred_margin": _fmt(pre.get("PredMargin")),
        "si_pred_total": _fmt(pre.get("PredTotal")),
        "si_last_updated": str(pre.get("LastUpdated") or "")[:32],
        "si_fetched_utc": now,
        "_home_score": h_score,
        "_away_score": a_score,
        "_live_status": live_status,
    }
    return rec


def _cache_file(sport: str, mid: str) -> Path:
    return CACHE / sport / f"{mid}.json"


def _cached(sport: str, mid: str) -> dict | None:
    f = _cache_file(sport, mid)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def _store(sport: str, mid: str, rec: dict) -> None:
    f = _cache_file(sport, mid)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, f)


def _score_guard(row, cutoff: datetime) -> bool:
    """Only trust a live score once the game's start is well in the past."""
    ts = pd.to_datetime(row.get("date"), errors="coerce", utc=True)
    return bool(pd.notna(ts)) and ts.to_pydatetime() < cutoff


def enhance(sport: str, *, limit: int | None, workers: int, budget: float,
            dry_run: bool) -> dict:
    path = history_path(sport)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in SI_COLS:
        if c not in df.columns:
            df[c] = ""
    for c in ("home_score", "away_score"):
        if c not in df.columns:
            df[c] = ""

    todo = []
    for idx, row in df.iterrows():
        mid = row.get("si_mid") or derive_mid(row, sport)
        if not mid:
            df.at[idx, "si_status"] = "no_id"
            continue
        df.at[idx, "si_mid"] = mid
        if _cached(sport, mid) is None:
            todo.append((idx, mid))
    if limit:
        todo = todo[:limit]

    start = time.time()
    done = failed = 0
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(fetch_one, mid, sport): (idx, mid)
                       for idx, mid in todo}
            for fut in futures:
                idx, mid = futures[fut]
                if time.time() - start > budget:
                    break
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001
                    rec = {"si_mid": mid, "si_status": f"err:{type(e).__name__}",
                           "si_fetched_utc": datetime.now(timezone.utc).isoformat()}
                _store(sport, mid, rec)
                done += 1
                if rec.get("si_status") not in ("ok",):
                    failed += 1

    cutoff = datetime.now(timezone.utc) - timedelta(hours=6)
    filled_scores = 0
    for idx, row in df.iterrows():
        mid = row.get("si_mid") or derive_mid(row, sport)
        rec = _cached(sport, mid) if mid else None
        if not rec:
            continue
        for c in SI_COLS:
            if c in rec:
                df.at[idx, c] = str(rec.get(c, ""))
        if _score_guard(row, cutoff):
            h, a = rec.get("_home_score", ""), rec.get("_away_score", "")
            if h and a:
                if not df.at[idx, "home_score"]:
                    df.at[idx, "home_score"] = h
                    filled_scores += 1
                if not df.at[idx, "away_score"]:
                    df.at[idx, "away_score"] = a

    summary = {
        "sport": sport,
        "rows": int(len(df)),
        "fetched_now": done,
        "remaining": max(0, len([1 for _, r in df.iterrows()
                                 if (_cached(sport, r.get("si_mid") or derive_mid(r, sport) or "")
                                     is None)])),
        "si_p_home": int((df["si_p_home"] != "").sum()),
        "scores_filled": filled_scores,
        "scores_present": int((df["home_score"] != "").sum()),
        "elapsed_s": round(time.time() - start, 1),
        "written": False,
    }
    if not dry_run:
        tmp = path.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
        summary["written"] = True
        summary["si_p_home_pct"] = round(100 * summary["si_p_home"] / max(1, len(df)), 2)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", default="both", choices=("both", "nhl", "nba"))
    ap.add_argument("--limit", type=int, default=None,
                    help="fetch at most N uncached rows per sport (sample runs)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=240.0,
                    help="seconds of fetching before saving what is done")
    ap.add_argument("--dry-run", action="store_true", help="fetch but do not write")
    args = ap.parse_args()

    sports = ("nhl", "nba") if args.sport == "both" else (args.sport,)
    for sport in sports:
        s = enhance(sport, limit=args.limit, workers=args.workers,
                    budget=args.budget, dry_run=args.dry_run)
        print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
