"""
Statcast data ingestion.

Pulls raw pitch-by-pitch data via pybaseball, normalizes columns for schema
drift, downcasts for memory, and saves to Parquet on disk.

No feature engineering — this module's only job is to produce a clean
``pitches.parquet`` file.

Usage:
    from ingestion import pull_statcast
    pull_statcast("2026-08-01", "2026-08-20", out_path="pitches.parquet")
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Statcast column schema ──────────────────────────────────────────────────

STATCAST_COLS = [
    "game_date", "game_pk", "game_type", "home_team", "away_team",
    "inning", "inning_topbot", "outs_when_up", "balls", "strikes",
    "on_1b", "on_2b", "on_3b",
    "at_bat_number", "pitch_number", "pitcher", "batter",
    "p_throws", "stand",
    "pitch_type", "release_speed", "release_pos_x", "release_pos_z",
    "player_name",
    "description", "events",
    "spin_rate", "spin_axis",
    "release_spin_rate", "release_extension",
    "plate_x", "plate_z",
    "zone", "pfx_x", "pfx_z",
    "hit_distance_sc", "launch_speed", "launch_angle",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "woba_value", "babip_value", "iso_value",
    "barrel", "hard_contact", "launch_speed_angle",
    "home_score", "away_score", "post_home_score", "post_away_score",
    "delta_home_win_exp", "delta_run_exp",
]

COLUMN_ALIASES = {
    "barrel_pct": "barrel", "is_barrel": "barrel",
    "hardhit": "hard_contact", "hard_hit": "hard_contact",
    "exit_velocity": "launch_speed", "exit_velo": "launch_speed",
    "la": "launch_angle",
    "xwoba": "estimated_woba_using_speedangle",
    "xwOBA": "estimated_woba_using_speedangle",
    "xba": "estimated_ba_using_speedangle",
    "pitcher_name": "player_name",
    "event": "events",
}

UNUSED_COLS = [
    "fielder_2", "fielder_3", "fielder_4", "fielder_5",
    "fielder_6", "fielder_7", "fielder_8", "fielder_9",
    "if_fielding_alignment", "of_fielding_alignment",
    "event", "type",
]


# ── Public API ──────────────────────────────────────────────────────────────

_REGULAR_SEASON_CORE_MONTHS = {4, 5, 6, 7, 8, 9}

# A transient network/parse failure (e.g. http.client.IncompleteRead, a
# Savant CSV tokenizing hiccup) retries with backoff before it may be judged
# empty. The 08-28 Statcast chunk failure came back EMPTY after a single
# IncompleteRead, silently dropping ~800 games from the decided frame.
CHUNK_RETRIES = 3           # attempts per chunk (1 initial + 2 retries)
CHUNK_RETRY_BASE_MS = 1000   # first backoff; each retry doubles this


def _is_past_dated_core_season_chunk(chunk_start: date, chunk_end: date) -> bool:
    """True when the chunk is (a) entirely past-dated — at least one completed
    game could exist — AND (b) its midpoint falls in April–September core
    regular-season months. This is the dangerous case: data silently went
    missing for real games.

    Future-dated chunks (chunk_start >= today) and offseason-nape chunks are
    exempt: no completed games can exist there, so emptiness is expected.
    """
    if chunk_start >= date.today():
        return False
    mid = chunk_start + (chunk_end - chunk_start) / 2
    return mid.month in _REGULAR_SEASON_CORE_MONTHS


#: Fully gameless MLB windows (verified 2026-09-30 against the season
#: calendars 2024-2026 and the official schedule windows the pipeline
#: itself pulls: the StatsAPI schedule queries return 0 games in the same
#: spans). The 2026-09-29 full-history re-pull burned 3 retries + backoff
#: on each of these before reporting them as possible data loss; they are
#: provably empty, so the pull skips them BEFORE the first attempt. Kept
#: as explicit date ranges — a silent "month in {12, 1, 2}" rule would
#: also skip early-March openers' neighborhoods and late-October
#: postseason, which DO carry games.
_KNOWN_GAMELESS_WINDOWS: tuple[tuple[date, date], ...] = (
    (date(2024, 1, 1), date(2024, 2, 29)),
    (date(2024, 12, 26), date(2025, 2, 23)),
    (date(2025, 12, 21), date(2026, 2, 18)),
)


def _is_known_gameless_window(chunk_start: date, chunk_end: date) -> bool:
    """True when the chunk sits inside a span with zero MLB games in every
    covered season (deep offseason). Skipping these is the quiet sibling
    of the pipeline's own 'gameless window' weather/coverage skips — the
    pull layer just never had one."""
    return any(chunk_start >= ws and chunk_end <= we
               for ws, we in _KNOWN_GAMELESS_WINDOWS)


def _report_exhausted_chunk(chunk_start: date, chunk_end: date, reason: str) -> None:
    """Emit EXACTLY ONE terminal line for a chunk that exhausted its retries.

    Every abandoned chunk must leave a trace. The 2026-09-26 production run
    quietly dropped three chunks (2024-01-01→2024-02-29,
    2024-12-26→2025-02-23, 2025-12-21→2026-02-18): three pairs of
    "↻ retrying" lines appeared, then the next chunk started, with
    nothing ever saying the give-up was terminal. The data loss itself was
    benign (all three were offseason windows with zero games) but the log was
    indistinguishable from a run that recovered — a reviewer cannot tell an
    abandoned chunk from a recovered one, which is the one question this
    guard exists to answer.

    The old helper only warned for April–September midpoints, but that
    branch was UNREACHABLE: _abort_on_exhausted_core_season_empty_chunk raises
    on exactly the same predicate just before it ran. Every other
    past-dated window therefore fell through both helpers and logged
    nothing at all.

    Level by risk, loudest to quietest:

    * past-dated, April–September core season → unreachable; the abort
      helper raises first.
    * KNOWN GAMELESS (deep offseason, _is_known_gameless_window) → never
      reaches here at all; the pull skips those windows before the first
      attempt, so a 2026-09-29-style retry storm (three offseason windows
      x 3 attempts + backoff on provably empty spans) cannot recur.
    * past-dated, any OTHER month → WARNING. This is the hole the 09-26 run
      fell into. Those windows are usually genuine offseason and truly empty,
      but they are NOT provably empty: October and early March carry
      postseason games and the season opener respectively, so a persistent
      empty there is possible real data loss. Warn, do not abort — aborting
      an October chunk would halt the daily run over a window that
      legitimately has no games in most years.
    * entirely future-dated → DEBUG. No completed game can exist yet
      (upcoming-slate runs include the run date in their range), so emptiness
      is expected rather than a signal.
    """
    if chunk_start >= date.today():
        logger.debug(
            "Statcast chunk %s → %s abandoned after %d attempts (%s) — "
            "entirely future-dated; no completed games can exist yet",
            chunk_start, chunk_end, CHUNK_RETRIES, reason)
        return
    mid = chunk_start + (chunk_end - chunk_start) / 2
    if mid.month in _REGULAR_SEASON_CORE_MONTHS:
        # Defensive: _abort_on_exhausted_core_season_empty_chunk should have
        # raised already. Keep the line so the gap is never silent even if
        # that guard is ever weakened.
        logger.warning(
            "Statcast chunk %s → %s abandoned after %d attempts (%s) in "
            "core regular-season months — games in this window are missing "
            "pitch data; investigate before trusting the decided frame",
            chunk_start, chunk_end, CHUNK_RETRIES, reason)
        return
    logger.warning(
        "Statcast chunk %s → %s abandoned after %d attempts (%s) — "
        "outside the Apr–Sep core, so this is usually genuine offseason "
        "(no games), but October and early-March windows DO carry "
        "postseason/opener games: if this window should have had games, the "
        "pull lost them",
        chunk_start, chunk_end, CHUNK_RETRIES, reason)


def _abort_on_exhausted_core_season_empty_chunk(
    chunk_start: date, chunk_end: date, reason: str) -> None:
    """ABORT the run when a PAST-DATED CORE-SEASON chunk stays empty after
    retry exhaustion. This is the class of silent data regression the
    project keeps getting bitten by: an IncompleteRead / parse error on one
    chunk drops real games from the decided frame and the pipeline trains on
    degraded data (08-28: ~800 games missing) anyway.

    Raises a descriptive RuntimeError so callers stop before training/push.
    ANY past-dated chunk whose midpoint falls in April–September ABORTS on a
    persistent empty, whether it died on an exception or a clean empty
    response — during the regular season there is essentially never a real
    day with zero MLB games, so a persistent empty there is data loss, not
    posting lag. Future-dated and offseason chunks remain exempt (no games).
    """
    if _is_past_dated_core_season_chunk(chunk_start, chunk_end):
        raise RuntimeError(
            f"Statcast chunk {chunk_start} → {chunk_end} came back EMPTY "
            f"after {CHUNK_RETRIES} attempts ({reason}) in core regular-season "
            f"months. Games in this window would silently drop from the "
            f"decided frame. Refusing to proceed to training. Re-run after the "
            f"transient failure clears (or set MLB_FULL_REPULL=1 for a clean "
            f"full re-pull); cannot train on this incomplete frame."
        )


def _chunked_statcast(
    start: date,
    end: date,
    chunk_days: int,
    pause_sec: float,
) -> list[pd.DataFrame]:
    """Pull Statcast in rate-limit-friendly chunks. Returns non-empty chunks.

    Verified empirically against the live Savant CSV endpoint: gt/lt bounds
    are INCLUSIVE (statcast(D, D) returns day D). Empty results for recent
    dates mean Savant hasn't posted them yet — posting lags game completion
    by hours to a day — NOT a query-semantics problem.

    A transient failure (http.client.IncompleteRead, CSV tokenizing error) or
    empty response is retried with backoff. A past-dated core-season chunk
    that is STILL empty, or still erroring, after all retries RAISES — it must
    never silently proceed to training with missing games.
    """
    from pybaseball import statcast

    chunks: list[pd.DataFrame] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        if _is_known_gameless_window(cursor, chunk_end):
            logger.info(
                "  Chunk: %s → %s — skipped: known gameless window "
                "(deep offseason; no MLB games in any covered season)",
                cursor, chunk_end)
            cursor = chunk_end + timedelta(days=1)
            continue
        logger.info("  Chunk: %s → %s", cursor, chunk_end)
        outcome: str = "ok"          # "ok" | "error" | "empty"
        last_exc: Exception | None = None
        for attempt in range(CHUNK_RETRIES):
            if attempt:
                backoff = (CHUNK_RETRY_BASE_MS * (2 ** (attempt - 1))) / 1000.0
                logger.info(
                    "    ↻ retrying %s → %s (attempt %d/%d, backoff %.1fs)",
                    cursor, chunk_end, attempt + 1, CHUNK_RETRIES, backoff,
                )
                time.sleep(backoff)
            try:
                df = statcast(str(cursor), str(chunk_end))
                if df is not None and not df.empty:
                    chunks.append(df)
                    logger.info("    → %d pitches", len(df))
                    outcome = "ok"
                    break
                # Clean/None empty response — a transient posting hiccup can
                # still clear on a later retry, so keep trying.
                outcome = "empty"
                last_exc = None
            except Exception as e:
                outcome = "error"
                last_exc = e
                logger.warning(
                    "    → Chunk %s → %s attempt %d/%d failed: %s",
                    cursor, chunk_end, attempt + 1, CHUNK_RETRIES, e,
                )
        # After the retry loop: a persistent empty on a past-dated core-season
        # chunk ABORTS the run. Any other empty is allowed (warn / debug).
        if outcome != "ok":
            reason = (f"error: {last_exc}" if outcome == "error" else "empty response")
            _abort_on_exhausted_core_season_empty_chunk(cursor, chunk_end, reason)
            _report_exhausted_chunk(cursor, chunk_end, reason)
        cursor = chunk_end + timedelta(days=1)
        if cursor <= end:
            time.sleep(pause_sec)
    return chunks


# Re-pull this many trailing days on every resume so games captured mid-game
# (partial Statcast posts) get their real finals instead of frozen scores.
REFRESH_TAIL_DAYS = 3


def _cache_bounds(path: Path) -> tuple[date | None, date | None]:
    """(earliest, latest) game_date in a cached parquet; (None, None) if
    unreadable. Both ends are needed: the max detects stale tails (the usual
    daily case), the min detects a request to extend history earlier."""
    try:
        gd = pd.read_parquet(path, columns=["game_date"])["game_date"]
        lo = pd.Timestamp(gd.min()).date() if pd.notna(gd.min()) else None
        hi = pd.Timestamp(gd.max()).date() if pd.notna(gd.max()) else None
        return lo, hi
    except Exception as e:
        logger.warning("Could not read cache date bounds from %s: %s", path, e)
        return None, None


def _merge_and_save(
    out: Path,
    inc: pd.DataFrame,
    existing_first: bool,
) -> Path:
    """Merge an increment with the existing cache, dedupe on pitch identity,
    and overwrite the file. ``existing_first`` puts cache rows before the
    increment so re-delivered rows resolve to the NEWER copy (keep=last)."""
    existing = pd.read_parquet(out)
    n_existing = len(existing)
    parts = ([existing, inc] if existing_first else [inc, existing])
    merged = pd.concat(parts, ignore_index=True)
    del existing, inc
    n_before_dedupe = len(merged)
    merged = merged.drop_duplicates(
        subset=[c for c in ("game_pk", "at_bat_number", "pitch_number")
                if c in merged.columns],
        keep="last",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out, index=False)
    logger.info(
        "Cache updated: %d pitches now (%d new vs old cache, %d overlap rows dropped) → %s",
        len(merged), max(len(merged) - n_existing, 0),
        n_before_dedupe - len(merged), out,
    )
    del merged
    return out


def pull_statcast(
    start_date: str | date,
    end_date: str | date,
    out_path: str | Path = "pitches.parquet",
    chunk_days: int = 7,
    pause_sec: float = 2.0,
    resume: bool = True,
) -> Path:
    """Pull Statcast data and save to Parquet.

    Args:
        start_date:  Inclusive start (YYYY-MM-DD or date).
        end_date:    Inclusive end.
        out_path:    Where to write the Parquet file.
        chunk_days:  Days per API chunk (Statcast rate-limits large queries).
        pause_sec:   Seconds to pause between chunks.
        resume:      If True and a cached file exists, reuse it — but ONLY
                     when its coverage covers the full request. A stale tail
                     gets a forward top-up (cached_max+1 → end); a requested
                     start EARLIER than the cache's first day back-fills the
                     head. Set resume=False (or MLB_FULL_REPULL=1 in
                     master_pipeline) for a clean full historical re-pull.

    Returns:
        Path to the written Parquet file.

    Raises:
        ValueError: If no data is returned by pybaseball.
    """
    out = Path(out_path)
    start = _to_date(start_date)
    end = _to_date(end_date)

    if resume and out.exists():
        import pyarrow.parquet as pq
        semantic_cols = {"post_home_score", "post_away_score", "launch_speed_angle"}
        try:
            cached_cols = set(pq.read_schema(out).names)
        except Exception:
            cached_cols = set()
        if not semantic_cols <= cached_cols:
            logger.warning("Statcast cache lacks observed post-pitch scores / barrel "
                           "classification (%s) — rebuilding requested history; "
                           "never synthesize these from pre-pitch scores or EV proxies",
                           sorted(semantic_cols - cached_cols))
            resume = False

    if resume and out.exists():
        cached_lo, cached_hi = _cache_bounds(out)
        if cached_hi is None:
            logger.warning("Existing cache unreadable — re-pulling full range")
        else:
            # NOTE: there is deliberately NO "cache fully covers the range —
            # skip" shortcut here. A prior run can cache PARTIAL data for the
            # most recent days (games pulled mid-progress), making the bounds
            # look complete while finals are frozen. The tail refresh below
            # re-pulls the trailing window on every resume so those games get
            # their real finals; the merge dedupes to the newest copy.

            # Backward gap first (history extension): start .. cached_min-1
            if cached_lo is not None and start < cached_lo:
                back_end = cached_lo - timedelta(days=1)
                logger.info(
                    "Request starts before cache (%s < %s) — back-filling %s → %s",
                    start, cached_lo, start, back_end,
                )
                chunks_back = _chunked_statcast(start, back_end, chunk_days, pause_sec)
                if chunks_back:
                    inc = _normalize_columns(pd.concat(chunks_back, ignore_index=True))
                    del chunks_back
                    inc = _downcast(inc)
                    for col in UNUSED_COLS:
                        if col in inc.columns:
                            inc.drop(columns=[col], inplace=True)
                    out = _merge_and_save(out, inc, existing_first=False)
                else:
                    logger.warning("No Statcast data found for %s → %s", start, back_end)
                # Recompute bounds after prepending
                cached_lo, cached_hi = _cache_bounds(out)

            # Forward top-up + TAIL REFRESH. Two failure modes this fixes:
            # 1. cached_hi < end: plain forward gap (new days to append).
            # 2. cached_hi >= end: cache LOOKS current but a prior run may
            #    have stored PARTIAL data for recent days (games pulled mid-
            #    progress keep frozen scores forever unless revisited).
            # Either way we re-pull the trailing REFRESH_TAIL_DAYS window;
            # merge dedupe keeps the NEWEST copy of each pitch, so completed
            # games overwrite their partial selves.
            if cached_hi is not None:
                refresh_start = end - timedelta(days=REFRESH_TAIL_DAYS - 1)
                inc_start = min(cached_hi + timedelta(days=1), refresh_start)
                inc_start = max(inc_start, start)
                logger.info(
                    "Cache covers through %s — pulling %s → %s "
                    "(includes %d-day tail refresh to fix in-progress games)",
                    cached_hi, inc_start, end, REFRESH_TAIL_DAYS,
                )
                inc_chunks = _chunked_statcast(inc_start, end, chunk_days, pause_sec)
                if not inc_chunks:
                    if cached_hi < end:
                        logger.warning(
                            "No Statcast data posted for %s → %s yet — keeping cache "
                            "(Savant lags game completion by hours to a day)",
                            inc_start, end,
                        )
                    else:
                        logger.error(
                            "Tail refresh returned ZERO pitches — likely Savant rate "
                            "limiting. STALE CACHE KEPT: recent finals may be frozen or "
                            "missing. Wait a few minutes and re-run; if it persists, "
                            "set MLB_FULL_REPULL=1 for one run."
                        )
                    return out
                inc = _normalize_columns(pd.concat(inc_chunks, ignore_index=True))
                del inc_chunks
                inc = _downcast(inc)
                for col in UNUSED_COLS:
                    if col in inc.columns:
                        inc.drop(columns=[col], inplace=True)
                out = _merge_and_save(out, inc, existing_first=True)
                new_lo, new_hi = _cache_bounds(out)
                logger.info("Cache now covers %s → %s", new_lo, new_hi)
                return out

            return out

    logger.info("Pulling Statcast: %s → %s (chunk_days=%d)", start, end, chunk_days)

    chunks = _chunked_statcast(start, end, chunk_days, pause_sec)

    if not chunks:
        raise ValueError(f"No Statcast data for {start} to {end}")

    raw = pd.concat(chunks, ignore_index=True)
    del chunks
    # Trimmed chunk ranges should not overlap, but boundary rows from vendor
    # quirks are cheap to guard against.
    before = len(raw)
    raw = raw.drop_duplicates(
        subset=[c for c in ("game_pk", "at_bat_number", "pitch_number")
                if c in raw.columns],
        keep="first",
    )
    if len(raw) < before:
        logger.warning("Dropped %d duplicate pitches at chunk boundaries", before - len(raw))
    logger.info("Total raw pitches: %d", len(raw))
    raw = _normalize_columns(raw)
    raw = _downcast(raw)

    for col in UNUSED_COLS:
        if col in raw.columns:
            raw.drop(columns=[col], inplace=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(out, index=False)
    logger.info("Saved %d pitches → %s (%.1f MB)", len(raw), out, out.stat().st_size / 1e6)

    del raw
    return out


def warn_missing_finals(
    pitches_path: str | Path,
    end_date: date,
    timeout: int = 20,
    info: dict | None = None,
) -> list[dict]:
    """Flag official finals the just-pulled pitch frame does NOT contain.

    Savant's search index lags game completion by hours to a day, so a run
    fired before yesterday's slate indexes pulls a frame whose horizon is
    OLDER than results MLB has already called final. Observed on the
    2026-10-08 run (MLB_FULL_REPULL, last chunk 2026-08-18 → 2026-10-08
    returned cleanly): the frame still stopped at 2026-10-06 while four
    10-07 games were already official finals — that slate never resolved
    into predictions_history / today's record, and nothing in the run log
    said so.

    Compares the frame's newest game against the official StatsAPI schedule
    for the tail window (horizon+1 → end_date) and WARNs loudly when finals
    are absent from the frame. Warn-only by design: posting lag on the
    freshest slate is transient — the next run's forward top-up +
    REFRESH_TAIL_DAYS refresh recovers the games — but the operator must
    SEE the gap in the pushed run log instead of discovering a day that
    never resolved days later.

    Returns one dict per missing final ({game_pk, game_date, away_team,
    home_team}), newest first. Empty when the frame is current, when no
    finals exist beyond it, or when every such final is already in the
    frame under an EARLIER date (suspended-and-resumed listings).

    ``info`` (optional) is filled with ``horizon`` and, when the official
    schedule proves that no game was played after the horizon,
    ``last_final``. Phase 1.5 uses ``last_final`` as the IL ledger's
    coverage anchor: in the off-season the run window ends months after
    the last game, and judging the pitch projection against the calendar
    end made the ledger rebuild fail on every off-season run (2026-11-21
    remote log: "IL ledger rebuild failed ... features degrade loudly",
    148-day gap). The anchor is only published from a positive schedule
    answer; a failed or empty schedule response, or a missing final, leaves
    it unset so the ledger keeps the strict calendar-end check.
    """
    path = Path(pitches_path)
    if not path.exists():
        logger.warning("missing-finals guard: no pitch frame at %s to compare", path)
        return []
    try:
        frame = pd.read_parquet(path, columns=["game_date", "game_pk"])
    except Exception as e:  # noqa: BLE001 — a guard must never break the run
        logger.warning("missing-finals guard: could not read %s (%s)", path, e)
        return []
    if frame.empty or frame["game_date"].isna().all():
        logger.warning("missing-finals guard: %s holds no dated pitches", path)
        return []
    horizon = pd.Timestamp(frame["game_date"].max()).date()
    end_date = _to_date(end_date)
    if info is not None:
        info["horizon"] = str(horizon)
    if horizon >= end_date:
        logger.info(
            "missing-finals guard: frame horizon %s covers the run window "
            "through %s — nothing missing", horizon, end_date)
        if info is not None:
            info["last_final"] = str(horizon)
        return []

    from results import fetch_mlb_results  # local: results is network-side only

    off = fetch_mlb_results(horizon + timedelta(days=1), end_date, timeout=timeout)
    if off is None or off.empty or "is_final" not in off.columns:
        # fetch_mlb_results already logged any network failure; a genuinely
        # gameless tail (offseason, off-day) is normal and stays silent-ish.
        logger.info(
            "missing-finals guard: no official schedule rows for %s → %s "
            "(frame horizon %s)", horizon + timedelta(days=1), end_date, horizon)
        return []

    finals = off[off["is_final"].fillna(False).astype(bool)].copy()
    if finals.empty:
        logger.info(
            "missing-finals guard: frame horizon %s; no official finals "
            "beyond it through %s", horizon, end_date)
        if info is not None:
            # The schedule answered and shows no played game after the
            # horizon: the last official final IS the horizon, so the gap to
            # the calendar end is the off-season, not a stale projection.
            info["last_final"] = str(horizon)
        return []

    frame_pks = set()
    try:
        pk = pd.to_numeric(frame["game_pk"], errors="coerce").dropna()
        frame_pks = set(pk.astype("int64").tolist())
    except Exception as e:  # noqa: BLE001 — degrade to date-only reasoning
        logger.warning("missing-finals guard: frame game_pk unusable (%s)", e)
    finals["pk_check"] = pd.to_numeric(finals["game_pk"], errors="coerce")
    missing = finals[finals["pk_check"].isna()
                    | ~finals["pk_check"].isin(frame_pks)]
    if missing.empty:
        logger.info(
            "missing-finals guard: frame horizon %s, and every final beyond "
            "it through %s is already in the frame (e.g. resumed listings)",
            horizon, end_date)
        if info is not None:
            info["last_final"] = str(horizon)
        return []

    missing = missing.sort_values("game_date", kind="stable")

    def _side(v):
        try:
            return "?" if v is None or pd.isna(v) else str(v)
        except (TypeError, ValueError):  # pragma: no cover — defensive
            return str(v)

    rows = [
        {
            "game_pk": (int(r["pk_check"]) if pd.notna(r.get("pk_check")) else None),
            "game_date": str(r.get("game_date")),
            "away_team": _side(r.get("away_team")),
            "home_team": _side(r.get("home_team")),
        }
        for r in missing.to_dict("records")
    ]
    # Cap the line so a badly-lagged horizon cannot flood the pushed log.
    shown = rows[:20]
    desc = ", ".join(
        f"{r['game_date']} {r['away_team']}@{r['home_team']} ({r['game_pk']})"
        for r in shown)
    if len(rows) > len(shown):
        desc += f", +{len(rows) - len(shown)} more"
    # Deliberately NO ``info['last_final']`` here: the projection is stale,
    # so the IL ledger must keep measuring it against the calendar end.
    logger.warning(
        "missing-finals guard: frame horizon %s but %d official final(s) "
        "newer than the frame are ABSENT from pitches.parquet: %s — Savant "
        "posting lag (results are official before pitch data indexes). This "
        "run will not resolve them into predictions_history (pitch features "
        "absent; today's board may still carry the official final via the "
        "results overlay); the next run's forward top-up + %d-day tail "
        "refresh recovers them into history.",
        horizon, len(rows), desc, REFRESH_TAIL_DAYS)
    return rows


# ── Helpers ─────────────────────────────────────────────────────────────────

def _to_date(d: str | date) -> date:
    if isinstance(d, date):
        return d
    return date.fromisoformat(d)


# Statcast game_type codes to KEEP. 'S' = Spring Training and 'E' =
# Exhibition are excluded: Savant posts pitch data for them, so a pull
# spanning Feb–March silently ingests hundreds of scrimmages whose stats
# are not representative of regular-season play.
KEEP_GAME_TYPES = {"R", "F", "D", "L", "W"}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply aliases and ensure all expected columns exist (missing → NaN).

    Also drops non-regular-season games (spring training, exhibitions);
    postseason codes (F/D/L/W) are kept.
    """
    n_before = len(df)
    if "game_type" in df.columns:
        df = df[df["game_type"].astype(str).str.strip().isin(KEEP_GAME_TYPES)]
        dropped = n_before - len(df)
        if dropped:
            logger.info("Dropped %d non-regular-season pitches (game_type S/E)", dropped)
    else:
        logger.warning("game_type column missing — cannot filter spring training games")
    # Apply aliases sequentially: two aliases of an absent canonical column
    # must coalesce, not both rename into duplicate model input columns.
    renamed = {}
    df = df.copy()
    for col in list(df.columns):
        canonical = COLUMN_ALIASES.get(col)
        if canonical and canonical != col:
            if canonical in df.columns:
                # Canonical observations win; aliases may only fill holes.
                df[canonical] = df[canonical].combine_first(df[col])
                df = df.drop(columns=[col])
            else:
                df = df.rename(columns={col: canonical})
                renamed[col] = canonical
    if renamed:
        logger.info("Renamed aliased columns: %s", renamed)

    for col in STATCAST_COLS:
        if col not in df.columns:
            df[col] = np.nan

    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    return df


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numerics and convert low-cardinality strings to category."""
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes(include=["int64"]).columns:
        # Cannot downcast int64 to int16/int32 if ANY value is NaN
        # (pandas raises ValueError: cannot convert NA to integer)
        if df[col].isna().any():
            continue
        col_max = df[col].max()
        col_min = df[col].min()
        # Nullable/Arrow-backed int columns can surface pd.NA sentinels even
        # when isna().any() is False (pandas >= 3 select_dtypes semantics);
        # skip rather than crash on the comparison.
        if pd.isna(col_max) or pd.isna(col_min):
            continue
        if col_max < 32767 and col_min >= -32768:
            df[col] = df[col].astype("int16")
        else:
            df[col] = df[col].astype("int32")

    _cat_cols = [
        "game_type", "home_team", "away_team", "inning_topbot",
        "pitch_type", "description", "events", "p_throws", "stand",
    ]
    for col in _cat_cols:
        if col in df.columns and df[col].dtype == "object" and df[col].nunique() < 100:
            df[col] = df[col].astype("category")

    return df
