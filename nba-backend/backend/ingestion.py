"""NBA data acquisition, rewritten around the division of labour MLB already runs.

Three upstreams, each asked for the one thing it is actually good at, and no
fallback route between them. The rewrite exists because the previous version
had one vendor with two hostnames pretending to be two routes.

**ESPN scoreboard owns the schedule.**  ``_fetch_schedule`` sweeps one request
per day across the window. It is the only source here that can answer for a
game nobody has played yet, which is what a pending slate *is*; stats.nba.com
reports no future games at all. It also supplies the result, so the model never
has to decide a winner from a narration.  This is the one pull that is *not*
sliced at 60 days, and the reason is measured rather than assumed: MLB can
chunk its schedule because StatsAPI's ``schedule`` endpoint takes
``startDate``/``endDate``, and ESPN's scoreboard has no equivalent.  Asked for
a range it either refuses (HTTP 400) or ignores the date and answers with
whatever slate it currently has - measured 2026-09-26, where a request for
January 2024 came back with October 2026's single game and a 200.  A silent
answer is worse than a refusal, so ``_answered_a_different_day`` treats it as
a refusal.

**stats.nba.com ``LeagueGameLog`` owns the features.**  One request per 60-day
slice returns every player line in that slice.  A whole season is 26,306 rows
for 2024-25; a 60-day slice of it is about a third of that and answers in
under two seconds.  Nothing reaches the same data in fewer requests, because a
per-game endpoint is one request per game.

**stats.nba.com ``playbyplayv3`` owns the play-by-play.**  One request per
game, about 0.1s. The response is ``{game: {actions: [...]}}``, NOT the
``resultSets`` envelope every other ``/stats/`` endpoint uses, and
``StartPeriod``/``EndPeriod`` are mandatory - omitting them is an HTTP 500.
The counted rollup is a declared contract frame (``team_events``), so
play-by-play is part of the model rather than a parquet nobody reads.

Three things this module deliberately does **not** do, each of which was a bug
or a dead end in the version it replaces:

* **No session priming as a fix.**  An earlier version treated a primed
  ``www.nba.com`` cookie as the reason a local run succeeded against
  stats.nba.com, and shipped that as a remedy for a Kaggle timeout. It was
  wrong: the season log, ``playbyplayv3`` and the CDN all answer with bare
  headers and no cookie at all, on this host, in under a quarter second. A
  cookie can therefore be sent if one is free, but nothing here depends on it,
  and a timeout is a host problem, not a handshake problem.
* **No per-game box-score walk as a fallback route.**  The CDN was a second
  hostname for the same vendor wearing a fallback's clothes, and it was the
  thing that made a blocked host look like a flaky pipeline.
* **No feature fallback.**  If stats.nba.com cannot be read, the run fails and
  says so. A second vendor's column names silently becoming the model's is a
  worse failure than a stopped run, and ``source_contract.py`` exists to make
  that seam visible if one is ever added deliberately.

The cache is per-source and per-key: a day's schedule, a 60-day slice of a
season's log, a game's play-by-play. A failed or partial sweep therefore
re-fetches only what it did not get, which is what makes a 3,461-game
play-by-play sweep affordable to run incrementally.
"""
from __future__ import annotations

import gzip
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

import config
import nba_sources as sources
import progress
import source_contract as contract

logger = logging.getLogger("nba_ingestion")

# ---------------------------------------------------------------------------
# Environment switches. Each one exists because a run on a different host
# needs a different budget, and each names what it bounds.
# ---------------------------------------------------------------------------

WINDOW_START_ENV = "NBA_START_DATE"
WINDOW_END_ENV = "NBA_END_DATE"
CACHE_DIR_ENV = "NBA_CACHE_DIR"
FULL_REPULL_ENV = "NBA_FULL_REPULL"
PBP_ENABLED_ENV = "NBA_FETCH_PLAY_BY_PLAY"
PBP_BUDGET_ENV = "NBA_PBP_BUDGET_SEC"
SCHEDULE_BUDGET_ENV = "NBA_SCHEDULE_BUDGET_SEC"
REQUEST_TIMEOUT_ENV = "NBA_REQUEST_TIMEOUT_SEC"
REQUEST_ATTEMPTS_ENV = "NBA_REQUEST_ATTEMPTS"
SCHEDULE_ATTEMPTS_ENV = "NBA_SCHEDULE_ATTEMPTS"
PBP_PAUSE_SEC_ENV = "NBA_PBP_PAUSE_SEC"
SCHEDULE_PAUSE_SEC_ENV = "NBA_SCHEDULE_PAUSE_SEC"
SEASON_LOG_PAUSE_SEC_ENV = "NBA_SEASON_LOG_PAUSE_SEC"
SCHEDULE_MAX_FAILURES_ENV = "NBA_SCHEDULE_MAX_CONSECUTIVE_FAILURES"
PBP_MAX_FAILURES_ENV = "NBA_PBP_MAX_CONSECUTIVE_FAILURES"
SLICE_DAYS_ENV = "NBA_SLICE_DAYS"
PULL_WORKERS_ENV = "NBA_PULL_WORKERS"

#: A single request's ceiling. 90s is deliberately long: a slow answer that
#: eventually arrives is worth waiting for, while the retry policy below means a
#: timeout costs two minutes of a budget that is itself bounded.
DEFAULT_TIMEOUT_SEC = 90.0
DEFAULT_ATTEMPTS = 3
#: Season-log patience. The LeagueGameLog pull has NO second source - a
#: missing slice is a stopped run, not a thinner one - so it retries deeper
#: than the default: 9 attempts x 90s with the 8s-capped backoff is a ~15
#: minute ceiling per slice before the run concedes, which rides out a
#: transient brownout that 3 attempts (~4.7 min) turned into a dead run on
#: 2026-09-29. Still bounded: a genuinely dead endpoint costs ~15 min, once.
SEASON_LOG_ATTEMPTS = 9
#: Schedule-sweep patience per day. The sweep calls ESPN once per day with a
#: short 25s timeout, and until now it allowed exactly 2 attempts - about 4s
#: of brownout tolerance per day. The 2026-11-09 Kaggle run died to a
#: transient ~30s burst of HTTP 502s: three offseason days in a row burned
#: their two tries inside the burst, and the 3-day breaker (which is there
#: for a *refusing* host) ended the run. 5 attempts x 25s with the 8s-capped
#: backoff is a ~2.5 minute ceiling per day, which rides out a short
#: brownout that 2 attempts turned into a dead run. Still bounded: a refusal
#: (4xx) is never retried, so a genuinely refusing host still trips the
#: breaker after 3 days, and a dead host costs ~2.5 min per day, 3 days max.
DEFAULT_SCHEDULE_ATTEMPTS = 5
#: Seconds between play-by-play request STARTS, counted across EVERY worker
#: at once - a turnstile the whole sweep passes through, not a per-thread
#: sleep. The old per-thread pause let N workers multiply the host-side rate
#: by N, which is precisely the direction a rate limit objects to; the
#: turnstile makes the aggregate rate a single number this file chooses.
#:
#: 0.25s is a measurement, not a guess (2026-10-13, stats.nba.com
#: playbyplayv3, 24-48 game waves): 1 worker sustained 2.05-2.12 games/s
#: with zero non-200, which is the rate the production sweep already runs
#: at for 38 minutes clean; UNGATED 4- and 8-worker waves answered 10
#: connection resets / read timeouts out of 48 - the host closes connections
#: it sees burst - while the SAME 4 workers behind a 0.25s turnstile held
#: 3.95 games/s with zero non-200, and 0.33s / 0.5s gates held 2.98 / 2.00.
#: So the gate is what makes concurrency safe, and 0.25s (4 starts/s) is the
#: highest rate measured clean for a full sweep-length run.
DEFAULT_PBP_PAUSE_SEC = 0.25
#: The schedule sweep's turnstile. ESPN measured an order of magnitude more
#: tolerant than stats.nba.com on the same day: 6.0 / 28.7 / 79.5 days/s at
#: 1 / 4 / 8 workers, zero non-200 in every wave - the serial sweep already
#: sustains 4.2 day/s without a pause. 0.1s (10 starts/s) is a small multiple
#: of the rate that already runs clean every day, and it still caps the
#: worst case no matter how many workers are configured.
DEFAULT_SCHEDULE_PAUSE_SEC = 0.1
#: Season-log pacing. Same host as play-by-play, but each answer is several
#: megabytes rather than 200 KB, so this sweep keeps a gentler gate (2
#: starts/s); at 4 workers the responses themselves, not the gate, become
#: the constraint, and the slice count is small either way.
DEFAULT_SEASON_LOG_PAUSE_SEC = 0.5
#: The play-by-play sweep is UNBOUNDED: every game the season log identifies
#: is requested every run. The retired selection limits (a 1,500-game cap and
#: a 240-day lookback) were what left 1,962 games of the 2024 band forward-
#: filled forever on the ephemeral production host - a limitation on features,
#: which is exactly what it must never be. The budget below stays as an
#: operational backstop against a genuinely dead or throttling endpoint; a
#: full-window cold sweep measured 18:58 at 1.32 games/s on 2026-09-29, so
#: the 5,400s default affords the whole history and the delivered rollup
#: archive (EVENT_ROLLUP_ARCHIVE) makes each sweep permanent for every run
#: after it, on any machine.
DEFAULT_PBP_BUDGET_SEC = 5400.0
DEFAULT_SCHEDULE_BUDGET_SEC = 1800.0

#: How wide one request's worth of season log is.  Sixty is MLB's number
#: (``results.SCHEDULE_CHUNK_DAYS``, ``statcast_chunk_days``) and it is a
#: measured one here too: on 2026-09-26 a 60-day slice of 2023-24 returned
#: 8,627 player rows across 405 games in 1.98s, where the unfiltered season
#: returned 26,401 rows in 2.84s.  Both slices' game sets were strict subsets
#: of the season's, and a single-day window nested inside its slice, so the
#: union of the slices is the season and slicing costs accuracy nothing.
DEFAULT_SLICE_DAYS = 60

#: How far a legitimately-returned game may sit from the day that was asked
#: for.  ESPN's ``date`` is UTC and the frame converts to Eastern, so a late
#: start rolls onto the next ET day; measured 2026-09-26, a request for
#: 2024-01-15 returned games on the 15th and the 16th.  One day either side is
#: that behaviour, and anything beyond it is ESPN answering a different
#: question entirely.
SCHEDULE_DAY_SLACK_DAYS = 1

#: The window's own default, in days back from today. The schedule sweep asks
#: ESPN one question per day, so this is what bounds a cold schedule pull.
DEFAULT_WINDOW_DAYS = 900
#: A sweep that has met a refusing host has to stop rather than keep asking.
#: The pre-rewrite code knew this - it gave up after one failed season log - and
#: rebuilding the data layer dropped the guard. What that cost was measured, not
#: guessed: against a refusing ESPN the day-by-day sweep issued all 1024
#: requests for a 2024-01-01..2026-10-20 window and then reported that the
#: schedule was missing, which names the wrong culprit. A 403 returns instantly
#: so that run cost about a minute; against a host that tarpits, at the 90s
#: request timeout, the same code would have spent roughly 25 hours proving one
#: thing. Three in a row is the threshold rather than one, because a single
#: failure is a blip and a short run of them is a decision about this client
#: rather than about the network.
DEFAULT_SCHEDULE_MAX_FAILURES = 3
DEFAULT_SEASON_LOG_MAX_FAILURES = 2
#: Higher than the schedule's, because one game genuinely having no play-by-play
#: is ordinary and a short run of them can be a sparse game list, not a block.
DEFAULT_PBP_MAX_FAILURES = 5
#: A probe is not a request the pipeline needed, so it gets a short ceiling: its
#: only job is to fail fast, and 20s is long enough to survive a slow answer.
DEFAULT_PROBE_TIMEOUT_SEC = 90.0

#: How many times the preflight probe asks before it believes the answer.
#: A REFUSAL (a non-retryable HTTP error) still costs exactly one request —
#: it is instant and unambiguous, which is the whole economy the probe was
#: built for — but a slow host is not a refusing host: the 2026-10-04 23:51
#: Kaggle run died to a single 20s read timeout while the same endpoint had
#: been serving it seconds earlier, and the verdict it printed ("a host
#: refusing this client") was wrong about an unreachable-or-slow network.
#: The probe now spends the pull's own patience before it pronounces a host
#: dead, and reports slowness as slowness.
DEFAULT_PROBE_ATTEMPTS = 3
#: How far back the stats.nba.com probe asks for a day of game log. Any date
#: answers; one day is a few hundred rows rather than a season's worth.
DEFAULT_PROBE_LOOKBACK_DAYS = 90

#: The User-Agent identifies this as a script. A full browser impersonation -
#: the string the pre-rewrite pipeline sent - is reproducibly refused by ESPN
#: with an immediate HTTP 403, measured five times out of five, so that much is
#: solid and a test pins it.
#:
#: What is NOT solid, and was previously written here as though it were, is the
#: claim that stats.nba.com tarpits a browser agent. That was measured once,
#: early in the rewrite, and it no longer reproduces: the same endpoint now
#: returns 4.5 MB in about 3s with the full browser header set. It was
#: transient, or it was this host's own rate limit after a long sweep. The
#: earlier version of this comment asserted it as fact and would have sent the
#: next reader looking for a block that does not exist.
#:
#: The remote Kaggle run is a third case again: it received HTTP 403 from ESPN
#: for all 1,024 days of its window, while the identical request made from a
#: workstation returns 200 four times out of four. That difference could not be
#: reproduced locally and is not claimed to be understood here. What the
#: pipeline does about it is ``preflight``, which is worth more than a guess at
#: the cause: it converts an unknowable-in-advance full-window sweep into a
#: 20-second failure that names the host.
USER_AGENT = "sports-prediction-model/1.0"

STATS_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": USER_AGENT,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}

#: ESPN's scoreboard is a different vendor behind a different edge, and it needs
#: none of stats.nba.com's tokens. This is deliberately the smallest header set
#: that works, and it matches what MLB's working ESPN path sends: an honest
#: client agent, ``Accept: */*``, and nothing else.
#:
#: The reduction is deliberate rather than incidental. While chasing the Kaggle
#: 403 it became clear how fragile the previous hand-written set was - the SAME
#: header dictionary returns 200 through urllib and 403 through requests,
#: because the two libraries add different ``Accept-Encoding`` and ``Connection``
#: headers and ESPN's edge is sensitive to the combination. Every header here is
#: one that cannot be justified by a measurement, so there are fewer of them.
#: ``Accept-Language`` in particular was observed flipping 200 to 403 under one
#: transport and not the other, which is not a rule worth relying on.
ESPN_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "*/*",
}

#: The route this run is recorded as having taken, for the run manifest. Kept
#: as a module constant because the manifest is read by things that do not
#: import the ingestion module's internals.
SOURCE_ID = "espn schedule + stats.nba.com LeagueGameLog + playbyplayv3"

#: The declared source for each frame. A reader can see the division of labour
#: without tracing a single call.
SOURCE_USED = {name: spec.route for name, spec in sources.FRAME_SOURCE.items()}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class HostUnavailable(RuntimeError):
    """A host did not answer, and retrying did not help."""


class ScheduleUnavailable(RuntimeError):
    """ESPN's scoreboard could not be read for the window."""


class SeasonLogUnavailable(RuntimeError):
    """stats.nba.com's season log could not be read."""


# ---------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------


@dataclass
class NBAFacts:
    """Everything the model stack reads, in contract frames.

    ``play_by_play`` is the raw action list and ``team_events`` its per-team
    rollup. Both are kept: the rollup is what the ladder consumes, and the raw
    actions are what makes a new event feature possible without another 3,461
    requests.
    """

    games: pd.DataFrame
    team_stats: pd.DataFrame
    player_stats: pd.DataFrame
    team_events: pd.DataFrame
    play_by_play: pd.DataFrame
    team_names: dict[str, str]
    manifest: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _float_env(name: str, default: float) -> float:
    try:
        value = float(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _int_env(name: str, default: int) -> int:
    try:
        value = int(float(str(os.environ.get(name, "")).strip()))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# ---------------------------------------------------------------------------
# Parallel sweeps
# ---------------------------------------------------------------------------
#
# The 2026-10-13 Kaggle run log: the play-by-play sweep was 38m21s of a
# 54-minute pipeline (3,461 games at 1.50 game/s) and the schedule sweep
# another 4m08s (1,025 ESPN days at 4.2 day/s). Both loops issued one request
# at a time, so every second of network latency was a second of wall clock
# while the CPU idled - parse + parquet write measure 5.5ms per game against
# ~420ms of network, so there was nothing on the CPU side to reclaim.
#
# The shape is NHL's 2026-10-13 fix, ported at the level that matters: a
# bounded worker pool fetches while the main thread keeps every piece of the
# serial loop's own logic - accounting, breakers, budgets, bar ticks and log
# lines - in input order, so the delivered frames and the log a human reads
# are unchanged. The host-side rate is bounded by a TURNSTILE (``_Pace``)
# that every worker passes through, never by the worker count: adding workers
# overlaps latency, it does not open the tap.

#: Workers for a cold sweep. 4 rather than NHL's 8 because the gate and not
#: the pool is the rate limit here (see DEFAULT_PBP_PAUSE_SEC's measurement),
#: and 4 is the smallest pool that saturates a 0.25s gate at stats.nba.com's
#: ~0.42s latency. ``NBA_PULL_WORKERS`` overrides it for a run that wants to
#: be gentler (or braver) than the measured default.
PULL_WORKERS = 4

#: One writer at a time. Each sweep writes only its own per-game / per-day /
#: per-slice cache path, so no two workers ever target one file in practice;
#: the lock keeps that true by construction (a test - or a future caller -
#: that maps several ids onto one path cannot race two writers into the same
#: parquet), and pyarrow's own serialization is not left to chance.
_CACHE_WRITE_LOCK = threading.Lock()

#: Probing must stay one request per process, and ``_PROBED`` is now read
#: from workers as well as the main thread. The lock is held across the probe
#: itself so two workers arriving at an unprobed host cannot both pay for it.
_PROBE_LOCK = threading.Lock()


@dataclass
class _ServeOutcome:
    """What one unit of a parallel sweep produced, for the main thread.

    ``kind`` is one of ``cached`` / ``fetched`` / ``empty`` / ``budget`` /
    ``probe-refused`` / ``failed``; each sweep's main loop maps it onto the
    exact counters and messages the serial loop used to own. ``extra`` carries
    the per-unit fact a counter needs (unattributed rebounds), ``error`` the
    exception a warning should print.
    """

    kind: str
    frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    extra: int = 0
    error: Exception | None = None


def _resolve_workers(workers: int | None = None) -> int:
    """Worker count for a pull: explicit arg > NBA_PULL_WORKERS > default."""
    if workers is None:
        workers = _int_env(PULL_WORKERS_ENV, PULL_WORKERS)
    try:
        return max(1, int(workers))
    except (TypeError, ValueError):
        return PULL_WORKERS


class _Pace:
    """The rate limit this pipeline imposes on itself, shared by all workers.

    A turnstile: each caller claims the next start slot at least
    ``min_interval_sec`` after the previous one, then sleeps until its slot.
    Claiming under the lock and sleeping outside it is what keeps the lock
    held for microseconds regardless of the interval - the workers queue on
    the clock, not on the mutex.

    This is the load-bearing safety property of the parallel sweeps: the
    aggregate request rate is one number this module chooses, independent of
    the worker count, so a future ``NBA_PULL_WORKERS=32`` can only overlap
    more latency, never ask the host for more requests per second.
    """

    def __init__(self, min_interval_sec: float) -> None:
        self._interval = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._next_start = 0.0

    def wait(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_start)
            self._next_start = start + self._interval
        delay = start - now
        if delay > 0.0:
            time.sleep(delay)


def _gate_note(paced: int, total: int, started: float,
               interval_sec: float, unit: str) -> str:
    """``; 3.97 game/s against a 4.00/s gate (99%)`` — which one limited it.

    2026-10-14 run-log review: the play-by-play sweep is 53% of the NBA
    pipeline and ran at 99.2% of its turnstile ceiling, so no worker count
    can shorten it — only the interval can, and that is a deliberate
    politeness choice about a third party rather than a knob to turn
    blind. The log as shipped says "4 worker(s)" up front and "3.97
    game/s" at the end and leaves the reader to divide them to discover
    that the gate, not the pool, is the binding constraint. Naming the
    ceiling makes that obvious, and it turns a future regression — workers
    no longer saturating the gate — into a visible number instead of a
    silent slowdown.

    ``paced`` is the units that actually reached the turnstile, not the
    units walked: a cache hit is served without a request start, so it must
    not sit in the numerator. That is also what makes the figure safe to
    trust -- the turnstile guarantees ``elapsed >= paced * interval_sec``,
    so this can never exceed its own ceiling. Counting the total instead
    would print over 100% on any partly-warm sweep (a fully-warm one already
    returns empty below), which is exactly the false reading that would
    discredit the number. ``total`` is only used to say how much of the
    elapsed wall clock the gate did not account for.
    """
    # Wall clock, not ``time.monotonic()``: every caller stamps ``started``
    # with ``time.time()`` because the same value feeds the sweep's budget
    # deadline. Mixing the two clocks would report an elapsed of decades.
    # A wall clock can step, so the figure is a log annotation, never a
    # control-flow input.
    elapsed = time.time() - started
    if paced <= 0 or elapsed < 1.0:
        # A sub-second sweep is a cache hit, not a measured rate: nothing
        # was paced, so dividing by it would print a nonsense figure (a
        # fully-warm 3461-game sweep reads back as millions of game/s).
        # Every sweep that actually paced takes well over a second.
        return ""
    achieved = paced / elapsed
    if interval_sec <= 0.0:
        return f"; {achieved:.2f} {unit}/s (no rate gate)"
    ceiling = 1.0 / interval_sec
    warm = total - paced
    cached = f"; {warm} of {total} {unit}(s) from cache" if warm > 0 else ""
    return (f"; {achieved:.2f} {unit}/s against a {ceiling:.2f}/s gate "
            f"({achieved / ceiling:.0%} of ceiling){cached}")


def _prefetched(items: Iterable[Any], serve, workers: int):
    """Yield ``(item, result-or-exception)`` in ITEM order, ``workers`` at a time.

    The whole point is the lookahead: ``serve`` starts up to ``workers``
    items ahead of the item the caller is accounting for, so the network
    works while the main thread does bookkeeping. Consumption stays strictly
    in input order, which is what lets every downstream loop - bars, breakers,
    budgets, concat order - keep its serial behaviour without a single line
    of re-ordering anywhere.

    A failure inside ``serve`` is yielded as the exception object rather than
    raised here, so it surfaces at ITS item's turn - a sweep that dies dies in
    the same place, and on the same message, as the serial one. ``workers=1``
    runs the serial path with no executor at all.
    """
    items = iter(items)
    if workers <= 1:
        for item in items:
            try:
                yield item, serve(item)
            except Exception as exc:  # noqa: BLE001 — re-raised in item order
                yield item, exc
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending: deque = deque()

        def fill() -> None:
            # Lookahead is capped at ``workers``: a sweep that trips its
            # breaker or spends its budget stops SUBMITTING at that instant,
            # so the overshoot on a refusing host is a handful of requests
            # rather than the whole window.
            while len(pending) < workers:
                try:
                    item = next(items)
                except StopIteration:
                    return
                pending.append((item, executor.submit(serve, item)))

        fill()
        while pending:
            item, future = pending.popleft()
            try:
                yield item, future.result()
            except Exception as exc:  # noqa: BLE001 — re-raised in item order
                yield item, exc
            fill()


def _to_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else stamp.date()


def window() -> tuple[date, date]:
    """The inclusive date window this run covers.

    Defaults to the first eligible season through today, which is what the
    model's training window is defined over. The schedule sweep is one request
    per day, so the start is also the thing that bounds a cold pull.
    """
    today = date.today()
    start_raw = _to_date(os.environ.get(WINDOW_START_ENV))
    end_raw = _to_date(os.environ.get(WINDOW_END_ENV))
    # Default reaches back at least to the first eligible season (2026-10-19:
    # the 900-day rolling default no longer reached the 2023-24 opener, so an
    # unset NBA_START_DATE silently excluded it; the min() keeps the rolling
    # cap meaningful if the OOF floor ever moves later). The max() below
    # remains the floor for explicit early pins.
    start = start_raw or min(today - timedelta(days=DEFAULT_WINDOW_DAYS),
                             date(config.OOF_FIRST_SEASON, 1, 1))
    start = max(start, date(config.OOF_FIRST_SEASON, 1, 1))
    end = end_raw or today
    if end_raw is not None and end < today:
        # Stale-pin guard (2026-10-06 NBA log review, MLB/NHL/NFL parity):
        # the Kaggle notebook pins a literal NBA_END_DATE for rebuilds and
        # leaves the pin there afterwards — the notebook is Kaggle-owned
        # (standing guardrail: never edit it from the repo), so the
        # PIPELINE defends itself: a pin before today extends to TODAY,
        # the SAME clock as the no-pin default above, so the daily slate
        # cannot freeze on the day after the pin's day. Malformed input
        # already resolves to None (→ today) in _to_date, and a same-day
        # or forward-looking pin passes through untouched.
        logger.warning(
            "%s %s is stale (before today) — extended to %s so the daily "
            "slate cannot freeze; re-date the notebook pin (or unset it) "
            "for a past-window backfill", WINDOW_END_ENV, end, today)
        end = today
    if end < start:
        logger.warning("%s (%s) precedes %s (%s); swapping",
                       WINDOW_END_ENV, end, WINDOW_START_ENV, start)
        start, end = end, start
    return start, end


def season_label(when: date) -> str:
    """``2024-10-20`` -> ``2024-25``; the league's season turns over in July."""
    first = when.year if when.month >= 7 else when.year - 1
    return f"{first}-{str(first + 1)[2:]}"


def season_starts(start: date, end: date) -> list[int]:
    """Every season-start year whose span overlaps the window."""
    years: list[int] = []
    for first in range(start.year - 1, end.year + 1):
        if date(first, 7, 1) > end or date(first + 1, 6, 30) < start:
            continue
        if first not in years:
            years.append(first)
    return years


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _decompress(raw: bytes, encoding: str | None) -> bytes:
    """Undo content-encoding the stdlib will not undo for us.

    urllib applies no transfer decoding, so asking for gzip in the request
    obliges us to undo it in the response. Forgetting produces a JSON parse
    error whose first bytes are the gzip magic number, which is a confusing
    way to learn that.
    """
    if (encoding or "").lower() not in {"gzip", "x-gzip"}:
        return raw
    try:
        return gzip.decompress(raw)
    except OSError:
        return raw


def http_json(url: str, headers: dict[str, str] | None = None,
              *, timeout: float | None = None,
              attempts: int | None = None) -> Any:
    """GET a JSON document, retrying only what is worth retrying.

    Retried: timeouts, connection resets, and 5xx. Not retried: 4xx. A 400 or
    a 404 means the request is wrong, and repeating it unchanged wastes a
    budget and delays the failure that would have explained it. A 500 from
    these endpoints is genuinely ambiguous - ``leaguedashplayerstats`` answers
    500 for a bad enum - so it is retried once and then reported verbatim,
    because the status text is the only clue about which of the two it was.
    """
    timeout = _float_env(REQUEST_TIMEOUT_ENV,
                         DEFAULT_TIMEOUT_SEC if timeout is None else timeout)
    attempts = _int_env(REQUEST_ATTEMPTS_ENV,
                        DEFAULT_ATTEMPTS if attempts is None else attempts)
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers=dict(headers or {}))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = _decompress(response.read(),
                                   response.headers.get("Content-Encoding"))
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            last = exc
            retryable = exc.code >= 500
            if not retryable:
                raise HostUnavailable(
                    f"{url} answered HTTP {exc.code} {exc.reason}; a request "
                    f"this pipeline sends will not change it") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
        if attempt < attempts:
            backoff = min(2.0 ** attempt, 8.0)
            logger.info("  %s failed (%s); retry %d/%d in %.0fs",
                        url.split("?")[0], _short(last), attempt, attempts,
                        backoff)
            time.sleep(backoff)
    raise HostUnavailable(
        f"{url.split('?')[0]} did not answer after {attempts} attempt(s): "
        f"{_short(last)}") from last


def _short(exc: Exception | None) -> str:
    if exc is None:
        return "no error recorded"
    text = str(exc).strip() or type(exc).__name__
    return f"{type(exc).__name__}: {text[:160]}"


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


#: Each upstream under the name a failure should print. Someone eleven seconds
#: into a failed run has not read the URL, and the URL is the thing they need.
HOST_LABELS = {
    "espn": "ESPN's scoreboard (site.api.espn.com)",
    "stats": "stats.nba.com",
}

#: What continuing would have cost, per host. This is the number that makes the
#: early stop worth taking rather than a tradeoff.
HOST_SWEEP_COST = {
    "espn": ("the schedule sweep asks ESPN one question per day, so a 1024-day "
             "window is 1024 requests, each burning the full timeout before "
             "failing identically"),
    "stats": ("the season log and every game's play-by-play both come from "
              "stats.nba.com, so a cold window is hundreds of requests and "
              "each one burns the full timeout before failing identically"),
}

#: Hosts already probed in this process, so a run that pulls from both asks
#: each one once rather than once per source.
_PROBED: set[str] = set()


def _probe_url(host: str) -> tuple[str, dict[str, str]]:
    """The single request that settles whether ``host`` serves this client.

    Both probes are the endpoint and the header set the real pull uses, only
    smaller. A probe aimed at some other endpoint could answer while the call
    that actually matters is the one being refused, and a false reassurance
    costs the whole sweep.
    """
    if host == "espn":
        return sources.espn_scoreboard_url(date.today()), ESPN_HEADERS
    if host == "stats":
        query = dict(urllib.parse.parse_qsl(sources.season_log_query(
            season_label(date.today()), sources.SEASON_TYPE_REGULAR)))
        # One day of the league instead of a whole season. ``DateFrom`` and
        # ``DateTo`` are already part of the query the pull sends, so filling
        # them in cannot introduce a parameter the endpoint would reject as an
        # unknown enum - which stats.nba.com answers with a 500. Verified: a
        # single in-season day returns a couple of hundred rows in under a
        # second.
        day = date.today() - timedelta(days=DEFAULT_PROBE_LOOKBACK_DAYS)
        query["DateFrom"] = query["DateTo"] = day.strftime("%m/%d/%Y")
        return (f"{sources.SEASON_LOG_URL}?"
                f"{urllib.parse.urlencode(query)}"), STATS_HEADERS
    raise ValueError(f"no preflight probe is defined for {host!r}")


def preflight(hosts: Iterable[str] = ("espn", "stats")) -> dict[str, float]:
    """Ask each host one question before a sweep starts, and fail naming it.

    A refusing host is ruinously expensive to discover by sweeping, because the
    refusal is cheap per request and total across a sweep. The remote run this
    was written for answered 403 on every one of 1024 days, burned the whole
    window proving it, and then raised an error about a missing schedule.

    Probed hosts are remembered for the life of the process, and callers only
    ask for a probe on the way to a request they do not already hold cached, so
    a fully cached run never probes and can never fail here.
    """
    report: dict[str, float] = {}
    for host in hosts:
        if host in _PROBED:
            continue
        url, headers = _probe_url(host)
        label = HOST_LABELS.get(host, host)
        started = time.time()
        # Held across the probe itself: a parallel sweep reaches this from
        # several workers at once, and "one probe per process" has to stay
        # true under that - two workers arriving at an unprobed host must not
        # both pay for it, and must not both believe a refusal.
        with _PROBE_LOCK:
            if host in _PROBED:
                # Another worker settled it while this one waited.
                continue
            try:
                http_json(url, headers, timeout=DEFAULT_PROBE_TIMEOUT_SEC,
                          attempts=DEFAULT_PROBE_ATTEMPTS)
            except HostUnavailable as exc:
                # Recorded before raising so a caller that catches this and retries
                # in the same process does not pay for the probe twice.
                _PROBED.add(host)
                cost = HOST_SWEEP_COST.get(host, "the sweep would only repeat it")
                if not isinstance(exc.__cause__, urllib.error.HTTPError):
                    # No HTTP answer at all — timeouts and connection failures.
                    # That is slowness or unreachability, NOT the client being
                    # refused, and saying so was how the 2026-10-04 crash log
                    # misdiagnosed a read timeout as a blacklist.
                    raise HostUnavailable(
                        f"{label} did not answer {DEFAULT_PROBE_ATTEMPTS} probe "
                        f"request(s) made before the pull began: {_short(exc)}. "
                        f"A host this slow from here repeats that wait across the "
                        f"whole sweep — {cost} — so the run stops instead of "
                        f"burning it, but this is a slow or unreachable host, not "
                        f"a refusal: run where {label} answers, or warm the cache "
                        f"here and re-run with --skip-pull."
                    ) from exc
                raise HostUnavailable(
                    f"{label} refused a single request made before the pull "
                    f"began: {_short(exc)}. That is a host refusing this client, "
                    f"not a malformed request, and no header this pipeline can "
                    f"send will change the answer; {cost} instead. Run where the "
                    f"host is reachable, or warm the cache here and re-run with "
                    f"--skip-pull."
                ) from exc
            _PROBED.add(host)
            report[host] = time.time() - started
        logger.info("preflight: %s answered in %.2fs", label, report[host])
    return report


def _ensure_probed(host: str) -> None:
    """Probe ``host`` the first time this process needs to ask it for something.

    Deliberately called outside the caller's ``try``: a refusal here is a
    decision about the host, and counting it as one more ordinary per-day
    failure would let the sweep carry on past the thing that explains them all.
    """
    if host not in _PROBED:
        preflight([host])


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def _cache_dir() -> Any:
    override = os.environ.get(CACHE_DIR_ENV, "").strip()
    return Path(override).expanduser() if override else Path(config.CACHE_DIR)


def _read_parquet(path) -> pd.DataFrame:
    try:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not read %s (%s); treating it as empty",
                       path.name, exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Position and availability
# ---------------------------------------------------------------------------
#
# Neither is in the season log or play-by-play, and both are needed to rate a
# player rather than a team. They are cached because the position pull is three
# requests per season and the availability pull is one per team, and neither
# changes within a day.

def _positions_path(season: str):
    """Cache key for one season's position table.

    Versioned in the filename rather than keyed on the shape (the roster
    precedent): v1 cached only the collapsed G/F/C cell, while the position
    segments need the feed's full listing (``positions``) to answer "what is
    this club's EPM at centre" for a roster whose centers are all listed F-C.
    A v1 file read back as if it were v2 would silently starve every segment
    that depends on the listing, which is exactly the stale-shape bug the
    roster versioning exists to prevent.

    v3 for the same reason one version later: it carries the listing as its
    own column, so a table written for the segments can never be mistaken for
    the v1 single-label shape.

    The COLLAPSED CELL is normalized on read (:func:`_convention_cell`), which
    is why the cell experiment that briefly lived in v3 needed no new version:
    a v3 file written before 2026-10-25 may hold a league-primary cell, and
    that column is re-derived from the listing rather than trusted.
    """
    return _cache_dir() / "positions" / f"positions_v3_{season}.parquet"


def _positions_path_v2(season: str):
    """The listing-era cache: full listing, convention-collapsed cell.

    Kept as the first read fallback. It is a superset of v1's information and
    the best available table when the feed is unreachable, because the
    segments - which read ``positions`` and are the reason nine features exist
    at all - still resolve from it exactly as they did.
    """
    return _cache_dir() / "positions" / f"positions_v2_{season}.parquet"


def _positions_path_v1(season: str):
    """The pre-listing cache file: single collapsed label per player.

    Kept as the read fallback for a feed outage - single-label is the behavior
    the pipeline ran with before the listing existed, so an unreachable
    stats.nba.com degrades the segments to today's coverage instead of
    dropping all nine ``pl_dpm_*`` features.
    """
    return _cache_dir() / "positions" / f"positions_{season}.parquet"


def _roster_path(team: str):
    """Cache key for one roster.

    Versioned in the filename rather than keyed on the shape. A roster cached
    under the old column name reads back as a frame the record builder cannot
    use - every ``status`` lookup misses, every player looks healthy, and the
    injury filter quietly stops binding while every other check still passes.
    That is a cache-invalidation bug that no type or shape check catches,
    because the stale frame is perfectly well-formed.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(team).strip().lower())
    return _cache_dir() / "rosters" / f"roster_v2_{slug}.parquet"


def _convention_cell(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-derive ``position`` from the listing under the G->F->C convention.

    Applied on READ rather than only at write time, for one reason: the cell is
    a policy, and a cached table is data. A v3 file written before 2026-10-25
    carries a league-primary cell that this pipeline no longer uses, and simply
    returning it would leave two conventions alive depending on when the file
    happened to be written - which is the exact inconsistency the policy was
    chosen to remove.

    The scan walks ``PLAYER_EPM_POSITION_PRIORITY`` in reverse and overwrites,
    so the result is the HIGHEST-priority letter the listing names. That is
    :func:`nba_sources.assign_positions`' rule expressed on the joined string,
    and it stays correct if the listing's own join order ever diverges from
    the priority order. A frame with no listing (the v1 outage fallback) is
    returned untouched: its single label is all the evidence there is.
    """
    if frame is None or not len(frame) or "positions" not in frame.columns:
        return frame
    out = frame.copy()
    listing = out["positions"].astype("object")
    cell = pd.Series(index=out.index, dtype="object")
    for position in reversed(tuple(config.PLAYER_EPM_POSITION_PRIORITY)):
        hit = listing.str.contains(position, regex=False).fillna(False)
        cell.loc[hit] = position
    out["position"] = cell
    return out


#: One pull per (cache root, season) per RUN. The slate phase and the feature
#: phase both ask for the same seasons inside one run, and a refresh they share
#: must cost one pull, not two. ``clear_positions_memo`` is called at the top
#: of ``master_pipeline.run`` so the scope is the run rather than the process:
#: a long-lived caller (a server that writes the ratings table) would otherwise
#: hold the first pull of the day forever, which is the freeze this whole
#: change exists to remove.
_POSITIONS_MEMO: dict = {}


def clear_positions_memo() -> None:
    """Forget every pull. Called once per pipeline run."""
    _POSITIONS_MEMO.clear()


def _fetch_positions(season: str, use_cache: bool = True,
                     refresh: bool = False) -> pd.DataFrame:
    """``player_id``/``position``/``positions`` for one season, one request each.

    ``positions`` carries the feed's full listing (a forward-centre is both),
    which is what the team position segments read; ``position`` stays the
    single collapsed cell the league prior divides by. When the pull cannot
    resolve at all, the v1 single-label cache is returned instead of nothing:
    a thinner segment beats a missing feature family, and the caller cannot
    tell the difference without the log saying so.

    ``refresh`` re-reads the season from the feed even when the cache is warm,
    and the pipeline asks for it on every run. That is the fix for a table that
    used to be frozen at the season's first pull: the cache was returned on any
    non-empty file with no TTL, so 2026-27 stayed at the 22 players of its
    opening night (written 2026-10-20) while the feed was answering 398 by
    2026-10-25. A completed season is stable, so its pull is usually identical
    - but the current season's is the whole point, and the same three requests
    answer both.

    A refresh writes only on a COMPLETE pull: all three positions resolved. A
    half-resolved pull never overwrites the file, because the failure mode that
    matters is the opposite of a missing file - a thin table that looks
    authoritative, which is how a season's positions can silently decay to
    whatever happened to be available at 7pm on opening night. What the caller
    then gets differs by contract: a normal run keeps serving the stored table
    (a thinner family beats a missing one), while a repull serves the partial
    frame and logs, because a repull measures rather than recalls.

    stats.nba.com publishes no POSITION column, so position is obtained by
    asking the ``PlayerPosition`` filter for G, F and C in turn. That is three
    requests, and each answers 500 intermittently under load - measured against
    the live endpoint, where four of five position codes came back 400 on the
    first try and then succeeded unchanged on a retry. So a single failure is
    retried, and a position that never resolves is LOGGED and skipped rather
    than aborting the pull: the consequence of a missing position cell is that
    its players carry no prior, which is a thinner rating rather than a wrong
    one, and losing two of three positions would at least still leave the
    ratings for the third.
    """
    memo_key = (str(_cache_dir()), season)
    if memo_key in _POSITIONS_MEMO:
        return _POSITIONS_MEMO[memo_key].copy()
    path = _positions_path(season)
    repull = _flag(FULL_REPULL_ENV)
    if repull:
        # The repull contract is that the FEED answers, never the file. Skip
        # the read; do NOT delete the file first. Deleting it bought nothing -
        # ``use_cache=False`` already guarantees the pull - and it destroyed
        # the last complete measurement before knowing whether the new pull
        # would succeed, so a rate-limited afternoon left no table at all
        # instead of the previous one.
        use_cache = False
        refresh = True
    if use_cache and not refresh:
        cached = _read_parquet(path)
        if len(cached):
            return _convention_cell(cached)
    by_position: dict = {}
    for position in config.PLAYER_EPM_POSITIONS:
        url = (f"{sources.PLAYER_POSITIONS_URL}?"
               f"{sources.position_query(season, position)}")
        for attempt in range(3):
            try:
                payload = http_json(url, STATS_HEADERS, timeout=45.0, attempts=1)
                by_position[position] = sources.players_at_position(payload)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    logger.warning("position %s for %s unresolved after 3 "
                                   "attempts (%s); its players carry no prior",
                                   position, season, _short(exc))
                else:
                    time.sleep(2.0)
    # The collapsed cell is the convention in EVERY season - see
    # nba_sources.assign_positions for the measurement that settled it. No
    # index request is made here any more: the cell it would have set cannot
    # be applied to the back seasons, and applying it only forward puts a step
    # in the middle of the training frame.
    frame = _convention_cell(sources.positions_frame(by_position))
    complete = all(by_position.get(p) for p in config.PLAYER_EPM_POSITIONS)
    if len(frame) and complete:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
            # Said on every run, at INFO, because "does this table actually get
            # repopulated?" was unanswerable from the log: a successful write
            # and a stale file looked identical.
            logger.info("positions for %s written: %d players from %d of %d "
                        "positions", season, len(frame), len(by_position),
                        len(config.PLAYER_EPM_POSITIONS))
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not cache %s (%s)", path.name, exc)
    elif len(frame):
        # A partial pull never replaces a complete table. Serving the thin
        # frame would also freeze it: the next run reads the cache unless it
        # refreshes, and a table that is merely short is indistinguishable
        # from one that is right.
        logger.warning(
            "position pull for %s resolved %d of %d positions (%d players); "
            "NOT writing it over the stored table",
            season, len(by_position), len(config.PLAYER_EPM_POSITIONS),
            len(frame))
        if repull:
            # A repull measures rather than recalls, so the stored table is
            # not a fallback here even though it is still on disk. The thin
            # frame is served so the run degrades instead of failing, and the
            # log above is the only honest statement about this season.
            pass
        else:
            previous = _read_parquet(path)
            if len(previous):
                logger.warning(
                    "keeping the stored table for %s (%d players) instead of "
                    "the partial pull", season, len(previous))
                frame = _convention_cell(previous)
    if not len(frame):
        if repull:
            # A repull measures the window itself: a stored legacy table
            # standing in for a refused feed is stored history dressed as a
            # fresh measurement. Return the empty pull (loudly missing, and
            # the G/F/C convention downstream) instead of the archive.
            logger.warning(
                "positions for %s unresolved under %s; returning empty "
                "rather than the stored legacy table", season,
                FULL_REPULL_ENV)
            return frame
        # Feed outage, not an empty league. The older caches still know who
        # plays what, and they can only ever be OLDER shapes, never wrong ones,
        # because v3 is only written from a live pull. v2 is tried first: it
        # carries the full listing the segments read, so an outage degrades the
        # COLLAPSED CELL to the convention while the nine features keep
        # resolving - which is the cheapest thing to lose. v1 is the last
        # resort and has no listing at all.
        for path_v2 in (_positions_path_v2(season), _positions_path_v1(season)):
            legacy = _read_parquet(path_v2)
            if not len(legacy):
                continue
            listing = ("the listing resolves" if "positions" in legacy.columns
                       else "the segments read the collapsed cell only")
            logger.warning("positions for %s unresolved; falling back to %s "
                           "(%d players) - %s until the feed answers",
                           season, path_v2.name, len(legacy), listing)
            served = _convention_cell(legacy)
            _POSITIONS_MEMO[memo_key] = served
            return served
    _POSITIONS_MEMO[memo_key] = frame
    return frame


ROSTER_HISTORY_ARCHIVE = "nba_roster_history.parquet"


def load_roster_history(cache_dir=None, delivery_dir=None) -> pd.DataFrame:
    """Union durable delivered observations with the local append-only ledger.

    Legacy position/ESPN caches have no membership observation instant and
    cannot be upgraded into this history. A corrupt record is reported.
    """
    root = Path(cache_dir) if cache_dir is not None else _cache_dir()
    delivery = Path(delivery_dir) if delivery_dir is not None else Path(config.DATA_DELIVERY_DIR)
    frames = [_read_parquet(delivery / ROSTER_HISTORY_ARCHIVE)]
    path = root / "roster_history.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                try:
                    item = json.loads(line)
                    frame = pd.DataFrame(item["players"])
                    frame["observed_at"] = item["observed_at"]
                    frame["season"] = item["season"]
                    frame["source"] = "nba_playerindex"
                    frames.append(frame)
                except (ValueError, KeyError, TypeError) as exc:
                    logger.warning("roster history line %d unreadable (%s)", number, exc)
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True) \
        if frames else pd.DataFrame()


def fetch_roster_history(cache_dir=None, delivery_dir=None) -> pd.DataFrame:
    """Observe CURRENT membership once per run, then retain it permanently.

    Completion time (UTC) is the knowledge floor: the endpoint supplies no
    transaction/publication instant. No cache mtime or past season query can
    backdate this observation. Failure leaves the dated history unchanged.
    """
    root = Path(cache_dir) if cache_dir is not None else _cache_dir()
    history = load_roster_history(root, delivery_dir)
    season = season_label(datetime.now(timezone.utc).date())
    url = f"{sources.PLAYER_INDEX_URL}?{sources.player_index_query(season)}"
    try:
        payload = http_json(url, STATS_HEADERS, timeout=30.0, attempts=2)
        observed = datetime.now(timezone.utc).isoformat()
        frame = sources.roster_membership(payload)
        if frame.empty:
            # Name the refusing rule: a bare "ambiguous" warning cannot be
            # diagnosed from the run log, and this one repeated every run.
            reason = sources.roster_refusal_reason(payload)
            raise ValueError("incomplete or ambiguous official league roster"
                             + (f" - {reason}" if reason else " - no active rows"))
    except Exception as exc:  # noqa: BLE001 - optional evidence must degrade visibly
        logger.warning("current roster unresolved (%s); using dated history/strict-prior appearances", _short(exc))
        return history
    item = {"observed_at": observed, "season": season,
            "players": frame.to_dict("records")}
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "roster_history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item) + "\n")
    except OSError as exc:
        logger.warning("roster observation not persisted (%s); current run only", exc)
    frame["observed_at"] = observed
    frame["season"] = season
    frame["source"] = "nba_playerindex"
    logger.info("observed official roster: %d players, %d teams, %s", len(frame), frame.team.nunique(), observed)
    return pd.concat([history, frame], ignore_index=True) if len(history) else frame


def _fetch_roster(team: str, use_cache: bool = True) -> pd.DataFrame:
    """One team's rostered athletes with a normalized availability status.

    ESPN's roster is the only source in this repo that publishes an NBA injury
    state, and it populates it sparsely by design - 7 of 76 rostered players in
    a four-team sample carried an entry, the rest were empty lists. An empty
    list is therefore the NORMAL case and means healthy, which is why a row is
    returned per athlete rather than only for the injured ones.
    """
    path = _roster_path(team)
    if _flag(FULL_REPULL_ENV):
        # The slate's availability is re-read under a repull like everything
        # else; a cached roster would serve yesterday's ESPN snapshot as
        # today's state.
        use_cache = False
    if use_cache:
        cached = _read_parquet(path)
        if len(cached):
            return cached
    url = sources.espn_roster_url(team)
    try:
        payload = http_json(url, ESPN_HEADERS, timeout=45.0, attempts=2)
    except Exception as exc:  # noqa: BLE001
        logger.warning("roster unavailable for %s (%s); its players are rated "
                       "as healthy", team, _short(exc))
        return pd.DataFrame(columns=["player_id", "team", "status",
                                     "raw_status", "published_at"])
    rows = sources.roster_availability(payload, team=team)
    if not rows:
        return pd.DataFrame(columns=["player_id", "team", "status",
                                     "raw_status", "published_at"])
    frame = pd.DataFrame(rows, columns=["player_id", "team", "status",
                                        "raw_status", "published_at"])
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not cache %s (%s)", path.name, exc)
    return frame


def injury_history_path():
    """Append-only store of every dated injury record ever observed."""
    return _cache_dir() / "injury_history.jsonl"


def record_injury_snapshot(roster: pd.DataFrame | None,
                           snapshot_date=None) -> int:
    """Append one dated snapshot to the permanent injury history.

    This is the instrument, not a cache. The roster endpoint publishes CURRENT
    state only, so nothing about the past can be reconstructed - which means
    every question about how a status behaved ("what fraction of day-to-day
    players actually played?") is unanswerable until records have been kept.
    Keeping them is cheap and the alternative is permanently unknowable.

    Written as JSONL and APPENDED, never rewritten: a store that is
    regenerated from today's endpoint contains exactly one day and answers
    nothing. A run that cannot append warns rather than raising, because a
    missing history row must not take down a run whose other work is valid.
    """
    if roster is None or not len(roster):
        return 0
    if "status" not in roster.columns:
        logger.warning("injury history not recorded: the roster frame has no "
                       "'status' column (columns=%s)",
                       list(roster.columns))
        return 0
    stamp = snapshot_date or date.today()
    path = injury_history_path()
    lines = []
    for record in roster.to_dict("records"):
        lines.append(json.dumps({
            "snapshot_date": str(stamp),
            "player_id": str(record.get("player_id")),
            "team": str(record.get("team") or ""),
            "status": record.get("status"),
            "raw_status": record.get("raw_status"),
            "published_at": (None if record.get("published_at") is None
                             or (isinstance(record.get("published_at"), float)
                                 and math.isnan(record.get("published_at")))
                             else str(record.get("published_at"))),
        }))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError as exc:
        logger.warning("could not append to %s (%s); injury history has a gap",
                       path.name, exc)
        return 0
    return len(lines)


def fetch_availability(teams, use_cache: bool = True) -> pd.DataFrame:
    """Availability for every team on the slate, one roster request each."""
    frames = []
    for team in dict.fromkeys(str(t).strip() for t in teams or [] if str(t).strip()):
        frame = _fetch_roster(team, use_cache=use_cache)
        if len(frame):
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["player_id", "team", "status",
                                     "raw_status", "published_at"])
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(subset=["player_id"]).reset_index(drop=True)


def _write_parquet(frame: pd.DataFrame, path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Normalize before writing, not only after reading: a frame written by
        # an older adapter holds different dtypes, and concatenating the two
        # produces a mixed column that ``to_parquet`` refuses with a type error
        # that names neither cause. This makes the cache self-healing.
        #
        # One writer at a time (see _CACHE_WRITE_LOCK): parallel sweep workers
        # each own a distinct cache path, so the lock is never contended in a
        # real sweep - it is here so that property holds by construction.
        with _CACHE_WRITE_LOCK:
            frame.to_parquet(path, index=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not write %s (%s); it will be refetched",
                       path.name, exc)


def _merge_cache(old: pd.DataFrame, new: pd.DataFrame,
                 keys: list[str]) -> pd.DataFrame:
    """Union two frames on ``keys``, newest row wins."""
    if old is None or old.empty:
        return new.reset_index(drop=True) if new is not None else pd.DataFrame()
    if new is None or new.empty:
        return old.reset_index(drop=True)
    combined = pd.concat([old, new], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(subset=keys, keep="last")
    return combined.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 1. The schedule - ESPN
# ---------------------------------------------------------------------------


def _slices(start: date, end: date, days: int) -> list[tuple[date, date]]:
    """Partition ``[start, end]`` into inclusive windows of at most ``days``.

    The shape MLB already uses for this job: ``results.SCHEDULE_CHUNK_DAYS``
    walks forward butting each window against the last, ``ingestion``'s
    ``pull_statcast`` logs one ``Chunk: a -> b`` line per window, and
    ``build_pbp_chunks`` partitions the same way from either end.  Windows are
    inclusive at both ends, so ``days=60`` is sixty calendar days and not
    sixty-one, and consecutive windows share no day.
    """
    if days < 1 or end < start:
        return []
    out: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        stop = min(cursor + timedelta(days=days - 1), end)
        out.append((cursor, stop))
        cursor = stop + timedelta(days=1)
    return out


class _DayWindows:
    """One bar per ``NBA_SLICE_DAYS`` window of a one-request-per-day sweep.

    This is MLB's progress shape copied at the level that matters, because
    MLB's bars are not MLB's code.  ``pybaseball.statcast`` wraps its per-day
    sub-requests in ``tqdm(total=len(date_range))`` and that bar is drawn
    inside the chunk loop which logs ``Chunk: a -> b``, so an operator
    watching a captured Kaggle cell sees three things per window: the line
    naming it, a bar walking ``0/N`` to ``N/N`` while the days are really
    being requested, and the ``-> N pitches`` line after it.

    A day-per-request sweep has the same work behind that bar, so the same
    three things are emitted here and each tick is a day actually walked.  The
    windows are for reporting only: which days are requested, how they are
    cached, and the sweep's budget are all unchanged.  MLB's own bar skips
    offseason days and totals 46 where the window has 60; this one does not
    skip, because an NBA window is a request for every day of it, and the days
    it did not skip are the days it did not have to ask about twice.
    """

    def __init__(self, start: date, end: date, slice_days: int, desc: str,
                 unit: str) -> None:
        self.windows = _slices(start, end, slice_days) or [(start, end)]
        self.desc = desc
        self.unit = unit
        #: Games, requests and cache hits since the current window opened.  The
        #: ``-> N`` line reports these, so the count is the window's own and
        #: not the sweep's running total.
        self.window_games = 0
        self.window_fetched = 0
        self.window_cached = 0
        self._at = 0
        self._lo = self._hi = start
        self.bar: progress._Bar | None = None
        self._ctx: Any | None = None

    def __enter__(self) -> "_DayWindows":
        return self

    def __exit__(self, *exc: Any) -> None:
        # Closes the window in flight on every exit, including the exceptional
        # one, so a sweep that dies mid-window still says where it got to.
        self._close()

    def _close(self) -> None:
        if self.bar is None:
            return
        logger.info("    -> %d game(s) over %d day(s) (%d fetched, %d from cache)",
                    self.window_games, (self._hi - self._lo).days + 1,
                    self.window_fetched, self.window_cached)
        # The bar is closed HERE rather than left to a stack of contexts, and
        # the difference is the whole display.  A stack unwinds in reverse at
        # the end of the sweep, so every window's bar would have stayed open
        # until the last day: they would have stacked on top of each other in
        # a terminal, emitted cursor-move escapes at each other in a captured
        # log, and - worst - the ``100%`` line for a window would have arrived
        # after the bar for the window three windows later.  MLB's log has them
        # in the order the work happened, and so does this one.
        ctx, self._ctx = self._ctx, None
        self.bar = None
        if ctx is not None:
            ctx.__exit__(None, None, None)
        self.window_games = self.window_fetched = self.window_cached = 0

    def day(self, day: date) -> progress._Bar:
        """The bar for ``day``, opening the window that contains it."""
        if self.bar is None or day > self._hi:
            self._close()
            self._lo, self._hi = self.windows[self._at]
            self._at += 1
            logger.info("  Chunk: %s -> %s", self._lo, self._hi)
            self._ctx = progress.track((self._hi - self._lo).days + 1,
                                       desc=self.desc, unit=self.unit)
            self.bar = self._ctx.__enter__()
        return self.bar

    def __len__(self) -> int:
        return len(self.windows)


def _season_bounds(first: int) -> tuple[date, date]:
    """The calendar span of the season that starts in year ``first``.

    October 1 through July 31 covers a regular season and its playoffs with room
    either side.  The span bounds what gets *asked for* and makes no claim about
    when games were actually played: a window that overhangs the end of a season
    returns nothing for the days past it, which is the same answer an unstarted
    season type already gives and is cached as one.
    """
    return date(first, 10, 1), date(first + 1, 7, 31)


def _answered_a_different_day(frame: pd.DataFrame, day: date) -> date | None:
    """The day ESPN answered with, when it was not the day that was asked for.

    ESPN's scoreboard takes a single ``dates=YYYYMMDD``.  Given a *range* it
    does one of two things, both measured on 2026-09-26: it answers HTTP 400, or
    - worse - it ignores the date entirely and returns whatever slate it
    currently holds.  A request for 2024-01-01 through 2024-03-01 came back 200
    with one event dated 2026-10-03.  Swept across a window, that produces a
    schedule that looks fine and is wrong: 18 requests, 18 copies of the same
    game, no error raised anywhere.

    So a response whose every game falls outside the day requested is treated as
    a refusal, and flows into the same consecutive-failure breaker a 403 does.
    A single stray game is not enough to condemn the response - the ET rollover
    is real, and a late start legitimately lands a game on the following day -
    which is why this asks whether *every* row is off rather than whether any
    is.
    """
    if frame.empty or "gameday" not in frame.columns:
        return None
    asked = pd.Timestamp(day)
    slop = pd.Timedelta(days=SCHEDULE_DAY_SLACK_DAYS)
    days = pd.to_datetime(frame["gameday"], errors="coerce").dropna()
    if days.empty:
        return None
    off = days[(days < asked - slop) | (days > asked + slop)]
    if len(off) == len(days):
        return off.min().date()
    return None


def _schedule_path(day: date):
    return _cache_dir() / "schedule" / f"{day:%Y%m%d}.parquet"


#: Columns the schedule parser emits beyond the contract's required set. A
#: cached day missing any of them was written by an older parser and is
#: refetched rather than trusted.
_SCHEDULE_PRESENT_COLUMNS = frozenset({"start_time_utc", "venue",
                                       "game_state", "game_status_detail"})


def _schedule_hit(frame: pd.DataFrame, path) -> bool:
    """Whether this cached day is usable by the current parser.

    A cache entry written before the schedule frame carried a tipoff, an arena
    and a game state reads back as a hit and silently yields empty values for
    all four. That is worse than a miss: the run reports a whole window of
    games with no tipoff while a freshly fetched day reports one, and the
    difference looks like flaky data rather than a stale cache. Treating a
    stale shape as a miss refetches only the days that are actually stale and
    overwrites them in place, so the cache heals without a version bump or a
    flag.

    An empty day is still a valid answer and stays a hit: most days in a window
    genuinely have no games, and their emptiness is the fact.
    """
    if not path.exists():
        return False
    if frame.empty:
        return True
    return _SCHEDULE_PRESENT_COLUMNS.issubset(frame.columns)


def _fetch_schedule(start: date, end: date,
                    workers: int | None = None) -> pd.DataFrame:
    """Every game in the window, from ESPN, one request per day.

    MLB's ``_espn_events_for_et_date`` solves the same problem for baseball by
    probing two UTC days and filtering on the converted Eastern date; that
    fix is applied inside the adapter instead, so a caller here only has to ask
    for an ET date and get that date's games.    An empty day is cached as an
    empty frame rather than retried forever: most days in a window are genuinely
    game-free, and treating those as failures would report a broken host.

    The sweep stays at one day per request because the endpoint does, and the
    rest of the pipeline is sliced at 60 days.  That asymmetry is the honest
    outcome, not an oversight: the reason is at the top of this module, and
    ``_answered_a_different_day`` is what stops the alternative from being
    attempted by accident and believed.  The 60-day windows are reported the
    way MLB reports its own - a ``Chunk:`` line, a bar counting the days in
    it, an ``-> N games`` line after it - which is reporting only and asks for
    exactly the same days in exactly the same order.

    A run of consecutive failures ends the sweep. That guard is not an
    optimization: against a refusing host this sweep does not fail quickly, it
    fails slowly, one burned timeout at a time, and the error it eventually
    raises blames the schedule rather than the host.

    The requests overlap (``workers``, ``NBA_PULL_WORKERS``) but the days are
    asked for in the same order, counted in the same order and delivered in
    the same order as the serial sweep this replaced; the aggregate request
    rate is capped by the ``NBA_SCHEDULE_PAUSE_SEC`` turnstile, not by the
    worker count. See the parallel-sweeps section for the measurement behind
    both.
    """
    if _flag(FULL_REPULL_ENV):
        logger.info("%s is set; every schedule day is refetched", FULL_REPULL_ENV)
    started = time.time()
    deadline = started + _float_env(SCHEDULE_BUDGET_ENV,
                                    DEFAULT_SCHEDULE_BUDGET_SEC)
    max_failures = _int_env(SCHEDULE_MAX_FAILURES_ENV,
                            DEFAULT_SCHEDULE_MAX_FAILURES)
    days = (end - start).days + 1
    frames: list[pd.DataFrame] = []
    fetched = cached = 0
    consecutive = 0
    last_reason = ""
    workers = _resolve_workers(workers)
    pause = _float_env(SCHEDULE_PAUSE_SEC_ENV, DEFAULT_SCHEDULE_PAUSE_SEC)
    pace = _Pace(pause)
    logger.info("schedule: %d day(s) from %s to %s, one request per day "
                "(ESPN's scoreboard has no date range); %d worker(s), at most "
                "one request start every %.2fs", days, start, end, workers,
                pause)

    def _serve_one(day: date) -> _ServeOutcome:
        """One day's whole serial body, ready to run on a worker.

        Cache read, budget check, probe, pace, fetch, wrong-day check, cache
        write - in the serial loop's order, because that order is load-bearing
        in two places: a warm day must never reach the network, and a day the
        budget has already spent must not be asked about or counted.
        """
        path = _schedule_path(day)
        if _flag(FULL_REPULL_ENV):
            # A repull must reach the network for every day. _schedule_hit
            # reports an existing empty file as a hit (an empty day stays
            # cached), so feeding it an emptied frame still serves the
            # stale file — the 2026-10-23 crash served 1,098 cached empties
            # as a "refetch" (0 fetched, 1,098 from cache) and died in
            # pd.concat. Bypass the hit check entirely under the flag.
            existing = None
        else:
            existing = _read_parquet(path)
            if _schedule_hit(existing, path):
                return _ServeOutcome("cached", existing)
        if time.time() > deadline:
            return _ServeOutcome("budget")
        try:
            # Deliberately outside the try below: a refusing probe is a fact
            # about the host rather than about this day, and the serial sweep
            # let it end the sweep instead of spending the failure breaker on
            # it once per day.
            _ensure_probed("espn")
        except HostUnavailable as exc:
            return _ServeOutcome("probe-refused", error=exc)
        pace.wait()
        try:
            payload = http_json(sources.espn_scoreboard_url(day), ESPN_HEADERS,
                                timeout=25.0, attempts=_int_env(
                                    SCHEDULE_ATTEMPTS_ENV,
                                    DEFAULT_SCHEDULE_ATTEMPTS))
            day_frame = sources.espn_schedule_frame(payload.get("events", []))
            answered = _answered_a_different_day(day_frame, day)
            if answered is not None:
                # Raised inside the same handler as a 403 on purpose: a
                # wrong answer and a refusal are the same operational
                # fact, and both must trip the breaker rather than be
                # cached as a day's schedule.
                raise HostUnavailable(
                    f"asked ESPN for {day} and every game it returned "
                    f"came back dated {answered}. Its scoreboard "
                    f"ignores a date it does not recognise and answers "
                    f"with whatever slate it currently holds")
        except HostUnavailable as exc:
            return _ServeOutcome("failed", error=exc)
        day_frame = day_frame.assign(_day=day)
        _write_parquet(day_frame, path)
        return _ServeOutcome("fetched", day_frame)

    with _DayWindows(start, end, _int_env(SLICE_DAYS_ENV, DEFAULT_SLICE_DAYS),
                     desc="schedule", unit="day") as windows:
        # The bar stays as bare as MLB's.  It names no window and carries no
        # running totals, because the ``Chunk:`` line above it names the window
        # and the ``-> N games`` line below it reports the result, and because a
        # bar line long enough to wrap turns into a staircase of escape
        # sequences in a captured log - which is the mess the operator is
        # watching, traded for detail that is already on screen twice.
        #
        # Consumption is in day order regardless of which worker finished
        # first, so the window bars, the counters and the failure breaker all
        # behave exactly as they did when the loop issued one request itself.
        queue = _prefetched((start + timedelta(days=offset)
                             for offset in range(days)), _serve_one, workers)
        try:
            for offset, (day, outcome) in enumerate(queue):
                with windows.day(day).item():
                    if isinstance(outcome, Exception):
                        # A parse bug, not a host problem: it surfaces here,
                        # at its own day, where the serial loop would have
                        # raised it.
                        raise outcome
                    if outcome.kind == "budget":
                        logger.warning(
                            "schedule sweep hit its budget after %d of %d days; "
                            "the rest is cached and the next run continues",
                            offset, days)
                        break
                    if outcome.kind == "probe-refused":
                        raise outcome.error
                    if outcome.kind == "cached":
                        cached += 1
                        windows.window_cached += 1
                        windows.window_games += (0 if outcome.frame.empty
                                                 else len(outcome.frame))
                        frames.append(outcome.frame)
                        continue
                    if outcome.kind == "failed":
                        consecutive += 1
                        last_reason = _short(outcome.error)
                        logger.warning(
                            "ESPN scoreboard unavailable for %s (%d in a row): %s",
                            day, consecutive, last_reason)
                        if consecutive >= max_failures:
                            remaining = days - offset - 1
                            raise ScheduleUnavailable(
                                f"ESPN's scoreboard failed {consecutive} days in "
                                f"a row (last {day}), so the sweep stopped rather "
                                f"than ask the same question {remaining} more "
                                f"time(s). It had spent "
                                f"{time.time() - started:.0f}s of its budget "
                                f"proving one thing, which is what a host refusing "
                                f"this client looks like: an instant 403, a "
                                f"connection that is accepted and then never "
                                f"answered, or an answer about a different day "
                                f"entirely. The last one was: {last_reason}. "
                                f"Nothing this pipeline sends will change any of "
                                f"them. Run where ESPN is reachable, or warm the "
                                f"cache here and re-run with --skip-pull."
                            ) from outcome.error
                        continue
                    consecutive = 0
                    fetched += 1
                    windows.window_fetched += 1
                    if not outcome.frame.empty:
                        windows.window_games += len(outcome.frame)
                        frames.append(outcome.frame)
        finally:
            # Ends the lookahead deterministically: in-flight days finish, and
            # days never submitted are never requested.
            queue.close()
    # Frames can hold only empties (every day cached-empty or fetched with
    # no games): the pre-filtered list is then empty and pd.concat raises
    # "No objects to concatenate" — the 2026-10-23 crash. Filter first so
    # the empty sweep returns empty and load_ingested raises the actionable
    # ScheduleUnavailable instead of a bare ValueError.
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    games = pd.concat(frames, ignore_index=True)
    games = games.drop_duplicates("game_id", keep="last")
    logger.info("schedule: %d games over %d days (%d fetched, %d from cache)%s",
                len(games), days, fetched, cached,
                _gate_note(fetched, days, started, pause, "day"))
    return games


# ---------------------------------------------------------------------------
# 2. The features - stats.nba.com LeagueGameLog
# ---------------------------------------------------------------------------


def _season_log_path(season: str, season_type: str, lo: date, hi: date):
    """Cache key for one slice.

    The window is part of the key on purpose. A whole-season file and a 60-day
    file are not interchangeable, and a key loose enough to let one stand in for
    the other would let a run assemble its window from whichever granularity
    happened to be on disk - which is how a feature set quietly stops being the
    same feature set twice.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "_", season_type)
    return (_cache_dir() / "season_logs"
            / f"log_{season}_{slug}_{lo:%Y%m%d}_{hi:%Y%m%d}.parquet")


def _season_log_units(start: date, end: date,
                      days: int) -> list[tuple[str, str, int, date, date]]:
    """The entire season-log pull, enumerated before a single request is made.

    One unit is one ``(season, season type, window)`` request, and the windows
    are ``days``-wide slices of each season's overlap with the requested window.
    Enumerating first is what lets the progress bar carry a real total instead
    of an unknown, and it makes the cost of the pull knowable before it is paid:
    a 1,024-day window over three seasons is 32 requests, not the 8 the
    per-season shape asked for, and an operator is better served knowing that up
    front than after the last one.
    """
    units: list[tuple[str, str, int, date, date]] = []
    for first in season_starts(start, end):
        label = f"{first}-{str(first + 1)[2:]}"
        season_lo, season_hi = _season_bounds(first)
        for lo, hi in _slices(max(start, season_lo), min(end, season_hi), days):
            for season_type, game_type in (
                    (sources.SEASON_TYPE_REGULAR, config.GAME_TYPE_REG),
                    (sources.SEASON_TYPE_PLAYOFFS, config.GAME_TYPE_POST)):
                units.append((label, season_type, game_type, lo, hi))
    return units


def _fetch_season_logs(start: date, end: date,
                      workers: int | None = None) -> pd.DataFrame:
    """Every player line in the window, one request per 60-day slice.

    ``LeagueGameLog`` already accepts ``DateFrom``/``DateTo`` - the pull has
    always sent both, empty, on every request - so the window is a parameter of
    the existing query rather than a new one.  Verified before this was built:
    a 60-day slice of 2023-24 returned 8,627 player rows across 405 games in
    1.98s against 26,401 rows in 2.84s for the unfiltered season, and each
    slice's game set was a strict subset of the season's while a single-day
    window nested inside its slice.  The union of the slices is therefore the
    season, which is the only property that makes slicing free rather than
    lossy.

    There is no fallback and no partial substitute. If a slice cannot be read
    the run reports which one failed and stops, because a feature set
    assembled from a different set of games each run is not a feature set - it
    is a series of unrelated models wearing one name.
    """
    slice_days = _int_env(SLICE_DAYS_ENV, DEFAULT_SLICE_DAYS)
    units = _season_log_units(start, end, slice_days)
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    max_failures = _int_env(SCHEDULE_MAX_FAILURES_ENV,
                            DEFAULT_SEASON_LOG_MAX_FAILURES)
    consecutive = 0
    stopped_early = False
    fetched = 0
    workers = _resolve_workers(workers)
    pause = _float_env(SEASON_LOG_PAUSE_SEC_ENV, DEFAULT_SEASON_LOG_PAUSE_SEC)
    pace = _Pace(pause)
    logger.info("season log: %d request(s) of up to %d day(s) over %s..%s "
                "(%s overrides the width); %d worker(s)",
                len(units), slice_days, start, end, SLICE_DAYS_ENV, workers)

    def _serve_one(unit) -> _ServeOutcome:
        """One slice's whole serial body, ready to run on a worker.

        There is no budget here (34 requests, not 3,461), so a worker owns
        exactly one slice: read the cache, and on a miss, pace, fetch, rename
        and write. The failure breaker stays entirely in the main thread,
        counted in slice order, which is what keeps "two consecutive failures
        stop the pull" meaning what it always meant.
        """
        label, season_type, game_type, lo, hi = unit
        path = _season_log_path(label, season_type, lo, hi)
        if _flag(FULL_REPULL_ENV):
            try:
                path.unlink()
            except OSError:
                pass
        cached = _read_parquet(path)
        if path.exists():
            # ``path.exists()`` rather than ``not cached.empty``: a
            # window with no games in it is cached as an empty file, and
            # testing the frame instead would re-ask for that window on
            # every run forever - which is exactly the "has not started
            # yet" answer this cache exists to remember.
            return _ServeOutcome("cached", cached)
        url = (f"{sources.SEASON_LOG_URL}?"
               f"{sources.season_log_query(label, season_type, lo, hi)}")
        _ensure_probed("stats")
        pace.wait()
        try:
            # The season log is the ONE feature source with no
            # second source (see the raise below), so it gets the
            # deepest patience in the file. The 2026-09-29 Kaggle
            # run stopped the whole pipeline because one slice hit
            # a slow patch: each 90s attempt itself succeeded with
            # 2026-05-29..2026-07-27 in the previous run and the
            # neighbors succeeded seconds later, but 3 attempts
            # with 2s/4s backoff spent ~4.7 minutes and quit. A
            # slow host is not a dead host; the deadline doubles
            # and the count triples so a transient brownout costs
            # minutes instead of the run.
            payload = http_json(url, STATS_HEADERS, timeout=90.0,
                                attempts=SEASON_LOG_ATTEMPTS)
        except HostUnavailable as exc:
            return _ServeOutcome("failed", error=exc)
        log = _result_set_to_frame(payload)
        log = sources.rename_log(log)
        log = log.assign(game_type=game_type)
        _write_parquet(log, path)
        return _ServeOutcome("fetched", log, extra=len(log))

    with progress.track(len(units), desc="season log slices",
                        unit="slice") as bar:
        started = time.time()
        queue = _prefetched(iter(units), _serve_one, workers)
        try:
            for number, (unit, outcome) in enumerate(queue, start=1):
                label, season_type, game_type, lo, hi = unit
                # No postfix on the bar: the ``Chunk:`` line inside this block
                # already names the window, the season and the type, and a bar
                # that repeated them would be the longest line in the log.
                with bar.item():
                    # MLB's chunked pulls announce each window as they take it
                    # (``Chunk: start -> end``). The season and type ride along
                    # because two seasons are in flight at once near an October
                    # boundary, and a bare date range would not say which one.
                    # Consumption is in slice order however the workers
                    # finished, so the Chunk lines, the counters and the
                    # breaker are the serial sweep's, message for message.
                    logger.info("  Chunk: %s -> %s  %s %s", lo, hi, label,
                                season_type)
                    if isinstance(outcome, Exception):
                        # A parse bug, not a host problem: it surfaces here,
                        # at its own slice, where the serial loop raised it.
                        raise outcome
                    if outcome.kind == "cached":
                        if outcome.frame.empty:
                            logger.info("%s %s %s..%s: cached, no games in this "
                                        "window", label, season_type, lo, hi)
                        else:
                            logger.info("%s %s %s..%s: %d rows from cache", label,
                                        season_type, lo, hi, len(outcome.frame))
                            frames.append(outcome.frame)
                        consecutive = 0
                        continue
                    if outcome.kind == "failed":
                        consecutive += 1
                        failures.append(f"{label} {season_type} {lo}..{hi}: "
                                        f"{_short(outcome.error)}")
                        logger.error("stats.nba.com season log unavailable, %s %s "
                                     "%s..%s (%d in a row): %s", label, season_type,
                                     lo, hi, consecutive, _short(outcome.error))
                        if consecutive >= max_failures:
                            logger.error("NBA season-log pull stopping after %d "
                                         "consecutive failures; the endpoint is not "
                                         "answering, so the remaining %d slice(s) "
                                         "would only repeat it.", consecutive,
                                         len(units) - number)
                            stopped_early = True
                            break
                        continue
                    consecutive = 0
                    fetched += 1
                    log = outcome.frame
                    if log.empty:
                        # A window nobody has played in answers with zero rows.
                        # That is an answer, not a failure, and caching it
                        # stops the next run asking again.
                        logger.info("%s %s %s..%s: no rows (no games in this "
                                    "window)", label, season_type, lo, hi)
                    else:
                        logger.info("%s %s %s..%s: %d player rows", label,
                                    season_type, lo, hi, len(log))
                    frames.append(log)
        finally:
            # Ends the lookahead deterministically: in-flight slices finish,
            # slices never submitted are never requested.
            queue.close()
    if failures:
        stopped = (" The pull stopped early rather than work through the "
                   "remaining slices, because the endpoint was not answering "
                   "and each of them would have burned its full timeout to say "
                   "the same thing." if stopped_early else "")
        raise SeasonLogUnavailable(
            "stats.nba.com could not return the season log for "
            f"{len(failures)} slice(s): {'; '.join(failures)}."
            f"{stopped} There is no second feature source, so a missing "
            "season log is a stopped run rather than a thinner one. Re-run "
            "where stats.nba.com is reachable, or warm the cache.")
    # Same all-empty guard as the schedule sweep: pd.concat on a
    # fully-filtered list raises "No objects to concatenate".
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    logger.info("season log: %d player row(s) over %d slice(s)%s",
                sum(len(f) for f in frames), len(units),
                _gate_note(fetched, len(units), started, pause, "slice"))
    return _dedupe_player_games(pd.concat(frames, ignore_index=True))


#: The identity of a player line: one row per player per game per season.
#: ``SEASON_ID`` is in the key because a player can appear in the same
#: ``nba_game_id`` under two season codes only if the upstream re-issued a
#: game, and the day is excluded because a game id already fixes the day.
PLAYER_GAME_KEY = ["nba_game_id", "player_id", "SEASON_ID"]


def _dedupe_player_games(log: pd.DataFrame) -> pd.DataFrame:
    """One row per player per game, asserted rather than assumed.

    The slices enumerated by :func:`_season_log_units` partition the window
    with no shared day and the seasons do not overlap, so a duplicate can only
    come from upstream returning a player twice inside one window. That has not
    happened, and the invariant is cheap to keep true: a doubled row silently
    doubles ``prior_eff``, ``prior_minutes`` and the game count in the player
    rating, which overstates a player's sample without any error anywhere.

    Note the cache directory deliberately holds several granularities at once -
    a whole-season file beside the 60-day slices - so anything that reads that
    directory by glob rather than by the enumerated windows will double count
    every game. This function is the seat of that invariant for the pipeline;
    it cannot police an external reader.
    """
    missing = [c for c in PLAYER_GAME_KEY if c not in log.columns]
    if missing:
        # Nothing to key on yet (an empty or unexpectedly-shaped frame). The
        # caller validates emptiness, so returning is not hiding a failure.
        return log
    before = len(log)
    out = log.drop_duplicates(subset=PLAYER_GAME_KEY, keep="first")
    dropped = before - len(out)
    if dropped:
        logger.warning("season log: dropped %d duplicate player-game row(s) "
                       "on %s; upstream returned the same player twice in one "
                       "window", dropped, PLAYER_GAME_KEY)
    return out.reset_index(drop=True)


def _result_set_to_frame(payload: Any) -> pd.DataFrame:
    """``resultSets[0]`` into a frame, whichever header shape came back.

    stats.nba.com answers some endpoints with ``headers`` as a list of strings
    and others as a list of objects carrying ``columnNames``. Assuming either
    one produces a frame of the wrong width and a downstream error about a
    column that should exist.
    """
    result_sets = (payload or {}).get("resultSets") or []
    if not result_sets:
        return pd.DataFrame()
    first = result_sets[0]
    rows = first.get("rowSet") or []
    if not rows:
        return pd.DataFrame()
    headers = first.get("headers")
    if isinstance(headers, list) and headers and isinstance(headers[0], dict):
        columns = headers[0].get("columnNames") or []
    else:
        columns = list(headers or [])
    if not columns:
        columns = [f"col{i}" for i in range(len(rows[0]))]
    width = len(columns)
    # A short row is padded rather than dropped: dropping loses a player line
    # silently, and a padded one becomes a NaN that the coverage report sees.
    padded = [list(r) + [None] * (width - len(r)) if len(r) < width else list(r)[:width]
              for r in rows]
    return pd.DataFrame(padded, columns=columns)


# ---------------------------------------------------------------------------
# 3. Play-by-play - stats.nba.com playbyplayv3
# ---------------------------------------------------------------------------


def _pbp_path(nba_game_id: str):
    return _cache_dir() / "play_by_play" / f"pbp_{nba_game_id}.parquet"


#: The delivered union of every play-by-play rollup prior runs have produced.
#: The per-game parquet cache lives on the MACHINE, and the production host's
#: machine is ephemeral: a cloud run starts from an empty cache, re-sweeps the
#: same newest slice, and the band behind it stays unmeasured forever - which
#: is exactly what the 2026-09-29 20:13 run showed ("1500 fetched, 0 from
#: cache" on every run, 1,962 games permanently forward-filled). The injury
#: designations solved this same problem by shipping the archive in the
#: delivery; the rollup gets the same treatment.
EVENT_ROLLUP_ARCHIVE = "nba_event_rollups.parquet"


def read_event_rollup_archive(directory) -> pd.DataFrame:
    """Read the shipped rollup union; empty when absent or malformed.

    Like every cache read, a missing or unreadable archive degrades to empty
    rather than failing the run - a cold run is the state this only improves.
    """
    frame = _read_parquet(Path(directory) / EVENT_ROLLUP_ARCHIVE)
    if frame.empty or not {"game_id", "team"}.issubset(frame.columns):
        return pd.DataFrame()
    out = frame.copy()
    out["game_id"] = out.game_id.astype(str)
    out["team"] = out.team.astype(str)
    return out.drop_duplicates(subset=["game_id", "team"], keep="last")


def _absorb_event_rollup_archive(team_events: pd.DataFrame,
                                 games: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fold the shipped rollup archive into this run's team_events.

    Fresh rollups win over archived ones for the same (game_id, team); rows
    for games outside the current window are dropped, so a stale archive can
    never inject a game the schedule does not know. This runs BEFORE the
    feature frame is built, so a cold machine's run trains on measured event
    profiles instead of forward-filled ones - the difference between the
    62.73% honest baseline coverage of 2026-09-29 and full coverage once the
    archive has seen one complete sweep.

    Returns ``(union, absorbed)`` where ``absorbed`` is the SORTED list of
    ``game_id|team`` keys that came from the archive - the run's own sweep
    did not measure them. The 2026-10-08 coverage audit found both paths
    feeding one frame with no provenance anywhere (1,414 team-games from the
    archive in that window) and asked the manifest to say which team-games
    came from which path; a bare count cannot answer that.
    """
    if _flag(FULL_REPULL_ENV):
        # A repull measures the whole window itself: folding the shipped
        # archive in would let a game this run did not measure arrive
        # dressed as measured. Gaps stay gaps (forward-filled downstream),
        # never silently historical.
        if team_events is not None and len(team_events):
            logger.info("event rollup archive not absorbed under %s; this "
                        "run's sweep of %d team-game(s) is the only source",
                        FULL_REPULL_ENV, len(team_events))
        return team_events, []
    archive = read_event_rollup_archive(Path(config.DATA_DELIVERY_DIR))
    if archive.empty or games is None or games.empty or "game_id" not in games.columns:
        return team_events, []
    archive = archive[archive.game_id.isin(games.game_id.astype(str))]
    if archive.empty:
        return team_events, []
    base = team_events if team_events is not None and len(team_events) else pd.DataFrame()
    if not base.empty:
        pair = archive.game_id.str.cat(archive.team, sep="|")
        fresh = base.game_id.astype(str).str.cat(base.team.astype(str), sep="|")
        archive = archive[~pair.isin(set(fresh))]
        if archive.empty:
            return team_events, []
        union = pd.concat([base, archive], ignore_index=True)
    else:
        union = archive
    absorbed = sorted(archive.game_id.astype(str)
                      .str.cat(archive.team.astype(str), sep="|"))
    return union, absorbed


def _fetch_play_by_play(games: pd.DataFrame,
                       workers: int | None = None) -> tuple[pd.DataFrame, dict]:
    """The action list for the games in the window, one request per game.

    Cached per game, and the sweep is UNBOUNDED: every game the season log
    has identified is in the target set, every run. The per-game cache and
    the delivered rollup archive make that affordable - a warm cache replays
    the whole history from disk, and one complete sweep is permanent for
    every later run on any machine. The budget stays only as a backstop
    against a dead or throttling endpoint, not as a selection mechanism.

    Only games the season log has already identified are requested. A game the
    log has not seen has no ``nba_game_id`` because nobody has played it, and a
    scheduled game has no play-by-play to fetch. A row whose id is missing
    outright (NaN/None/empty) is likewise not a target: stringified it would
    sail through a length filter and buy a guaranteed 400 from the host.
    """
    info: dict[str, Any] = {"enabled": _flag(PBP_ENABLED_ENV, True),
                            "requested": 0, "cached": 0, "fetched": 0,
                            "failed": 0, "unattributed_rebounds": 0,
                            "tripped": False}
    if not info["enabled"]:
        logger.info("%s is off; play-by-play is not fetched", PBP_ENABLED_ENV)
        return pd.DataFrame(), info
    raw_ids = games.get("nba_game_id", pd.Series(dtype=str)).astype(str)
    # A missing id stringifies as "nan" (or "none"/"null" further downstream),
    # which passes a bare length filter. The 2026-09-30 sweep paid for that:
    # it requested playbyplayv3?GameID=nan, collected a guaranteed HTTP 400,
    # and reported "1 unavailable" every run. A game with no id has nothing
    # to fetch - it is not a target, it is a nameless row - so it is dropped
    # here, by name, instead of being spent against the host.
    missing_id = (raw_ids.isna()
                   | raw_ids.str.strip().str.lower().isin(
                       ["", "nan", "nat", "none", "null"]))
    if missing_id.any():
        # A nameless row is invisible in every downstream table, so the
        # warning names each one (day + matchup); the count alone told
        # the 2026-10-01 run "16" and nothing about WHICH 16.
        _nameless = games.loc[missing_id]
        _labeled = []
        for _, row in _nameless.iterrows():
            _day = pd.to_datetime(row.get("gameday"), errors="coerce")
            _when = _day.date().isoformat() if pd.notna(_day) else "?"
            _labeled.append(
                f"{row.get('game_id', '?')} ({_when} "
                f"{row.get('home_team', '?')}@{row.get('away_team', '?')})")
        logger.warning(
            "%d game(s) carry no NBA game id; they have no play-by-play "
            "to fetch and are not swept: %s",
            int(missing_id.sum()), ", ".join(_labeled[:25])
            + (f" (+{len(_labeled) - 25} more)" if len(_labeled) > 25
               else ""))
    eligible = (games.loc[~missing_id]
                .drop_duplicates("nba_game_id")
                .sort_values("gameday"))
    if eligible.empty:
        logger.warning("no game in the window has an NBA game id, so there is "
                       "no play-by-play to fetch")
        return pd.DataFrame(), info

    # REACH: every eligible game, always. (Directive 2026-09-29: no game
    # limitation in ingestion, features, or feature engineering.) The retired
    # cap/lookback selection is what froze the 2024 band permanently on the
    # ephemeral production host. There is no selection step left to reason
    # about: the target set is the whole eligible list, the per-game cache
    # makes the repeat cost disk-reads, and the delivered rollup archive
    # makes one sweep permanent across hosts.
    uncached = [str(gid) for gid in eligible.nba_game_id
                if not _pbp_path(str(gid)).exists()]
    if uncached:
        logger.info("play-by-play backfill: %d game(s) have no cached "
                    "rollup; the sweep covers the full window",
                    len(uncached))
    else:
        logger.info("play-by-play backfill: cache complete, nothing to fill")
    targets = eligible
    workers = _resolve_workers(workers)
    logger.info("play-by-play: %d candidate game(s), sweeping %d on %d "
                "worker(s), at most one request start every %.2fs",
                len(eligible), len(targets), workers,
                _float_env(PBP_PAUSE_SEC_ENV, DEFAULT_PBP_PAUSE_SEC))

    with progress.track(len(targets), desc="play-by-play", unit="game") as bar:
        started = time.time()
        deadline = started + _float_env(PBP_BUDGET_ENV, DEFAULT_PBP_BUDGET_SEC)
        pause = _float_env(PBP_PAUSE_SEC_ENV, DEFAULT_PBP_PAUSE_SEC)
        pace = _Pace(pause)
        max_failures = _int_env(PBP_MAX_FAILURES_ENV, DEFAULT_PBP_MAX_FAILURES)
        consecutive = 0
        frames: list[pd.DataFrame] = []

        def _serve_one(item) -> _ServeOutcome:
            """One game's whole serial body, ready to run on a worker.

            Cache read, budget check, probe, pace, fetch, parse, write - in
            the serial loop's order, for the two reasons the schedule sweep
            keeps its own: a warm game must never reach the network, and a
            game the budget has already spent must not be asked about.
            """
            nba_id, gameday = item
            path = _pbp_path(nba_id)
            if _flag(FULL_REPULL_ENV):
                # A repull re-measures every game: the per-game cache is
                # dropped first so a stale sweep can never serve as a fresh
                # one (schedule and season log already bypass theirs under
                # the flag). A game the host then refuses stays a gap -
                # honestly missing, not quietly historical.
                try:
                    path.unlink()
                except OSError:
                    pass
                existing = pd.DataFrame()
            else:
                existing = _read_parquet(path)
            if not existing.empty:
                return _ServeOutcome("cached", existing)
            if time.time() > deadline:
                return _ServeOutcome("budget")
            url = (f"{sources.PLAY_BY_PLAY_URL}?"
                   f"{sources.play_by_play_query(nba_id)}")
            try:
                # A refusal at the probe is about the host, not about this
                # game, and it is not worth re-testing once per game: every
                # one of them would fail identically for the same reason.
                # Play-by-play is optional - the event features it feeds are
                # forward-filled without it - so this ends the sweep and not
                # the run.
                _ensure_probed("stats")
            except HostUnavailable as exc:
                return _ServeOutcome("probe-refused", error=exc)
            pace.wait()
            try:
                # 2026-10-02: a stats.nba.com 502 burst beat two attempts
                # and cost three games their sweep, while retries on
                # neighbouring games succeeded seconds later - a flaky
                # gateway, not a refusal. A third attempt (2s/4s backoff)
                # rides that out at near-zero cost; the probe and the
                # consecutive-failure trip still bound a dead host, and
                # the archive absorbs any gap that survives anyway.
                payload = http_json(url, STATS_HEADERS, timeout=45.0, attempts=3)
            except HostUnavailable as exc:
                return _ServeOutcome("failed", error=exc)
            actions = sources.play_by_play_actions(payload, nba_id, gameday)
            if actions.empty:
                return _ServeOutcome("empty")
            unattributed = sources.unattributed_rebounds(actions)
            _write_parquet(actions, path)
            return _ServeOutcome("fetched", actions, extra=unattributed)

        # Consumed in gameday order however the workers finished, so the
        # counters, the failure breaker and the delivered frame are the
        # serial sweep's - and the lookahead stops SUBMITTING the moment a
        # breaker or the budget trips, so a refusing host costs a handful of
        # extra requests rather than the whole window.
        queue = _prefetched(((str(row.nba_game_id), row.gameday)
                             for _, row in targets.iterrows()),
                            _serve_one, workers)
        try:
            for number, ((nba_id, _gameday), outcome) in enumerate(queue,
                                                                  start=1):
                with bar.item(nba_id):
                    if isinstance(outcome, Exception):
                        # A parse bug, not a host problem: it surfaces here,
                        # at its own game, where the serial loop raised it.
                        raise outcome
                    if outcome.kind == "cached":
                        info["cached"] += 1
                        frames.append(outcome.frame)
                        continue
                    if outcome.kind == "budget":
                        logger.warning("play-by-play sweep hit its budget at %d "
                                       "of %d games; the rest is cached and the "
                                       "next run continues", number - 1,
                                       len(targets))
                        break
                    info["requested"] += 1
                    if outcome.kind == "probe-refused":
                        info["tripped"] = True
                        logger.error("play-by-play sweep not started: %s",
                                     _short(outcome.error))
                        break
                    if outcome.kind == "failed":
                        info["failed"] += 1
                        consecutive += 1
                        # Log sparsely: a budget-limited sweep can hit
                        # thousands of these.
                        if info["failed"] <= 3 or info["failed"] % 50 == 0:
                            logger.warning("play-by-play unavailable for %s: %s",
                                           nba_id, _short(outcome.error))
                        if consecutive >= max_failures:
                            # Not fatal. Play-by-play feeds a trailing feature
                            # that is forward-filled across games without it, so
                            # a run with no play-by-play is a thinner model
                            # rather than a wrong one. What is not acceptable is
                            # spending the whole budget rediscovering a refusal
                            # once per game, so the sweep stops and says why.
                            info["tripped"] = True
                            logger.error(
                                "play-by-play sweep stopping after %d games in "
                                "a row could not be read; stats.nba.com is "
                                "refusing this client, and the remaining %d "
                                "game(s) would only repeat it. The run continues "
                                "with no play-by-play, so the event features "
                                "will be absent from the model rather than "
                                "wrong.", consecutive, len(targets) - number + 1)
                            break
                        continue
                    consecutive = 0
                    if outcome.kind == "empty":
                        logger.warning("play-by-play for %s returned no actions",
                                       nba_id)
                        info["failed"] += 1
                        continue
                    info["unattributed_rebounds"] += outcome.extra
                    frames.append(outcome.frame)
                    info["fetched"] += 1
        finally:
            # Ends the lookahead deterministically: in-flight games finish,
            # games never submitted are never requested.
            queue.close()
    logger.info("play-by-play: %d fetched, %d from cache, %d unavailable%s",
                info["fetched"], info["cached"], info["failed"],
                _gate_note(info["requested"], len(targets), started, pause,
                           "game"))
    if not frames:
        return pd.DataFrame(), info
    return pd.concat(frames, ignore_index=True), info


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _attach_game_ids(games: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """Join the schedule to the season log on (date, and the two teams).

    This is the seam where the two vendors meet. The key is deliberately
    ORIENTATION-FREE - a date plus the unordered pair of teams - because the
    season log's matchup text cannot be trusted for which side was home. It
    spells the matchup from each row's own team's perspective, and for 5 games
    in the 2024-25 log it uses ``@`` on both sides, so ``WAS @ MIA`` appears on
    WAS's rows even though WAS is home. Keying on the ordered pair therefore
    fails to match those games, and a rule that guesses which spelling to keep
    inverts the sides of every game it guesses about - which is a schedule that
    looks entirely normal and poisons the 65-point home advantage in Elo.

    So the log contributes only the NBA game id and the schedule contributes
    home/away, and the key is the one fact both upstreams agree on: these two
    teams played on this date. A team plays at most once a day, so that key is
    unique, which is what makes the one-to-one validation meaningful.

    "At most once a day" held until the 2026 all-star, which was a four-game
    tournament on one date and played the same two squads twice. Two schedule
    rows then carried the same key and the merge refused to proceed. The
    adapter now drops non-franchise participants, so that event is gone before
    it reaches here - but the assumption is still an assumption about the
    world rather than about the data, so a collision is resolved rather than
    raised. Losing one game to a duplicate key is recoverable; losing the run
    is not.
    """
    if log.empty or games.empty:
        return games.assign(nba_game_id="")
    log_games = sources.games_from_log(log)
    if log_games.empty:
        return games.assign(nba_game_id="")
    keys = log_games[["pair_key", "nba_game_id"]]
    if keys.pair_key.duplicated().any():
        dupes = int(keys.pair_key.duplicated().sum())
        logger.warning("the season log reports %d date/team-pair key(s) twice; "
                       "the schedule join may multiply rows", dupes)
    out = games.drop(columns=["nba_game_id"], errors="ignore").copy()
    out["pair_key"] = [sources.pair_key(g, a, b) for g, a, b in
                       zip(out.gameday, out.home_team, out.away_team)]
    if out.pair_key.duplicated().any():
        collided = out.loc[out.pair_key.duplicated(keep=False), "pair_key"]
        logger.warning(
            "%d schedule game(s) share a date/team-pair key that the join "
            "assumes is unique - %s. The key cannot tell them apart, so the "
            "extra game(s) are dropped rather than allowed to fail the run.",
            len(collided), "; ".join(sorted(set(collided))[:5]))
        out = out.drop_duplicates("pair_key", keep="first")
    merged = out.merge(keys, on="pair_key", how="left", validate="one_to_one")
    missing = int((merged.nba_game_id.fillna("") == "").sum())
    if missing:
        # The count alone cannot tell a neutral-site exhibition from a
        # broken join, so each unmatched game is named by day and
        # matchup - the 2026-10-01 run logged "16" with no way to see
        # which 16.
        _unmatched = merged.loc[merged.nba_game_id.fillna("") == ""]
        # A game that has not been played cannot have a season-log row, so
        # counting it beside a settled game that is missing one made nine
        # expected rows read as a join failure every night (2026-11-13 log).
        if {"home_score", "away_score"}.issubset(_unmatched.columns):
            _settled_mask = (_unmatched["home_score"].notna()
                             & _unmatched["away_score"].notna())
        else:
            _settled_mask = pd.Series(False, index=_unmatched.index)
        _labeled = []
        for _, row in _unmatched[_settled_mask].iterrows():
            _day = pd.to_datetime(row.get("gameday"), errors="coerce")
            _when = _day.date().isoformat() if pd.notna(_day) else "?"
            _labeled.append(
                f"{row.get('game_id', '?')} ({_when} "
                f"{row.get('home_team', '?')}@{row.get('away_team', '?')})")
        if len(_labeled):
            logger.warning("%d settled game(s) have no season-log match; they "
                           "have no player lines and no play-by-play: %s",
                           len(_labeled), ", ".join(_labeled[:25])
                           + (f" (+{len(_labeled) - 25} more)"
                              if len(_labeled) > 25 else ""))
        _pending_rows = _unmatched[~_settled_mask]
        if len(_pending_rows):
            _days = pd.to_datetime(_pending_rows.get("gameday"),
                                   errors="coerce").dropna()
            logger.info("%d scheduled game(s) are not yet played, so they "
                        "have no season-log row yet%s; that is a pending "
                        "slate, not a join failure",
                        len(_pending_rows),
                        (f" (gamedays {_days.min().date()}.."
                         f"{_days.max().date()})" if len(_days) else ""))
    known = set(merged.nba_game_id.dropna().astype(str)) - {""}
    orphaned = log_games[~log_games.nba_game_id.astype(str).isin(known)]
    if len(orphaned):
        # Only worth reporting when the schedule covered the log's dates. In a
        # short window the log returns whole seasons, so most of it is outside
        # the schedule on purpose and saying so would be noise.
        in_window = orphaned[
            pd.to_datetime(orphaned.gameday).dt.normalize().between(
                pd.to_datetime(out.gameday).min(),
                pd.to_datetime(out.gameday).max())]
        if len(in_window):
            logger.warning("%d game(s) in the season log fall inside the "
                           "schedule window but are absent from it; the "
                           "schedule is missing those dates", len(in_window))
    return merged.drop(columns=["pair_key"])


def _with_contract_ids(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Put the contract's ``game_id`` on the log rows, and drop the rest.

    The log only knows stats.nba.com's game id. Adding the schedule's id once,
    here, is what lets the player frame and the team rollup key on the same
    identity the published artifacts use.

    Rows that found no schedule game are DROPPED rather than kept with an empty
    id. A season log returns whole seasons, so a short window leaves most of
    its rows unmatched; keeping them would put thousands of feature rows with
    no game into the frames, and they would all share one empty ``game_id`` -
    which is indistinguishable, to every duplicate check, from thousands of
    genuinely duplicated players.
    """
    mapping = (games[["nba_game_id", "game_id"]]
               .dropna(subset=["nba_game_id"])
               .drop_duplicates("nba_game_id"))
    out = log.drop(columns=["game_id"], errors="ignore").merge(
        mapping, on="nba_game_id", how="left")
    out["game_id"] = out.game_id.fillna("").astype(str)
    unmatched = int((out.game_id == "").sum())
    if unmatched:
        logger.info("%d season-log row(s) belong to games outside the schedule "
                    "window and are not part of this run", unmatched)
    return out[out.game_id != ""].reset_index(drop=True)


def _team_names(games: pd.DataFrame) -> dict[str, str]:
    """Longest name seen per abbreviation, for the published artifacts."""
    names: dict[str, str] = {}
    for abbr, full in (("ATL", "Atlanta Hawks"), ("BOS", "Boston Celtics"),
                       ("BKN", "Brooklyn Nets"), ("CHA", "Charlotte Hornets"),
                       ("CHI", "Chicago Bulls"), ("CLE", "Cleveland Cavaliers"),
                       ("DAL", "Dallas Mavericks"), ("DEN", "Denver Nuggets"),
                       ("DET", "Detroit Pistons"), ("GSW", "Golden State Warriors"),
                       ("HOU", "Houston Rockets"), ("IND", "Indiana Pacers"),
                       ("LAC", "LA Clippers"), ("LAL", "Los Angeles Lakers"),
                       ("MEM", "Memphis Grizzlies"), ("MIA", "Miami Heat"),
                       ("MIL", "Milwaukee Bucks"), ("MIN", "Minnesota Timberwolves"),
                       ("NOP", "New Orleans Pelicans"), ("NYK", "New York Knicks"),
                       ("OKC", "Oklahoma City Thunder"), ("ORL", "Orlando Magic"),
                       ("PHI", "Philadelphia 76ers"), ("PHX", "Phoenix Suns"),
                       ("POR", "Portland Trail Blazers"), ("SAC", "Sacramento Kings"),
                       ("SAS", "San Antonio Spurs"), ("TOR", "Toronto Raptors"),
                       ("UTA", "Utah Jazz"), ("WAS", "Washington Wizards")):
        if abbr in set(games.get("home_team", pd.Series(dtype=str)).astype(str)) | \
                   set(games.get("away_team", pd.Series(dtype=str)).astype(str)):
            names[abbr] = full
    return names


def eligible_games(games: pd.DataFrame) -> pd.DataFrame:
    """Games the model may train or predict on.

    Both game types the contract declares are kept - regular season and
    playoffs - because ``is_playoffs`` is a model feature. Anything outside them
    is dropped, along with rows with no identity, since a feature row that
    cannot be joined to a schedule card is not a game.
    """
    if games is None or games.empty:
        return pd.DataFrame()
    out = games.copy()
    out = out[out.game_id.astype(str).str.len() > 0]
    out = out[pd.to_numeric(out.game_type, errors="coerce").isin(
        config.GAME_TYPES)]
    return out.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def trainable_games(games: pd.DataFrame) -> pd.DataFrame:
    """Settled games that have feature rows to learn from.

    A finished game is only trainable if the season log has player lines for
    it, which is exactly what an ``nba_game_id`` records. Some finished games
    have none, and they are not edge cases in a schedule:

    * a **postponed** game ESPN kept on the calendar;
    * the **NBA Cup final**, played at a neutral site and therefore absent from
      ``LeagueGameLog`` under ``Regular Season`` (the 2024 one is the
      Bucks-Thunder game on 2024-12-17, which ESPN reports as a 97-81 final);
    * the **All-Star** games, which ESPN files as ``regular-season`` and whose
      squads (KEN, CHK, CAN, SHQ) are not league teams at all.

    Every one of these looks finished and settled, so a pipeline that splits on
    the score alone turns it into a training row whose every feature is NaN -
    and NaN is a value a model will fit to rather than reject. The requirement
    is general rather than a list of known exceptions: a game nobody in the
    season log played cannot become a training label.
    """
    if games is None or games.empty:
        return pd.DataFrame()
    out = games.copy()
    settled = out[out.home_score.notna() & out.away_score.notna()]
    # State-keyed finality (MLB parity): scores alone do not settle a game.
    # The ESPN door already nulls running scores, so scores-present implies
    # final today - but a stale or hand-built frame carrying a frozen partial
    # score must never become a training label. Rows with positive underway
    # evidence are excluded even when both scores are present; frames that
    # predate the game_state column keep today's behavior (default True).
    if "game_state" in settled.columns or "game_status_detail" in settled.columns:
        _st = (settled["game_state"] if "game_state" in settled.columns
               else pd.Series([None] * len(settled), index=settled.index))
        _dt = (settled["game_status_detail"].astype(str)
               if "game_status_detail" in settled.columns
               else pd.Series([""] * len(settled), index=settled.index))
        _live = pd.Series(
            [bool(sources.is_underway(s, d)) for s, d in zip(_st, _dt)],
            index=settled.index)
        if _live.any():
            logger.info("trainable_games: excluding %d score-carrying but "
                        "underway game(s) from training", int(_live.sum()))
            settled = settled[~_live].copy()
    has_lines = settled.get("nba_game_id", pd.Series("", index=settled.index))
    keep = settled[has_lines.astype(str).str.len() > 0]
    missing = settled[has_lines.astype(str).str.len() == 0]
    if len(missing):
        logger.info(
            "%d finished game(s) have no season-log player lines and so no "
            "features; they are excluded from training. These are the "
            "postponed, neutral-site and all-star games, not a join failure: "
            "%s", len(missing),
            ", ".join(
                f"{pd.to_datetime(r.gameday):%Y-%m-%d} {r.away_team}@{r.home_team}"
                for r in missing.head(6).itertuples()))
    return keep.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def _drop_lagging_finals(games, team_stats, player_stats, team_events,
                         play_by_play, window_end, recent_days: int = 1):
    """Hold out settled games whose box score has not caught up with the final.

    ESPN's scoreboard and stats.nba.com's ``LeagueGameLog`` are different
    systems and do not flip to FINAL at the same instant. A game that ended
    minutes before the pull is 123-112 in the schedule and still 60-112 in
    the box score. That is a timing artifact, not a join failure -- and it
    used to end the whole run (2026-11-13 02:46, ``401909976`` PHI/TOR: the
    only run of that day's slate died on it).

    The exemption is narrow on purpose. A game is held out only when every
    one of its two team rows is present, every one is STRICTLY short of the
    schedule final, and it sits on one of the last ``recent_days`` gamedays.
    A row over the final, or missing entirely, still reaches ``_validate``
    and crashes the run with the game named, so this cannot excuse a
    renamed-team join, a stale schedule row, or a duplicated team-game.

    Returns ``(frames, report)``; ``report`` carries one entry per held-out
    team-row, so the log and manifest can state exactly what was withheld.
    """
    frames = (games, team_stats, player_stats, team_events, play_by_play)
    if games is None or games.empty or team_stats is None or team_stats.empty:
        return frames, []
    needed = {"home_score", "away_score", "gameday", "game_id",
              "home_team", "away_team"}
    if not needed.issubset(games.columns):
        return frames, []
    settled = games[games["home_score"].notna()
                    & games["away_score"].notna()]
    if settled.empty:
        return frames, []
    cutoff = (pd.Timestamp(window_end).normalize()
              - pd.Timedelta(days=int(recent_days)))
    gameday = pd.to_datetime(settled["gameday"], errors="coerce")
    recent = settled[gameday >= cutoff]
    if recent.empty:
        return frames, []

    expected = pd.concat([
        recent[["game_id", "home_team", "home_score"]].rename(
            columns={"home_team": "team", "home_score": "final"}),
        recent[["game_id", "away_team", "away_score"]].rename(
            columns={"away_team": "team", "away_score": "final"}),
    ], ignore_index=True)
    # one_to_many, not one_to_one: a duplicated team-game has to reach
    # ``_validate`` and fail with its own message, not raise a MergeError here.
    observed = expected.merge(
        team_stats[["game_id", "team", "points_for"]],
        on=["game_id", "team"], how="left", validate="one_to_many")
    observed["short"] = (observed["points_for"].notna()
                         & (observed["points_for"] < observed["final"]))
    per_game = observed.groupby("game_id").agg(
        rows=("team", "size"), shorts=("short", "sum"),
        missing=("points_for", lambda s: int(s.isna().sum())))
    lagging = per_game.index[(per_game["rows"] == 2)
                             & (per_game["shorts"] == 2)
                             & (per_game["missing"] == 0)]
    if len(lagging) == 0:
        return frames, []

    detail = observed[observed["game_id"].isin(lagging)]
    report = [{"game_id": str(row.game_id), "team": str(row.team),
               "final": int(row.final), "box": int(row.points_for)}
              for row in detail.itertuples()]
    out = []
    for frame in frames:
        if frame is None or frame.empty or "game_id" not in frame.columns:
            out.append(frame)
        else:
            out.append(frame[~frame["game_id"].isin(lagging)]
                       .reset_index(drop=True))
    return tuple(out), report


def _validate(facts: NBAFacts) -> None:
    """Refuse a fact set the model cannot be trained on, naming what is wrong."""
    games = facts.games
    if games.empty:
        raise RuntimeError("NBA schedule returned no games; nothing to train on")
    settled = games[games.home_score.notna() & games.away_score.notna()]
    if len(settled) < max(10, config.MIN_VAL_FOLD_GAMES):
        raise RuntimeError(
            f"NBA window has only {len(settled)} settled game(s); the model "
            f"needs at least {max(10, config.MIN_VAL_FOLD_GAMES)} for a "
            "walk-forward fold")
    if facts.team_stats.empty:
        raise RuntimeError(
            "no team facts were built; the season log did not join to the "
            "schedule. Check that both upstreams spell the teams the same way "
            "- a join on team name drops every game involving a renamed team "
            "with no error anywhere.")
    if facts.player_stats.empty:
        raise RuntimeError("no player lines were read from the season log")
    # The identity of a row is not the same in every frame: games are one row
    # per game, team facts are one per team per game, and player lines are one
    # per player per game. Checking ``game_id`` alone would call a correct
    # two-row team frame a duplicate and stop every run.
    for name, frame, keys in (("games", games, ["game_id"]),
                              ("team_stats", facts.team_stats,
                               ["game_id", "team"]),
                              ("player_stats", facts.player_stats,
                               ["game_id", "player_id"])):
        if frame.duplicated(keys).any():
            dupes = int(frame.duplicated(keys).sum())
            raise RuntimeError(
                f"the {name} frame has {dupes} duplicated "
                f"{' + '.join(keys)} row(s); a feature row that appears "
                "twice is counted twice by every trailing window")
    # A linked decided game must have both measured sides, and each side's
    # player-summed points must equal the independently ingested final score.
    linked = trainable_games(games)
    expected = pd.concat([
        linked[["game_id", "home_team", "home_score", "away_score"]].rename(
            columns={"home_team": "team", "home_score": "points_for",
                     "away_score": "points_against"}),
        linked[["game_id", "away_team", "away_score", "home_score"]].rename(
            columns={"away_team": "team", "away_score": "points_for",
                     "home_score": "points_against"})], ignore_index=True)
    observed = expected.merge(facts.team_stats[["game_id", "team", "points_for",
                               "points_against"]], on=["game_id", "team"],
                              how="left", suffixes=("_expected", "_observed"),
                              validate="one_to_one")
    bad = ((observed.points_for_expected != observed.points_for_observed)
           | (observed.points_against_expected != observed.points_against_observed))
    if bad.any():
        # Name the rows (2026-11-12 log review): the crash record said only
        # "1 team-game(s)", which left the failure unactionable — the same
        # review could not tell a stale schedule row from a lagging season log
        # without re-running the whole repull.
        def _num(value) -> str:
            return "missing" if pd.isna(value) else f"{int(value)}"

        offenders = observed.loc[bad, ["game_id", "team", "points_for_expected",
                                       "points_for_observed",
                                       "points_against_expected",
                                       "points_against_observed"]]
        detail = ", ".join(
            f"{row.game_id} {row.team} (final "
            f"{_num(row.points_for_expected)}-{_num(row.points_against_expected)},"
            f" team facts {_num(row.points_for_observed)}-"
            f"{_num(row.points_against_observed)})"
            for row in offenders.head(6).itertuples())
        more = ("" if len(offenders) <= 6
                else f" (+{len(offenders) - 6} more)")
        raise RuntimeError(f"NBA team facts missing or disagree with final scores: "
                           f"{int(bad.sum())} team-game(s): {detail}{more}")
    if not facts.team_events.empty:
        duplicated = facts.team_events.duplicated(["game_id", "team"]).sum()
        if duplicated:
            raise RuntimeError(
                f"the play-by-play rollup has {duplicated} duplicated "
                "(game_id, team) row(s); two actions for one team-game would "
                "double its counts")


# Per-stage wall clock of the most recent ``load_ingested``.  The ingest trio
# is entered as ONE call (schedule, stats.nba.com season log, play-by-play),
# so the phase bar cannot measure its three labels separately; this tally is
# what lets the log say which upstream the minutes went to instead of
# charging the whole call to "ingest schedule" and printing 0s beside it.
# Readings only — nothing here can reorder, shorten or skip a fetch.
_INGEST_TIMING: dict[str, float] = {}


def ingest_timing() -> dict[str, float]:
    """Wall-clock split of the last ``load_ingested`` (display only)."""
    return dict(_INGEST_TIMING)


class _StageClock:
    """Tiny per-stage stopwatch for the ingest log line."""

    __slots__ = ("started", "last", "parts")

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.last = self.started
        self.parts: dict[str, float] = {}

    def tick(self, stage: str) -> None:
        now = time.perf_counter()
        self.parts[stage] = self.parts.get(stage, 0.0) + (now - self.last)
        self.last = now

    def total(self) -> float:
        return time.perf_counter() - self.started


def _log_ingest_timing(clock: _StageClock, mode: str, games: int,
                       player_rows: int, actions: int) -> None:
    """State the ingest split as one line a reviewer can hold next to the
    phase bar.  ``contract`` is frame normalisation and ``archive`` is the
    committed event-rollup absorption, both part of the same call."""
    parts = clock.parts
    logger.info(
        "ingest timing: %.0fs = schedule %.0fs + season log %.0fs + "
        "play-by-play %.0fs + contract %.0fs + archive %.0fs (%s; "
        "%d game(s), %d player row(s), %d play-by-play action(s))",
        clock.total(), parts.get("schedule", 0.0),
        parts.get("season_log", 0.0), parts.get("play_by_play", 0.0),
        parts.get("contract", 0.0), parts.get("archive", 0.0),
        mode, games, player_rows, actions)


def load_ingested(use_cache: bool = True, allow_download: bool = True,
                  start: date | None = None, end: date | None = None,
                  ) -> NBAFacts:
    """Read the whole NBA fact set: schedule, features, play-by-play.

    ``allow_download=False`` builds from the cache alone, which is how a host
    that cannot reach either upstream still runs the model against a window
    that was fetched elsewhere.
    """
    window_start, window_end = (start, end) if start and end else window()
    logger.info("NBA window %s..%s (%s)", window_start, window_end,
                "download allowed" if allow_download else "cache only")
    clock = _StageClock()

    if not allow_download:
        # A host that cannot reach either upstream can still run the model
        # against a window fetched elsewhere. This is the cache-warm path, and
        # it is the reason the cache is per-source and per-key rather than one
        # file per run.
        games = _read_schedule_only(window_start, window_end)
        clock.tick("schedule")
        log = _read_logs_only(window_start, window_end)
        clock.tick("season_log")
        pbp = _read_pbp_only()
        clock.tick("play_by_play")
        pbp_info: dict = {"mode": "cache only"}
    else:
        games = _fetch_schedule(window_start, window_end)
        clock.tick("schedule")
        log = _fetch_season_logs(window_start, window_end)
        clock.tick("season_log")
        if games.empty:
            raise ScheduleUnavailable(
                f"no NBA schedule for {window_start}..{window_end}. The "
                "schedule comes from ESPN's scoreboard and there is no second "
                "source, so a run that cannot read it stops here rather than "
                "training on a partial league.")
        if log.empty:
            raise SeasonLogUnavailable(
                "no season log was read, so the window has no features")
        # The NBA game ids live in the season log, so the play-by-play sweep
        # cannot start until the log has been joined to the schedule. Asking
        # for play-by-play first would request nothing at all and report a
        # clean sweep.
        games = _attach_game_ids(games, log)
        log = _with_contract_ids(log, games)
        pbp, pbp_info = _fetch_play_by_play(games)
        clock.tick("play_by_play")

    if games.empty:
        raise ScheduleUnavailable(
            f"no NBA schedule for {window_start}..{window_end}")
    if log.empty:
        raise SeasonLogUnavailable("no season log was read, so the window has "
                                   "no features")
    if not allow_download:
        games = _attach_game_ids(games, log)
        log = _with_contract_ids(log, games)

    normalized_games = contract.normalize(games, "games", source="espn")
    team_stats = contract.normalize(
        sources.team_stats_from_log(log, games), "team_stats",
        source="stats.nba.com")
    player_stats = contract.normalize(
        log.drop(columns=["nba_game_id"], errors="ignore"),
        "player_stats", source="stats.nba.com")
    clock.tick("contract")

    team_events = pd.DataFrame()
    normalized_pbp = pd.DataFrame()
    pbp_report: dict = {}
    if pbp is not None and not pbp.empty:
        # The actions are keyed by the NBA game id they were fetched with; the
        # contract's id is ESPN's, so it arrives from the schedule here.
        context = games[["nba_game_id", "game_id", "gameday", "home_team",
                         "away_team", "home_score", "away_score"]].dropna(
                             subset=["nba_game_id"])
        keyed = pbp.merge(context, on="nba_game_id", how="inner",
                          suffixes=("", "_sched"))
        if not keyed.empty:
            normalized_pbp = contract.normalize(
                keyed.drop(columns=["nba_game_id"], errors="ignore"),
                "play_by_play", source="stats.nba.com")
            team_events = contract.normalize(
                sources.team_events_from_actions(
                    keyed.merge(context, on="nba_game_id", how="inner",
                                suffixes=("", "_ctx")), games),
                "team_events", source="stats.nba.com")
            pbp_report = sources.cross_check(team_events, team_stats)
    # Absorb the shipped rollup archive BEFORE anything downstream builds
    # features. The per-game cache is machine-local and the production host
    # is ephemeral, so without this a cloud run re-measures only the newest
    # slice every day and the band behind it is forward-filled forever. The
    # archive makes one full sweep permanent for every run after it.
    team_events, archived = _absorb_event_rollup_archive(team_events, games)
    clock.tick("archive")
    if archived:
        pbp_info["archive_rows"] = len(archived)
        logger.info("event rollup archive absorbed: %d team-game(s) this "
                    "run's own sweep did not cover", len(archived))
    pbp_info["cross_check"] = pbp_report

    # Before validation: a final the box score has not caught up with is a
    # timing artifact, so hold that game out instead of losing the run.
    (normalized_games, team_stats, player_stats, team_events,
     normalized_pbp), pending_finals = _drop_lagging_finals(
        normalized_games, team_stats, player_stats, team_events,
        normalized_pbp, window_end)
    if pending_finals:
        _named = "; ".join(
            f"{r['game_id']} {r['team']} (final {r['final']}, box {r['box']})"
            for r in pending_finals[:6])
        logger.warning(
            "%d settled game(s) are still short of their final in the season "
            "log; they are held out of this run as pending facts rather than "
            "treated as a data defect, and the next run refreshes them: %s%s",
            len({r["game_id"] for r in pending_finals}), _named,
            (f" (+{len(pending_finals) - 6} more team-row(s))"
             if len(pending_finals) > 6 else ""))

    facts = NBAFacts(
        games=normalized_games, team_stats=team_stats,
        player_stats=player_stats, team_events=team_events,
        play_by_play=normalized_pbp,
        team_names=_team_names(normalized_games),
        manifest={
            "source_id": SOURCE_ID,
            "source_route": SOURCE_ID,
            "frame_sources": dict(SOURCE_USED),
            "window": [str(window_start), str(window_end)],
            "seasons": [f"{y}-{str(y + 1)[2:]}" for y in
                        season_starts(window_start, window_end)],
            "tables": {name: int(len(frame)) for name, frame in (
                    ("games", normalized_games), ("team_stats", team_stats),
                    ("player_stats", player_stats),
                    ("team_events", team_events),
                    ("play_by_play", normalized_pbp))},
            # WHICH team-events came from WHICH path (2026-10-08 coverage
            # audit): this run's own sweep vs the committed
            # ``nba_event_rollups.parquet`` archive it absorbs. The archive
            # side is listed because it is the exceptional half (1,414
            # team-games across 707 games in the audited window); the sweep
            # is every other row of ``tables.team_events``. The two
            # acquisition paths hold different action slices of the same
            # events, so a manifest reporting only the total hides the split
            # the audit had to reconstruct by hand.
            "event_rollup": {
                "sweep_team_games": max(int(len(team_events)) - len(archived), 0),
                "archive_team_games": list(archived),
            },
            "play_by_play": pbp_report,
            # Withheld for lag, not for error: named so an audit can tell them
            # apart from games that simply have no season-log row at all.
            "pending_finals": pending_finals,
            "feature_set_version": config.FEATURE_SET_VERSION,
        })
    _validate(facts)
    logger.info("NBA facts: %d games, %d team rows, %d player rows, "
                "%d play-by-play actions, %d event rows",
                len(normalized_games), len(team_stats), len(player_stats),
                len(normalized_pbp), len(team_events))
    _INGEST_TIMING.clear()
    _INGEST_TIMING.update({k: round(v, 3) for k, v in clock.parts.items()})
    _INGEST_TIMING["total"] = round(clock.total(), 3)
    _log_ingest_timing(
        clock, "download allowed" if allow_download else "cache only",
        len(normalized_games), len(player_stats), len(normalized_pbp))
    return facts


def _read_schedule_only(start: date, end: date) -> pd.DataFrame:
    frames = []
    for offset in range((end - start).days + 1):
        frame = _read_parquet(_schedule_path(start + timedelta(days=offset)))
        if not frame.empty:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _read_logs_only(start: date, end: date) -> pd.DataFrame:
    """The season log from cache alone, at the same slice width the pull uses.

    Derived from ``_season_log_units`` rather than re-walked, because a
    cache-only reader that enumerates a different set of keys than the pull
    writes is a reader that reports an empty window on a fully warm cache -
    and reports it as a missing season log rather than as a key mismatch.
    """
    frames = []
    slice_days = _int_env(SLICE_DAYS_ENV, DEFAULT_SLICE_DAYS)
    for label, season_type, _game_type, lo, hi in _season_log_units(
            start, end, slice_days):
        frame = _read_parquet(_season_log_path(label, season_type, lo, hi))
        if not frame.empty:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _read_pbp_only() -> pd.DataFrame:
    root = _cache_dir() / "play_by_play"
    if not root.exists():
        return pd.DataFrame()
    frames = []
    for path in sorted(root.glob("pbp_*.parquet")):
        frame = _read_parquet(path)
        if not frame.empty:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
