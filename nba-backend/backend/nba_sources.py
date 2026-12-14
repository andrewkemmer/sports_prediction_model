"""The NBA sources, declared against the contract, and their translations.

``source_contract.py`` owns the vocabulary; this module owns the translations.
Each source is a ``SourceSpec`` whose adapters map one upstream's shape onto
the contract, so a change to an upstream's column names is a change to one
dict in one function rather than an edit that reaches into the feature code.

The division of labour is the one MLB already runs, which is the reason it is
worth copying rather than inventing:

``ESPN scoreboard`` owns the SCHEDULE
    Which games exist, on what date, between which teams, and whether they are
    final. It is the only one of the three that can answer for a game nobody
    has played yet, which is what a pending slate *is*. ``stats.nba.com`` has
    no future games to report and ``cdn.nba.com`` neither.

``stats.nba.com LeagueGameLog`` owns the FEATURES
    One request per season and season type returns every player line of that
    season - 26,306 rows for 2024-25. No per-game API reaches the same data in
    fewer requests, because per-game APIs are one request per game.

``stats.nba.com playbyplayv3`` owns the PLAY-BY-PLAY
    One request per game, ~0.1s, and the response is ``{game: {actions: [...]}}``
    rather than the ``resultSets`` envelope every other ``/stats/`` endpoint
    uses. It carries 23 fields, ``actionId`` present on every action, and
    ``StartPeriod``/``EndPeriod`` are mandatory: omitting them is an HTTP 500,
    not an empty result.

Identity is ESPN's. ``game_id`` is the ESPN event id, and stats.nba.com's own
game id rides alongside in ``nba_game_id`` because that is the key the
play-by-play endpoint is addressed by. The two are joined on
``(gameday, home_team, away_team)`` - a team plays at most once a day, so that
triple is unique within a league, and it is the only join key both upstreams
agree on.

Note on parameters, because it is the reason the query dicts below are built
explicitly and pinned by tests: ``leaguedashplayerstats`` answers HTTP 500 when
``Weight`` carries a value it does not recognise, and answers 200 with the full
69-column result set when the parameter is omitted. An endpoint that reports a
bad enum as a server error rather than a client error is exactly why this file
exists in this shape.
"""
from __future__ import annotations

import logging
import math
import re
import urllib.parse
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

import config
import source_contract as contract
from source_contract import ContractError, SourceSpec, make_source

logger = logging.getLogger(__name__)

#: Eastern time. ESPN's ``dates`` parameter is a UTC calendar key, so a game is
#: grouped under the UTC date it tipped off on; an 8pm ET tipoff therefore
#: arrives under the next UTC day. Deciding the game day in UTC would move
#: every late game onto the wrong date and, worse, onto a date the season-log
#: join then fails to match.
_EASTERN = "America/New_York"

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

ESPN_SCOREBOARD_URL = ("https://site.api.espn.com/apis/site/v2/sports/"
                       "basketball/nba/scoreboard")
SEASON_LOG_URL = "https://stats.nba.com/stats/LeagueGameLog"
PLAY_BY_PLAY_URL = "https://stats.nba.com/stats/playbyplayv3"

# stats.nba.com validates its parameter set strictly and reports a mismatch as
# a 500. These are the parameters ``LeagueGameLog`` is known to accept,
# expressed once so a test can pin them and a reader can see the contract
# without guessing.
_STATS_QUERY: dict[str, str] = {
    "LeagueID": "00", "PerMode": "PerGame", "College": "", "Conference": "",
    "Country": "", "Division": "", "DraftPick": "", "DraftYear": "",
    "GameScope": "", "GameSegment": "", "Height": "", "LastNGames": "0",
    "Location": "", "MeasureType": "Base", "Month": "0", "OpponentTeamID": "0",
    "Outcome": "", "PORound": "0", "PaceAdjust": "N", "Period": "0",
    "PlayerExperience": "", "PlayerPosition": "", "PlusMinus": "N",
    "Rank": "N", "SeasonSegment": "", "ShotClockRange": "",
    "StarterBench": "", "TeamID": "0", "VsConference": "", "VsDivision": "",
}

SEASON_TYPE_REGULAR = "Regular Season"
SEASON_TYPE_PLAYOFFS = "Playoffs"

# ESPN's ``season.type`` codes. They are 2 and 3, and the league writes them
# that way deliberately - they are not an offset of anything - so they are
# mapped explicitly instead of being offset into our own game types.
ESPN_SEASON_REGULAR = 2
ESPN_SEASON_POST = 3
ESPN_GAME_TYPE = {ESPN_SEASON_REGULAR: 1, ESPN_SEASON_POST: 2}

# A shot's ``distance`` is measured in feet from the rim. The three cut points
# are the league's own shot-chart bands, chosen here so a team can be split
# into rim / mid-range / corner without consulting a vendor's opinion.
RIM_FEET = 5.0
MID_FEET = 22.0


#: The date format ``LeagueGameLog`` expects. Month-first, and the only one
#: this module sends. Verified 2026-09-26 by reading the rows back: a
#: ``DateFrom``/``DateTo`` pair in this format returns rows whose ``GAME_DATE``
#: falls inside the window, and a window in this format is what the 60-day
#: slices are built from.
STATS_DATE_FMT = "%m/%d/%Y"


def stats_date(when: date) -> str:
    return when.strftime(STATS_DATE_FMT)


def season_log_query(season: str, season_type: str,
                     date_from: date | None = None,
                     date_to: date | None = None) -> str:
    """``LeagueGameLog``'s query string, shared by the pull and any probe.

    ``date_from``/``date_to`` narrow the request to a window and default to
    empty, which is the unfiltered season.  The empty default is load-bearing
    rather than a convenience: the preflight probe builds on this call and
    fills in a single day of its own, so a required argument here would have
    forced the probe to restate the question the sweep asks.
    """
    return urllib.parse.urlencode({
        **_STATS_QUERY, "Season": season, "SeasonType": season_type,
        "DateFrom": stats_date(date_from) if date_from else "",
        "DateTo": stats_date(date_to) if date_to else "",
    })


def play_by_play_query(game_id: str) -> str:
    """``playbyplayv3``'s query string.

    ``StartPeriod``/``EndPeriod`` are not optional. ``playbyplayv3?GameID=...``
    with no period range answers HTTP 500, and a wrapper that forgets them
    therefore looks like an upstream outage rather than a missing argument.
    Period 0 to 14 is the whole game, including any overtime.
    """
    return urllib.parse.urlencode({
        "GameID": str(game_id), "StartPeriod": 0, "EndPeriod": 14,
    })


def espn_scoreboard_url(when) -> str:
    return (f"{ESPN_SCOREBOARD_URL}?dates={when:%Y%m%d}&limit=400")


# ---------------------------------------------------------------------------
# Position and availability -> the player-level TS rating inputs
# ---------------------------------------------------------------------------
#
# Neither the season log nor play-by-play carries a position: ``_LOG_RENAME``
# maps every counting column the log publishes and position is simply not one of
# them, and playbyplayv3's 23 columns include no roster field. So position has
# to be asked for separately, and it is asked for from stats.nba.com rather
# than a second vendor - one edge, one header set, one failure mode.

PLAYER_POSITIONS_URL = "https://stats.nba.com/stats/leaguedashplayerstats"
#: The roster index. It is the ONLY endpoint in this repo that publishes a
#: ``POSITION`` column at all (``playerindex``, verified live 2026-10-02), and
#: the code it publishes is ORDERED - ``C-F`` and ``F-C`` are different
#: designations of the same two letters, with the league's own primary first.
PLAYER_INDEX_URL = "https://stats.nba.com/stats/playerindex"
ESPN_TEAM_ROSTER_URL = ("https://site.api.espn.com/apis/site/v2/sports/"
                        "basketball/nba/teams/{team}/roster")

#: ``leaguedashplayerstats`` requires the same full parameter set the season log
#: does. Measured against the live endpoint, an incomplete set answers HTTP 500
#: rather than a parameter complaint, so the enumeration below would look like
#: an outage instead of a missing argument.
_POSITION_QUERY: dict[str, str] = {
    "LeagueID": "00", "PerMode": "PerGame", "College": "", "Conference": "",
    "Country": "", "DateFrom": "", "DateTo": "", "Division": "",
    "DraftPick": "", "DraftYear": "", "GameScope": "", "GameSegment": "",
    "Height": "", "LastNGames": "0", "Location": "", "MeasureType": "Base",
    "Month": "0", "OpponentTeamID": "0", "Outcome": "", "PORound": "0",
    "PaceAdjust": "N", "Period": "0", "PlayerExperience": "",
    "PlayerPosition": "", "PlusMinus": "N", "Rank": "N", "SeasonSegment": "",
    "SeasonType": SEASON_TYPE_REGULAR, "ShotClockRange": "",
    "StarterBench": "", "TeamID": "0", "VsConference": "", "VsDivision": "",
}


def position_query(season: str, position: str) -> str:
    """``leaguedashplayerstats``'s query string for ONE position.

    The endpoint publishes no ``POSITION`` column - verified: its 69 headers
    contain none, and neither does ``leaguedashplayerstats`` with any filter
    set. Position is therefore obtained the only way this source allows, by
    asking the ``PlayerPosition`` filter for one position at a time and reading
    the players who come back.

    That filter accepts exactly G, F and C. ``PG``/``SG``/``SF``/``PF`` and
    compound codes like ``G-F`` all answer HTTP 400, so the five-way split is
    not available from stats.nba.com and the position prior is carried at
    G/F/C. The error is a 400 and not a 500, which is what makes the limit
    diagnosable rather than a mystery.

    The ceiling was re-measured across every position-bearing source this repo
    can reach (2026-10-02) because it is the load-bearing assumption under the
    whole feature family: the filter 400s as above; ESPN's roster
    ``position.abbreviation`` reads G/F/C on a live pull; ``playerindex``
    publishes only those three letters plus ordered compounds; and
    ``boxscoresummaryv3``'s ``homeTeam.players[]`` carries no position key at
    all. So G/F/C is the SOURCE's granularity, not this pipeline's choice.
    """
    return urllib.parse.urlencode({
        **_POSITION_QUERY, "Season": season, "PlayerPosition": position,
    })


def player_index_query(season: str) -> str:
    """``playerindex``'s query string for one season's roster index.

    ``Historical=0`` is required, not cosmetic: with ``Historical=1`` the
    endpoint ignores ``Season`` entirely and answers with the ALL-TIME index
    (measured 2026-10-02: 5,238 rows across 44 teams for every season asked
    for), which would assign current-season positions to retired players.
    """
    return urllib.parse.urlencode({
        "LeagueID": "00", "Season": season, "TeamID": "0", "Historical": "0",
    })


def players_at_position(payload: Any) -> set:
    """Player ids in a ``leaguedashplayerstats`` result.

    Returns a set of ids rather than a frame because the endpoint answers the
    position question as a FILTER: what comes back is a player list, and a
    player listed at two positions legitimately appears in two of these calls.
    Collapsing to a set here is what lets the caller see that overlap instead
    of having it hidden by a de-duplicated frame.
    """
    if not isinstance(payload, dict):
        return set()
    result_sets = payload.get("resultSets") or []
    if not result_sets:
        return set()
    block = result_sets[0] or {}
    headers = block.get("headers") or []
    rows = block.get("rowSet") or []
    if "PLAYER_ID" not in headers:
        return set()
    at = headers.index("PLAYER_ID")
    return {row[at] for row in rows if row and row[at] is not None}


def _roster_membership(payload: Any) -> "tuple[pd.DataFrame, str]":
    """Parse the playerindex pull, or name the rule that refuses it.

    The refusal is all-or-nothing on purpose, so the REASON has to be named
    here: a run that only prints "incomplete or ambiguous" cannot be fixed
    from its log, and this one repeated for weeks before the reason existed.
    """
    import pandas as pd

    columns = ["player_id", "player_name", "team", "position", "positions"]
    empty = pd.DataFrame(columns=columns)
    blocks = payload.get("resultSets") if isinstance(payload, dict) else None
    if not isinstance(blocks, list) or not blocks or not isinstance(blocks[0], dict):
        return empty, "the payload carries no resultSets block"
    headers = blocks[0].get("headers") or []
    required = {"PERSON_ID", "TEAM_ABBREVIATION", "POSITION", "ROSTER_STATUS"}
    missing = sorted(required - set(headers))
    if missing:
        return empty, "missing header(s) " + ", ".join(missing)
    records = []
    for values in blocks[0].get("rowSet") or []:
        if len(values) != len(headers):
            return empty, (f"a row carries {len(values)} value(s) for "
                           f"{len(headers)} header(s)")
        row = dict(zip(headers, values))
        try:
            active = float(row["ROSTER_STATUS"])
            pid = int(row["PERSON_ID"])
            if float(row["PERSON_ID"]) != pid or pid <= 0 or active not in (0, 1):
                return empty, (f"unreadable record (PERSON_ID={row['PERSON_ID']!r}, "
                               f"ROSTER_STATUS={row['ROSTER_STATUS']!r})")
        except (TypeError, ValueError, OverflowError):
            return empty, (f"unreadable record (PERSON_ID={row['PERSON_ID']!r}, "
                           f"ROSTER_STATUS={row['ROSTER_STATUS']!r})")
        if not active:
            continue
        team = config.normalize_team_abbr(row["TEAM_ABBREVIATION"])
        code = str(row["POSITION"] or "").strip().upper()
        listing = code.split("-") if code else []
        if team not in config.NBA_TEAM_ID:
            return empty, f"team {team!r} is not one of the 30 franchises"
        if not set(listing) <= set(config.PLAYER_EPM_POSITIONS):
            return empty, (f"position {code!r} is not one of "
                           f"{'/'.join(config.PLAYER_EPM_POSITIONS)}")
        records.append({"player_id": str(pid), "team": team,
                        "player_name": " ".join(str(row.get(k) or "").strip()
                                                for k in ("PLAYER_FIRST_NAME", "PLAYER_LAST_NAME")),
                        "position": listing[0] if listing else "", "positions": "|".join(listing)})
    frame = pd.DataFrame(records, columns=columns)
    counts = frame.groupby("team").size()
    duplicated = frame.player_id[frame.player_id.duplicated()]
    if len(duplicated):
        return empty, (f"{duplicated.nunique()} player id(s) list more than one "
                       f"active team (first {duplicated.iloc[0]})")
    absent = sorted(set(config.NBA_TEAM_ID) - set(counts.index))
    if absent:
        return empty, (f"{len(absent)} franchise(s) absent "
                       f"({', '.join(absent[:5])})")
    thinnest = counts.idxmin()
    if counts.min() < 10:
        return empty, f"{thinnest} lists {int(counts.min())} active player(s), under 10"
    return frame, ""


def roster_membership(payload: Any) -> "pd.DataFrame":
    """Current NBA-id membership from playerindex; never a historical roster.

    ROSTER_STATUS is membership, not availability. Only a complete league
    snapshot can establish absence; truncated/malformed pulls are refused.
    """
    return _roster_membership(payload)[0]


def roster_refusal_reason(payload: Any) -> str:
    """Which rule refuses this pull, so the warning can be acted on.

    Empty when the pull is accepted.
    """
    return _roster_membership(payload)[1]


def assign_positions(by_position: dict) -> dict:
    """Collapse per-position player id sets into one position per player.

    A player the feed lists at more than one position belongs to EXACTLY ONE
    prior cell. That is not tidiness: the position cells are the denominators of
    the league prior, so a player counted in two cells is counted twice in the
    league mean and the cells stop being comparable - the same silent
    double-count the NHL ratings table avoids by keying on a single normalized
    position.

    ONE RULE, EVERY SEASON (2026-10-25). The collapsed cell is this
    convention's answer in every season, because the alternative - the
    league's own ordered primary from ``playerindex`` - cannot be applied
    uniformly and put a step in the middle of the training set:

    * The index only answers for the LIVE season. Measured 2026-10-25, it
      covers 582 of 582 players in 2025-26 and 516 in 2026-27, but 99, 138
      and 132 for 2022-23, 2023-24 and 2024-25 - and of the 17 players whose
      ``C-F`` listing makes the convention file them as forwards, ZERO appear
      in any back-season index. There is no historical primary to retrieve.
    * Applying it only from 2025-26 onward reprices the TEAM centre segment
      part-way through the feature's history. The share of centre-segment
      minutes held by players whose prior cell is ``F`` runs 57.0% (2023-24),
      51.0% (2024-25) and then 25.6% (2025-26). Segment membership does not
      change at all - the listing is what the segments read - so the step is
      pure re-pricing of the same men, which is noise in a training column
      rather than a correction.

    Carrying the primary BACKWARD would remove the step, but it would label a
    2023 game with a 2026 roster designation, and the index is not
    point-in-time even where it exists (asking it for 2025-26 returns where
    those players stand today). So the cell stays a convention, applied to
    every season and to the slate alike: Embiid is a forward-centre whose cell
    is ``F`` in 2022-23 and in 2026-27. The cost is bounded and known - the
    centre cell holds 64 players instead of 81 in 2025-26 - and it buys a
    column that means one thing everywhere.
    """
    priority = tuple(config.PLAYER_EPM_POSITION_PRIORITY)
    assigned: dict = {}
    for position in priority:
        for player_id in by_position.get(position) or ():
            assigned.setdefault(player_id, position)
    return assigned


def positions_frame(by_position: dict) -> "pd.DataFrame":
    """``player_id``/``position``/``positions`` frame, or an empty one like it.

    Two label columns, deliberately. ``position`` is the SINGLE collapsed cell
    from :func:`assign_positions` - it is the denominator of the league prior,
    so a player may live in exactly one of them. ``positions`` is the feed's
    FULL listing, pipe-joined in config order (``"F|C"`` for a forward-centre),
    and it is what the team-level position segments read: "what is this club's
    RAPM at centre" is answered by every player the league lists at centre, and
    collapsing the 47 F-C players of 2025-26 into F left whole rosters with no
    C segment at all (ORL starts Wendell Carter Jr. and Goga Bitadze - both
    listed F-C - which is most of the 62% ``pl_dpm_c_diff`` baseline coverage
    the monitor flags). The prior keeps its single cell; the segment keeps the
    whole listing; neither can double-count in the other's arithmetic.

    The two columns answer different questions on purpose. ``position`` is the
    single prior cell and follows one convention in every season (see
    :func:`assign_positions` for why the league index does not decide it).
    ``positions`` is the full listing the segments read, so a forward-centre is
    in BOTH the F and the C segment - which is membership, not double-counting:
    each segment is its own weighted mean over its own members.

    An empty result is returned as a well-formed empty frame rather than None so
    a caller can audit "no positions resolved" without a special case, and so
    the rating build can tell an empty position table apart from a missing one.
    """
    assigned = assign_positions(by_position)
    if not assigned:
        return pd.DataFrame({"player_id": [], "position": [], "positions": []})
    listed: dict = {}
    for position in tuple(config.PLAYER_EPM_POSITIONS):
        for player_id in by_position.get(position) or ():
            listed.setdefault(player_id, []).append(position)
    return pd.DataFrame({
        "player_id": list(assigned.keys()),
        "position": list(assigned.values()),
        "positions": ["|".join(listed.get(pid, [position]))
                      for pid, position in assigned.items()],
    })


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------

#: The NBA's own designation vocabulary, as filed in the official injury
#: report. This is a closed set of six, measured across a full season, and it
#: is the authoritative one - ESPN's two-status snapshot is the impoverished
#: view, not this.
#:
#: The table rather than a chain of substring tests is the point, and it is
#: also a BUG FIX. The previous implementation folded ``questionable`` and
#: ``doubtful`` into ``out`` on a substring match, which is right for ESPN and
#: badly wrong here: over the 2025-26 season a player filed ``Questionable``
#: before tipoff played 34 times in 52. Mapping that to ``out`` deletes a
#: third of a real player's appearances and then calls the result an absence.
#: The old docstring claimed this function refused substring matching while
#: the code below it did exactly that.
_OFFICIAL_STATUSES = ("out", "doubtful", "recovery", "questionable",
                      "available", "probable")

#: ESPN's roster vocabulary, which is not the league's. Kept so an ESPN
#: snapshot is still readable, and kept SEPARATE so the two vocabularies are
#: never silently merged - ``day_to_day`` maps to nothing in
#: ``config.PLAYER_EPM_STATUS_TREATMENT`` and therefore to ``unknown``, which
#: suppresses nobody and shows up in the vocabulary report.
_ESPN_STATUSES = {"injur": "out", "injured": "out", "suspended": "out",
                  "suspension": "out", "day-to-day": "day_to_day",
                  "day to day": "day_to_day", "dtd": "day_to_day"}


def availability_status(status: object) -> str:
    """Normalize a raw availability string to the official NBA vocabulary.

    Returns one of the six filed designations (lowercased), or ``healthy`` for
    a word the sources do not publish. Idempotent, which matters because
    callers re-normalize values that have already been through it - the injury
    table stores a normalized status and the stint builder normalizes it again.

    ``healthy`` is the fallback rather than ``out`` on purpose: an
    unrecognised word should not delete a player, and the raw string is carried
    alongside so the value stays auditable.
    """
    if status is None or (isinstance(status, float) and math.isnan(status)):
        return "healthy"
    text = str(status).strip().lower()
    if not text or text in {"nan", "none", "healthy", "active", "ok"}:
        return "healthy"
    if text in _OFFICIAL_STATUSES:
        return text
    return _ESPN_STATUSES.get(text, "healthy")


#: Availability multiplier per normalized status, MEASURED rather than
#: inherited. The previous table was NHL's, which halved Day-To-Day on no
#: evidence at all; these are the fractions of 2025-26 point-in-time
#: designations that went on to play the game.
#:
#: The available-bucket designations share ONE pooled rate rather than their
#: own: (2,006 + 34 + 23) / (2,448 + 52 + 24) = 0.817. Questionable alone
#: played 34/52, but at n=52 that is a +/-13 point estimate and a third
#: parameter fitted to 0.4% of a season. Pooling costs the distinction and
#: buys an estimate that means something.
#:
#: ``availability_multiplier`` was removed, not retired: the injury path
#: decided to treat unavailability as a binary REMOVAL (``lineup_projection``
#: projects from the surviving pool, so a replacement inherits the slot) and
#: the weighted form stopped having a caller. The measured rates themselves
#: live on in ``config.PLAYER_EPM_DESIGNATION_PLAY_RATE`` - the audit program
#: prints them - and this comment keeps the numbers where the next reader
#: can find them without resurrecting a function whose only remaining work
#: was to be a documented trap.
#:   out 0.0 (0/10,639) | doubtful 0.0 (0/5) | recovery 0.0 (no tipoff obs)
#:   questionable 0.817, available 0.817, probable 0.817 (pooled bucket:
#:   (2,006+34+23)/(2,448+52+24)) | day_to_day 0.5 (ESPN's word, unmeasured)
#:   healthy 1.0 (no report filed at all)
#: Note ``healthy`` is 1.0 while the available bucket is 0.817. They are NOT
#: the same statement: a designation is the league telling us a specific
#: player is expected to dress, and it is still wrong one time in five.


#: stats.nba.com and ESPN do not abbreviate two franchises the same way, and
#: ESPN's roster path is strict about it. Measured 2026-09-27 against the live
#: endpoint: ``/teams/nop/roster`` and ``/teams/uta/roster`` both answer HTTP
#: 400, while ``/teams/no/roster`` answers 200 with 19 athletes and
#: ``/teams/utah/roster`` 200 with 18. The other 28 pipeline tokens are
#: answered as-is - including the three more ESPN abbreviates differently
#: (``gsw``/``gs``, ``nyk``/``ny``, ``sas``/``sa``, ``was``/``wsh``), all of
#: which the legacy three-letter path still serves.
#:
#: This matters because a 400 is a MALFORMED request, not an outage: the run's
#: own wording ("a request this pipeline sends will not change it") is correct,
#: and the only thing that changes it is the right segment. Without the table
#: two of thirty clubs are silently rated as fully healthy on the slate, which
#: is the one state this source must never be mistaken for.
ESPN_ROSTER_SLUG_ALIASES = {"NOP": "no", "UTA": "utah"}


def espn_roster_url(team: str) -> str:
    """The roster URL for a stats.nba.com team token.

    Lower-cased and alias-resolved, because a token is not necessarily a path
    segment ESPN serves (see ``ESPN_ROSTER_SLUG_ALIASES``).
    """
    token = str(team).strip()
    return ESPN_TEAM_ROSTER_URL.format(
        team=ESPN_ROSTER_SLUG_ALIASES.get(token.upper(), token.lower()))


def roster_availability(payload: Any, team: str | None = None) -> list:
    """``(player_id, team, status, raw_status, published_at)`` per athlete.

    ESPN's roster endpoint is the only source in this repo that publishes an
    injury state for NBA players, and it populates it sparsely by design: 8 of
    95 athletes across five rosters carried an entry, the rest had an empty
    list. An empty list is therefore the NORMAL case and means healthy, not
    missing - which is why this returns a row per athlete rather than only the
    injured ones, so a caller can tell "healthy" from "never looked up".

    ``published_at`` is the record's OWN timestamp, and it is the whole reason
    this is point-in-time. The endpoint publishes only current state, so there
    is no history here to backfill; what makes a snapshot usable anyway is that
    each record carries the moment it was published (``{"status": "Out",
    "date": "2026-08-24T15:23Z"}``). The PIT floor is that date, never the
    snapshot's own - a snapshot taken this morning says nothing about what was
    knowable at last night's tipoff, and treating its date as the floor is the
    leak this column exists to prevent.

    The raw status is carried alongside the normalized one so an unrecognized
    vocabulary entry is visible in the artifact instead of silently resolving
    to healthy.
    """
    rows: list = []
    if not isinstance(payload, dict):
        return rows
    for athlete in payload.get("athletes") or []:
        if not isinstance(athlete, dict):
            continue
        player_id = athlete.get("id")
        if player_id is None:
            continue
        raw = ""
        published = None
        for entry in athlete.get("injuries") or []:
            if not isinstance(entry, dict):
                continue
            # Measured: the live feed sends ``status`` as a BARE STRING, not a
            # nested object. A parser written for the nested shape reads
            # nothing off it and reports the whole league healthy while every
            # downstream check still passes, so both shapes are handled.
            detail = entry.get("status") or {}
            name = (detail.get("name") if isinstance(detail, dict)
                    else detail) or entry.get("name") or ""
            if name:
                raw = str(name)
                published = entry.get("date")
                break
        # The column is named ``status`` throughout, matching MLB's il_stints
        # vocabulary, so the record builder and the roster frame cannot drift
        # apart on what the field is called.
        rows.append((str(player_id), str(team or ""),
                     availability_status(raw), raw, published))
    return rows


# ---------------------------------------------------------------------------
# ESPN scoreboard -> the games frame
# ---------------------------------------------------------------------------


def _parse_espn_event(event: dict, game_type: int | None) -> dict | None:
    """One ESPN event into one contract games row, or ``None`` if unusable.

    The two decisions worth reading are both about not inventing a game:

    * A score is kept only when the event is ``post`` AND completed. ESPN
      publishes a ``'0'`` score for a scheduled game, so a naive read of the
      score field would turn tonight's slate into 0-0 results and train on
      them. ``status.type.completed`` is the league's own final flag.
    * The date is converted to Eastern before the day is decided, because
      ESPN's ``dates`` parameter is a UTC calendar key and a 10pm ET tipoff
      lands on the following UTC day. Filtering on the raw timestamp would
      move every late game onto the wrong day.
    """
    comp = (event.get("competitions") or [{}])[0]
    competitors = comp.get("competitors") or []
    if len(competitors) != 2:
        return None
    home = next((c for c in competitors if c.get("homeAway") == "home"), None)
    away = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not home or not away:
        return None
    event_id = str(event.get("id") or "").strip()
    if not event_id:
        return None

    status = (comp.get("status") or {}).get("type") or {}
    status_state = str(status.get("state") or "")
    status_detail = str(status.get("detail") or "")
    is_final = bool(status.get("completed")) or status_state == "post"
    if is_final and is_postponed_detail(status_detail):
        is_final = False

    def _score(competitor: dict) -> float:
        if not is_final:
            return np.nan
        text = str(competitor.get("score") or "").strip()
        try:
            return float(text)
        except ValueError:
            return np.nan

    home_score = _score(home)
    away_score = _score(away)
    if is_final and home_score == 0.0 and away_score == 0.0:
        # ESPN files a postponed or abandoned game as a completed 0-0. No NBA
        # game has ever finished 0-0, so this is always a game nobody played.
        # Accepting it would put a scoreless tie into the training set, hand
        # both teams a zero net rating, and add a phantom settled game to every
        # trailing window - all of it invisible, because the row looks settled.
        is_final = False
        home_score = away_score = np.nan

    teams = {}
    for side, competitor in (("home", home), ("away", away)):
        team = competitor.get("team") or {}
        abbr = (team.get("abbreviation") or team.get("shortDisplayName")
                or team.get("name") or "").strip()
        teams[side] = config.normalize_team_abbr(abbr)
    if not teams["home"] or not teams["away"]:
        return None

    raw_date = event.get("date") or comp.get("date")
    if not raw_date:
        return None
    gameday = pd.to_datetime(raw_date, errors="coerce", utc=True)
    if pd.isna(gameday):
        return None

    return {
        "game_id": event_id,
        "gameday": gameday.tz_convert(_EASTERN).tz_localize(None).normalize(),
        "home_team": teams["home"],
        "away_team": teams["away"],
        "home_score": home_score,
        "away_score": away_score,
        "game_type": game_type if game_type is not None else np.nan,
        "is_final": is_final,
        "espn_name": event.get("name") or "",
        # Passthrough presentation facts, MLB's structure.  None of these are
        # features and none reach a fold: the tipoff and the arena are what a
        # card needs to be readable, and ESPN has been publishing both in the
        # payload this function already parses.  Carrying them is a passthrough;
        # the contract declares them, so nothing here can leak into the model.
        "start_time_utc": _utc_iso(gameday),
        "venue": str((comp.get("venue") or {}).get("fullName") or "").strip(),
        "game_state": status_state,
        "game_status_detail": status_detail,
    }


def _to_eastern(value):
    """Eastern time as a tz-aware ``Timestamp``; None if unparseable."""
    stamp = pd.to_datetime(value, errors="coerce", utc=True)
    return None if pd.isna(stamp) else stamp.tz_convert(_EASTERN)


#: Words ESPN uses in ``status.type.detail`` for a game that will not be played
#: as scheduled.  Defined once and shared: the parser decides what counts as
#: final, the slate decides what counts as upcoming, and the card decides what
#: to label.  Three separate lists would drift, and a drift between them shows
#: up as a postponed game with a result on it.
POSTPONED_WORDS = ("postpon", "cancel", "suspend", "reschedul")


def is_postponed_detail(detail) -> bool:
    """Whether an ESPN status detail describes a game that is not being played."""
    text = str(detail or "").lower()
    return any(word in text for word in POSTPONED_WORDS)


#: Detail fragments ESPN reports while a game is underway but not final: a
#: clock plus a quarter ("8:33 - 3rd Quarter"), the intermission
#: ("Halftime"), or overtime. Matched against the lowercased detail, so
#: the call sites never grow their own case handling.
_UNDERWAY_RE = re.compile(
    r"\b\d\s*(?:st|nd|rd|th)\s*quarter\b|halftime|\bot\b|\bend of\b")


def is_underway_detail(detail) -> bool:
    """Whether an ESPN status detail describes a game already in progress.

    A ``Final`` (including ``Final/OT``) is never underway no matter what
    else the text carries: a finished game belongs to the decided frame,
    not the slate, and the score-presence split already routes it there.
    Anything without a tipoff-clock shape ("7:30 PM ET", "", a
    postponement word) is not underway either - that verdict belongs to
    the postponed predicate and the pre-game default.
    """
    text = str(detail or "").lower()
    if "final" in text:
        return False
    return bool(_UNDERWAY_RE.search(text))


def is_underway(game_state, detail="") -> bool:
    """Whether a schedule row describes a game already in progress.

    The ``game_state`` column (ESPN ``status.type.state``) is exact when
    present - ``"in"`` is the league's own underway flag - and the detail
    text above is the fallback for rows whose state is missing or
    unrecognised (older caches predate the column). A ``pre``/``post``
    state is trusted over the text: a finished game whose final has not
    been posted yet is delayed, not underway, and stays out of neither
    frame by this predicate's hand.
    """
    state = str(game_state or "").strip().lower()
    if state == "in":
        return True
    if state in ("pre", "post"):
        return False
    return is_underway_detail(detail)


def is_final_state(game_state, detail="") -> bool:
    """Whether a schedule row describes a game that has actually finished.

    MLB parity: state, not score presence, decides finality. ``post`` is the
    league's own final flag; the detail text ("Final", "Final/OT") is the
    fallback for rows whose state is missing. Anything else - including a
    row that merely carries two non-null scores - is not final by this
    predicate's hand, so a frozen mid-game score can never be finalized by
    a downstream ``scores-present`` check alone.
    """
    state = str(game_state or "").strip().lower()
    if state == "post":
        return True
    if state in ("pre", "in"):
        return False
    return "final" in str(detail or "").lower()


def _utc_iso(stamp) -> str:
    """A UTC instant as ``...Z``, or "" when there is no instant to report.

    Deliberately never substitutes midnight.  ``gameday`` is an Eastern *board*
    date, so a fabricated midnight UTC lands on the previous evening in New
    York and renders as a plausible, wrong tipoff - which is the exact failure
    the NHL backend refuses to risk in ``serving._start_time_utc``.  An absent
    tipoff is reported as absent.
    """
    if stamp is None or pd.isna(stamp):
        return ""
    try:
        moment = pd.Timestamp(stamp)
        if moment.tzinfo is None:
            moment = moment.tz_localize("UTC")
        return moment.tz_convert("UTC").isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OverflowError):
        return ""


def _is_franchise_game(row: dict) -> bool:
    """Whether both sides of a parsed event are one of the 30 franchises.

    The season-type check below cannot catch the all-star event, because ESPN
    files it as ``regular-season``: the league has no other code for it. What
    gives it away is the participants. A league game is played by two
    franchises, and these are not franchises - they are the all-star squads,
    which ESPN abbreviates STARS, STRIPES and WORLD. The season log agrees and
    is the proof: it returns zero player lines for every one of them, so such
    an event can never contribute a feature, a win, or a point.

    The 2026 all-star made this a correctness problem rather than a tidiness
    one. It was a four-game tournament on a single date, and two of those games
    were the same two teams, so the orientation-free date/team-pair key that
    joins the schedule to the season log - which is unique precisely because a
    team plays at most once a day - was not unique. That raised
    ``MergeError: Merge keys are not unique in left dataset`` and took the
    whole pipeline down over four games nobody can train on.
    """
    for side in ("home_team", "away_team"):
        if config.team_category_id(row.get(side)) == config.UNK_TEAM_ID:
            return False
    return True


def espn_schedule_frame(day_events: list[dict]) -> pd.DataFrame:
    """A list of raw ESPN scoreboard events into contract games rows.

    The event's own ``season.type`` decides the game type, and a date whose
    season type is neither regular season nor post-season is dropped: the
    model's windows are defined over those two.

    An event between two non-franchises is dropped as well, which is the only
    thing that catches the all-star event. Both drops happen here rather than
    in the eligibility filter so that these games never enter the frames.
    """
    rows = []
    for event in day_events or []:
        if not isinstance(event, dict):
            continue
        espn_type = (event.get("season") or {}).get("type")
        game_type = ESPN_GAME_TYPE.get(espn_type)
        if game_type is None:
            # A game whose season type is neither regular season nor
            # post-season is not one the model can score. The all-star event
            # is NOT caught here - it arrives as ``regular-season`` - which is
            # what ``_is_franchise_game`` below is for.
            continue
        row = _parse_espn_event(event, game_type)
        if row is None:
            continue
        if not _is_franchise_game(row):
            logger.warning(
                "dropping %s on %s (%s vs %s): a side is not one of the 30 "
                "franchises, and the season log has no player lines for it, "
                "so it is not a game this model can score",
                row.get("game_id"), row.get("gameday"),
                row.get("home_team"), row.get("away_team"))
            continue
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    if frame.duplicated("game_id").any():
        # The same event legitimately arrives from two UTC probes when a late
        # game straddles midnight, so the second copy is a duplicate to drop,
        # never a second game.
        frame = frame.drop_duplicates("game_id", keep="first")
    return frame


# ---------------------------------------------------------------------------
# LeagueGameLog -> player lines and the team facts derived from them
# ---------------------------------------------------------------------------

_LOG_RENAME = {
    "GAME_ID": "nba_game_id", "GAME_DATE": "gameday", "MATCHUP": "matchup",
    "TEAM_ABBREVIATION": "team", "TEAM_ID": "team_id",
    "PLAYER_ID": "player_id", "PLAYER_NAME": "player_name",
    "MIN": "minutes", "WL": "win", "PLUS_MINUS": "plus_minus",
    "FG_PCT": "fg_pct", "FG3_PCT": "three_point_pct",
    "FT_PCT": "free_throw_pct",
    # The counting columns. Every name here is one the team rollup sums, and
    # one that must be renamed before it can be summed - the log says FGA and
    # the contract says fga, and a rollup that sums "FGA" would produce a
    # column the contract does not declare and the ladder never reads.
    "PTS": "points", "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m",
    "FG3A": "fg3a", "FTM": "ftm", "FTA": "fta", "OREB": "oreb",
    "DREB": "dreb", "REB": "reb", "AST": "ast", "TOV": "tov",
    "STL": "stl", "BLK": "blk", "PF": "pf",
}


def rename_log(log: pd.DataFrame) -> pd.DataFrame:
    """``LeagueGameLog`` headers to contract names, leaving the rest alone."""
    out = log.rename(columns=_LOG_RENAME).copy()
    if "game_type" not in out.columns:
        out["game_type"] = np.nan
    # Both upstreams spell six of the thirty teams differently, so both are
    # folded to the model's own abbreviation here. The schedule and the season
    # log are joined on team names; if one side is left un-normalized the join
    # quietly loses every game involving a renamed team.
    if "team" in out.columns:
        out["team"] = out.team.map(config.normalize_team_abbr)
    return out


def matchup_teams(matchup: Any) -> tuple[str, str] | None:
    """The two team abbreviations in a matchup string, in written order.

    The ORDER is deliberately not interpreted. The log writes the matchup from
    each row's own team's perspective, and it is not even self-consistent: for
    most games the home team's rows use ``vs.`` and the visitors' use ``@``,
    which the connector alone would decode correctly - but 5 games in the
    2024-25 log use ``@`` on both sides, so ``WAS @ MIA`` appears on WAS's rows
    even though WAS is home. Any rule that reads order out of this string
    therefore inverts the sides of some games, silently, and a schedule with
    swapped venues still looks like a schedule.

    So the string contributes an unordered pair, and the schedule supplies the
    orientation. ``matchup_sides`` below is kept for the one caller that wants
    a best-effort reading, and is not used to key anything.
    """
    parts = str(matchup or "").replace(".", "").split()
    if len(parts) != 3 or parts[1].lower() not in {"vs", "@"}:
        return None
    return (config.normalize_team_abbr(parts[0]),
            config.normalize_team_abbr(parts[2]))


def matchup_sides(matchup: Any) -> tuple[str, str] | None:
    """Best-effort (away, home) from a matchup string.

    Correct for the 1,225 of 1,230 games the log spells consistently, and
    wrong for the handful that use ``@`` on both sides. Use this only where a
    guess is better than nothing; key joins on ``pair_key`` instead.
    """
    teams = matchup_teams(matchup)
    if teams is None:
        return None
    parts = str(matchup or "").replace(".", "").split()
    if parts[1].lower() == "@":
        return teams[0], teams[1]
    return teams[1], teams[0]


#: Columns the log carries per player line. These are summed per team per
#: game to make the box-score-equivalent team facts, so a column missing from
#: the log is a column the team frame cannot fill and the coverage report is
#: where that shows up.
STAT_SUMS: tuple[str, ...] = (
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
    "ast", "tov", "stl", "blk", "pf", "points", "minutes",
)


def team_stats_from_log(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one season's player lines into one row per team per game.

    ``games`` supplies sides, because the log only names the team the player
    was on: home/away lives in the matchup string, and the *result* lives only
    in the schedule. So this is the join point where stats.nba.com's features
    and ESPN's schedule meet, and it is done on ``nba_game_id`` because that
    is the only identity the log carries.
    """
    counted = [c for c in STAT_SUMS if c in log.columns]
    if log.empty or games.empty or not counted:
        return pd.DataFrame()
    out = (log.groupby(["nba_game_id", "team"], as_index=False)[counted]
           .sum(min_count=1)
           .rename(columns={"points": "points_for"}))
    context = games.dropna(subset=["nba_game_id"]) if "nba_game_id" in games else games
    if context.empty:
        return pd.DataFrame()
    # The schedule's own ``game_id`` is the contract's id and the log's is not,
    # so the context is projected onto exactly what a team row needs. Merging
    # the whole frame would bring a second ``game_id`` in behind the one the
    # log carries and the later rename would collide with it.
    context = context[["nba_game_id", "game_id", "gameday", "home_team",
                       "away_team", "home_score", "away_score"]]
    out = out.merge(context, on="nba_game_id", how="inner")
    # Which side this team was on is the join itself: the log named the team,
    # the schedule named the sides, and the two meeting is what says "home".
    out["is_home"] = out.team.astype(str) == out.home_team.astype(str)
    out["opponent"] = np.where(out.is_home, out.away_team, out.home_team)
    out["points_against"] = np.where(out.is_home, out.away_score, out.home_score)
    if "dreb" in out and "oreb" in out and "reb" not in out:
        out["reb"] = out.oreb + out.dreb
    for made, att, name in (("fgm", "fga", "fg_pct"),
                            ("fg3m", "fg3a", "three_point_pct"),
                            ("ftm", "fta", "free_throw_pct")):
        if name not in out and {made, att}.issubset(out.columns):
            with np.errstate(divide="ignore", invalid="ignore"):
                out[name] = np.where(out[att] > 0, out[made] / out[att], np.nan)
    if "net_points" not in out:
        out["net_points"] = out.points_for - out.points_against
    # Team margins are derived here, at the one place both sides of the
    # arithmetic exist per row. ``turnover_margin``/``rebound_margin`` used to
    # be absent from this frame, defaulted to constant 0.0 downstream, and
    # rode in the served contract as pure noise - the drift table showed
    # them as 0.0 vs 0.0 and the coverage table certified them 100% measured.
    # A margin is this team's count minus the opponent's count in the SAME
    # game; where the opponent's count is missing the derivation stays NaN
    # rather than wearing a 0.
    # Opponent-side counts AND shooting, re-keyed onto each team row: within
    # one game, the team named in the opponent column IS the other side, so
    # grouping by (game, opponent) and reading the result as (game, team)
    # puts each side's counts in front of its rival. This is the same game-
    # paired lookup the margins below already rely on, extended from
    # turnovers/rebounds to the shooting counts so allowed-side form
    # (forced turnovers, conceded rebounds, allowed eFG%/3P%/FT%) reads real
    # opponent measurements. Where the opponent's count is missing the
    # derivation stays NaN rather than wearing a 0.
    _opp_need = ("tov", "reb", "fgm", "fg3m", "fga", "fg3a",
                 "ftm", "fta")
    _opp_have = [c for c in _opp_need if c in out]
    if _opp_have:
        opp = (out.groupby(["nba_game_id", "opponent"], as_index=False)[_opp_have]
                  .sum(min_count=1)
                  .rename(columns={"opponent": "team",
                                   **{c: f"opp_{c}" for c in _opp_have}}))
        out = out.merge(opp, on=["nba_game_id", "team"], how="left",
                        validate="many_to_one")
    if {"opp_fgm", "opp_fg3m", "opp_fga"}.issubset(out.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            out["opp_efg_pct"] = np.where(
                out.opp_fga > 0,
                (out.opp_fgm + 0.5 * out.opp_fg3m) / out.opp_fga, np.nan)
    if {"opp_fg3m", "opp_fg3a"}.issubset(out.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            out["opp_three_point_pct"] = np.where(
                out.opp_fg3a > 0, out.opp_fg3m / out.opp_fg3a, np.nan)
    if {"opp_ftm", "opp_fta"}.issubset(out.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            out["opp_free_throw_pct"] = np.where(
                out.opp_fta > 0, out.opp_ftm / out.opp_fta, np.nan)
    if "turnover_margin" not in out:
        out["turnover_margin"] = (out.tov - out.opp_tov
                                  if {"tov", "opp_tov"}.issubset(out.columns)
                                  else np.nan)
    if "rebound_margin" not in out:
        out["rebound_margin"] = (out.reb - out.opp_reb
                                 if {"reb", "opp_reb"}.issubset(out.columns)
                                 else np.nan)
    if "efg_pct" not in out and {"fgm", "fg3m", "fga"}.issubset(out.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            out["efg_pct"] = np.where(
                out.fga > 0, (out.fgm + 0.5 * out.fg3m) / out.fga, np.nan)
    # Efficiency must use possessions, not 100 +/- score margin. Pair the
    # two measured box-score estimates on the same game before dividing.
    if {"fga", "fta", "oreb", "tov"}.issubset(out.columns):
        out["_poss"] = out.fga + 0.44 * out.fta - out.oreb + out.tov
        opp = out[["nba_game_id", "opponent", "_poss"]].rename(
            columns={"opponent": "team", "_poss": "_opp_poss"})
        out = out.merge(opp, on=["nba_game_id", "team"], how="left",
                        validate="one_to_one")
        poss = ((out._poss + out._opp_poss) / 2).where(
            (out._poss > 0) & (out._opp_poss > 0))
        out["off_rating"] = 100 * out.points_for / poss
        out["def_rating"] = 100 * out.points_against / poss
        # Player minutes sum to five times game duration, including OT.
        duration = out.minutes / 5 if "minutes" in out else np.nan
        out["pace"] = (48 * poss / duration).where(duration > 0)
        out = out.drop(columns=["_poss", "_opp_poss"])
    return out.drop(columns=["nba_game_id"], errors="ignore")


def pair_key(gameday: Any, first: Any, second: Any) -> str:
    """A join key for a game that does not depend on which side is which.

    Sorting the two abbreviations makes ``A@B`` and ``B@A`` produce the same
    key, which is what allows the two upstreams to be matched on WHO played
    rather than on WHO WAS HOME - and the schedule, which is reliable about
    that, then supplies the orientation.
    """
    day = pd.to_datetime(gameday, errors="coerce")
    stamp = "" if pd.isna(day) else f"{day:%Y-%m-%d}"
    teams = sorted([str(first or ""), str(second or "")])
    return f"{stamp}|{teams[0]}|{teams[1]}"


def games_from_log(log: pd.DataFrame) -> pd.DataFrame:
    """Which games the log says were played, keyed without an orientation.

    Returns ``nba_game_id``, ``gameday``, ``pair_key`` and the two teams in
    written order. The schedule supplies home/away; this only has to say that
    a game happened, on what date, between whom, under which NBA id.

    The two-team check is enforced rather than assumed: a game whose rows name
    more than one pair of teams is not a game this function can key, and
    guessing which pair is right would attach a box score to the wrong game.
    """
    if log.empty or not {"nba_game_id", "matchup", "gameday"}.issubset(log.columns):
        return pd.DataFrame()
    teams = log["matchup"].map(matchup_teams)
    out = log.assign(_a=teams.map(lambda t: t[0] if t else None),
                     _b=teams.map(lambda t: t[1] if t else None))
    out = out.dropna(subset=["_a", "_b"])
    out = out[out._a != out._b]
    per_game = out.groupby("nba_game_id")[["_a", "_b"]].nunique().max(axis=1)
    broken = per_game[per_game > 2]
    if len(broken):
        raise ValueError(
            f"{len(broken)} game(s) in the season log name more than two teams, "
            "so they cannot be keyed to a schedule game")
    out = (out.groupby("nba_game_id", as_index=False)
           .agg(gameday=("gameday", "first"), _a=("_a", "first"),
                _b=("_b", "first")))
    out["pair_key"] = [pair_key(g, a, b)
                       for g, a, b in zip(out.gameday, out._a, out._b)]
    out = out.rename(columns={"_a": "team_a", "_b": "team_b"})
    return out[["nba_game_id", "gameday", "team_a", "team_b", "pair_key"]]


# ---------------------------------------------------------------------------
# playbyplayv3 -> the action list, and the team rollup counted from it
# ---------------------------------------------------------------------------

#: The action types stats.nba.com actually emits, verified against live
#: payloads rather than assumed. The notable absences are assists, steals and
#: blocks: this feed has no action for them, so no feature may be built from
#: them, and an assist appears only inside a made shot's free-text
#: ``description``. Anything derived from this frame is limited to what is
#: listed here.
ACTION_TYPES = ("Made Shot", "Missed Shot", "Free Throw", "Rebound",
                "Turnover", "Foul", "Substitution", "Timeout", "period",
                "Jump Ball", "Instant Replay", "Violation")

#: Turnover sub-types that cost a live possession. The rest (traveling,
#: offensive fouls, shot-clock violations) are treated separately because
#: they do not exchange the ball the same way.
LIVE_TURNOVER_SUBTYPES = ("Bad Pass", "Lost Ball", "Backcourt Turnover",
                          "Traveling")

#: A free throw that was made. The feed does not set ``shotResult`` on a free
#: throw - it is empty on every one of them - so a make is only identifiable
#: from the text, which opens with ``MISS`` for a miss and has no such prefix
#: for a make. The trailing ``(N PTS)`` cannot be used for this: the number is
#: the points so far in the trip, not on the shot, so the second free throw of
#: a made pair reads ``(2 PTS)`` and a naive match on ``(1 PTS)`` counts three
#: made free throws in a game that had twenty-two.
FT_MISSED_PATTERN = re.compile(r"^\s*MISS\b", re.IGNORECASE)

#: The feed reports a rebound's side in its own text - ``Murray REBOUND
#: (Off:1 Def:0)`` - and its sub-type says only ``Unknown`` or ``Normal
#: Rebound``, which is no help at all. The two numbers are the REBOUNDING
#: PLAYER's running totals, not the count on this rebound and not the team's:
#: a player's third defensive board reads ``Def:3``, and a different teammate
#: starts again from their own zero. So a team total is the sum of each
#: player's maximum, never the team maximum - which for this game gives an
#: offensive-rebound count of 6 against a true 19, and no error anywhere to
#: say so. A row with no counts - ``Hawks Rebound`` - is a rebound credited to
#: the team rather than a player, which the box score's player-line sum
#: excludes.
REBOUND_COUNTS_PATTERN = re.compile(r"Off:(\d+)\s*Def:(\d+)", re.IGNORECASE)

#: An assist is named in a made shot's text - ``(Sabonis 1 AST)`` - and the
#: action's own ``personId`` is the *shooter*, so assists can be counted per
#: team but not attributed to a player id from this feed.
ASSIST_PATTERN = re.compile(r"\(\s*[A-Za-z'.\- ]+\s+\d+\s+AST\s*\)",
                            re.IGNORECASE)

#: Foul sub-types that count against a player in the box score. ``Loose Ball``
#: is in this list because it does: a real game here charged 12 team fouls
#: against Boston with 11 of them personal, shooting or offensive, and the one
#: loose-ball foul is the difference between matching the box and being short
#: by one.
#:
#: The three added at the end were not reasoned out - they were measured. The
#: rollup previously agreed with the box score on 62-66% of team-games, short
#: by 0.5 fouls a game on average, and the feed offers nineteen foul sub-types
#: of which only five were counted. Testing each remaining candidate against
#: the box score over 400 team-games, then validating the winning combination
#: on 3,446 team-games the search never saw, gives:
#:
#: ==========================  =========  ==================
#: sub-type                     search     held out
#: ==========================  =========  ==================
#: five sub-types (before)        61.8%       63-66%
#: + ``Personal Take``            80.0%          -
#: + all three                    92.2%     90.2 / 92.9 / 92.3%
#: ==========================  =========  ==================
#:
#: ``Personal Take`` is the bulk of it: a take foul is scored as a personal
#: foul, and excluding it alone accounted for most of the shortfall. ``Away
#: From Play`` and ``Flagrant Type 1`` are also charged to the player.
#:
#: Technicals, double technicals, delay technicals, ``Defense 3 Second``,
#: ``Flopping`` and ``Excess Timeout Technical`` stay excluded: they appear in
#: no player's PF. ``Defense 3 Second`` is charged to the team rather than a
#: player, and counting it made agreement *worse* (55.5%), which is how it was
#: identified as a team foul rather than guessed at.
PLAYER_FOUL_SUBTYPES = ("Personal", "Shooting", "Offensive",
                        "Offensive Charge", "Loose Ball",
                        "Personal Take", "Away From Play",
                        "Flagrant Type 1")


def play_by_play_actions(payload: Any, nba_game_id: str, gameday: Any) -> pd.DataFrame:
    """Flatten one game's action list into contract rows.

    ``playbyplayv3`` does not return the ``resultSets`` envelope that every
    other ``/stats/`` endpoint returns; it returns ``{game: {actions: [...]}}``,
    the same shape cdn.nba.com serves. A client that looks for ``resultSets``
    finds none and reports zero actions for a game that returned 569 of them,
    which is the failure this function's docstring exists to prevent.

    Unlike cdn.nba.com, this endpoint *does* populate ``actionId`` on every
    action, so the cache key below is the upstream's own and needs no
    substitute.

    The row is keyed by ``nba_game_id`` - the id the request was addressed by -
    and not by the contract's ``game_id``, because at this point the schedule
    has not been consulted and the ESPN id is not yet known. The ingestion
    joins the schedule on this id and renames it, which is why the contract's
    ``game_id`` is absent here rather than guessed.
    """
    actions = ((payload or {}).get("game") or {}).get("actions") or []
    if not actions:
        return pd.DataFrame()
    fields = ("actionId", "actionNumber", "period", "clock", "teamTricode",
              "teamId", "personId", "playerName", "actionType", "subType",
              "description", "location", "shotDistance", "shotResult",
              "isFieldGoal", "shotValue", "pointsTotal", "scoreHome",
              "scoreAway", "xLegacy", "yLegacy")
    frame = pd.DataFrame([{**{k: a.get(k) for k in fields},
                           "nba_game_id": nba_game_id, "gameday": gameday}
                          for a in actions])
    frame = frame.rename(columns={
        "actionId": "action_id", "actionNumber": "action_number",
        "teamTricode": "team", "personId": "player_id",
        "playerName": "player_name", "actionType": "action_type",
        "subType": "sub_type", "shotDistance": "shot_distance",
        "shotResult": "shot_result", "isFieldGoal": "is_field_goal",
        "shotValue": "shot_value", "pointsTotal": "points",
        "scoreHome": "score_home", "scoreAway": "score_away",
        "xLegacy": "x", "yLegacy": "y",
    })
    # Derived, not a feed field: 1.0 on the made shot that drew the shooting
    # foul and the single free throw. Computed here, in feed order, because
    # the rule reads the action sequence and the rollup below reorders rows.
    frame["is_and_one"] = _and_one_shots(frame)
    return frame


def _and_one_flags(acts: pd.DataFrame) -> pd.Series:
    """1.0 on each shooting foul that produced a single free throw.

    An and-one is the one foul in basketball that is followed by exactly one
    free throw, so "shooting foul, then a 1-of-1 free throw" identifies it
    without trusting the order of the shot itself. The obvious alternative -
    look back from the foul for the made basket - does not work on this feed:
    its action list is not strictly causal, and a real game here shows a
    shooting foul recorded *after* the rebound that preceded it, so a
    look-back window misses the make it is supposed to find.

    The scan runs over the game's own action order, NOT grouped by team: a
    shooting foul is charged to the team defending and the free throw to the
    team attacking, so within any one team's actions the pair is never
    adjacent and grouping by team finds no and-ones at all. The flag is put on
    the free throw, so the count lands on the team that drew the foul.
    """
    ordered = acts.sort_values(["nba_game_id", "_seq"], kind="stable")
    types = ordered["action_type"].to_numpy()
    subs = ordered["sub_type"].astype(str).to_numpy()
    flags = np.zeros(len(ordered), dtype=float)
    for i in range(len(ordered) - 1):
        if types[i] != "Foul" or str(subs[i]).strip() != "Shooting":
            continue
        if types[i + 1] == "Free Throw" and "1 of 1" in str(subs[i + 1]):
            flags[i + 1] = 1.0
    out = pd.Series(0.0, index=acts.index, dtype=float)
    out.loc[ordered.index] = flags
    return out


#: How far past a made shot (and past a shooting foul) the and-one scan
#: looks. Measured 2026-12-10: the largest observed gap between a foul and
#: its free throw was 6 actions (timeout, substitution, replay, technical
#: foul in between), so 8 covers the observed worst case with room.
AND_ONE_WINDOW = 8


def _and_one_shots(acts: pd.DataFrame) -> pd.Series:
    """1.0 on the made shot that drew a shooting foul and one free throw.

    The flag sits on the MADE SHOT, derived from three facts in the game's
    action order: the make, the first foul after it, and the first
    non-technical free throw after that foul. Each guard exists because the
    26-game Dec 10 cache showed the failure it stops:

    * The make must be a made field goal by a real team. Administrative
      one-shot free throws (double technical, away-from-play, transition
      take, loose ball) have no make before them - 7 of 136 ``1 of 1``
      free throws on the slate.
    * The first foul after the make must be Shooting by the OTHER team, and
      the scan stops at any shot, free throw or turnover. Loose-ball fouls
      sitting after a make, and a later possession's foul, otherwise pair
      up (the 150-hit version had 20 false pairs this way).
    * The conversion must be the first non-technical free throw: a technical
      free throw in between is skipped, not terminal (3 real and-ones hid
      behind one on the slate), and its sub-type must read ``1 of 1``.
    * The free throw taker must be the shooter (missing taker accepted).
      Loose-ball ``1 of 1`` attempts shot by a different player otherwise
      count (2 cases: Adams, Omier).

    Measured 2026-12-10: 129 and-ones, agreeing exactly with the independent
    shooter-linked ``1 of 1`` reference - 129 of 129, no misses, no extras.
    The old foul-row rule (``_and_one_flags``) found 72 and stays as the
    fallback for cached frames that predate this column.
    """
    out = np.zeros(len(acts))
    if acts is None or acts.empty:
        return pd.Series(out, index=acts.index if acts is not None else [])
    kind = acts["action_type"].astype(str).to_numpy()
    sub = acts["sub_type"].fillna("").astype(str).str.strip().to_numpy()
    team = acts["team"].fillna("").astype(str).to_numpy()
    res = acts["shot_result"].fillna("").astype(str).to_numpy()
    fg = pd.to_numeric(acts["is_field_goal"], errors="coerce").to_numpy()
    pid = acts["player_id"].to_numpy()

    for i in range(len(acts)):
        if not (fg[i] == 1 and res[i] == "Made" and team[i]):
            continue
        # 1. the foul on the make: opponents only, before any
        # shot/turnover/free throw.
        foul = None
        for j in range(i + 1, min(i + AND_ONE_WINDOW + 1, len(acts))):
            if fg[j] == 1 or kind[j] in ("Turnover", "Free Throw"):
                break
            if kind[j] == "Foul":
                if sub[j] == "Shooting" and team[j] and team[j] != team[i]:
                    foul = j
                break  # the first foul decides
        if foul is None:
            continue
        # 2. the conversion: first non-technical free throw is 1 of 1,
        # same team and (where known) same player as the shooter.
        for k in range(foul + 1, min(foul + AND_ONE_WINDOW + 1, len(acts))):
            if kind[k] == "Free Throw":
                if sub[k] == "Free Throw Technical":
                    continue  # a technical FT is not the shot's FT
                if "1 of 1" in sub[k] and team[k] == team[i] and (
                        pid[k] == pid[i] or pd.isna(pid[k])):
                    out[i] = 1.0
                break
    return pd.Series(out, index=acts.index)


def unattributed_rebounds(actions: pd.DataFrame) -> int:
    """How many rebounds in these actions the feed attributes to no side.

    The feed writes a team rebound as ``Hawks Rebound`` with an empty player
    and an empty team, so there is nothing to key it on and nothing to
    aggregate it into. Reporting the count keeps the gap between the event
    stream's board totals and the box score's visible instead of letting the
    two quietly disagree.
    """
    if actions is None or actions.empty or "action_type" not in actions:
        return 0
    kind = actions["action_type"].astype(str)
    team = actions.get("team", pd.Series("", index=actions.index)).fillna("").astype(str)
    return int((kind.eq("Rebound") & team.str.len().eq(0)).sum())


def cross_check(events: pd.DataFrame, team_stats: pd.DataFrame) -> dict:
    """Compare the play-by-play rollup against the box score, column by column.

    Two independent counts of the same game that agree are evidence the pull is
    right. This is advisory, not a gate: the box score is a sum of player lines
    and the event stream is a narration, so small residual differences are
    expected. A column that disagrees on most games is a defect; one that
    disagrees by a rebound on a few is not, and refusing to run over it would
    be a worse mistake than recording it.
    """
    if events is None or team_stats is None or events.empty or team_stats.empty:
        return {}
    pairs = {"fga": "fga", "fgm": "fgm", "fg3a": "fg3a", "fg3m": "fg3m",
             "fta": "fta", "ftm": "ftm", "oreb": "oreb", "dreb": "dreb",
             "tov": "tov", "pf": "pf", "assists": "ast", "points": "points_for"}
    left = events.copy()
    left["_key"] = left.game_id.astype(str) + "|" + left.team.astype(str)
    right = team_stats.copy()
    right["_key"] = right.game_id.astype(str) + "|" + right.team.astype(str)
    # The right frame's columns are suffixed on the merge. Reading the box side
    # by its unsuffixed name would look up the EVENT column instead and compare
    # the rollup against itself - which agrees perfectly, always, and says
    # nothing at all.
    merged = left.merge(right, on="_key", how="inner", suffixes=("", "_box"))
    if merged.empty:
        return {}
    report = {}
    for event_col, box_col in pairs.items():
        box_column = f"{box_col}_box" if f"{box_col}_box" in merged else box_col
        if event_col not in merged or box_column not in merged:
            continue
        a = pd.to_numeric(merged[event_col], errors="coerce")
        b = pd.to_numeric(merged[box_column], errors="coerce")
        both = a.notna() & b.notna()
        if not both.any():
            continue
        diff = (a[both] - b[both]).abs()
        entry = {
            "compared": int(both.sum()),
            "exact": int((diff == 0).sum()),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": round(float(diff.mean()), 4),
        }
        # The summary stats say HOW FAR the two counts diverge but not
        # WHERE: a max_abs_diff of 22 on assists is unfalsifiable until
        # the games carrying it are named. The worst three rows per
        # column make the advisory check pointable - the 2026-10-01 run
        # reported oreb/dreb/pf/assists gaps with no game to inspect.
        if (diff > 0).any():
            _bad = diff[diff > 0]
            _worst = (pd.DataFrame({
                "game_id": merged.loc[_bad.index, "game_id"].astype(str),
                "team": merged.loc[_bad.index, "team"].astype(str),
                "abs_diff": _bad,
            }).sort_values("abs_diff", ascending=False).head(3))
            entry["worst_offenders"] = [
                {"game_id": str(r.game_id), "team": str(r.team),
                 "abs_diff": float(r.abs_diff)}
                for r in _worst.itertuples(index=False)]
        report[event_col] = entry
    return report


def _rebound_sides(description: pd.Series) -> tuple[np.ndarray, np.ndarray,
                                                   np.ndarray]:
    """(offensive, defensive, team-flag) read out of each rebound's text.

    The feed writes ``Murray REBOUND (Off:1 Def:0)`` for a player rebound and a
    bare ``Hawks Rebound`` for a team rebound. The two numbers are that
    player's running totals, returned unmodified; the caller takes a
    per-player maximum and then sums - see ``REBOUND_COUNTS_PATTERN``.
    """
    text = description.fillna("").astype(str)
    pairs = text.str.extract(REBOUND_COUNTS_PATTERN)
    offensive = pd.to_numeric(pairs[0], errors="coerce")
    defensive = pd.to_numeric(pairs[1], errors="coerce")
    # Whether a row had counts at all must be decided BEFORE filling: filling
    # first makes notna() true everywhere and every rebound reads as a player
    # rebound, which is how the team-rebound count silently stayed at zero.
    is_player_rebound = offensive.notna() | defensive.notna()
    team = (~is_player_rebound).astype(float)
    return (offensive.to_numpy(float), defensive.to_numpy(float),
            team.to_numpy(float))


def team_events_from_actions(actions: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Count one game's action list into one row per team per game.

    Everything here is counted, not inferred. Three derivations are worth
    naming:

    * **Possessions** use the standard ``FGA + 0.44*FTA - OREB + TOV`` estimate.
      The event stream has no possession counter, so this is an estimate - but
      it is computed on the same basis for every team and every game, which
      makes the error a level shift in pace rather than a per-game distortion.
    * **And-ones** come from the ordered action list, not from the description
      text, because the wording varies and a missed and-one is invisible.
    * **Corner-three distances** are recomputed from the ``x``/``y``
      coordinates. The feed reports ``shotDistance`` 0 on roughly half of all
      corner threes (measured 2026-12-10: 203 of 442 true-corner attempts read
      0, the rest 24-25, none 22-23) while the same rows carry real corner
      coordinates. The coordinates are tenths of a foot from the hoop -
      rounding the radius reproduces the feed's own distance on 99.6% of
      recorded shots - so the distance is recomputed from them rather than
      kept as a false 0, which would otherwise land threes in the rim bucket
      and drag the mean distance down by ~1 ft. Where the coordinates are
      missing too, the distance stays unknown (NaN) rather than wearing a 0.

    The rollup deliberately re-counts the box score's own columns (``fga``,
    ``fgm``, ``fta``, ``ftm``, ``oreb``, ``dreb``, ``tov``, ``pf``). Two
    independent counts of the same game that agree are evidence the pull is
    right; two that disagree mean one of them is wrong, which is the only
    cross-check available and is checked in ``ingestion``.
    """
    if actions is None or actions.empty or games is None or games.empty:
        return pd.DataFrame()
    if "nba_game_id" in games.columns:
        games = games.dropna(subset=["nba_game_id"])
    if games.empty:
        return pd.DataFrame()

    acts = actions.copy()
    acts["action_type"] = acts.get("action_type", pd.Series("", index=acts.index)).astype(str)
    acts["nba_game_id"] = acts.get("nba_game_id", pd.Series("", index=acts.index)).astype(str)
    acts["sub_type"] = acts.get("sub_type", pd.Series("", index=acts.index)).fillna("").astype(str)
    acts["team"] = acts.get("team", pd.Series("", index=acts.index)).fillna("").astype(str)
    acts["_order"] = pd.to_numeric(acts.get("action_number"), errors="coerce").fillna(0.0)
    acts = acts[acts.team.str.len() > 0].copy()
    if acts.empty:
        return pd.DataFrame()
    # ``action_number`` is not the list's own order - it runs 2..788 across 569
    # actions - so anything that depends on narrative sequence (which foul
    # precedes which free throw) has to sort on the position the feed listed
    # the action in, captured before any filtering renumbered anything.
    acts = acts.reset_index(drop=True)
    acts["_seq"] = np.arange(len(acts), dtype=float)

    kind = acts.action_type
    sub = acts.sub_type.str.lower()
    desc = acts.get("description", pd.Series("", index=acts.index)).fillna("").astype(str).str.lower()
    result = acts.get("shot_result", pd.Series("", index=acts.index)).fillna("").astype(str)
    period = pd.to_numeric(acts.get("period"), errors="coerce")
    dist = pd.to_numeric(acts.get("shot_distance"), errors="coerce")
    value = pd.to_numeric(acts.get("shot_value"), errors="coerce")

    is_shot = kind.isin(["Made Shot", "Missed Shot"])
    is_made = kind.eq("Made Shot")
    is_three = value.eq(3)
    # A three at distance 0 is a feed dropout, never a real shot: the
    # shortest three on the floor is the 22-foot corner, and the same rows
    # carry real corner coordinates (see the docstring). Recompute from
    # x/y; where those are missing too the distance stays unknown.
    _zero_three = is_shot & is_three & dist.eq(0)
    if _zero_three.any():
        _x = pd.to_numeric(acts.get("x", pd.Series(
            np.nan, index=acts.index)), errors="coerce")
        _y = pd.to_numeric(acts.get("y", pd.Series(
            np.nan, index=acts.index)), errors="coerce")
        _has_xy = (_x.notna() & _y.notna()
                   & ((_x != 0) | (_y != 0)))
        _geo = (np.sqrt(_x.fillna(0.0) ** 2 + _y.fillna(0.0) ** 2)
                / 10).round()
        dist = dist.mask(_zero_three & _has_xy, _geo)
        dist = dist.mask(_zero_three & ~_has_xy, np.nan)
    is_ft = kind.eq("Free Throw")
    is_reb = kind.eq("Rebound")
    is_tov = kind.eq("Turnover")
    is_foul = kind.eq("Foul")
    # A free throw's make is marked only in the text, as the absence of a
    # leading "MISS". ``shotResult`` is empty on every free throw this feed
    # returns, so matching "Made" against it counts zero made free throws for
    # a whole game while looking like a well-formed column.
    is_ft_made = is_ft & ~acts.get(
        "description", pd.Series("", index=acts.index)).fillna("").astype(
            str).str.contains(FT_MISSED_PATTERN)
    # The assister is named in a made shot's text; the action's own personId
    # is the shooter, so assists are counted for the team and never attributed
    # to a player id from this feed.
    is_assist = is_made & acts.get("description", pd.Series(
        "", index=acts.index)).fillna("").astype(str).str.contains(ASSIST_PATTERN)

    oreb, dreb, team_reb = _rebound_sides(
        acts.get("description", pd.Series("", index=acts.index)))
    # These three are numpy arrays in ``acts`` row order. They must stay
    # arrays: wrapping them in ``pd.Series`` gives them a fresh RangeIndex
    # while ``acts`` carries the index it kept from filtering out teamless
    # actions, and the two then align to different rows - which lands the
    # rebound counts on the wrong teams with no error anywhere.
    reb_mask = is_reb.to_numpy()
    is_oreb = reb_mask & (oreb > 0)
    is_dreb = reb_mask & (dreb > 0)
    is_team_reb = reb_mask & (team_reb > 0)
    is_shooting_foul = is_foul & sub.str.strip().str.lower().eq("shooting")
    is_personal_foul = is_foul & sub.str.strip().str.lower().eq("personal")
    is_live_tov = is_tov & acts.sub_type.isin(LIVE_TURNOVER_SUBTYPES)
    is_player_foul = is_foul & acts.sub_type.isin(PLAYER_FOUL_SUBTYPES)

    # A shot worth 3 points is never a rim attempt even when its distance
    # reads short: the shortest three is the 22-foot corner, so any value-3
    # row inside the rim band is a feed dropout (see the recompute above).
    # Real 0-foot twos (dunks, layups, tips) still count - the guard is on
    # the shot value, not the distance.
    rim = is_shot & (dist <= RIM_FEET) & ~is_three
    mid = is_shot & (dist > RIM_FEET) & (dist <= MID_FEET)
    deep = is_shot & (dist > MID_FEET)

    # Points on the play. ``pointsTotal`` on this endpoint is the RUNNING team
    # total, so using it here would give a team's last basket a 40-point row;
    # the point value of the play is recomputed from the shot type instead.
    play_points = is_made.astype(float) * np.where(is_three, 3.0, 2.0)
    play_points = play_points + is_ft_made.astype(float)

    # The and-one count rides the parser's derived ``is_and_one`` flag, which
    # sits on the made shot and credits the team that drew the foul - the same
    # team the old foul-row rule credited via the free throw. Cached frames
    # parsed before the flag existed fall back to that rule instead of
    # crashing, and keep its meaning (foul-row and-ones, fewer of them).
    if "is_and_one" in acts.columns:
        acts["_and_in"] = pd.to_numeric(acts["is_and_one"],
                                        errors="coerce").fillna(0.0)
    else:
        acts["_and_in"] = _and_one_flags(acts)
    for period_no in (1, 2, 3, 4):
        acts[f"_q{period_no}_points"] = np.where(period == period_no,
                                                 play_points, 0.0)
    # Overtime is period 5 and up. Without this column the quarters sum to
    # less than the game total for every game that went to overtime, which is
    # roughly one in twelve and would read as a scoring bug.
    acts["_ot_points"] = np.where(period > 4, play_points, 0.0)

    # Rebound sides are per-player running counters, so a team's total is the
    # sum of each of its players' maxima. A player with no name - a rebound
    # the feed attributes to the team - collapses into one bucket, whose
    # maximum is that bucket's own running total.
    player = acts.get("player_name", pd.Series("", index=acts.index)).fillna("").astype(str)
    acts["_reb_player"] = player
    acts["_reb_off"] = np.where(reb_mask, np.nan_to_num(oreb), np.nan)
    acts["_reb_def"] = np.where(reb_mask, np.nan_to_num(dreb), np.nan)
    acts["_reb_team"] = np.where(reb_mask, team_reb, 0.0)

    counts = {
        "fga": is_shot.astype(float), "fgm": is_made.astype(float),
        "fg3a": (is_shot & is_three).astype(float),
        "fg3m": (is_made & is_three).astype(float),
        "fta": is_ft.astype(float), "ftm": is_ft_made.astype(float),
        "tov": is_tov.astype(float), "live_turnovers": is_live_tov.astype(float),
        "pf": is_player_foul.astype(float), "assists": is_assist.astype(float),
        "shooting_fouls": is_shooting_foul.astype(float),
        "personal_fouls": is_personal_foul.astype(float),
        "and_in": acts["_and_in"].astype(float),
        "rim_attempts": rim.astype(float), "mid_attempts": mid.astype(float),
        "corner_three_attempts": deep.astype(float),
        "points": play_points.astype(float),
    }
    # Each count becomes a column before the groupby, so the rollup is a plain
    # sum over named columns rather than a bespoke loop per team.
    for name, values in counts.items():
        acts[name] = np.asarray(values, dtype=float)
    events = (acts.groupby(["nba_game_id", "team"], sort=False)[list(counts)]
              .sum().reset_index())
    groups = acts.groupby(["nba_game_id", "team"], sort=False)
    # Mean shot distance over FIELD-GOAL ATTEMPTS, made and missed alike.
    # The filter is the feed's own ``is_field_goal`` flag, not "distance > 0":
    # a dunk or layup recorded at 0 feet is a shot, and dropping it biased the
    # mean upward (measured on the 2026-12-10 slate: 14.52 ft with the old
    # filter, 13.30 ft over all attempts, worst team-game gap 3.05 ft). The
    # attempt bins above already include distance 0, so one row basis now
    # serves both the bins and the mean. When the column is absent (older
    # fixtures), fall back to the action types that define an attempt.
    fg = pd.to_numeric(acts.get("is_field_goal",
                                pd.Series(np.nan, index=acts.index)),
                       errors="coerce")
    fg_attempt = fg.eq(1) if fg.notna().any() else is_shot
    events["shot_distance"] = (acts.assign(_d=dist.where(fg_attempt))
                                   .groupby(["nba_game_id", "team"], sort=False)["_d"]
                                   .mean().reset_index()["_d"])
    for q in (1, 2, 3, 4):
        events[f"q{q}_points"] = groups[f"_q{q}_points"].sum().reset_index()[f"_q{q}_points"]
    events["ot_points"] = groups["_ot_points"].sum().reset_index()["_ot_points"]
    # Max per player, then sum per team. Team rebounds carry no team in the
    # feed, so they were already dropped by the team filter and are counted per
    # game by ``unattributed_rebounds`` rather than being forced onto a side.
    per_player = (acts.groupby(["nba_game_id", "team", "_reb_player"], sort=False)
                  .agg(_off=("_reb_off", "max"), _def=("_reb_def", "max"))
                  .reset_index())
    events = events.merge(
        per_player.groupby(["nba_game_id", "team"], sort=False)
        [["_off", "_def"]].sum().reset_index(),
        on=["nba_game_id", "team"], how="left")
    events = events.rename(columns={"_off": "oreb", "_def": "dreb"})
    for col in ("oreb", "dreb"):
        events[col] = events[col].fillna(0.0)
    # Possessions is the standard estimate, which needs the corrected
    # offensive-rebound count: a triangular rebound total would subtract far
    # more possessions than the game has.
    events["possessions"] = (events.fga + 0.44 * events.fta - events.oreb
                             + events.tov)

    # Attach sides from the schedule and re-key onto the contract's game id.
    # The join is on ``nba_game_id`` because the play-by-play was fetched by
    # that id; the contract's ``game_id`` is ESPN's.
    context = games[["nba_game_id", "game_id", "gameday", "home_team",
                     "away_team", "home_score", "away_score"]]
    events = events.merge(context, on="nba_game_id", how="inner",
                          suffixes=("", "_sched"))
    events["is_home"] = events.team.astype(str) == events.home_team.astype(str)
    events["opponent"] = np.where(events.is_home, events.away_team,
                                  events.home_team)
    return events.drop(columns=[c for c in events.columns
                                if c.endswith("_sched")])


# ---------------------------------------------------------------------------
# Declared sources
# ---------------------------------------------------------------------------

ESPN_SCHEDULE = make_source(
    name="espn scoreboard",
    route="espn scoreboard",
    adapters={"games": espn_schedule_frame},
    frames=("games",),
)

SEASON_LOG = make_source(
    name="stats.nba.com LeagueGameLog",
    route="stats.nba.com LeagueGameLog",
    adapters={
        "player_stats": rename_log,
        "team_stats": lambda f: f,   # needs the games context; the pull does it
    },
    frames=("games", "team_stats", "player_stats"),
)

PLAY_BY_PLAY = make_source(
    name="stats.nba.com playbyplayv3",
    route="stats.nba.com playbyplayv3",
    adapters={
        "play_by_play": lambda f: f,
        "team_events": lambda f: f,
    },
    frames=("play_by_play", "team_events"),
)

#: The pull order. The schedule comes first because everything else is keyed
#: on it: a feature row with no schedule row has no game to attach to and no
#: sides to aggregate.
ALL_SOURCES = (ESPN_SCHEDULE, SEASON_LOG, PLAY_BY_PLAY)

#: Which source answers which frame. Declared rather than inferred, so a
#: reader can see the division of labour without tracing the pull.
FRAME_SOURCE = {
    "games": ESPN_SCHEDULE,
    "team_stats": SEASON_LOG,
    "player_stats": SEASON_LOG,
    "play_by_play": PLAY_BY_PLAY,
    "team_events": PLAY_BY_PLAY,
}


def source_by_name(name: str) -> SourceSpec:
    for source in ALL_SOURCES:
        if source.name == name:
            return source
    raise ContractError(f"no source named {name!r}; known: "
                        f"{[s.name for s in ALL_SOURCES]}")


__all__ = [
    "ESPN_SCHEDULE", "SEASON_LOG", "PLAY_BY_PLAY", "ALL_SOURCES",
    "FRAME_SOURCE", "ESPN_SCOREBOARD_URL", "SEASON_LOG_URL", "PLAY_BY_PLAY_URL",
    "SEASON_TYPE_REGULAR", "SEASON_TYPE_PLAYOFFS", "ESPN_SEASON_REGULAR",
    "ESPN_SEASON_POST", "ESPN_GAME_TYPE", "STAT_SUMS", "ACTION_TYPES",
    "LIVE_TURNOVER_SUBTYPES", "PLAYER_FOUL_SUBTYPES", "RIM_FEET", "MID_FEET",
    "season_log_query", "play_by_play_query", "espn_scoreboard_url",
    "espn_schedule_frame", "rename_log", "matchup_sides", "matchup_teams",
    "pair_key", "team_stats_from_log",
    "games_from_log", "play_by_play_actions", "team_events_from_actions",
    "unattributed_rebounds", "cross_check", "source_by_name",
]
