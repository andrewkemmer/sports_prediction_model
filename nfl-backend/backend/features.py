"""Authoritative point-in-time NFL feature engine.

Single owner of every production feature. No competing legacy engine exists;
the models consume frames built here and nowhere else.

LEAKAGE CONTRACT (enforced structurally and asserted):
  feature(game_t) = f(information available STRICTLY BEFORE game_t)

- Elo: iterated strictly chronologically; each row's ``elo_entering`` is the
  team's rating at kickoff (updated only after that game settles).
- Trailing windowed / EWM statistics: computed per team over its own games
  in chronological order, then ``shift(1)`` — the current and all future
  games are excluded from a row's own value.
- Team state (records, Elo) updates only after a game settles.
- Venue/schedule facts (roof, division, stadium, kickoff hour) are static
  pre-game facts.
- Weather: only provenance-complete Open-Meteo hourly rows whose selected
  timestamp is strictly before kickoff; forecast rows must also have been
  fetched before kickoff. Daily aggregates and raw schedule weather are barred.

Model-family representations (spec section 14):
  - linear view: difference features + the constant ``is_home`` anchor
  - tree view: differences + raw home/away side values
  - mlp view: linear columns, standard-scaled at fit time
All views are deterministic in ordering and dimensionality.
"""
from __future__ import annotations

import functools
import logging
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    from backend import config
except ImportError:
    import config

try:
    from backend import weather as weather_provider
except ImportError:
    import weather as weather_provider

try:
    from backend import team_score_ratings as _score_ratings
except ImportError:
    import team_score_ratings as _score_ratings

logger = logging.getLogger(__name__)

EARTH_RADIUS_MILES = 3958.8

# ---------------------------------------------------------------------------
# Events: long-form (team, game) view
# ---------------------------------------------------------------------------
REQUIRED_GAME_COLS = ["game_id", "season", "week", "gameday", "home_team",
                      "away_team", "home_score", "away_score"]


def team_events(games: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, game) with team-perspective scores."""
    missing = [c for c in REQUIRED_GAME_COLS if c not in games.columns]
    if missing:
        raise ValueError(f"team_events: missing columns {missing}")
    gd = pd.to_datetime(games["gameday"], errors="coerce")
    # Schedule gametime is ET. Keep the exact kickoff ordering when present;
    # date-only synthetic inputs fall back to UTC midnight for stable ordering.
    kickoff = (_kickoff_utc(games)
               if {"gameday", "gametime"} <= set(games.columns)
               else pd.Series(pd.NaT, index=games.index,
                              dtype="datetime64[ns, UTC]"))
    fallback_kickoff = pd.to_datetime(gd, errors="coerce", utc=True)
    event_time = kickoff.where(kickoff.notna(), fallback_kickoff)
    home = pd.DataFrame({
        "game_id": games["game_id"], "season": games["season"],
        "week": games["week"], "gameday": gd, "kickoff_utc": event_time,
        "team": games["home_team"].map(config.canonical_team),
        "opponent": games["away_team"].map(config.canonical_team),
        "is_home": True,
        "for": games["home_score"].astype(float),
        "against": games["away_score"].astype(float),
    })
    away = pd.DataFrame({
        "game_id": games["game_id"], "season": games["season"],
        "week": games["week"], "gameday": gd,
        "team": games["away_team"].map(config.canonical_team),
        "opponent": games["home_team"].map(config.canonical_team),
        "is_home": False, "kickoff_utc": event_time,
        "for": games["away_score"].astype(float),
        "against": games["home_score"].astype(float),
    })
    ev = pd.concat([home, away], ignore_index=True)
    ev["net_from_team"] = ev["for"] - ev["against"]
    ev["team_win"] = np.select(
        [ev["for"] > ev["against"], ev["for"] < ev["against"],
         ev["for"] == ev["against"]],
        [1.0, 0.0, 0.5], default=np.nan)
    return ev


# ---------------------------------------------------------------------------
# Elo — pre-game entering rating, updated only after a game settles
#
# Season-boundary semantics (re-aligned 2026-09-29, owner decision): ratings
# carry across the offseason but REVERT ELO_SEASON_REVERT (1/3) toward
# ELO_PRIOR at each season flip — the MLB/NHL/NBA structural contract (MLB
# data_ingestion.ELO_REVERT_FACTOR; NBA/NHL features._elo_apply revert on
# the season flip with the same constant). Mechanism mirrors NBA's
# _elo_apply: the boundary is the row's own season column, so the Dec->Jan
# span of an NFL season can never fire it; the revert runs before the new
# season's first game reads its entering rating; a team's first-ever game
# still enters at ELO_PRIOR. Audit on record (paired walk-forward,
# identical folds, 1,673 OOF games): pooled logloss gain +0.00033 +/-
# 0.00099 (0.33 SE, under the RFE commit gate); week-1 logloss -0.0104/game
# vs no-revert; univariate week-1 elo_diff AUC 0.7315 (no revert) -> 0.7042
# (1/3 revert) vs 0.4925 under a full reset. Adopted for cross-sport
# structural parity, not gate strength.
# ---------------------------------------------------------------------------
def _elo_apply(events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    K, prior, scale = (config.ELO_K, config.ELO_PRIOR, config.ELO_SCALE)
    revert = float(getattr(config, "ELO_SEASON_REVERT", 0.0))
    time_col = "kickoff_utc" if "kickoff_utc" in events.columns else "gameday"
    ev = events.sort_values([time_col, "game_id", "is_home"]).reset_index(drop=True)
    # Adopted 2026-10-18 (z=1.5 gate): per-game home margin, precomputed from
    # the home row so the itertuples loop never touches the "for" keyword
    # column. Unsettled games have no margin and keep the binary K.
    home_margin: dict = {}
    if {"is_home", "for", "against"} <= set(ev.columns):
        _hm = ev[ev["is_home"].astype(bool)]
        for _g, _f, _a in zip(_hm["game_id"], _hm["for"], _hm["against"]):
            try:
                home_margin[str(_g)] = float(_f) - float(_a)
            except (TypeError, ValueError):
                continue
    home_adv = float(getattr(config, "ELO_HOME_ADV", 0.0))
    rating: dict = {}
    entering: dict = {}
    last_season = None
    for game_id, rows in ev.groupby("game_id", sort=False):
        a, b = list(rows.itertuples(index=False))[:2]
        season = getattr(a, "season", None)
        try:
            season = int(season)
        except (TypeError, ValueError):
            season = None
        if (last_season is not None and season is not None
                and season != last_season):
            rating = {t: v + revert * (prior - v) for t, v in rating.items()}
        if season is not None:
            last_season = season
        ra, rb = rating.get(a.team, prior), rating.get(b.team, prior)
        entering[(game_id, a.team)] = ra
        entering[(game_id, b.team)] = rb
        # A scheduled/unsettled row has no result. Preserve its entering
        # rating, but never update team state with a fabricated tie/loss.
        if pd.isna(a.team_win) or pd.isna(b.team_win):
            continue
        exp_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / scale))
        exp_b = 1.0 / (1.0 + 10.0 ** ((ra - rb) / scale))
        k = K
        if config.ELO_MARGIN_MULT:
            mov = home_margin.get(str(game_id))
            if mov is not None and pd.notna(mov):
                k = (K * ((abs(mov) + 3.0) ** 0.8)
                     / (7.5 + 0.006 * abs((ra + home_adv) - rb)))
        rating[a.team] = ra + k * (a.team_win - exp_a)
        rating[b.team] = rb + k * (b.team_win - exp_b)
    ev = ev.copy()
    ev["elo_entering"] = [entering.get((gid, team), prior)
                          for gid, team in zip(ev["game_id"], ev["team"])]
    return ev, rating


def compute_elo(events: pd.DataFrame) -> pd.DataFrame:
    """Attach pre-game ``elo_entering`` (strictly prior information only)."""
    return _elo_apply(events)[0]


# ---------------------------------------------------------------------------
# Trailing primitives — per-team, strictly-prior via shift(1)
# ---------------------------------------------------------------------------
def _trailing_per_team(srt: pd.DataFrame, value_col: str, window: int) -> np.ndarray:
    settled = (srt["for"].notna() & srt["against"].notna()
               if {"for", "against"} <= set(srt.columns)
               else pd.Series(True, index=srt.index))
    post = (srt.loc[settled].groupby("team", sort=False)[value_col]
            .rolling(window, min_periods=1).mean()
            .reset_index(level=0, drop=True).reindex(srt.index))
    state = post.groupby(srt.team, sort=False).ffill()
    return state.groupby(srt.team, sort=False).shift(1).to_numpy()


def _trailing_ewm(srt: pd.DataFrame, value_col: str, halflife: float) -> np.ndarray:
    settled = (srt["for"].notna() & srt["against"].notna()
               if {"for", "against"} <= set(srt.columns)
               else pd.Series(True, index=srt.index))
    post = (srt.loc[settled].groupby("team", sort=False)[value_col]
            .ewm(halflife=halflife, min_periods=1).mean()
            .reset_index(level=0, drop=True).reindex(srt.index))
    state = post.groupby(srt.team, sort=False).ffill()
    return state.groupby(srt.team, sort=False).shift(1).to_numpy()


# Trailing-window spec for the pbp candidate-pool metrics: per-game metric ->
# the ladder suffixes it is served at. DECLARED ONCE in config
# (PBP_CANDIDATE_TRAILING_SPECS — the same declaration that names the RFE
# candidates) and pulled here: "ewm" = decaying halflife-2 mean
# (config.EWM_HALFLIFE, the contract's existing recency primitive); "roll" =
# 4-game mean (config.PBP_ROLL_WINDOW). Every derivation rides the shared
# _trailing_ewm / _trailing_per_team primitives, so the shift(1) leakage
# discipline is inherited, not reimplemented.
PBP_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    **config.PBP_CANDIDATE_TRAILING_SPECS,
    **config.PBP_OPP_ADJ_TRAILING_SPECS,
    **config.PBP_TRENCH_TRAILING_SPECS,
    **config.PBP_PBWR_TRAILING_SPECS,
    **config.PS_CANDIDATE_TRAILING_SPECS,
    **config.NGS_CANDIDATE_TRAILING_SPECS,
    **config.FTN_CANDIDATE_TRAILING_SPECS,
    **config.SC_CANDIDATE_TRAILING_SPECS,
}

# metric -> the family prefix its served candidates carry (pbp_ / ps_ / ngs_)
_FAMILY_OF: dict[str, str] = {
    metric: family
    for family, specs in config.CANDIDATE_FAMILIES.items()
    for spec in specs.values()
    for metric in spec
}


# ---------------------------------------------------------------------------
# Venue facts (committed stadiums table)
# ---------------------------------------------------------------------------
VENUE_FILE = config.BACKEND_DIR / "nfl_stadiums.csv"
VENUE_SCHEMA = ["stadium", "facility", "teams", "lat", "lon", "altitude_ft",
                "roof", "tz", "source"]


@functools.lru_cache(maxsize=1)
def _load_venue_table() -> pd.DataFrame:
    if not VENUE_FILE.exists():
        return pd.DataFrame(columns=VENUE_SCHEMA)
    return pd.read_csv(VENUE_FILE)


@functools.lru_cache(maxsize=1)
def _venue_facts() -> dict[str, dict]:
    t = _load_venue_table()
    out: dict[str, dict] = {}
    for r in t.itertuples(index=False):
        out[getattr(r, "stadium")] = {
            "lat": float(r.lat) if pd.notna(getattr(r, "lat", np.nan)) else np.nan,
            "lon": float(r.lon) if pd.notna(getattr(r, "lon", np.nan)) else np.nan,
            "altitude_ft": float(r.altitude_ft) if pd.notna(getattr(r, "altitude_ft", np.nan)) else np.nan,
            "roof": str(getattr(r, "roof", "") or "").strip().lower(),
            "tz": getattr(r, "tz", "") or "",
        }
    return out


# Neutral-site truth table (committed): game_id -> the venue the game was
# actually played at. International and Super Bowl venues are announced
# before kickoff, so this calendar is point-in-time honest; the feed's own
# labels are not (the 2025 international slate ships the NOMINAL team
# stadium, and 2026_05_PHI_JAX ships location="Home").
NEUTRAL_VENUE_FILE = config.BACKEND_DIR / "nfl_neutral_venues.csv"


@functools.lru_cache(maxsize=1)
def _neutral_venues() -> dict[str, str]:
    """Committed neutral-site calendar: ``game_id`` -> true venue name.

    This is the only source that makes both teams' travel measurable on a
    neutral row: each side's own PRIOR home stadium is already computed
    above, so the table only has to name the venue those distances are
    measured to. Every stadium it names must exist in :data:`VENUE_FILE`
    (pinned by test_production) or the row silently falls back to NaN.
    Rows absent from the table stay NaN -- unknown, never guessed.
    """
    if not NEUTRAL_VENUE_FILE.exists():
        return {}
    t = pd.read_csv(NEUTRAL_VENUE_FILE)
    return dict(zip(t["game_id"].astype(str), t["stadium"].astype(str)))


def _is_dome_home(df: pd.DataFrame) -> np.ndarray:
    """1.0 when the home venue is roofed, 0.0 when open-air, NaN when unknown.

    The schedule's per-game ``roof`` is the primary evidence (``dome``/
    ``closed`` = roofed, ``outdoors``/``open`` = played with the roof open).
    Only when the schedule is silent does the committed venue classification
    decide, and a venue with no roof at all is the only case that can settle
    weather-adjacent questions: a retractable or fixed roof tells us nothing
    about the game-day state, so it stays unknown there.
    """
    sched = weather_provider.schedule_roof(df)
    venue = weather_provider.venue_roof(df)
    roofed = weather_provider.is_roofed(df)
    open_air = (sched.isin(["outdoors", "outdoor", "open"])
                | (sched.isna() & venue.eq(weather_provider.ROOF_OUTDOOR))
                ).fillna(False)
    return np.where(roofed, 1.0, np.where(open_air, 0.0, np.nan))


def _prior_home_stadiums(games: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Map each game/team to its most recent STRICTLY-prior home stadium.

    The venue timeline is schedule data, never the current team→stadium
    association in the venue table. A team's first home game in the supplied
    timeline has no prior venue and therefore receives NaN travel distance.
    Exact kickoff ordering is used when available so a same-time row can never
    become a "prior" venue.
    """
    required = {"game_id", "gameday", "gametime", "home_team", "away_team"}
    if not required <= set(games.columns):
        return {}
    rows = games[list(required)].copy()
    rows["_kickoff"] = _kickoff_utc(rows)
    rows = rows.dropna(subset=["_kickoff", "home_team", "away_team"])
    rows = rows.sort_values(["_kickoff", "game_id"])
    if "stadium" not in games.columns:
        return {}
    home_rows = games[["game_id", "gameday", "gametime", "home_team", "stadium"]].copy()
    if "location" in games.columns:
        # Neutral-site guard (2026-09-29 v9.6): a Neutral row is not a home
        # game. The 2026 feed labels neutrals with the TRUE venue (LA's
        # Melbourne opener, NE's Super Bowl LX at Levi's), so without this
        # guard the ladder treated a foreign stadium as the team's most
        # recent home venue and priced their next real home game thousands
        # of miles (LA->SoFi 7929 mi, NE->Gillette 2674 mi — the drift
        # monitor's travel_miles_home current mean of 136.7 was the
        # symptom). Earlier vintages label neutrals with the nominal team's
        # own stadium, which was accidentally harmless here; excluding every
        # Neutral row is correct for both vintages. NOTE: the location column
        # is read from ``games`` (the selection above does not carry it).
        _neutral = games["location"].astype(str).str.strip().str.lower().eq("neutral")
        home_rows = home_rows[~_neutral.reindex(home_rows.index, fill_value=False)]
    if "game_id" in games.columns:
        # Truth-table guard (2026-10-03): the location flag is not
        # authoritative -- 2026_05_PHI_JAX, the Oct-11 London game, ships
        # location="Home" with the true stadium, which is exactly the LA/NE
        # mispricing class above (a foreign stadium becomes the team's most
        # recent "home" venue). The committed neutral calendar decides.
        _tbl_neutral = games["game_id"].astype(str).isin(_neutral_venues())
        home_rows = home_rows[~_tbl_neutral.reindex(home_rows.index, fill_value=False)]
    home_rows["_kickoff"] = _kickoff_utc(home_rows)
    home_rows = home_rows.dropna(subset=["_kickoff", "home_team", "stadium"])
    home_rows = home_rows.sort_values(["home_team", "_kickoff", "game_id"])
    histories = {
        str(team): group[["_kickoff", "stadium"]]
        for team, group in home_rows.groupby("home_team", sort=False)
    }
    out: dict[tuple[str, str], str] = {}
    for _, game in rows.iterrows():
        for team_col in ("home_team", "away_team"):
            team = str(game[team_col])
            history = histories.get(team)
            if history is None:
                continue
            prior = history[history["_kickoff"] < game["_kickoff"]]
            if prior.empty:
                continue
            stadium = prior.iloc[-1]["stadium"]
            if isinstance(stadium, str) and stadium.strip():
                out[(str(game["game_id"]), team)] = stadium
    return out


def _haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.asarray(a, dtype=float)
                              for a in (lat1, lon1, lat2, lon2))
    r = np.pi / 180.0
    dlat = (lat2 - lat1) * r
    dlon = (lon2 - lon1) * r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin(dlon / 2) ** 2
    d = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return np.where(np.isfinite(d), d, np.nan)


def _utc_offset_hours(tz_name: str, gameday) -> float:
    if not tz_name:
        return float("nan")
    try:
        dt = pd.Timestamp(gameday).replace(hour=12, minute=0)
        off = dt.tz_localize(ZoneInfo(tz_name)).utcoffset()
        return float(off.total_seconds()) / 3600.0 if off is not None else float("nan")
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# PBP per-game metric spec — the candidate-pool expansion (2026-09-22)
# ---------------------------------------------------------------------------
# One row per (game_id, posteam): every metric is a per-game sum/rate of THAT
# game only; the trailing shift downstream keeps them strictly-prior.
#
#   epa_play          mean EPA per play (offensive efficiency beyond yards)
#   qb_epa_dropback   mean QB EPA per dropback (pass_attempt + sack)
#   def_epa_play      mean EPA allowed per play on the team's defensive snaps
#                     (lower = stingier defense; the raw input to the
#                     epa_play opponent-adjustment below)
#   cpoe_play         mean completion-probability-over-expectation (dropbacks)
#   air_yards_att     mean air yards per pass attempt (passing depth)
#   yac_epa_att       mean YAC-as-EPA per pass attempt (separation value;
#                     nflreadpy publishes no raw yac column)
#   turnovers         interceptions + fumbles lost (giveaways)
#   takeaways         opponent turnovers on the team's defensive snaps
#   sack_rate         sacks / dropbacks (protection)
#   dropback_rate     dropbacks / plays (playcalling tendency)
#   third_down_rate   conversions / third-down outcomes (situational strength)
#   penalty_yards_pg  penalty yards (raw per-game volume, discipline)
#   penalties_pg      penalty count (raw per-game volume, discipline)
#   redzone_td_rate   TD drives / red-zone drives (finishing)
#   start_field_pos   mean starting yardline_100 on drives (field-position edge)
#   fg_accuracy       made FGs / attempted FGs (special teams)
#   shotgun_rate      shotgun snaps / plays (formation tendency)
#   no_huddle_rate    no-huddle snaps / plays (pace/formation tendency)
#   drives_pg         distinct drive count (possessions/pace)
#
# Passing-depth metrics need the widened PBP_NEEDS (pbp cache v3); on older
# caches / unavailable seasons the source column is absent and the metric
# degrades to NaN per the documented missing-value policy.


def _add_pbp_metrics(p: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Attach the per-game metric columns to the (game_id, posteam) rollup.

    ``p`` is the play frame (posteam non-null, ``game_id`` + ``yards_gained``
    present); ``g`` is its grouped total_yards/n_plays rollup. Every metric
    guards its own source columns — an absent source yields an all-NaN
    column, never a fabricated value.
    """

    def _num(name: str) -> pd.Series | None:
        if name not in p.columns:
            return None
        return pd.to_numeric(p[name], errors="coerce")

    def _group_mean(name: str, out: str) -> None:
        v = _num(name)
        if v is None:
            g[out] = np.nan
        else:
            g[out] = (v.groupby([p["game_id"], p["posteam"]])
                      .mean().reindex(
                          pd.MultiIndex.from_frame(g[["game_id", "posteam"]]))
                      .to_numpy())

    def _group_sum(name: str, out: str) -> None:
        v = _num(name)
        if v is None:
            g[out] = np.nan
        else:
            g[out] = (v.fillna(0.0).groupby([p["game_id"], p["posteam"]])
                      .sum().reindex(
                          pd.MultiIndex.from_frame(g[["game_id", "posteam"]]))
                      .to_numpy())

    _group_mean("epa", "epa_play")

    # Defensive efficiency: mean EPA ALLOWED per play from the DEFENSIVE snaps
    # (defteam perspective, same play rows). Lower = stingier defense; this is
    # the opponent-strength series the epa_play adjustment is denominated in.
    if "defteam" in p.columns and "epa" in p.columns:
        d_eff = p.dropna(subset=["defteam"])
        d_epa = pd.to_numeric(d_eff["epa"], errors="coerce")
        idx0 = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
        g["def_epa_play"] = (d_epa.groupby([d_eff["game_id"], d_eff["defteam"]])
                             .mean().reindex(idx0).to_numpy())
    else:
        g["def_epa_play"] = np.nan

    # QB EPA / cpoe / air yards / YAC live on the dropback population.
    pa = _num("pass_attempt")
    sack = _num("sack")
    if pa is not None and sack is not None:
        dropback = (pa.fillna(0.0) + sack.fillna(0.0))
        dropback = dropback.where(dropback > 0)
    else:
        dropback = None
    for src, out in (("qb_epa", "qb_epa_dropback"), ("cpoe", "cpoe_play")):
        v = _num(src)
        if dropback is None or v is None:
            g[out] = np.nan
        else:
            masked = v.where(dropback.notna())
            g[out] = (masked.groupby([p["game_id"], p["posteam"]])
                      .mean().reindex(
                          pd.MultiIndex.from_frame(g[["game_id", "posteam"]]))
                      .to_numpy())
    for src, out in (("air_yards", "air_yards_att"), ("yac_epa", "yac_epa_att")):
        v = _num(src)
        if pa is None or v is None:
            g[out] = np.nan
        else:
            masked = v.where(pa.fillna(0.0) > 0)
            g[out] = (masked.groupby([p["game_id"], p["posteam"]])
                      .mean().reindex(
                          pd.MultiIndex.from_frame(g[["game_id", "posteam"]]))
                      .to_numpy())

    # Defensive sacks generated: sacks by the defense per opponent dropback
    # faced (the rush half of the trench battle; the offense half allowed is
    # sack_rate above). Same defteam-perspective grouping as def_epa_play:
    # the offense's pass_attempt + sack sums on those snaps reindexed to the
    # defense's rows.
    if {"defteam", "sack", "pass_attempt"} <= set(p.columns):
        _d = p.dropna(subset=["defteam"])
        _idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
        _ds = (pd.to_numeric(_d["sack"], errors="coerce").fillna(0.0)
               .groupby([_d["game_id"], _d["defteam"]]).sum()
               .reindex(_idx).fillna(0.0))
        _dp = (pd.to_numeric(_d["pass_attempt"], errors="coerce").fillna(0.0)
               .groupby([_d["game_id"], _d["defteam"]]).sum()
               .reindex(_idx).fillna(0.0))
        _dd = _ds + _dp
        g["def_sack_rate"] = (_ds / _dd.replace(0, np.nan)).to_numpy()
    else:
        g["def_sack_rate"] = np.nan

    # Pass-block / pass-rush win rates (2026-11-01 trial): clean-pocket
    # share, not a 2.5s sustain threshold (nflverse publishes no pocket
    # time). Play-level OR semantics: measured 2024, 94.6% of sacks also
    # carry qb_hit=1, so sack_rate + qb_hit_rate would double-count; a
    # dropback is a WIN only when it is neither a sack nor a hit.
    # Offense side (ol_pbwr, clean rate allowed) and defense side (dl_prwr,
    # pressure generated per opponent dropback) share the dropback
    # denominator definition. Absent source degrades to NaN.
    hit = _num("qb_hit")
    if (pa is not None and sack is not None and hit is not None
            and dropback is not None):
        _idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
        _clean = (((pa.fillna(0.0) > 0)
                   & (sack.fillna(0.0) <= 0)
                   & (hit.fillna(0.0) <= 0)).astype(float))
        _cn = (_clean.groupby([p["game_id"], p["posteam"]]).sum()
               .reindex(_idx))
        _cd = (dropback.fillna(0.0).groupby([p["game_id"], p["posteam"]])
               .sum().reindex(_idx))
        g["ol_pbwr"] = (_cn / _cd.replace(0, np.nan)).to_numpy()
        if "defteam" in p.columns:
            _press = (((sack.fillna(0.0) > 0)
                       | (hit.fillna(0.0) > 0)).astype(float))
            _pn = (_press.groupby([p["game_id"], p["defteam"]]).sum()
                   .reindex(_idx).fillna(0.0))
            _pd = (dropback.fillna(0.0).groupby([p["game_id"], p["defteam"]])
                   .sum().reindex(_idx).fillna(0.0))
            g["dl_prwr"] = (_pn / _pd.replace(0, np.nan)).to_numpy()
        else:
            g["dl_prwr"] = np.nan
    else:
        g["ol_pbwr"] = np.nan
        g["dl_prwr"] = np.nan

    # Turnovers: own giveaways from the possession frame; takeaways from the
    # DEFENSIVE snaps (same play rows, defteam perspective).
    for src, out in (("interception", "_int"), ("fumble_lost", "_fumble")):
        _group_sum(src, out)
    own_tos = (g["_int"].fillna(0.0) + g["_fumble"].fillna(0.0)
               if "_int" in g.columns else np.nan)
    g["turnovers"] = own_tos
    d = p if "defteam" in p.columns else None
    if d is not None:
        d = d.dropna(subset=["defteam"])
        d_int = (pd.to_numeric(d["interception"], errors="coerce").fillna(0.0)
                 if "interception" in d.columns else None)
        d_fum = (pd.to_numeric(d["fumble_lost"], errors="coerce").fillna(0.0)
                 if "fumble_lost" in d.columns else None)
        if d_int is not None and d_fum is not None:
            idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
            opp = d_int.add(d_fum, fill_value=0.0).groupby(
                [d["game_id"], d["defteam"]]).sum().reindex(idx)
            g["takeaways"] = opp.to_numpy()
        else:
            g["takeaways"] = np.nan
    else:
        g["takeaways"] = np.nan
    g.drop(columns=["_int", "_fumble"], errors="ignore", inplace=True)

    # Rates: numerator/denominator play populations per side.
    plays = p["yards_gained"].notna().astype(float)  # the n_plays population

    def _rate(num: pd.Series | None, den: pd.Series, out: str) -> None:
        if num is None:
            g[out] = np.nan
            return
        idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
        n = num.fillna(0.0).groupby([p["game_id"], p["posteam"]]).sum().reindex(idx)
        dd = den.fillna(0.0).groupby([p["game_id"], p["posteam"]]).sum().reindex(idx)
        g[out] = (n / dd.replace(0, np.nan)).to_numpy()

    _rate(sack, dropback, "sack_rate")
    # QB hits absorbed per dropback (pbp cache v7; the higher-frequency
    # pressure sibling of sacks). Absent source degrades to all-NaN.
    _rate(_num("qb_hit"), dropback, "qb_hit_rate")
    _rate(dropback, plays, "dropback_rate")
    td_c = _num("third_down_converted")
    td_f = _num("third_down_failed")
    if td_c is not None and td_f is not None:
        _rate(td_c, td_c + td_f.fillna(0.0), "third_down_rate")
    else:
        g["third_down_rate"] = np.nan

    _group_sum("penalty_yards", "penalty_yards_pg")
    pen = _num("penalty")
    _rate(pen, plays, "penalties_pg")

    # Red zone: a drive enters when a possession snap starts inside the 20.
    # td_team guards the touchdown count (post-1999 attribution column); when
    # absent the TD numerator degrades to NaN and the rate stays NaN.
    yl = _num("yardline_100")
    dr = p["drive"] if "drive" in p.columns else None
    if yl is not None and dr is not None:
        rz_mask = (yl < 20) & yl.notna() & dr.notna()
        rz_drives = (p.loc[rz_mask].groupby(["game_id", "posteam"])["drive"]
                     .nunique())
        td_team = p["td_team"] if "td_team" in p.columns else None
        if td_team is not None:
            td_drives = (p.loc[p["td_team"].notna()]
                         .groupby(["game_id", "posteam"])["drive"].nunique())
        else:
            td_drives = None
        idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
        g["redzone_td_rate"] = (td_drives.reindex(idx)
                                / rz_drives.reindex(idx).replace(0, np.nan)
                                ).to_numpy() if td_drives is not None else np.nan
        # Starting field position: mean yardline_100 on possession snaps.
        _group_mean("yardline_100", "start_field_pos")
        # Drives per game: distinct drive ids on the possession snaps.
        g["drives_pg"] = (p.loc[dr.notna()].groupby(["game_id", "posteam"])["drive"]
                          .nunique().reindex(idx).to_numpy())
    else:
        g["redzone_td_rate"] = np.nan
        g["start_field_pos"] = np.nan
        g["drives_pg"] = np.nan

    # Field-goal accuracy from the result strings (made / attempted).
    if "field_goal_result" in p.columns:
        fgm = (p["field_goal_result"].eq("made")
               .groupby([p["game_id"], p["posteam"]]).sum())
        fga = (p["field_goal_result"].notna()
               .astype(float).groupby([p["game_id"], p["posteam"]]).sum())
        idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])
        g["fg_accuracy"] = (fgm.reindex(idx)
                            / fga.reindex(idx).replace(0, np.nan)).to_numpy()
    else:
        g["fg_accuracy"] = np.nan

    # Formation/pace tendencies.
    shotgun = _num("shotgun")
    _rate(shotgun, plays, "shotgun_rate")
    nh = _num("no_huddle")
    _rate(nh, plays, "no_huddle_rate")

    # ------------------------------------------------------------------
    # Situational / platoon rollups (2026-09-23): two-minute tendency,
    # fourth-down aggression/volume, close-game run balance. Shares are
    # sums over a play mask (mean of a 0/1 mask); rows missing context
    # stay NaN and are skipped by the aggregation — never fabricated to 0.
    # ------------------------------------------------------------------
    qtr = _num("qtr")
    half_sec = _num("half_seconds_remaining")
    score_diff = _num("score_differential")
    down = _num("down")
    ydstogo = _num("ydstogo")
    g2g = _num("goal_to_go")
    pt = (p["play_type"].astype(str).str.lower()
          if "play_type" in p.columns else None)
    idx = pd.MultiIndex.from_frame(g[["game_id", "posteam"]])

    def _share(mask: pd.Series, out: str) -> None:
        """Group-mean of a 0/1 series with NaN context rows skipped."""
        v = mask.where(plays.notna())
        g[out] = (v.groupby([p["game_id"], p["posteam"]]).mean()
                  .reindex(idx).to_numpy())

    def _count(mask: pd.Series, out: str) -> None:
        """Group-sum of a 0/1 series (0 where context valid but absent)."""
        v = mask.where(plays.notna()).fillna(0.0)
        g[out] = (v.groupby([p["game_id"], p["posteam"]]).sum()
                  .reindex(idx).to_numpy())

    if qtr is not None and half_sec is not None and score_diff is not None:
        ctx_ok = qtr.notna() & half_sec.notna() & score_diff.notna()
        _share(((qtr.isin([2, 4])) & (half_sec <= 120) & (score_diff < 0))
               .where(ctx_ok), "two_min_trail_share")
    else:
        g["two_min_trail_share"] = np.nan

    if down is not None and ydstogo is not None and pt is not None:
        is_fourth = down.eq(4)
        short_fourth = is_fourth & ydstogo.le(2)
        went_for = (short_fourth & pt.isin(["pass", "run"])
                    ).where(down.notna() & ydstogo.notna())
        _share(went_for, "fourth_go_rate")
        _count(is_fourth, "fourth_downs_pg")
    else:
        g["fourth_go_rate"] = np.nan
        g["fourth_downs_pg"] = np.nan

    if score_diff is not None and g2g is not None and pt is not None:
        close = (score_diff.abs().le(8) & ~g2g.eq(1).fillna(False)
                 ).where(score_diff.notna() & g2g.notna())
        _share(close & pt.eq("run"), "close_run_rate")
    else:
        g["close_run_rate"] = np.nan
    return g


# ---------------------------------------------------------------------------
# PBP rollup — per (game_id, team) aggregates (functions of that game only)
# ---------------------------------------------------------------------------
PBP_AGG_COLS = ["game_id", "team", "total_yards", "n_plays", "n_plays_reg",
                "elapsed_min",
                "epa_play", "qb_epa_dropback", "def_epa_play", "cpoe_play", "air_yards_att",
                "yac_epa_att", "turnovers", "takeaways", "sack_rate",
                "def_sack_rate", "qb_hit_rate",
                "ol_pbwr", "dl_prwr",
                "dropback_rate", "third_down_rate", "penalty_yards_pg",
                "penalties_pg", "redzone_td_rate", "start_field_pos",
                "fg_accuracy", "shotgun_rate", "no_huddle_rate", "drives_pg",
                "two_min_trail_share", "fourth_go_rate", "fourth_downs_pg",
                "close_run_rate"]


def pbp_team_agg(pbp: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(game_id, posteam) play aggregates. Every column is a per-game
    sum/rate — the trailing shift downstream keeps them strictly-prior.
    Absent source columns degrade to NaN (never fabricated).

    Pace/yards-per-play population, stated explicitly (2026-10-08 coverage
    audit, medium finding "not conventional offensive-play measures"):
    ``n_plays`` counts every row with a possession team AND a non-null
    ``yards_gained`` — ALL play types, not filtered to a run/pass
    ``play_type`` flag (kneels, spikes and penalty plays carrying recorded
    yards sit inside the population; measured +~19 rows per team-game vs
    an offensive-type filter). ``total_yards`` sums exactly those rows, so
    ``ypp_game = total_yards/n_plays`` is this engine's own play
    population, NOT an official-boxscore offensive-play rate. The pace
    denominator ``elapsed_min`` = (3600 − the game's minimum recorded
    ``game_seconds_remaining``)/60 — the game clock as published, which
    never exceeds regulation length (measured 59.37–60.00 min), so
    overtime adds no denominator time: pace is regulation-denominated on
    purpose. ``pace_plays_min_game = n_plays/elapsed_min`` rides the
    trailing windows downstream. These are the definitions as measured;
    the values are deliberately unchanged (restricting the population or
    adding an OT clock would version the feature contract and require a
    rebuild).
    ``n_plays_reg`` (2026-10-31) is the regulation-only twin: the same
    ``n_plays`` population restricted to regulation periods (``qtr <= 4``;
    rows with missing ``qtr`` count as regulation so absent context never
    fabricates a cut). The denominator is already regulation-denominated
    by construction, so ``n_plays_reg`` is regulation plays per regulation
    game — the OT-free pace-projection population. ``n_plays`` itself is
    deliberately unchanged.
    """
    cols = list(PBP_AGG_COLS)
    if pbp is None or "posteam" not in getattr(pbp, "columns", []):
        return pd.DataFrame(columns=cols)
    p = pbp.dropna(subset=["posteam"])
    if "game_id" not in p.columns or "yards_gained" not in p.columns:
        return pd.DataFrame(columns=cols)
    p = p.copy()
    p["yards_gained"] = pd.to_numeric(p["yards_gained"], errors="coerce")
    agg = {"total_yards": ("yards_gained", "sum"),
           "n_plays": ("yards_gained", "count")}
    g = p.groupby(["game_id", "posteam"], as_index=False).agg(**agg)
    # Regulation-only play count (OT-stripped numerator; same population
    # otherwise). Missing qtr never drops a play: it counts as regulation.
    if "qtr" in p.columns:
        _qtr = pd.to_numeric(p["qtr"], errors="coerce")
        _reg = p[_qtr.isna() | (_qtr <= 4)]
        _reg_g = (_reg.groupby(["game_id", "posteam"], as_index=False)
                  .agg(n_plays_reg=("yards_gained", "count")))
        g = g.merge(_reg_g, on=["game_id", "posteam"], how="left")
        g["n_plays_reg"] = g["n_plays_reg"].fillna(g["n_plays"])
    else:
        g["n_plays_reg"] = g["n_plays"]
    if "game_seconds_remaining" in p.columns:
        p["game_seconds_remaining"] = pd.to_numeric(
            p["game_seconds_remaining"], errors="coerce")
        last = (p.dropna(subset=["game_seconds_remaining"])
                 .sort_values("game_seconds_remaining")
                 .drop_duplicates("game_id", keep="first"))
        last = last.assign(elapsed_min=(3600.0 - last["game_seconds_remaining"]) / 60.0)
        g = g.merge(last[["game_id", "elapsed_min"]], on="game_id", how="left")
    else:
        g["elapsed_min"] = np.nan
    g = _add_pbp_metrics(p, g)
    out = g.rename(columns={"posteam": "team"})
    # Franchise normalization at the boundary (2026-10-08 audit): nflverse
    # spells the relocations modernly (LV/LAC/LAR), the schedule keeps the
    # era label — one canonical join key on both sides.
    out["team"] = out["team"].map(config.canonical_team)
    return out[cols]


# ---------------------------------------------------------------------------
# FTN charting rollup — per (game_id, team) structure/tendency aggregates
# ---------------------------------------------------------------------------
FTN_AGG_COLS = ["game_id", "team", "def_box", "off_backfield", "motion_rate",
                "play_action_rate", "rpo_rate", "screen_rate"]


def ftn_team_agg(ftn: pd.DataFrame | None,
                 pbp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-(game_id, team) charting aggregates, attributed per PLAY side
    (functions of that game only; the trailing shift downstream keeps them
    strictly-prior).

    2026-10-08 coverage audit, HIGH finding ("FTN attribution is wrong for
    team-tendency candidates"): the old rollup averaged every charted play
    of a game ONCE and copied that mean to BOTH team rows, so every
    tendency described neither side — measured against independent
    play-team attribution on 2,406 team-games, motion rate differed on
    2,404 of them. The payload carries ``nflverse_play_id``, so the plays
    join back to PBP possession identity and each measure lands on the
    side it actually describes:

      * motion / play-action / RPO / screen rates and the offensive
        backfield count → the OFFENSE on the play (``posteam``);
      * the defensive box count → the DEFENSE facing it (``defteam``).

    Play-key coverage is logged: charted plays whose key does not reach
    this window's PBP drop out of the numerator AND the denominator,
    never attributed by guesswork. No pbp or no usable keys degrades to
    an EMPTY frame — the candidates stay NaN downstream rather than    wrong; the old both-sides copy is never resurrected.
    """
    cols = list(FTN_AGG_COLS)
    if ftn is None or ftn.empty or "nflverse_game_id" not in ftn.columns:
        return pd.DataFrame(columns=cols)
    p = ftn.rename(columns={"nflverse_game_id": "game_id"}).copy()
    if "game_id" not in p.columns:
        return pd.DataFrame(columns=cols)
    for src in ("n_defense_box", "n_offense_backfield", "is_motion",
                "is_play_action", "is_rpo", "is_screen_pass"):
        p[src] = (pd.to_numeric(p[src], errors="coerce")
                  if src in p.columns else np.nan)
    p = p.dropna(subset=["game_id"])
    if p.empty:
        return pd.DataFrame(columns=cols)
    if (pbp is None or not len(pbp) or "nflverse_play_id" not in p.columns
            or not {"game_id", "play_id", "posteam"} <= set(pbp.columns)):
        logger.warning(
            "ftn attribution unavailable (no PBP possession keys); %d "
            "charted game(s) un-attributed - the team-tendency candidates "
            "stay NaN rather than the old both-sides copy",
            p["game_id"].nunique())
        return pd.DataFrame(columns=cols)
    plays = p[["game_id", "nflverse_play_id", "n_defense_box",
               "n_offense_backfield", "is_motion", "is_play_action",
               "is_rpo", "is_screen_pass"]].rename(
                   columns={"nflverse_play_id": "play_id"})
    plays["game_id"] = plays["game_id"].astype(str)
    plays["play_id"] = pd.to_numeric(plays["play_id"], errors="coerce")
    key_cols = ["game_id", "play_id", "posteam"] + (
        ["defteam"] if "defteam" in pbp.columns else [])
    keys = pbp[key_cols].copy()
    keys["game_id"] = keys["game_id"].astype(str)
    keys["play_id"] = pd.to_numeric(keys["play_id"], errors="coerce")
    joined = plays.merge(keys, on=["game_id", "play_id"], how="inner")
    logger.info(
        "ftn attribution: %d of %d charted play(s) bound to possession "
        "identity (%d without a PBP key in this window)",
        len(joined), len(plays), len(plays) - len(joined))
    if joined.empty:
        return pd.DataFrame(columns=cols)
    joined["team"] = joined["posteam"].map(config.canonical_team)
    offense = (joined.groupby(["game_id", "team"], as_index=False)
               .agg(off_backfield=("n_offense_backfield", "mean"),
                    motion_rate=("is_motion", "mean"),
                    play_action_rate=("is_play_action", "mean"),
                    rpo_rate=("is_rpo", "mean"),
                    screen_rate=("is_screen_pass", "mean")))
    if "defteam" in joined.columns:
        defense = (joined.dropna(subset=["defteam"])
                   .assign(team=lambda d: d["defteam"]
                           .map(config.canonical_team))
                   .groupby(["game_id", "team"], as_index=False)
                   .agg(def_box=("n_defense_box", "mean")))
        out = offense.merge(defense, on=["game_id", "team"], how="outer")
    else:
        out = offense.assign(def_box=np.nan)
    return out[cols]


# ---------------------------------------------------------------------------
# Snap-count rollup — per (game_id, team) participation shares by position
# ---------------------------------------------------------------------------
SC_AGG_COLS = ["game_id", "team", "rb_snap_share", "te_snap_share",
               "te2_snap_share", "wr1_snap_share", "qb_snap_share",
               "db_snap_share", "dl_snap_share"]

_RB_POS = {"RB", "FB"}
_TE_POS = {"TE"}
_WR_POS = {"WR"}
_QB_POS = {"QB"}
_DB_POS = {"CB", "DB", "S", "FS", "SS", "NB"}
_DL_POS = {"DE", "DT", "NT", "DL", "EDGE"}


def snap_counts_team_agg(snaps: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(game_id, team) snap-share aggregates (functions of that game
    only; the trailing shift downstream keeps them strictly-prior).

    Offense: RB/FB, TE, TE-beyond-the-most-used, most-used WR and QB snap
    shares of team offensive snaps. Defense: DB (sub-package rate) and DL
    snap shares of team defensive snaps. Absent source degrades to an empty
    frame; a group with zero snaps at a side yields NaN shares (never 0)."""
    cols = list(SC_AGG_COLS)
    if (snaps is None or snaps.empty
            or not {"game_id", "team", "position", "offense_snaps",
                    "defense_snaps"} <= set(snaps.columns)):
        return pd.DataFrame(columns=cols)
    p = snaps.copy()
    for c in ("offense_snaps", "defense_snaps"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["_pos"] = p["position"].astype(str).str.upper().str.strip()

    off = p[p["offense_snaps"].gt(0).fillna(False)]
    defn = p[p["defense_snaps"].gt(0).fillna(False)]

    def _side_shares(df: pd.DataFrame, snap_col: str,
                     shares: dict[str, set[str] | str]) -> pd.DataFrame:
        """shares: name -> position set, or 'te2' / 'wr1' special forms."""
        g = df.groupby(["game_id", "team"])[snap_col]
        tot = g.sum()
        parts = {}
        for name, positions in shares.items():
            if isinstance(positions, set):
                sub = df[df["_pos"].isin(positions)]
                s = sub.groupby(["game_id", "team"])[snap_col].sum()
                parts[name] = s.reindex(tot.index) / tot.where(tot.gt(0))
            elif positions == "te2":
                te = df[df["_pos"].isin({"TE"})]
                s = te.groupby(["game_id", "team"])[snap_col].sum().reindex(tot.index).fillna(0.0)
                m = te.groupby(["game_id", "team"])[snap_col].max().reindex(tot.index).fillna(0.0)
                parts[name] = (s - m) / tot.where(tot.gt(0))
            elif positions == "wr1":
                wr = df[df["_pos"].isin({"WR"})]
                m = wr.groupby(["game_id", "team"])[snap_col].max().reindex(tot.index)
                parts[name] = m / tot.where(tot.gt(0))
        frame = pd.concat(list(parts.values()), axis=1)
        frame.columns = list(parts.keys())
        return frame.reset_index()

    out = pd.DataFrame(columns=["game_id", "team"])
    if len(off):
        off_shares = _side_shares(
            off, "offense_snaps",
            {"rb_snap_share": _RB_POS, "te_snap_share": _TE_POS,
             "te2_snap_share": "te2", "wr1_snap_share": "wr1",
             "qb_snap_share": _QB_POS})
        out = off_shares if out.empty else out.merge(off_shares, on=["game_id", "team"], how="outer")
    if len(defn):
        def_shares = _side_shares(
            defn, "defense_snaps",
            {"db_snap_share": _DB_POS, "dl_snap_share": _DL_POS})
        out = def_shares if out.empty else out.merge(def_shares, on=["game_id", "team"], how="outer")
    if out.empty:
        return pd.DataFrame(columns=cols)
    out["team"] = out["team"].map(config.canonical_team)
    return out[cols]


# ---------------------------------------------------------------------------
# The ladder — team state + trailing stats, one row per (game_id, team)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Opponent adjustment — production rescaled by the defense actually faced
# ---------------------------------------------------------------------------
# For each (base, opponent_metric) pair in config.PBP_OPP_ADJ_METRICS the
# per-game series becomes
#
#   <base>_opp_adj = base + (prior league mean - shrunk opponent prior)
#
# where the opponent prior is the opponent's shift(1) halflife-EWM of
# ``opponent_metric`` shrunk toward the prior expanding league mean. The
# mapping now runs BOTH ways and the same form is correct for both because
# the sign lives in the metric: producing against a good defence (low
# def_epa_play, below the mean) RAISES the offensive value, and allowing
# production to a good offence (high epa_play, above the mean) LOWERS the
# defensive value. Before the defensive entry existed, every defensive
# number here was schedule-blind — including the ``def_epa_play`` the
# offensive adjustment used as its strength. Every input is strictly prior: the
# strength series is the ordinary shift(1) primitive, and the league mean is
# the expanding mean of the same shifted series (so game t's strength uses
# only games strictly before t). The adjusted series is then consumed by the
# normal PBP_TRAILING_SPECS machinery, so its candidates inherit the same
# shift(1) discipline a second time (shift-of-shift, still causal).

def _add_opp_adj_metrics(srt: pd.DataFrame) -> None:
    """Attach the per-game opponent-adjusted columns to the sorted ladder IN
    PLACE. Degenerates to all-NaN when either source metric is absent.

    Row (team T, opponent B, game g):
      adj = base_T(g) + (league_mean(g) − strength_B(g))
    where strength_B(g) is B's quality in the metric the pair names, entering
    game g — the shift(1) halflife-EWM of that metric on B's OWN timeline,
    shrunk toward the expanding prior league mean with weight
    n_B / (n_B + OPP_ADJ_SHRINKAGE), n_B = B's games strictly before g. For
    the offensive entries B's quality is defensive (lower is better); for
    the defensive entry it is offensive (higher is better), which flips the
    sign of the adjustment without changing this expression.
    league_mean(g) is the expanding mean over gameday of per-team shift(1)
    defensive values, so every input is strictly prior and game g's own
    performances never enter either side's adjustment."""
    for base, defense in config.PBP_OPP_ADJ_METRICS.items():
        out = f"{base}_opp_adj"
        if base not in srt.columns or "opponent" not in srt.columns:
            srt[out] = np.nan
            continue
        if defense not in srt.columns:
            srt[out] = np.nan
            continue
        d = pd.to_numeric(srt[defense], errors="coerce")
        if not d.notna().any():
            srt[out] = np.nan
            continue

        # Per-team strictly-prior defensive value (the shift(1) primitive).
        settled = srt["for"].notna() & srt["against"].notna()
        d_prior = (d.where(settled).groupby(srt.team, sort=False).ffill()
                   .groupby(srt.team, sort=False).shift(1))

        # Expanding prior league mean keyed by gameday: at date G it averages
        # every team's PRIOR-game defensive value known by G.
        by_day = d_prior[settled].groupby(srt.loc[settled, "gameday"], sort=True).mean()
        league_mean_by_day = by_day.sort_index().expanding(min_periods=1).mean()
        league_mean = league_mean_by_day.reindex(
            pd.DatetimeIndex(srt.gameday), method="ffill").to_numpy(dtype=float)

        # Opponent's prior quality entering THIS game: its own shift(1) EWM
        # value on its row for the same game (exact keying, no timeline
        # mixing) + its prior-games count for the shrinkage weight.
        prior = _trailing_ewm(srt, defense, config.EWM_HALFLIFE)
        row_key = pd.MultiIndex.from_frame(srt[["game_id", "team"]])
        strength_by_row = pd.Series(prior, index=row_key)
        n_prior_by_row = pd.Series(
            (settled.groupby(srt.team, sort=False).cumsum() - settled.astype(int))
            .to_numpy(dtype=float),
            index=row_key)
        opp_key = pd.MultiIndex.from_frame(srt[["game_id", "opponent"]])
        opp_prior = strength_by_row.reindex(opp_key).to_numpy(dtype=float)
        opp_n = n_prior_by_row.reindex(opp_key).to_numpy(dtype=float)

        shrink = float(config.OPP_ADJ_SHRINKAGE)
        w = opp_n / (opp_n + shrink)
        # An opponent with no prior games (or no defensive data yet) shrinks
        # fully to the league mean; NaN n (own games missing) degrades to NaN.
        opp_prior = pd.Series(opp_prior, index=srt.index).fillna(
            pd.Series(league_mean, index=srt.index))
        strength = w * opp_prior + (1.0 - w) * league_mean
        srt[out] = (pd.to_numeric(srt[base], errors="coerce")
                    + (league_mean - strength))


def _add_trench_metrics(srt: pd.DataFrame) -> None:
    """Attach the per-game net trench-pressure series to the sorted ladder IN
    PLACE: trench_edge = (opponent's shrunk prior sacks-generated rate) -
    (team's own shrunk prior sacks-allowed rate).

    Positive = this team's QB walks into more pressure than his own line
    usually allows. Both priors are shift(1) halflife-EWMs on their own
    timelines shrunk toward their expanding prior league means with weight
    n / (n + OPP_ADJ_SHRINKAGE) — the same shrinkage the opp-adj pre-pass
    uses, so September edges sit near zero instead of screaming on two
    games. Every input is strictly prior; the series then rides the normal
    PBP_TRAILING_SPECS machinery (shift-of-shift, still causal). Degenerates
    to all-NaN when either source metric is absent.
    """
    out = "trench_edge"
    if not {"sack_rate", "def_sack_rate", "opponent", "team",
            "game_id", "gameday"} <= set(srt.columns):
        srt[out] = np.nan
        return
    allow = pd.to_numeric(srt["sack_rate"], errors="coerce")
    rush = pd.to_numeric(srt["def_sack_rate"], errors="coerce")
    if not allow.notna().any() or not rush.notna().any():
        srt[out] = np.nan
        return

    settled = srt["for"].notna() & srt["against"].notna()
    n_prior = (settled.groupby(srt.team, sort=False).cumsum()
               - settled.astype(int)).to_numpy(dtype=float)
    row_key = pd.MultiIndex.from_frame(srt[["game_id", "team"]])
    opp_key = pd.MultiIndex.from_frame(srt[["game_id", "opponent"]])
    n_by_row = pd.Series(n_prior, index=row_key)

    def _league_mean(values: pd.Series) -> np.ndarray:
        pr = (values.where(settled).groupby(srt.team, sort=False).ffill()
              .groupby(srt.team, sort=False).shift(1))
        by_day = (pr[settled]
                  .groupby(srt.loc[settled, "gameday"], sort=True).mean())
        return (by_day.sort_index().expanding(min_periods=1).mean()
                .reindex(pd.DatetimeIndex(srt.gameday), method="ffill")
                .to_numpy(dtype=float))

    shrink = float(config.OPP_ADJ_SHRINKAGE)

    def _shrunk(ewm_by_row: pd.Series, mean: np.ndarray,
                nn_by_row: pd.Series) -> np.ndarray:
        nn = nn_by_row.to_numpy(dtype=float)
        ev = ewm_by_row.to_numpy(dtype=float)
        ev = np.where(nn > 0, ev, mean)  # no history -> league mean, not NaN
        w = nn / (nn + shrink)
        return w * np.nan_to_num(ev, nan=mean) + (1.0 - w) * mean

    allow_ewm = pd.Series(_trailing_ewm(srt, "sack_rate", config.EWM_HALFLIFE),
                          index=row_key)
    rush_ewm = pd.Series(_trailing_ewm(srt, "def_sack_rate",
                                       config.EWM_HALFLIFE), index=row_key)
    own_allowed = _shrunk(allow_ewm, _league_mean(allow), n_by_row)
    opp_rush = _shrunk(rush_ewm.reindex(opp_key), _league_mean(rush),
                       n_by_row.reindex(opp_key))
    srt[out] = (pd.Series(opp_rush, index=srt.index).fillna(
        pd.Series(_league_mean(rush), index=srt.index))
        - pd.Series(own_allowed, index=srt.index).fillna(
            pd.Series(_league_mean(allow), index=srt.index)))


# ---------------------------------------------------------------------------
def _add_pbwr_metrics(srt: pd.DataFrame) -> None:
    """Attach the per-game pass-block-win matchup edge to the ladder IN PLACE.

    PLACE: pbwr_edge = (team's own shrunk prior OL clean-pocket rate) -
    (opponent's shrunk prior DL pressure-generated rate).

    Positive = this team's QB walks into a cleaner pocket than the opposing
    rush usually allows. Both priors are shift(1) halflife-EWMs on their own
    timelines shrunk toward their expanding prior league means with weight
    n / (n + OPP_ADJ_SHRINKAGE) -- the _add_trench_metrics convention, so
    September edges sit near zero instead of screaming on two games. Every
    input is strictly prior; the series then rides the normal trailing
    machinery (shift-of-shift, still causal). The served game diff
    (home edge minus away edge) is exactly
    (home OL - away DL) - (away OL - home DL). Degenerates to all-NaN when
    either source metric is absent. The raw dl_prwr per-game series stays
    on the ladder for its own trailing spec; ol_pbwr is intermediate only.
    """
    out = "pbwr_edge"
    if not {"ol_pbwr", "dl_prwr", "opponent", "team",
            "game_id", "gameday"} <= set(srt.columns):
        srt[out] = np.nan
        return
    block = pd.to_numeric(srt["ol_pbwr"], errors="coerce")
    rush = pd.to_numeric(srt["dl_prwr"], errors="coerce")
    if not block.notna().any() or not rush.notna().any():
        srt[out] = np.nan
        return

    settled = srt["for"].notna() & srt["against"].notna()
    n_prior = (settled.groupby(srt.team, sort=False).cumsum()
               - settled.astype(int)).to_numpy(dtype=float)
    row_key = pd.MultiIndex.from_frame(srt[["game_id", "team"]])
    opp_key = pd.MultiIndex.from_frame(srt[["game_id", "opponent"]])
    n_by_row = pd.Series(n_prior, index=row_key)

    def _league_mean(values: pd.Series) -> np.ndarray:
        pr = (values.where(settled).groupby(srt.team, sort=False).ffill()
              .groupby(srt.team, sort=False).shift(1))
        by_day = (pr[settled]
                  .groupby(srt.loc[settled, "gameday"], sort=True).mean())
        return (by_day.sort_index().expanding(min_periods=1).mean()
                .reindex(pd.DatetimeIndex(srt.gameday), method="ffill")
                .to_numpy(dtype=float))

    shrink = float(config.OPP_ADJ_SHRINKAGE)

    def _shrunk(ewm_by_row: pd.Series, mean: np.ndarray,
                nn_by_row: pd.Series) -> np.ndarray:
        nn = nn_by_row.to_numpy(dtype=float)
        ev = ewm_by_row.to_numpy(dtype=float)
        ev = np.where(nn > 0, ev, mean)
        w = nn / (nn + shrink)
        return w * np.nan_to_num(ev, nan=mean) + (1.0 - w) * mean

    block_ewm = pd.Series(_trailing_ewm(srt, "ol_pbwr", config.EWM_HALFLIFE),
                          index=row_key)
    rush_ewm = pd.Series(_trailing_ewm(srt, "dl_prwr",
                                       config.EWM_HALFLIFE), index=row_key)
    own_block = _shrunk(block_ewm, _league_mean(block), n_by_row)
    opp_rush = _shrunk(rush_ewm.reindex(opp_key), _league_mean(rush),
                       n_by_row.reindex(opp_key))
    srt[out] = (pd.Series(own_block, index=srt.index).fillna(
        pd.Series(_league_mean(block), index=srt.index))
        - pd.Series(opp_rush, index=srt.index).fillna(
            pd.Series(_league_mean(rush), index=srt.index)))


def team_stats_ladder(events: pd.DataFrame,
                      team_game_agg: pd.DataFrame | None = None,
                      extra_per_game: dict[str, pd.DataFrame | None] | None = None,
                      ) -> pd.DataFrame:
    """Per-(game_id, team) point-in-time state: elo_entering, form_pts,
    win_pct, rest_days, ypp, ewm_net_pts, ewm_ypp, pace_plays_min,
    short_rest + the candidate-pool trailing metrics (pbp incl. the
    opponent-adjusted EPA series, trench-edge pressure, ps usage shares,
    ngs tracking efficiency)
    — every trailing value strictly-prior (asserted).

    ``extra_per_game`` maps a rollup name to its per-game frame; frames are
    merged on their natural keys ((game_id, team) or (season, week, team))
    and their metric columns ride the SAME trailing machinery."""
    ev = events.copy()
    if team_game_agg is not None and len(team_game_agg):
        agg = team_game_agg.rename(columns={"total_yards": "tot_yd",
                                            "n_plays": "npl",
                                            "n_plays_reg": "npl_reg"})
        if "npl_reg" not in agg.columns:
            agg["npl_reg"] = agg["npl"]
        agg["ypp_game"] = agg["tot_yd"] / agg["npl"].replace(0, np.nan)
        agg["pace_plays_min_game"] = agg["npl"] / agg["elapsed_min"].replace(0, np.nan)
        # Regulation-only pace population (2026-10-31): OT-stripped numerator
        # over the regulation-denominated clock. ``plays_reg_game`` is
        # regulation plays per regulation game; the trailing mean below is
        # the per-60 projection input. Same-game values only — the served
        # columns are the strictly-prior trailing means.
        agg["plays_reg_game"] = agg["npl_reg"]
        agg["pace_reg_game"] = (agg["npl_reg"]
                                 / agg["elapsed_min"].replace(0, np.nan))
        metric_cols = [c for c in PBP_AGG_COLS[3:]
                       if c in agg.columns and c != "elapsed_min"]
        ev = ev.merge(agg[["game_id", "team", "ypp_game", "pace_plays_min_game",
                            "plays_reg_game", "pace_reg_game"]
                          + metric_cols],
                      on=["game_id", "team"], how="left")
    else:
        metric_cols = []
    # Skill / tracking per-game rollups (ps, ngs): natural-key merges; their
    # metric columns join the trailing loop below like any pbp metric.
    for frame in (extra_per_game or {}).values():
        if frame is None or not len(frame):
            continue
        if {"game_id", "team"} <= set(frame.columns):
            keys = ["game_id", "team"]
        elif {"season", "week", "team"} <= set(frame.columns):
            keys = ["season", "week", "team"]
        else:
            continue
        fr = frame.drop(columns=[c for c in frame.columns
                                 if c not in keys and c in ev.columns])
        ev = ev.merge(fr, on=keys, how="left")

    time_col = "kickoff_utc" if "kickoff_utc" in ev.columns else "gameday"
    srt = ev.sort_values(["team", time_col, "gameday", "game_id"]).reset_index(drop=True)

    # LEAKAGE GATE: kickoff time strictly increasing within each team. The
    # date-only fallback still rejects multiple same-day rows rather than
    # silently choosing a future observation as a prior.
    diffs = srt.groupby("team", sort=False)[time_col].diff()
    bad = srt.loc[(diffs.notna()) & (diffs <= pd.Timedelta(0))]
    if len(bad):
        raise AssertionError(
            f"team_stats_ladder: team kickoff order not strictly increasing "
            f"({len(bad)} rows) — trailing features could leak")

    srt["form_pts"] = _trailing_per_team(srt, "net_from_team", config.FORM_WINDOW)
    srt["win_pct"] = _trailing_per_team(srt, "team_win", config.WINPCT_WINDOW)
    # Rest is a within-season property.  A season opener has no in-season
    # predecessor; differencing the whole team history would turn the offseason
    # into a fake 150-260 day "rest" interval.
    # The short-rest FLAG prices an opener as 0.0, not NaN: an opener is
    # definitionally not short rest, and a NaN level would break the served
    # twin coherence home - away == diff (structural promotion of the
    # rest_short_diff halves). rest_days itself keeps its honest opener NaN.
    rest_groups = ["team", "season"] if "season" in srt.columns else ["team"]
    settled = srt["for"].notna() & srt["against"].notna()
    groupers = [srt[c] for c in rest_groups]
    prior_day = (srt.gameday.where(settled)
                 .groupby(groupers, sort=False, dropna=False).ffill()
                 .groupby(groupers, sort=False, dropna=False).shift())
    srt["rest_days"] = (srt.gameday - prior_day).dt.days
    srt["short_rest"] = np.where(
        srt["rest_days"].isna(),
        0.0,  # season opener: no in-season predecessor is never short rest
        (srt["rest_days"] < 7).astype(float))
    srt["ypp"] = (_trailing_per_team(srt, "ypp_game", config.YPP_WINDOW)
                  if "ypp_game" in srt.columns else np.nan)
    srt["ewm_net_pts"] = _trailing_ewm(srt, "net_from_team", config.EWM_HALFLIFE)
    srt["ewm_ypp"] = (_trailing_ewm(srt, "ypp_game", config.EWM_HALFLIFE)
                      if "ypp_game" in srt.columns else np.nan)
    srt["pace_plays_min"] = (_trailing_per_team(srt, "pace_plays_min_game",
                                                config.PACE_WINDOW)
                             if "pace_plays_min_game" in srt.columns else np.nan)
    # Regulation-pace trailing means (2026-10-31 challenger): strictly-prior
    # per-team means over EPA_PACE_WINDOW games. ``proj_team_plays`` prices
    # regulation plays/game (the per-60 unit); ``pace_plays_reg`` is the
    # per-minute twin. Both shift(1) like every other ladder column.
    srt["proj_team_plays"] = (_trailing_per_team(srt, "plays_reg_game",
                                                  EPA_PACE_WINDOW)
                               if "plays_reg_game" in srt.columns else np.nan)
    srt["pace_plays_reg"] = (_trailing_per_team(srt, "pace_reg_game",
                                                 EPA_PACE_WINDOW)
                              if "pace_reg_game" in srt.columns else np.nan)

    # Opponent-adjusted per-game series (epa_play vs prior opponent-defense
    # quality), then the pbp candidate-pool trailing metrics (2026-09-22
    # expansion). Every game metric rides the SAME causal primitives as the
    # served features:
    #   ewm      — per-team EWM (halflife = EWM_HALFLIFE), shift(1)
    #   roll     — per-team rolling mean (window = PBP_ROLL_WINDOW), shift(1)
    #   roll_opp — per-team rolling mean over OPP_ADJ_WINDOW games, shift(1)
    # A metric lists the window(s) it is served at; absent source columns are
    # all-NaN per-game and degrade to all-NaN trailing (never fabricated).
    _add_opp_adj_metrics(srt)
    _add_trench_metrics(srt)
    _add_pbwr_metrics(srt)
    for metric, windows in PBP_TRAILING_SPECS.items():
        if metric not in srt.columns:
            for w in windows:
                srt[f"{metric}_{w}"] = np.nan
            continue
        for w in windows:
            if w == "ewm":
                srt[f"{metric}_{w}"] = _trailing_ewm(srt, metric,
                                                     config.EWM_HALFLIFE)
            elif w == "roll_opp":
                srt[f"{metric}_{w}"] = _trailing_per_team(
                    srt, metric, config.OPP_ADJ_WINDOW)
            else:
                srt[f"{metric}_{w}"] = _trailing_per_team(
                    srt, metric, config.PBP_ROLL_WINDOW)
    return srt


def _home_minus_away(ladder: pd.DataFrame, game_ids: pd.Index, col: str) -> np.ndarray:
    home = ladder[ladder["is_home"]].set_index("game_id")[col]
    away = ladder[~ladder["is_home"]].set_index("game_id")[col]
    return (home.reindex(game_ids) - away.reindex(game_ids)).to_numpy()


def _per_side(ladder: pd.DataFrame, game_ids: pd.Index, col: str) -> tuple[np.ndarray, np.ndarray]:
    home = ladder[ladder["is_home"]].set_index("game_id")[col]
    away = ladder[~ladder["is_home"]].set_index("game_id")[col]
    return (home.reindex(game_ids).to_numpy(), away.reindex(game_ids).to_numpy())


# ---------------------------------------------------------------------------
# Skill rollups — player stats and Next-Gen Stats
# ---------------------------------------------------------------------------
PS_AGG_COLS = ["game_id", "team", "rb_load_share", "wr1_target_share"]


def player_stats_team_agg(ps: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(game_id, team) skill-position usage shares from weekly player
    stats. Every column is a per-game ratio of THAT game only; absent source
    columns degrade to NaN (never fabricated)."""
    cols = list(PS_AGG_COLS)
    if ps is None or "game_id" not in getattr(ps, "columns", []):
        return pd.DataFrame(columns=cols)
    p = ps.copy()
    need = ["game_id", "team", "position"]
    if any(c not in p.columns for c in need):
        return pd.DataFrame(columns=cols)
    p["team"] = p["team"].map(config.canonical_team)

    def _num(name: str) -> pd.Series | None:
        if name not in p.columns:
            return None
        return pd.to_numeric(p[name], errors="coerce")

    carries = _num("carries")
    targets = _num("targets")
    pos = p["position"].astype("string")
    rb_carries = (carries.where(pos.isin(["RB", "FB"]))
                  if carries is not None else None)
    rush_att = carries
    wr_targets = (targets.where(pos.eq("WR")) if targets is not None else None)

    g = pd.MultiIndex.from_frame(p[["game_id", "team"]].drop_duplicates())
    out = pd.DataFrame(index=g).reset_index().rename_axis(None)
    idx = pd.MultiIndex.from_frame(out[["game_id", "team"]])

    def _ratio(num: pd.Series | None, den: pd.Series | None, name: str) -> None:
        if num is None or den is None:
            out[name] = np.nan
            return
        n = num.fillna(0.0).groupby([p["game_id"], p["team"]]).sum().reindex(idx)
        d = den.fillna(0.0).groupby([p["game_id"], p["team"]]).sum().reindex(idx)
        out[name] = (n / d.replace(0, np.nan)).to_numpy()

    _ratio(rb_carries, rush_att, "rb_load_share")
    if wr_targets is not None and targets is not None:
        wr1 = wr_targets.groupby([p["game_id"], p["team"]]).max().reindex(idx)
        tt = targets.fillna(0.0).groupby([p["game_id"], p["team"]]).sum().reindex(idx)
        out["wr1_target_share"] = (wr1 / tt.replace(0, np.nan)).to_numpy()
    else:
        out["wr1_target_share"] = np.nan
    return out[cols]


NGS_AGG_COLS = ["season", "week", "team", "cpoe", "rush_eff", "sep"]


def ngs_team_agg(ngs: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(season, week, team) Next-Gen-Stats efficiency aggregates.

    Weekly NGS rows describe the COMPLETED game — joined to the week's games
    they become per-game metrics and the ordinary shift(1) trailing makes
    them strictly prior. Volume-weighted means (attempts / attempts /
    targets); week-0 aggregates never reach here (dropped at load)."""
    cols = list(NGS_AGG_COLS)
    if ngs is None or "season" not in getattr(ngs, "columns", []):
        return pd.DataFrame(columns=cols)
    p = ngs.copy()
    need = ["season", "week", "team_abbr"]
    if any(c not in p.columns for c in need):
        return pd.DataFrame(columns=cols)
    p = p.rename(columns={"team_abbr": "team"})
    # NGS spells the Rams LAR where every other feed says LA (2026-10-08
    # audit: 185 team-games missed the join on that one spelling alone).
    p["team"] = p["team"].map(config.canonical_team)
    p["week"] = pd.to_numeric(p["week"], errors="coerce")
    p = p[p["week"].notna() & (p["week"] > 0)]
    if p.empty:
        return pd.DataFrame(columns=cols)

    def _num(name: str) -> pd.Series | None:
        if name not in p.columns:
            return None
        return pd.to_numeric(p[name], errors="coerce")

    pos = p["player_position"].astype("string") if "player_position" in p.columns else None
    att = _num("attempts")
    rush_att = _num("rush_attempts")
    tgt = _num("targets")
    cpoe_v = _num("completion_percentage_above_expectation")
    rye_v = _num("rush_yards_over_expected_per_att")
    sep_v = _num("avg_separation")

    keys = ["season", "week", "team"]
    g = pd.MultiIndex.from_frame(p[keys].drop_duplicates())
    out = pd.DataFrame(index=g).reset_index().rename_axis(None)
    idx = pd.MultiIndex.from_frame(out[keys])

    def _wmean(value: pd.Series | None, weight: pd.Series | None,
               name: str, pos_mask: pd.Series | None = None) -> None:
        if value is None or pos_mask is None:
            out[name] = np.nan
            return
        v = value.where(pos_mask)
        if weight is not None:
            w = weight.where(pos_mask).fillna(0.0)
            num = (v * w).groupby([p["season"], p["week"], p["team"]]).sum().reindex(idx)
            den = w.groupby([p["season"], p["week"], p["team"]]).sum().reindex(idx)
            out[name] = (num / den.replace(0, np.nan)).to_numpy()
        else:
            out[name] = (v.groupby([p["season"], p["week"], p["team"]])
                         .mean().reindex(idx).to_numpy())

    qb_mask = pos.eq("QB") if pos is not None else None
    rb_mask = pos.isin(["RB", "FB"]) if pos is not None else None
    wr_mask = pos.isin(["WR", "TE"]) if pos is not None else None
    _wmean(cpoe_v, att, "cpoe", qb_mask)
    _wmean(rye_v, rush_att, "rush_eff", rb_mask)
    _wmean(sep_v, tgt, "sep", wr_mask)
    return out[cols]


def _align_ngs_super_bowl_weeks(ngs: pd.DataFrame,
                                games: pd.DataFrame) -> pd.DataFrame:
    """Reconcile NGS's Super Bowl week number with the schedule's own.

    2026-10-08 coverage audit, medium finding: NGS files the Super Bowl one
    week past the schedule's number (2025 NGS Week 23 vs schedule Week 22),
    so BOTH teams of every Super Bowl 2016-2025 missed the
    (season, week, team) join — 20 team-games whose tracking metrics
    silently went NaN. The other playoff rounds already agree, so the fix
    reconciles the one round through GAME METADATA (the audit's repair):
    the schedule's ``game_type=SB`` row declares that season's real week,
    and NGS rows sitting one past it move down. An exact-week row always
    wins — the shift never overwrites one.
    """
    if ngs is None or not len(ngs) or games is None or not len(games):
        return ngs
    if "game_type" not in games.columns or not {"season", "week", "team"} \
            <= set(ngs.columns):
        return ngs
    sb = games.loc[games["game_type"].astype(str).str.upper().eq("SB"),
                   ["season", "week"]]
    if sb.empty:
        return ngs
    out = ngs.copy()
    out["season"] = pd.to_numeric(out["season"], errors="coerce")
    out["week"] = pd.to_numeric(out["week"], errors="coerce")
    moved = np.zeros(len(out), dtype=bool)
    for season, week in sb.drop_duplicates().itertuples(index=False):
        season = pd.to_numeric(season, errors="coerce")
        week = pd.to_numeric(week, errors="coerce")
        if pd.isna(season) or pd.isna(week):
            continue
        exact = (out["season"] == season) & (out["week"] == week)
        exact_teams = set(out.loc[exact, "team"])
        cand = ((out["season"] == season) & (out["week"] == week + 1)
                & ~out["team"].isin(exact_teams))
        moved |= cand.to_numpy()
    if moved.any():
        out.loc[moved, "week"] = out.loc[moved, "week"] - 1
        logger.info("NGS Super Bowl week reconciled: %d row(s) moved to "
                    "the schedule's week number", int(moved.sum()))
    return out


def _kickoff_utc(games: pd.DataFrame) -> pd.Series:
    """Parse schedule kickoff timestamps; schedule ``gametime`` is ET."""
    out = pd.Series(pd.NaT, index=games.index, dtype="datetime64[ns, UTC]")
    if not {"gameday", "gametime"} <= set(games.columns):
        return out
    day = pd.to_datetime(games["gameday"], errors="coerce")
    clock = games["gametime"].astype("string").str.strip()
    parsed = pd.to_datetime(
        day.dt.strftime("%Y-%m-%d") + " " + clock.fillna(""),
        errors="coerce",
    )
    try:
        out = parsed.dt.tz_localize("America/New_York", ambiguous="NaT",
                                     nonexistent="NaT").dt.tz_convert("UTC")
    except (TypeError, ValueError):
        # A malformed/missing schedule time must not become a permissive
        # timestamp; leave the value unavailable instead.
        return pd.Series(pd.NaT, index=games.index, dtype="datetime64[ns, UTC]")
    return out


def _attach_static_team_facts(df: pd.DataFrame,
                              venue_timeline: pd.DataFrame | None = None,
                              weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach PIT-gated weather and structural venue facts."""
    df = df.copy()

    # Venue geometry (travel distance, altitude) and prime-time flag. Travel
    # uses each team's most recent PRIOR home venue, not a current team→venue
    # map: the latter would encode relocations/stadium names that were not
    # knowable at historical kickoff.
    facts = _venue_facts()
    stadium = df["stadium"] if "stadium" in df.columns else pd.Series(np.nan, index=df.index)
    prior_home = _prior_home_stadiums(venue_timeline if venue_timeline is not None else df)

    def _game_fact(name: str) -> np.ndarray:
        return stadium.map(lambda s: facts.get(s, {}).get(name, np.nan)).to_numpy()

    game_lat, game_lon = _game_fact("lat"), _game_fact("lon")
    home_lat = np.array([
        facts.get(prior_home.get((str(gid), str(team)), ""), {}).get("lat", np.nan)
        for gid, team in zip(df["game_id"], df["home_team"])
    ], dtype=float)
    home_lon = np.array([
        facts.get(prior_home.get((str(gid), str(team)), ""), {}).get("lon", np.nan)
        for gid, team in zip(df["game_id"], df["home_team"])
    ], dtype=float)
    away_lat = np.array([
        facts.get(prior_home.get((str(gid), str(team)), ""), {}).get("lat", np.nan)
        for gid, team in zip(df["game_id"], df["away_team"])
    ], dtype=float)
    away_lon = np.array([
        facts.get(prior_home.get((str(gid), str(team)), ""), {}).get("lon", np.nan)
        for gid, team in zip(df["game_id"], df["away_team"])
    ], dtype=float)
    df["travel_miles_diff"] = (_haversine_miles(home_lat, home_lon, game_lat, game_lon)
                               - _haversine_miles(away_lat, away_lon, game_lat, game_lon))
    # Per-side levels (the raw halves of travel_miles_diff, served tree-only):
    # each team's own PIT distance to the game venue, from the same
    # strictly-prior home-venue computation as the diff.
    df["travel_miles_home"] = _haversine_miles(home_lat, home_lon, game_lat, game_lon)
    df["travel_miles_away"] = _haversine_miles(away_lat, away_lon, game_lat, game_lon)
    df["altitude_home"] = _game_fact("altitude_ft")
    # Neutral-site repair (2026-09-29): the nflreadpy schedule carries the
    # NOMINAL home team's stadium on ``location == "Neutral"" rows for
    # earlier seasons — the 2025 international games (Dublin 09-28, London
    # 10-05 and 10-12, Madrid 11-16) are all labeled with the nominal team's
    # home venue and stadium_id (verified against the real calendar), so the
    # computation above priced every one of them 0 travel miles (the drift
    # monitor's travel_miles_home baseline mean of exactly 0.0 was the
    # symptom). Later vintages do carry true venues (2026: Melbourne), which
    # cannot be distinguished from a nominal label inside this feed. The only
    # point-in-time-honest value for a Neutral row is UNKNOWN: blank the
    # venue-derived quantities and let the serving imputation path handle
    # them, exactly like any other unmeasurable venue fact.
    _table_row = (df["game_id"].astype(str).isin(_neutral_venues())
                  if "game_id" in df.columns
                  else pd.Series(False, index=df.index))
    if "location" in df.columns:
        _neutral = (df["location"].astype(str).str.strip().str.lower().eq("neutral")
                    | _table_row)
        if _neutral.any():
            for _col in ("travel_miles_diff", "travel_miles_home",
                         "travel_miles_away", "altitude_home"):
                df.loc[_neutral, _col] = np.nan
        # Neutral-site truth table (2026-10-03): blanking above is no longer
        # the last word for CALENDARED games. Both teams really travel to a
        # neutral venue and the venue was announced pre-kickoff, so a
        # committed game -> venue table makes the four blanks measurable
        # again: each side's prior home stadium (already computed above,
        # with neutral rows barred from the ladder) measured to the TRUE
        # venue -- never the feed's label, which is nominal for the 2025
        # international slate. Calendared rows win even when the feed's
        # location flag says "Home" (2026_05_PHI_JAX); uncalendared
        # neutral rows keep the NaN above -- unknown, never guessed.
        if _table_row.any():
            _venues = df.loc[_table_row, "game_id"].astype(str).map(_neutral_venues())
            _m = _table_row.to_numpy()
            _vlat = np.array([facts.get(v, {}).get("lat", np.nan)
                              for v in _venues], dtype=float)
            _vlon = np.array([facts.get(v, {}).get("lon", np.nan)
                              for v in _venues], dtype=float)
            _valt = np.array([facts.get(v, {}).get("altitude_ft", np.nan)
                              for v in _venues], dtype=float)
            _h = _haversine_miles(home_lat[_m], home_lon[_m], _vlat, _vlon)
            _a = _haversine_miles(away_lat[_m], away_lon[_m], _vlat, _vlon)
            df.loc[_table_row, "travel_miles_home"] = _h
            df.loc[_table_row, "travel_miles_away"] = _a
            df.loc[_table_row, "travel_miles_diff"] = _h - _a
            df.loc[_table_row, "altitude_home"] = _valt

    gametime = (df["gametime"].astype(str) if "gametime" in df.columns
                else pd.Series("", index=df.index))
    hour = pd.to_numeric(gametime.str.split(":").str[0], errors="coerce")
    df["prime_time"] = np.where(hour >= config.PRIME_TIME_HOUR, 1.0,
                                np.where(hour.isna(), np.nan, 0.0))

    # Playing surface of the HOME venue: normalize the schedule's messy
    # surface strings to a turf flag. NaN when unlisted — never fabricated.
    # 2026-10-18 remote-log remediation: the exact-match set below missed
    # real nflverse variants ("FieldTurf 360", "A-Turf Titan",
    # "Hellas Matrix Turf", "UBU Sports Speed S5-M",
    # "Shaw Sports Momentum Pro", "Natural Grass", "SISGrass", ...) so
    # is_turf_home sat at ~75% coverage in the current window (LOW_COVERAGE).
    # Substring rules classify every listed surface; truly blank/unknown
    # strings stay NaN.
    # 2026-11-01 remote-log review (residual class, NOT a defect): after the
    # 10-18 substring fix the current-window LOW_COVERAGE did not clear -
    # it decayed 51.67% -> 28.33% over the 10-24..11-01 runs while the
    # season-phase-matched prior-season baseline holds 97.6% measured.
    # That signature is blank upstream `surface` for in-progress-season
    # weeks (nflverse backfills the field with a lag), not a normalization
    # miss: everything listed is classified, and the monitoring
    # LOW_COVERAGE/INSUFFICIENT alarm firing on the unstable drop is the
    # designed 10-08-audit behavior, not a bug. Deliberately no
    # venue-table fallback: no sourced 2026 surfaces exist in-repo, so
    # filling from a hand-authored table would violate the never-fabricate
    # policy the manifest pins for this feature.
    surface = (df["surface"].astype(str).str.strip().str.lower()
               if "surface" in df.columns
               else pd.Series("", index=df.index))
    _s = surface.fillna("").astype(str)
    _blank = _s.str.strip().isin({"", "nan", "none", "null", "unknown", "n/a", "na"})
    _is_turf = (
        _s.str.contains("turf", na=False)
        | _s.str.contains("astro", na=False)
        | _s.str.contains("a-turf", na=False)
        | _s.str.contains("a_turf", na=False)
        | _s.str.contains("matrix", na=False)
        | _s.str.contains("fieldturf", na=False)
        | _s.str.contains("sportturf", na=False)
        | _s.str.contains("ubu", na=False)
        | _s.str.contains("shaw", na=False)
        | _s.str.contains("hellas", na=False)
        | _s.str.contains("synthetic", na=False)
        | _s.str.contains("artificial", na=False)
    )
    _is_grass = _s.str.contains("grass", na=False) | _s.str.contains("natural", na=False) | _s.str.contains("sod", na=False) | _s.str.contains("bermuda", na=False)
    df["is_turf_home"] = np.where(_blank, np.nan,
                                  np.where(_is_turf, 1.0,
                                           np.where(_is_grass, 0.0, np.nan)))

    return _attach_weather(df, weather)


def _attach_weather(df: pd.DataFrame,
                    weather: pd.DataFrame | None) -> pd.DataFrame:
    """Attach only provenance-proven hourly weather strictly before kickoff.

    The accepted provider contract is intentionally narrow: an allowed
    Open-Meteo source, an exact schedule kickoff match, a selected weather
    timestamp strictly before that kickoff, and — for forecast rows — a fetch
    timestamp strictly before kickoff. Legacy daily tables, raw schedule
    temperature/wind, missing rows, and indoor/closed games remain NaN.
    """
    out = df.copy()
    for col in ("temp_f", "wind_mph", "is_precip", "is_snow"):
        out[col] = np.nan
    for col in ("pit_weather_source", "pit_weather_time_utc",
                "pit_weather_fetched_at_utc", "pit_weather_kickoff_utc"):
        out[col] = (pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
                    if col.endswith("_utc") else "")

    required = {
        "game_id", "stadium", "kickoff_utc", "weather_time_utc",
        "fetched_at_utc", "source", "temp_f", "wind_mph", "precip_in",
        "snow_in",
    }
    if (weather is None or weather.empty or out.empty
            or not required <= set(weather.columns)):
        return out

    records = weather[list(required)].copy()
    for col in ("kickoff_utc", "weather_time_utc", "fetched_at_utc"):
        records[col] = pd.to_datetime(records[col], errors="coerce", utc=True)
    records["source"] = records["source"].astype("string")
    records = records[
        records["source"].isin(weather_provider.PIT_WEATHER_SOURCES)
        & records["kickoff_utc"].notna()
        & records["weather_time_utc"].notna()
        & records["fetched_at_utc"].notna()
        & (records["weather_time_utc"] < records["kickoff_utc"])
    ].copy()
    observed = records["source"].isin([
        weather_provider.OPEN_METEO_ARCHIVE,
        weather_provider.OPEN_METEO_FORECAST_PAST,
    ])
    records = records[
        (~observed) | (records["fetched_at_utc"] >= records["weather_time_utc"])
    ].copy()
    if records.empty:
        return out

    # One unambiguous record per game. Conflicting duplicate IDs fail closed.
    records = records.drop_duplicates(list(required), keep="last")
    duplicate_ids = set(
        records.groupby("game_id", sort=False).size().loc[lambda s: s > 1].index
    )
    records = records[~records["game_id"].isin(duplicate_ids)]
    by_id = records.set_index("game_id", drop=False)
    game_kickoffs = _kickoff_utc(out)
    outdoor = weather_provider.outdoor_mask(out)

    def _numeric(value: object) -> float:
        number = pd.to_numeric(value, errors="coerce")
        return float(number) if pd.notna(number) else np.nan

    for idx, game in out.iterrows():
        game_id = str(game.get("game_id", ""))
        game_stadium = game.get("stadium")
        if (not game_id or game_id not in by_id.index
                or pd.isna(game_stadium) or not str(game_stadium).strip()
                or not bool(outdoor.loc[idx])):
            continue
        row = by_id.loc[game_id]
        if isinstance(row, pd.DataFrame):
            continue
        game_ko = game_kickoffs.loc[idx]
        row_ko = row["kickoff_utc"]
        weather_time = row["weather_time_utc"]
        fetched_at = row["fetched_at_utc"]
        if (pd.isna(game_ko) or pd.isna(row_ko) or row_ko != game_ko
                or pd.isna(weather_time) or weather_time >= game_ko
                or str(row["stadium"]) != str(game_stadium)):
            continue
        if (row["source"] == weather_provider.OPEN_METEO_FORECAST
                and (pd.isna(fetched_at) or fetched_at >= game_ko)):
            continue

        temp = _numeric(row["temp_f"])
        wind = _numeric(row["wind_mph"])
        precip = _numeric(row["precip_in"])
        snow = _numeric(row["snow_in"])
        out.at[idx, "temp_f"] = temp
        out.at[idx, "wind_mph"] = wind
        out.at[idx, "is_precip"] = (
            float(precip >= config.PRECIP_FLAG_IN) if pd.notna(precip) else np.nan
        )
        out.at[idx, "is_snow"] = (
            float(snow >= config.SNOW_FLAG_IN) if pd.notna(snow) else np.nan
        )
        out.at[idx, "pit_weather_source"] = str(row["source"])
        out.at[idx, "pit_weather_time_utc"] = weather_time
        out.at[idx, "pit_weather_fetched_at_utc"] = fetched_at
        out.at[idx, "pit_weather_kickoff_utc"] = row_ko
    return out


# ---------------------------------------------------------------------------
# pbp candidate-pool serving (shared by the decided and slate builders)
# ---------------------------------------------------------------------------
def _attach_pbp_candidate_features(df: pd.DataFrame,
                                   ladder: pd.DataFrame,
                                   gids: pd.Index) -> pd.DataFrame:
    """Serve every trailing candidate family onto a game frame IN PLACE.

    Every PBP_TRAILING_SPECS metric (pbp, the opponent-adjusted series, ps
    usage, ngs tracking) appears exactly once per representation — the
    home−away diff and the raw per-side levels — under its family prefix
    (config.CANDIDATE_FAMILIES; config.PBP_CANDIDATE_COLS is derived from the
    same specs, so the served names and the declared RFE candidates stay
    name-for-name identical). Columns the ladder could not derive (absent
    source data / old caches) are served as all-NaN, matching the documented
    missing-value policy.

    Returns the frame with all candidate columns joined in ONE concat
    (pandas fragmentation otherwise degrades every later operation on this
    frame — even ``df[list] = frame`` inserts column-by-column internally);
    per metric the ladder is joined once for the per-side values, and the
    diff is the home−away difference of those sides (identical to a
    separate join).
    """
    if not PBP_TRAILING_SPECS:
        return df
    sides: dict[str, np.ndarray] = {}
    for metric, windows in PBP_TRAILING_SPECS.items():
        family = _FAMILY_OF.get(metric, "pbp")
        for w in windows:
            col = f"{metric}_{w}"
            home_v, away_v = _per_side(ladder, gids, col)
            sides[f"{family}_{col}_diff"] = home_v - away_v
            sides[f"{family}_{col}_home"] = home_v
            sides[f"{family}_{col}_away"] = away_v
    return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# Expected-game pace projection + pace-scaled EPA (2026-10-31 challenger)
# ---------------------------------------------------------------------------
# NBA D-arm analogue: the game pace both sides are scaled by is the
# projected GAME pace (home x away / trailing league mean), never each
# team's own pace, so a scaled diff stays exactly home - away. All inputs
# are strictly-prior trailing means; no same-game joins, no snap counts.
PLAYS_PROJ_COLS = ["proj_team_plays_home", "proj_team_plays_away",
                   "proj_team_plays_diff", "league_avg_plays",
                   "proj_game_plays_total", "s_game"]
# Served under the original clean names since v10.1 (same values as the
# config twin; module-local so each attach reads one source).
EPA_PACE_SCALED_BASES: tuple[str, ...] = ("pl_epa_qb", "pl_epa_wr",
                                           "pl_epa_te", "pl_epa_rb")
# Projected-lineup DVOA bases (challenger, unvalidated): same four lineup
# slots, defense-adjusted rates. Trial pool only -- never the contract.
DVOA_QUALITY_BASES: tuple[str, ...] = ("pl_dvoa_qb", "pl_dvoa_wr",
                                       "pl_dvoa_te", "pl_dvoa_rb")


def _attach_plays_projection(df: pd.DataFrame, ladder: pd.DataFrame,
                             games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach the standalone expected-game pace columns (always-created).

    ``proj_team_plays_{home,away}`` are the trailing regulation plays/game
    per side (OT-stripped numerator, regulation-denominated clock).
    ``league_avg_plays`` is the trailing-30d mean of ``proj_team_plays``
    over ladder rows strictly before the target gameday;
    ``proj_game_plays_total = home * away / league_avg`` (NBA tot form)
    and ``s_game`` the pace scaler. Missing inputs degrade to NaN.
    """
    out = df.copy() if df is not None else pd.DataFrame()
    for column in PLAYS_PROJ_COLS:
        if column not in out.columns:
            out[column] = np.nan
    if out.empty or ladder is None or not len(ladder):
        return out
    if "proj_team_plays" not in ladder.columns:
        return out
    if "game_id" not in out.columns:
        return out
    gids = out["game_id"].astype(str)
    home_v, away_v = _per_side(ladder, gids, "proj_team_plays")
    out["proj_team_plays_home"] = home_v
    out["proj_team_plays_away"] = away_v
    out["proj_team_plays_diff"] = home_v - away_v
    day_of = None
    if games is not None and {"game_id", "gameday"} <= set(games.columns):
        _g = games[["game_id", "gameday"]].copy()
        _g["game_id"] = _g["game_id"].astype(str)
        _g["gameday"] = pd.to_datetime(_g["gameday"], errors="coerce")
        day_of = _g.drop_duplicates("game_id").set_index("game_id")["gameday"]
    pace_day = None
    if "gameday" in ladder.columns:
        _ld = ladder[["gameday", "proj_team_plays"]].copy()
        _ld["gameday"] = pd.to_datetime(_ld["gameday"], errors="coerce")
        _ld["proj_team_plays"] = pd.to_numeric(_ld["proj_team_plays"],
                                                errors="coerce")
        pace_day = (_ld.dropna(subset=["gameday"])
                    .groupby(_ld["gameday"].dt.normalize())["proj_team_plays"]
                    .mean())
    if day_of is not None and pace_day is not None and len(pace_day):
        idx = pace_day.index.sort_values()
        vals = pace_day.reindex(idx).to_numpy(dtype=float)
        for i, _gid in enumerate(gids.to_numpy()):
            try:
                gd = pd.Timestamp(day_of.get(str(_gid)))
            except Exception:  # noqa: BLE001 - one bad row never fails a frame
                continue
            if gd is pd.NaT or pd.isna(gd):
                continue
            _gd = gd.normalize()
            lo = _gd - pd.Timedelta(days=EPA_PACE_LEAGUE_WINDOW_DAYS)
            mask = (idx < _gd) & (idx >= lo)
            w = vals[np.asarray(mask)]
            w = w[np.isfinite(w)]
            if len(w):
                out.loc[out.index[i], "league_avg_plays"] = float(w.mean())
    h = pd.to_numeric(out["proj_team_plays_home"], errors="coerce")
    a = pd.to_numeric(out["proj_team_plays_away"], errors="coerce")
    la = pd.to_numeric(out["league_avg_plays"], errors="coerce")
    _la = la.where(la.notna() & (la != 0))
    tot = h * a / _la
    out["proj_game_plays_total"] = tot.where(
        np.isfinite(tot.to_numpy(dtype=float)), np.nan)
    s = tot / _la
    out["s_game"] = s.where(np.isfinite(s.to_numpy(dtype=float)), np.nan)
    return out


def _drop_pace_intermediates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the pace-projection intermediates from the output frame.

    ``s_game`` / the projected totals are scaling inputs, not features:
    computed, consumed by the pace attaches, then dropped so no deleted
    unscaled name survives on the served frame. (The EPA/yards unscaled
    legs vanish by in-place overwrite and need no drop.)
    """
    return df.drop(columns=[c for c in PLAYS_PROJ_COLS if c in df.columns])


def _attach_epa_pace_scaled(df: pd.DataFrame) -> pd.DataFrame:
    """Attach pace EPA legs (always-created).

    One scaler ``s_game`` multiplies every unscaled leg on BOTH sides, so
    each diff stays exactly home - away. ``s_game`` NaN propagates
    to NaN (never 1.0-filled). The unscaled intermediates are overwritten
    in place (served under the original clean names since v10.1): each
    side is read before its own write, so the math is unchanged.
    """
    out = df.copy() if df is not None else pd.DataFrame()
    for base in EPA_PACE_SCALED_BASES:
        for rep in ("home", "away", "diff"):
            if f"{base}_{rep}" not in out.columns:
                out[f"{base}_{rep}"] = np.nan
    if out.empty:
        return out
    s = (pd.to_numeric(out["s_game"], errors="coerce")
           if "s_game" in out.columns
           else pd.Series(np.nan, index=out.index))
    for unscaled, scaled in zip(config.EPA_QUALITY_BASES, EPA_PACE_SCALED_BASES):
        for rep in ("home", "away"):
            u = (pd.to_numeric(out[f"{unscaled}_{rep}"], errors="coerce")
                 if f"{unscaled}_{rep}" in out.columns
                 else pd.Series(np.nan, index=out.index))
            out[f"{scaled}_{rep}"] = u * s
    for scaled in EPA_PACE_SCALED_BASES:
        out[f"{scaled}_diff"] = out[f"{scaled}_home"] - out[f"{scaled}_away"]
    return out


def _record_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Return each event team's record entering that event's kickoff.

    CURRENT-SEASON scope (MLB data_ingestion.compute_season_records parity —
    "records reset across offseasons"): the cumulative counter is grouped by
    (team, season), so a season opener reads 0-0 instead of carrying the
    franchise's multi-season tally — the unseasoned groupby printed career
    numbers like ``69-97-2`` on the game cards.
    """
    cols = ["game_id", "team", "prior_wins", "prior_losses", "prior_ties", "record"]
    if events.empty:
        return pd.DataFrame(columns=cols)
    time_col = "kickoff_utc" if "kickoff_utc" in events.columns else "gameday"
    srt = events.sort_values(["team", time_col, "gameday", "game_id"]).copy()
    groups = [srt["team"]] + ([srt["season"]] if "season" in srt.columns else [])
    for name, value in (("wins", 1.0), ("losses", 0.0), ("ties", 0.5)):
        flag = (srt["team_win"] == value).astype(float)
        cumulative = flag.groupby(groups, sort=False).cumsum()
        srt[f"prior_{name}"] = cumulative - flag
    srt["record"] = [
        (f"{int(w)}-{int(l)}" if not t else f"{int(w)}-{int(l)}-{int(t)}")
        for w, l, t in zip(srt["prior_wins"], srt["prior_losses"],
                          srt["prior_ties"])
    ]
    return srt[cols].reset_index(drop=True)


def _attach_record_fields(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Attach PIT (entering) records; never use a season-final cumulative row."""
    out = df.copy()
    records = _record_frame(events)
    if records.empty:
        for side in ("home", "away"):
            out[f"{side}_record"] = ""
            out[f"{side}_wins"] = np.nan
            out[f"{side}_losses"] = np.nan
        return out
    records["game_id"] = records["game_id"].astype(str)
    records["team"] = records["team"].astype(str)
    key = records.set_index(["game_id", "team"])
    for side in ("home", "away"):
        team_col = f"{side}_team"
        # Canonical lookup side (2026-10-08 audit): team_events keys state
        # by franchise, the schedule keeps its era label — an OAK/SD-era
        # row must still find its LV/LAC-keyed record.
        idx = pd.MultiIndex.from_arrays([
            out["game_id"].astype(str),
            out[team_col].map(config.canonical_team).astype(str)
        ])
        rows = key.reindex(idx)
        out[f"{side}_record"] = rows["record"].fillna("").to_numpy()
        out[f"{side}_wins"] = rows["prior_wins"].to_numpy(dtype=float)
        out[f"{side}_losses"] = rows["prior_losses"].to_numpy(dtype=float)
    return out


# ---------------------------------------------------------------------------
# Player quality — per-position shrunk EPA
#
# MLB's shrunk_woba + lineup_agg structural analogue (MLB features.py):
# retain lagged player ratings and remove players explicitly designated
# Out/IR/Doubtful before selecting the projected offensive pool. EPA and
# opportunity history is constructed independently of current-game status.
# The per-position shrunk ratings are aggregated to team features, with raw
# home/away inputs routed tree-only and home-away diffs shared by all members.
# k is 20% of the position's pooled prior median rolling-8 opportunities.

# ---------------------------------------------------------------------------
EPA_QB_POSITIONS = ("QB", "WR", "TE", "RB")
EPA_QUALITY_WINDOW = 8
EPA_QUALITY_K_FRAC = 0.20
# NFL bye weeks can leave 14–17 days between a team's games; keep the same
# widened-candidate-roster pattern as MLB while allowing a three-week roster
# freshness window so a bye does not erase every projected-lineup candidate.
EPA_QUALITY_POOL_DAYS = 21
# Quarterback freshness (2026-10-25): QBs get a widened admissible window.
# The 21-day window is tuned for skill positions, where an absent week is
# genuinely missing information. A quarterback is different in one specific
# way: a starter who misses two or three games and returns on a Questionable
# designation is still the passer his team will field, and his body of work
# from before the absence is the best estimate of it. Under the 21-day window
# that body of work is dropped and the interim starter -- who started only
# because the starter was hurt -- is priced instead.
#
# The motivating case is 2026 Week 7 TB/CAR: Mayfield last threw on 09-27,
# Daniels started Weeks 4-6, and the 10-25 target put 09-27 exactly 28 days
# back -- one week outside the skill window, so pl_epa_qb_* priced Daniels alone
# while the official report listed Mayfield Questionable. 35 days clears a
# three-game absence plus a bye plus the report cycle (28-32 days) and stays
# inside the same regular season, so the widened window can never reach back
# across a season boundary (that is still the carry pass's job).
#
# The wider window also admits more passers: measured on 2016-2026
# play-by-play, 44.8% of team-weeks already have two QBs with dropbacks inside
# 21 days, and 35 days raises that to 57.9%. That is why the volume ceiling
# below ships with it -- the cap bounds the room's total PROJECTED volume at
# one passer's, so a wider window adds rate information without adding
# phantom dropbacks.
EPA_QUALITY_POOL_DAYS_QB = 35
# QB volume ceiling (2026-10-25). A team runs roughly ONE quarterback's worth
# of dropbacks per game no matter how many passers take them: measured on
# 2017-2026 decided games, two-passer team-weeks realize LESS team EPA than
# one-passer weeks (-0.93 vs +1.47) while a room sum prices them higher --
# +1.66 bias across 1,000 two-passer rooms against -0.43 across 3,941
# one-passer rooms. Capping the QB group's projected per-game volume at its
# LARGEST member's own volume, with members keeping their proportional share,
# keeps the rate a volume-weighted blend of whoever is in the pool while the
# total can never describe two quarterbacks. It needs no starter signal, so it
# is train/serve symmetric by construction -- unlike a starter pick, which has
# to guess the identity from history and gets it wrong precisely for the
# demoted veteran.
EPA_QUALITY_QB_VOLUME_CAP = True
# Season-boundary carry (2026-10-08): a team's last-game-to-Week-1 gap runs
# ~188 days (Jan 5 -> Sep 10) to ~245 days (Feb 5 Super Bowl -> Sep 7), so
# the 21-day freshness window is EMPTY for every season opener and the whole
# epa_* family shipped NaN on Week-1 games -- the family's largest structural
# coverage hole (the MLB pool and the NHL pool's 45->200-day lookback both
# carry prior-season ratings across the boundary; the NFL pool did not).
# The carry pass re-fills ONLY (game, team) pairs the fresh window found
# nothing for, so an in-season team the fresh window covers never pulls
# stale rows, and the strictly-earlier-calendar-date gate still bars the
# target's own result. 300 days clears the 245-day worst case while staying
# prior-season-only when it fires at a Week-1 target.
EPA_QUALITY_POOL_SEASON_DAYS = 300
EPA_QUALITY_TOP_N = 11
# Challenger (2026-10-31, unvalidated): rank the projected lineup by
# injury-adjusted expected opportunities (_phase1_redistribute_tpg output)
# instead of the raw rolling-8 total _den, with fallback
# adjusted -> _tpg -> _den. Weights use the same adjusted _tpg that the
# cut ranked on. Gated: legacy rank-by-_den reproduces exactly when False.
EPA_QUALITY_USE_ADJUSTED_TPG_RANK = False
# Regulation-pace projection (2026-10-31, unvalidated challenger):
# trailing window (games) for regulation plays/game, and the trailing
# league-mean window (days) for the expected-game pace denominator.
EPA_PACE_WINDOW = 4
EPA_PACE_LEAGUE_WINDOW_DAYS = 30


# Fullbacks are grouped with running backs, consistent with the existing
# player usage and snap-count aggregates.
def _normalize_epa_lineup_positions(positions: pd.Series) -> pd.Series:
    return positions.astype("string").str.upper().str.strip().replace({"FB": "RB"})


# nflverse opportunity flags, summed per player-game.  These replace a
# play_type derivation because they handle the cases play_type gets wrong:
# a scramble is a qb_dropback on a play_type of "run", and pass_attempt is 0
# on a play a defensive penalty nullified.  Measured league-wide 2025, a
# player-game with EPA but all three flags at zero does not exist (0 of
# 5,598), so the denominator has no structural zero. The flag names live in
# EPA_ROLE_COLS, which is the only thing that reads them.
EPA_ROLE_COLS = (("passer_player_id", "qb_dropback"),
                 ("receiver_player_id", "pass_attempt"),
                 ("rusher_player_id", "rush_attempt"))

EPA_QUALITY_METRICS = tuple(f"pl_epa_{p.lower()}" for p in EPA_QB_POSITIONS)
EPA_QUALITY_AGG_COLS = ["game_id", "team", "position", "epa_q"]


def epa_opportunity_table(pbp: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(game_id, team, player) EPA and role-specific opportunity count.

    Each player is matched to the opportunity flag for his play role (passer
    -> qb_dropback, receiver -> pass_attempt, rusher -> rush_attempt). If one
    player is credited under multiple roles on a single play, the play is
    counted once, with the maximum applicable role flag, for both EPA and
    opportunity totals.
    """
    cols = ["game_id", "team", "player_id", "epa", "opp"]
    if pbp is None or "epa" not in getattr(pbp, "columns", []):
        return pd.DataFrame(columns=cols)
    need = ["game_id", "posteam", "epa", "play_id"] + \
        [c for pair in EPA_ROLE_COLS for c in pair]
    if any(c not in pbp.columns for c in need):
        return pd.DataFrame(columns=cols)
    p = pbp.copy()
    p["epa"] = pd.to_numeric(p["epa"], errors="coerce")
    p = p[p["epa"].notna() & p["posteam"].notna()]

    long: list[pd.DataFrame] = []
    for role_col, flag in EPA_ROLE_COLS:
        s = p[["game_id", "play_id", "posteam", "epa", role_col, flag]].rename(
            columns={role_col: "player_id", flag: "opp"})
        s["player_id"] = s["player_id"].astype("string")
        s = s[s["player_id"].notna()
              & ~s["player_id"].isin(["", "nan", "None"])]
        long.append(s)
    if not long:
        return pd.DataFrame(columns=cols)
    L = pd.concat(long, ignore_index=True)
    L["opp"] = pd.to_numeric(L["opp"], errors="coerce").fillna(0.0)
    # A player's opportunity is the flag for the role that identified him
    # (dropback for passer, pass attempt for receiver, rush attempt for rusher).
    # Deduplicate same-player/same-play dual-role rows, counting EPA once and
    # one play opportunity rather than adding unrelated PBP flags together.
    per_play = (L.groupby(["game_id", "posteam", "player_id", "play_id"],
                          as_index=False)
                .agg(epa=("epa", "first"), opp=("opp", "max")))
    out = (per_play.groupby(["game_id", "posteam", "player_id"], as_index=False)
           .agg(epa=("epa", "sum"), opp=("opp", "sum"))
           .rename(columns={"posteam": "team", "epa": "epa"}))
    return out[cols]


# ---------------------------------------------------------------------------
# Projected-lineup DVOA family (challenger, unvalidated): defense-adjusted
# player value over average at the same grain as the EPA legs.
#
# Per play, adjusted EPA = epa + (league_mean - opp_strength), where
# opp_strength is the opposing defense's shrunk prior EPA-allowed quality
# entering the game -- the _add_opp_adj_metrics convention (shift(1)
# halflife-EWM on the defense's own timeline, shrunk toward the expanding
# prior league mean with n/(n+OPP_ADJ_SHRINKAGE)) -- computed here from
# pbp team-game aggregates rather than the ladder. "Over average": the
# league mean is average points allowed, so the adjustment prices what an
# average offense would have produced against the same defense.
# Situation (down/distance/field) baselines are explicitly out of scope:
# this challenger isolates the DEFENSE adjustment; a full DVOA would add
# situation-expected EPA on top (follow-up, own validation burden).
# The per-(game, team, player) adjusted totals reuse the EPA pipeline
# unchanged (ratings -> lineup pool -> pace scale); only the play values
# differ, so PIT discipline is inherited, not reimplemented.
def dvoa_opportunity_table(pbp: pd.DataFrame | None,
                           games: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(game_id, team, player) defense-adjusted EPA and opportunities.

    Same schema as epa_opportunity_table (column ``epa`` carries the
    adjusted values) so the shared quality pipeline runs unmodified.
    Degenerates toward raw EPA when a defense has no prior evidence
    (full shrinkage to the league mean) and drops plays with no EPA,
    posteam, or game date.
    """
    cols = ["game_id", "team", "player_id", "epa", "opp"]
    if pbp is None or "epa" not in getattr(pbp, "columns", []):
        return pd.DataFrame(columns=cols)
    need = ["game_id", "posteam", "defteam", "epa", "play_id"] + \
        [c for pair in EPA_ROLE_COLS for c in pair]
    if any(c not in pbp.columns for c in need):
        return pd.DataFrame(columns=cols)
    if games is None or not {"game_id", "gameday"} <= set(games.columns):
        return pd.DataFrame(columns=cols)
    p = pbp.copy()
    p["epa"] = pd.to_numeric(p["epa"], errors="coerce")
    p = p[p["epa"].notna() & p["posteam"].notna()]
    if p.empty:
        return pd.DataFrame(columns=cols)
    days = games[["game_id", "gameday"]].copy()
    days["game_id"] = days["game_id"].astype(str)
    days["gameday"] = pd.to_datetime(
        days["gameday"], errors="coerce").dt.normalize()

    # Team-game defensive EPA allowed per play, keyed by game date.
    d = p.dropna(subset=["defteam"]).copy()
    d["defteam"] = (d["defteam"].astype("string").str.strip()
                    .map(config.canonical_team))
    d = d.merge(days, left_on=d["game_id"].astype(str),
                right_on="game_id", how="inner")
    defagg = (d.groupby(["game_id", "defteam", "gameday"], as_index=False)
              .agg(allowed=("epa", "sum"), n_plays=("epa", "size")))
    defagg["rate"] = (defagg["allowed"]
                      / defagg["n_plays"].where(defagg["n_plays"] > 0))
    defagg = defagg.sort_values(["defteam", "gameday", "game_id"])
    half = float(config.EWM_HALFLIFE)
    defagg["prior_ewm"] = (defagg.groupby("defteam", sort=False)["rate"]
                           .transform(lambda x: x.shift(1)
                                      .ewm(halflife=half,
                                           min_periods=1).mean()))
    defagg["n_prior"] = defagg.groupby("defteam", sort=False).cumcount()
    by_day = defagg.groupby("gameday", sort=True)["prior_ewm"].mean()
    league_mean_by_day = by_day.sort_index().expanding(min_periods=1).mean()
    gday = pd.to_datetime(defagg["gameday"])
    league_mean = (league_mean_by_day.reindex(gday, method="ffill")
                   .to_numpy(dtype=float))
    shrink = float(config.OPP_ADJ_SHRINKAGE)
    npr = defagg["n_prior"].to_numpy(dtype=float)
    w = npr / (npr + shrink)
    pe = defagg["prior_ewm"].to_numpy(dtype=float)
    prior_filled = np.where(np.isfinite(pe), pe, league_mean)
    strength = w * prior_filled + (1.0 - w) * league_mean
    key = pd.MultiIndex.from_frame(defagg[["game_id", "defteam"]])
    strength_by_row = pd.Series(strength, index=key)
    mean_by_gameday = (pd.Series(league_mean, index=defagg.index)
                       .groupby(defagg["gameday"]).first())

    pkey = pd.MultiIndex.from_frame(pd.DataFrame({
        "game_id": p["game_id"].astype(str),
        "defteam": (p["defteam"].astype("string").str.strip()
                    .map(config.canonical_team)),
    }))
    p_strength = strength_by_row.reindex(pkey).to_numpy(dtype=float)
    pgday = pd.to_datetime(p.merge(days, left_on=p["game_id"].astype(str),
                                   right_on="game_id",
                                   how="left")["gameday"])
    p_mean = (mean_by_gameday.reindex(pgday, method="ffill")
              .to_numpy(dtype=float))
    padj = np.where(np.isfinite(p_strength),
                    p_strength, np.where(np.isfinite(p_mean), p_mean, 0.0))
    adj = (p["epa"].to_numpy(dtype=float)
           + np.where(np.isfinite(p_mean), p_mean - padj, 0.0))
    p = p.assign(_adj_epa=adj)

    long: list[pd.DataFrame] = []
    for role_col, flag in EPA_ROLE_COLS:
        s = p[["game_id", "play_id", "posteam", "_adj_epa",
               role_col, flag]].rename(
            columns={role_col: "player_id", flag: "opp",
                     "_adj_epa": "epa"})
        s["player_id"] = s["player_id"].astype("string")
        s = s[s["player_id"].notna()
              & ~s["player_id"].isin(["", "nan", "None"])]
        long.append(s)
    if not long:
        return pd.DataFrame(columns=cols)
    L = pd.concat(long, ignore_index=True)
    L["opp"] = pd.to_numeric(L["opp"], errors="coerce").fillna(0.0)
    per_play = (L.groupby(["game_id", "posteam", "player_id", "play_id"],
                          as_index=False)
                .agg(epa=("epa", "first"), opp=("opp", "max")))
    out = (per_play.groupby(["game_id", "posteam", "player_id"],
                            as_index=False)
           .agg(epa=("epa", "sum"), opp=("opp", "sum"))
           .rename(columns={"posteam": "team"}))
    return out[cols]


def epa_quality_ratings(obs: pd.DataFrame,
                         group_keys: tuple[str, ...] = ("player_id",),
                         value_col: str = "epa") -> pd.DataFrame:
    """Post-game rolling player totals used to rate the next game.

    ``_num`` / ``_den`` are inclusive through this player's most recent
    observed game. The team aggregator admits rows only from an earlier
    calendar date than the target, so neither the target result nor another
    game still in progress that date can enter the rating.

    ``group_keys`` sets the rating grain (default one row per player-game,
    exactly the legacy behavior); the yardage family rates per
    (player, role) with ``value_col="yds"``.
    """
    empty_cols = list(obs.columns) + ["_num", "_den", "_vol", "_n_games"]
    if obs.empty:
        return obs.assign(_num=np.nan, _den=np.nan, _vol=np.nan,
                          _n_games=np.nan)
    d = obs.copy()
    required = {"game_id", "team", "player_id", "position", "gameday",
                "kickoff_utc", value_col, "opp"}
    if not required.issubset(d.columns):
        return pd.DataFrame(columns=empty_cols)
    d["game_id"] = d["game_id"].astype(str)
    d["player_id"] = d["player_id"].astype("string").str.strip()
    d["gameday"] = pd.to_datetime(d["gameday"], errors="coerce").dt.normalize()
    d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], errors="coerce", utc=True)
    d["position"] = _normalize_epa_lineup_positions(d["position"])
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d["opp"] = pd.to_numeric(d["opp"], errors="coerce")
    d = d.dropna(subset=["player_id", "gameday", "kickoff_utc", "position",
                         value_col, "opp"])
    d = d[d["position"].isin(EPA_QB_POSITIONS)]
    d = d[~d["player_id"].isin(["", "nan", "none", "<na>", "null"])]
    if d.empty:
        return d.assign(_num=np.nan, _den=np.nan, _vol=np.nan, _n_games=np.nan)
    d = d.sort_values([*group_keys, "gameday", "kickoff_utc", "game_id"])
    # Exactly one observation per (group, game), in exact chronological order.
    d = d.drop_duplicates(["game_id", *group_keys], keep="last")
    g = d.groupby(list(group_keys), sort=False)
    # The current row represents the completed historical game; target
    # aggregation chooses only rows with gameday < target gameday.
    d["_num"] = g[value_col].transform(
        lambda s: s.rolling(EPA_QUALITY_WINDOW, min_periods=1).sum())
    d["_den"] = g["opp"].transform(
        lambda s: s.rolling(EPA_QUALITY_WINDOW, min_periods=1).sum())
    d["_vol"] = d["_den"]
    # Games actually observed by this player inside the same rolling window.
    # _den / _n_games is the trailing per-GAME opportunity count that weights
    # the per-game aggregate; _den alone is a window total and would price a
    # per-game feature on eight games' worth of volume.
    d["_n_games"] = g["game_id"].transform(
        lambda s: s.rolling(EPA_QUALITY_WINDOW, min_periods=1).count())
    return d


def _position_priors_asof(history: pd.DataFrame,
                          target_days: pd.Series) -> pd.DataFrame:
    """Position mu and k known before each target calendar date.

    ``mu`` is a pooled EPA/opportunity ratio over all earlier dates.
    ``k`` is 20% of the median rolling-8 opportunity total across all prior
    player-game rows. Same-day rows are excluded, avoiding ordering leaks for
    games that are still in progress when a same-date target kicks off.
    """
    targets = pd.Series(pd.to_datetime(target_days, errors="coerce")).dropna()
    targets = targets.dt.normalize().drop_duplicates().sort_values()
    if targets.empty:
        return pd.DataFrame(columns=["target_day", "position", "mu", "k"])
    target_values = targets.to_numpy(dtype="datetime64[ns]")
    rows: list[dict] = []
    for pos in EPA_QB_POSITIONS:
        p = (history.loc[history["position"].eq(pos),
                         ["game_id", "gameday", "epa", "opp", "_den"]]
             .dropna(subset=["gameday", "epa", "opp", "_den"])
             .sort_values(["gameday", "game_id"]))
        if p.empty:
            rows.extend({"target_day": day, "position": pos,
                         "mu": np.nan, "k": np.nan} for day in targets)
            continue

        daily = (p.groupby("gameday", sort=True)
                 .agg(day_epa=("epa", "sum"), day_opp=("opp", "sum")))
        daily["prior_epa"] = daily["day_epa"].cumsum()
        daily["prior_opp"] = daily["day_opp"].cumsum()
        dates = daily.index.to_numpy(dtype="datetime64[ns]")
        idx = np.searchsorted(dates, target_values, side="left") - 1
        mu = np.full(len(target_values), np.nan, dtype=float)
        valid = idx >= 0
        if valid.any():
            num = daily["prior_epa"].to_numpy(dtype=float)[idx[valid]]
            den = daily["prior_opp"].to_numpy(dtype=float)[idx[valid]]
            mu[valid] = np.divide(num, den, out=np.full(len(num), np.nan),
                                  where=den > 0)

        # Expanding medians across historical player-games are computed in
        # chronological order. Keep the last value of each date (so all
        # player-games on that date are included together), then as-of join
        # strictly before the target date.
        p["expanding_den_median"] = p["_den"].expanding(min_periods=1).median()
        med_by_day = p.groupby("gameday", sort=True)["expanding_den_median"].last()
        med_dates = med_by_day.index.to_numpy(dtype="datetime64[ns]")
        med_idx = np.searchsorted(med_dates, target_values, side="left") - 1
        k = np.full(len(target_values), np.nan, dtype=float)
        med_valid = med_idx >= 0
        if med_valid.any():
            k[med_valid] = (EPA_QUALITY_K_FRAC
                            * med_by_day.to_numpy(dtype=float)[med_idx[med_valid]])
        rows.extend({"target_day": pd.Timestamp(day), "position": pos,
                     "mu": float(m), "k": float(kv)}
                    for day, m, kv in zip(targets, mu, k))
    return pd.DataFrame(rows, columns=["target_day", "position", "mu", "k"])


def _strict_pit_timestamp(value):
    """Normalize explicitly zoned PIT timestamps to UTC; reject naive values."""
    if value is None or pd.isna(value):
        return pd.NaT
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        return pd.NaT
    return stamp.tz_convert("UTC")


def _projected_opportunities_per_game(den: pd.Series,
                                      n_games: pd.Series) -> pd.Series:
    """Projected opportunities per game for each candidate player.

    The historical ``_den`` is a rolling-window TOTAL; the per-game family
    needs the same quantity in per-game units to weight a shrunk RATE into
    an EPA-per-game total. ``den / n_games`` is the trailing per-game mean,
    which is the honest PIT-safe projection available from the player panel:
    it uses only strictly-prior games, so it carries no future information.

    This is a SEAM. A depth-chart projection conditioned on the injury-
    adjusted pool would be a strictly better estimate of tonight's volume
    (a promoted backup inherits a starter's share), but that is a
    modeling change with its own validation burden, so it is not folded in
    here. Until it exists, the trailing per-game mean is what the per-game
    family weights by, and the residual bias is that an injury-promoted
    player keeps his own low trailing rate of usage.
    """
    return den / n_games.where(n_games > 0)


# Phase-1 availability redistribution (2026-10-22, unvalidated challenger):
# same-position proportional absorption of an Out player's projected
# volume, with partial conservation. The shrunk RATE (epa_q) is frozen;
# only the per-game volume (_tpg) is adjusted, per-group (one team-game).
# QB defaults to full conservation (backup takes the dropbacks); skill
# spots default to 0.7 (the rest vanishes = worse offense, fewer plays).
# Caps are p95 trailing _tpg ceilings supplied by the caller; excess
# waterfalls to under-cap same-position survivors, remainder vanishes.
# Cross-position spill is explicitly out of scope (phase 2).
PHASE1_ALPHA_DEFAULT = {"QB": 1.0, "WR": 0.7, "TE": 0.7, "RB": 0.7}
# Adopted production setting (2026-10-22, moneyline OOF: AUC +0.0017,
# logloss -0.00075 inside noise, ECE 0.0405 -> 0.0390): full conservation
# for QB, 90% same-position redistribution for skill, rest vanishes.
PHASE1_ALPHA_ADOPTED = {"QB": 1.0, "WR": 0.9, "TE": 1.0, "RB": 0.9}


def _phase1_redistribute_tpg(survivors: pd.DataFrame,
                             donors: pd.DataFrame,
                             alpha: dict | None = None,
                             caps: dict | None = None) -> pd.Series:
    """Phase-1 volume redistribution for one (game, team) pool.

    ``survivors`` needs ``position`` + ``_tpg``; ``donors`` needs
    ``position`` + ``_tpg`` (removed Out players' trailing per-game
    volume). Returns adjusted ``_tpg`` aligned to ``survivors.index``.
    Donor rates are never read, survivor rates are never touched.
    """
    base = pd.to_numeric(survivors["_tpg"], errors="coerce")
    out = base.copy()
    if survivors.empty or donors is None or donors.empty:
        return out
    a = dict(PHASE1_ALPHA_DEFAULT)
    if alpha:
        a.update(alpha)
    d = donors.copy()
    d["_tpg"] = pd.to_numeric(d["_tpg"], errors="coerce")
    d["position"] = _normalize_epa_lineup_positions(
        d["position"].astype("string"))
    s_pos = _normalize_epa_lineup_positions(
        survivors["position"].astype("string"))
    # QB first: top-survivor takeover, no spillover (see _qb_takeover_allocate).
    qb_missing = float(d.loc[d["position"].eq("QB"), "_tpg"]
                        .dropna().clip(lower=0.0).sum())
    if np.isfinite(qb_missing) and qb_missing > 0:
        qb_pool = float(a.get("QB", 0.7)) * qb_missing
        if np.isfinite(qb_pool) and qb_pool > 0:
            qb_mask = s_pos.eq("QB") & base.notna() & (base >= 0)
            if qb_mask.any():
                qb_cap = None if not caps else caps.get("QB")
                add = _qb_takeover_allocate(base[qb_mask], qb_pool, qb_cap)
                out.loc[add.index] = (base[qb_mask] + add).to_numpy()
            # no QB survivor: pool vanishes (same as below)
    for pos in ("WR", "TE", "RB"):
        missing = float(d.loc[d["position"].eq(pos), "_tpg"]
                        .dropna().clip(lower=0.0).sum())
        if not np.isfinite(missing) or missing <= 0:
            continue
        pool = float(a.get(pos, 0.7)) * missing
        if not np.isfinite(pool) or pool <= 0:
            continue
        mask = s_pos.eq(pos) & base.notna() & (base >= 0)
        if not mask.any():
            continue  # no same-position survivor: pool vanishes
        cap = None if not caps else caps.get(pos)
        add = _waterfall_allocate(base[mask], pool, cap)
        out.loc[add.index] = (base[mask] + add).to_numpy()
    return out


def _qb_takeover_allocate(group_base: pd.Series, pool: float,
                          cap: float | None) -> pd.Series:
    """One backup takes the job: the top trailing-volume survivor absorbs
    the pool up to the cap and the rest vanishes.

    QB is a one-man position - validated 2026-10-23 on BAL@CLE week 6
    (Lamar Jackson Out, Huntley 34/34 attempts + 3/3 sacks, no other QB
    took a dropback). Dressed backups don't rotate on cap grounds, so
    unlike skill spots there is no waterfall to the next survivor.
    Ties break to the first member (stable order), which is deterministic
    for a given pool frame; tied members are low-volume and heavily
    shrunk anyway, so the pick barely moves the number.
    """
    added = pd.Series(0.0, index=group_base.index)
    if not np.isfinite(pool) or pool <= 0 or len(group_base) == 0:
        return added
    vals = group_base.fillna(0.0).to_numpy(dtype=float)
    top = int(np.argsort(-vals, kind="stable")[0])
    if cap is None or not np.isfinite(cap):
        take = float(pool)
    else:
        take = min(float(pool), max(float(cap) - vals[top], 0.0))
    added.iloc[top] = take
    return added


def _waterfall_allocate(group_base: pd.Series, pool: float,
                        cap: float | None) -> pd.Series:
    """Split ``pool`` over one same-position survivor group.

    Proportional to trailing volume; a finite ``cap`` fills each member
    up to the ceiling in trailing-volume order and the remainder
    waterfalls to the next member. Anything still not fitting vanishes.
    Returns added volume aligned to ``group_base.index``.
    """
    added = pd.Series(0.0, index=group_base.index)
    vals = group_base.fillna(0.0).to_numpy(dtype=float)
    if not np.isfinite(pool) or pool <= 0 or len(vals) == 0:
        return added
    w = vals.copy()
    if w.sum() <= 0:
        w = np.full(len(w), 1.0 / len(w))
    else:
        w = w / w.sum()
    alloc = pool * w
    if cap is None or not np.isfinite(cap):
        return pd.Series(alloc, index=group_base.index)
    room = np.maximum(float(cap) - vals, 0.0)
    take = np.minimum(alloc, room)
    prop = take.copy()
    excess = float(pool - take.sum())
    if excess > 1e-12:
        order = np.argsort(-vals, kind="stable")
        for k in order:
            if excess <= 1e-12:
                break
            head = float(cap) - (vals[k] + prop[k])
            if head <= 0:
                continue
            step = min(excess, head)
            prop[k] += step
            excess -= step
    return pd.Series(prop, index=group_base.index)


# Phase-2 spill matrix (2026-10-22 DiD estimator, 2020-2024 REG,
# single-donor-position team-games, no-donor baseline subtracted): share of
# a donor position's missing trailing _tpg that reappears in each absorber
# position. Remainder vanishes. WR row is the best measured (n=409);
# TE row normalized to sum 1 (raw sums to 1.17, small-volume noise).
# QB has no row: backup-QB takeover stays the phase-1 full-conservation rule.
PHASE2_SPILL_ESTIMATE = {
    "WR": {"WR": 0.61, "TE": 0.22, "RB": 0.08},
    "TE": {"WR": 0.44, "TE": 0.44, "RB": 0.12},
    "RB": {"WR": 0.38, "TE": 0.06, "RB": 0.29},
}


def _phase2_redistribute_tpg(survivors: pd.DataFrame,
                             donors: pd.DataFrame,
                             matrix: dict | None = None,
                             caps: dict | None = None,
                             qb_alpha: float = 1.0) -> pd.Series:
    """Phase-2 volume redistribution for one (game, team) pool.

    Each donor position's missing volume is split across absorber
    positions by ``matrix`` (DiD-estimated shares; remainder vanishes),
    then within each absorber position proportionally with p95-cap
    waterfall. QB donors fall back to the phase-1 same-position rule.
    Rates are never read or touched; returns adjusted ``_tpg``.
    """
    base = pd.to_numeric(survivors["_tpg"], errors="coerce")
    out = base.copy()
    if survivors.empty or donors is None or donors.empty:
        return out
    m = PHASE2_SPILL_ESTIMATE if matrix is None else matrix
    d = donors.copy()
    d["_tpg"] = pd.to_numeric(d["_tpg"], errors="coerce")
    d["position"] = _normalize_epa_lineup_positions(
        d["position"].astype("string"))
    s_pos = _normalize_epa_lineup_positions(
        survivors["position"].astype("string"))
    # QB: one backup takes the dropbacks (takeover, no spillover - see
    # _qb_takeover_allocate). No cross-position involvement either way.
    qb_missing = float(d.loc[d["position"].eq("QB"), "_tpg"]
                       .dropna().clip(lower=0.0).sum())
    if np.isfinite(qb_missing) and qb_missing > 0 and qb_alpha > 0:
        qb_mask = s_pos.eq("QB") & base.notna() & (base >= 0)
        if qb_mask.any():
            cap = None if not caps else caps.get("QB")
            add = _qb_takeover_allocate(base[qb_mask],
                                        qb_alpha * qb_missing, cap)
            out.loc[add.index] = (base[qb_mask] + add).to_numpy()
    for donor_pos in ("WR", "TE", "RB"):
        missing = float(d.loc[d["position"].eq(donor_pos), "_tpg"]
                        .dropna().clip(lower=0.0).sum())
        if not np.isfinite(missing) or missing <= 0:
            continue
        row = m.get(donor_pos, {})
        for absorber in ("WR", "TE", "RB"):
            share = float(row.get(absorber, 0.0))
            if not np.isfinite(share) or share <= 0:
                continue
            pool = share * missing
            mask = s_pos.eq(absorber) & base.notna() & (base >= 0)
            if not mask.any():
                continue  # no absorber: share vanishes
            cap = None if not caps else caps.get(absorber)
            add = _waterfall_allocate(base[mask], pool, cap)
            out.loc[add.index] = (out.loc[add.index] + add).to_numpy()
    return out


def _phase1_tpg_caps(history: pd.DataFrame) -> dict:
    """p95 trailing per-game opportunities per position (phase-1 caps).

    Computed from the player rating panel (``_den / _n_games``); positions
    with no finite volume get no cap (unbounded). Callers may override
    with hand-picked ceilings; this is the data-driven default.
    """
    if history is None or history.empty:
        return {}
    need = {"position", "_den", "_n_games"}
    if not need.issubset(history.columns):
        return {}
    h = history.copy()
    h["position"] = _normalize_epa_lineup_positions(
        h["position"].astype("string"))
    den = pd.to_numeric(h["_den"], errors="coerce")
    ng = pd.to_numeric(h["_n_games"], errors="coerce")
    tpg = den / ng.where(ng > 0)
    h["_tpg_hist"] = tpg
    h = h[h["_tpg_hist"].notna() & np.isfinite(h["_tpg_hist"].to_numpy())
            & (h["_tpg_hist"] > 0)]
    if h.empty:
        return {}
    caps: dict = {}
    for pos, grp in h.groupby("position"):
        if pos not in ("QB", "WR", "TE", "RB") or grp.empty:
            continue
        try:
            caps[str(pos)] = float(np.quantile(
                grp["_tpg_hist"].to_numpy(dtype=float), 0.95))
        except (TypeError, ValueError):
            continue
    return caps


def _lineup_pool(history: pd.DataFrame, games: pd.DataFrame,
                 injuries: pd.DataFrame | None = None,
                 roster_unavailable: pd.DataFrame | None = None,
                 weekly_injuries: pd.DataFrame | None = None,
                 redistribute_phase1: bool = False,
                 phase1_caps: dict | None = None,
                 phase1_alpha: dict | None = None,
                 spill_matrix: dict | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Projected-lineup candidate pool shared by the EPA and yardage families.

    ``history`` is player-grain RATED history (rolling ``_den`` / ``_n_games``
    totals); ranking, the top-11 cut, and all volume (``_tpg``) -- including
    phase-1 redistribution, caps, and the QB cap -- are computed in ``_den``
    units, so every family that pools here must rank and weight its own
    volume (a family's cut and its weights always agree). Returns
    ``(top, d)``: the post-cut pool with per-player ``_tpg`` set, and the
    normalized rated history (for position priors downstream).
    """
    cols = list(EPA_QUALITY_AGG_COLS)
    if history.empty or games is None or games.empty:
        return pd.DataFrame(columns=cols), pd.DataFrame()
    needed_history = {"game_id", "team", "player_id", "position", "gameday",
                      "kickoff_utc", "_num", "_den", "_n_games"}
    needed_games = {"game_id", "gameday", "gametime", "home_team", "away_team"}
    if (not needed_history.issubset(history.columns)
            or not needed_games.issubset(games.columns)):
        return pd.DataFrame(columns=cols), pd.DataFrame()

    d = history.copy()
    d["game_id"] = d["game_id"].astype(str)
    d["player_id"] = d["player_id"].astype("string").str.strip()
    d["team"] = d["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
    d["gameday"] = pd.to_datetime(d["gameday"], errors="coerce").dt.normalize()
    d["kickoff_utc"] = pd.to_datetime(d["kickoff_utc"], errors="coerce", utc=True)
    d["position"] = _normalize_epa_lineup_positions(d["position"])
    d = d.dropna(subset=["gameday", "kickoff_utc", "player_id", "position",
                         "_num", "_den", "_n_games"])
    if d.empty:
        return pd.DataFrame(columns=cols)

    tgt = games[["game_id", "gameday", "gametime", "home_team", "away_team"]].copy()
    tgt["game_id"] = tgt["game_id"].astype(str)
    tgt["home_team"] = tgt["home_team"].astype("string").str.strip().str.upper()
    tgt["away_team"] = tgt["away_team"].astype("string").str.strip().str.upper()
    tgt["gameday"] = pd.to_datetime(tgt["gameday"], errors="coerce").dt.normalize()
    tgt["kickoff_utc"] = _kickoff_utc(tgt)
    tgt = tgt.dropna(subset=["gameday", "kickoff_utc"])
    if tgt.empty:
        return pd.DataFrame(columns=cols)
    tgt = pd.concat([
        tgt[["game_id", "gameday", "kickoff_utc", "home_team"]]
        .rename(columns={"home_team": "team"}),
        tgt[["game_id", "gameday", "kickoff_utc", "away_team"]]
        .rename(columns={"away_team": "team"}),
    ], ignore_index=True)
    tgt["team"] = tgt["team"].map(config.canonical_team)
    tgt = tgt.drop_duplicates(["game_id", "team"])
    tgt = tgt.rename(columns={"gameday": "target_day"})

    pool = (d[["game_id", "team", "player_id", "position", "gameday",
               "_num", "_den", "_n_games"]]
            .rename(columns={"game_id": "history_game_id",
                             "gameday": "rating_day"}))
    j = tgt.merge(pool, on="team", how="inner")
    # Only prior calendar dates qualify. PBP/player stats do not supply an
    # authoritative end-of-game publication time, so a same-day prior kickoff
    # is not proof that the completed EPA rating was known before target kickoff.
    _prior = j["rating_day"] < j["target_day"]
    # Per-position freshness: QB uses EPA_QUALITY_POOL_DAYS_QB (a returning
    # starter's body of work survives a multi-game absence), every other
    # position keeps the 21-day skill window.
    _pool_days = np.where(j["position"].eq("QB"),
                          EPA_QUALITY_POOL_DAYS_QB,
                          EPA_QUALITY_POOL_DAYS)
    fresh = j[_prior & (j["rating_day"] >= j["target_day"]
                        - pd.to_timedelta(_pool_days, unit="D"))]
    # Season-boundary carry (EPA_QUALITY_POOL_SEASON_DAYS): re-fill ONLY the
    # (game, team) pairs the fresh window found nothing for -- a team the
    # fresh window already covers never pulls its stale rows. The gate stays
    # on the BASE window so the widened QB window cannot shrink an existing
    # carry: a (game, team) whose only base-window row was a QB still takes
    # the carry pass exactly as before.
    _covered = j[_prior & (j["rating_day"] >= j["target_day"]
                           - pd.Timedelta(days=EPA_QUALITY_POOL_DAYS))][
        ["game_id", "team"]].drop_duplicates()
    carry = (j[_prior & (j["rating_day"] >= j["target_day"]
                         - pd.Timedelta(days=EPA_QUALITY_POOL_SEASON_DAYS))]
             .merge(_covered, on=["game_id", "team"], how="left",
                    indicator=True))
    j = pd.concat([fresh, carry[carry["_merge"] == "left_only"]
                   .drop(columns="_merge")], ignore_index=True)
    j = (j.sort_values(["game_id", "team", "player_id", "rating_day",
                        "history_game_id"])
         .drop_duplicates(["game_id", "team", "player_id"], keep="last"))
    # Pre-exclusion snapshot for phase-1 donor volume: the three removal
    # channels below can only shrink j, so donors = pre minus post.
    # (Post = the pool AFTER exclusions but BEFORE the top-11 cut: a
    # healthy rank-12 player cut by the cap is depth, not a donor.)
    _pre_vol = None
    _post_excl_vol = None
    if redistribute_phase1:
        _pre_vol = j[["game_id", "team", "player_id", "position",
                      "_den", "_n_games"]].copy()
        _pre_vol["_tpg_pre"] = _projected_opportunities_per_game(
            pd.to_numeric(_pre_vol["_den"], errors="coerce"),
            pd.to_numeric(_pre_vol["_n_games"], errors="coerce"))
        _pre_keys = (_pre_vol[["game_id", "team", "player_id"]]
                     .astype(str))

    if injuries is not None and not injuries.empty:
        pit_cols = {"game_id", "team", "player_id", "availability_weight",
                    "published"}
        if not pit_cols.issubset(injuries.columns):
            raise ValueError("injuries must come from load_injuries_pit and carry "
                             "game_id, team, player_id, availability_weight, published")
        pit = injuries[["game_id", "team", "player_id", "availability_weight",
                        "published"]].copy()
        pit["game_id"] = pit["game_id"].astype(str)
        pit["team"] = pit["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
        pit["player_id"] = pit["player_id"].astype("string").str.strip()
        pit = pit.dropna(subset=["team", "player_id"])
        pit = pit[pit["team"].ne("") & pit["player_id"].ne("")]
        pit["availability_weight"] = pd.to_numeric(
            pit["availability_weight"], errors="coerce")
        pit["published"] = pd.to_datetime(
            pit["published"].map(_strict_pit_timestamp), errors="coerce", utc=True)
        target_kickoff = tgt[["game_id", "kickoff_utc"]].drop_duplicates("game_id")
        pit = pit.merge(target_kickoff, on="game_id", how="inner")
        pit = pit[pit["published"] < pit["kickoff_utc"]]
        # For conflicting rows at an identical latest timestamp, an explicit
        # injury designation (weight 0) wins; latest admissible PIT report wins
        # otherwise. The team key prevents another matchup's report bleeding
        # onto this player's target-team lineup.
        pit = (pit.sort_values(["game_id", "team", "player_id", "published",
                                "availability_weight"],
                               ascending=[True, True, True, True, False],
                               kind="mergesort")
               .drop_duplicates(["game_id", "team", "player_id"], keep="last")
               [["game_id", "team", "player_id", "availability_weight"]])
        j = j.merge(pit, on=["game_id", "team", "player_id"], how="left")
        # Missing reports/timestamps and every status other than the explicit
        # Out/IR/Doubtful classifier value leave the player in the candidate
        # pool. The historical rolling EPA/_den was computed before this join.
        j["availability_weight"] = pd.to_numeric(
            j["availability_weight"], errors="coerce")
        j = j[~j["availability_weight"].eq(0.0)]

    # Availability overlays (2026-09-28): three removal channels, unioned —
    # the candidate pool can only shrink. (1) The strict-PIT channel above
    # (pre-kickoff publication, 2016-2024). (2) The REPORT-CYCLE channel:
    # the weekly report is the ONLY availability source covering 2025/2026
    # (the strict-PIT feed is empty there — no date_modified), and a
    # (season, week, team) report row is pre-kickoff information for that
    # team-week's game by league rule — the identical rule the injury-share
    # family pins. Excluded statuses: Out / IR / Doubtful — the same
    # classifier as the injury-share family and
    # ingestion.injury_availability_weight; Questionable stays eligible
    # (Bagent-class late calls do not remove a player). (3) The roster-
    # snapshot overlay: frozen BEFORE their week's games, removing
    # Reserve/Injured, inactive, and cut players the report never lists.
    _tw_ok = {"season", "week"} <= set(games.columns)
    if _tw_ok:
        gmap = games[["game_id", "season", "week", "home_team",
                      "away_team"]].copy()
        gmap["game_id"] = gmap["game_id"].astype(str)
        gmap["season"] = pd.to_numeric(gmap["season"], errors="coerce")
        gmap["week"] = pd.to_numeric(gmap["week"], errors="coerce")
        gmap = pd.concat([
            gmap[["game_id", "season", "week", "home_team"]]
            .rename(columns={"home_team": "team"}),
            gmap[["game_id", "season", "week", "away_team"]]
            .rename(columns={"away_team": "team"}),
        ], ignore_index=True).drop_duplicates(["game_id", "team"])
        gmap["team"] = gmap["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
        j = j.merge(gmap, on=["game_id", "team"], how="left")

    if _tw_ok and weekly_injuries is not None and not weekly_injuries.empty:
        wi = weekly_injuries.copy()
        wi["season"] = pd.to_numeric(wi["season"], errors="coerce")
        wi["week"] = pd.to_numeric(wi["week"], errors="coerce")
        wi["team"] = wi["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
        wi["player_id"] = wi["gsis_id"].map(_normalize_player_id)
        wi = wi.dropna(subset=["season", "week", "team", "player_id"])
        wi = wi[wi["report_status"].map(_injured_report_status)]
        wi = wi[["season", "week", "team", "player_id"]].drop_duplicates()
        if not wi.empty:
            j = j.merge(wi.assign(_report_out=True),
                        on=["season", "week", "team", "player_id"],
                        how="left")
            j = j[~j["_report_out"].eq(True)]

    if (_tw_ok and roster_unavailable is not None
            and not roster_unavailable.empty):
        ro = roster_unavailable.copy()
        ro["season"] = pd.to_numeric(ro["season"], errors="coerce")
        ro["week"] = pd.to_numeric(ro["week"], errors="coerce")
        ro["team"] = ro["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
        ro["player_id"] = ro["player_id"].astype("string").str.strip()
        ro = ro.dropna(subset=["season", "week", "team", "player_id"])
        j = j.merge(
            ro[["season", "week", "team", "player_id"]].assign(
                _roster_out=True),
            on=["season", "week", "team", "player_id"], how="left")
        j = j[~j["_roster_out"].eq(True)]

    if redistribute_phase1 and _pre_vol is not None:
        _post_excl_vol = j[["game_id", "team", "player_id"]].copy()

    if j.empty:
        return pd.DataFrame(columns=cols)
    # Challenger (2026-10-31, gated by EPA_QUALITY_USE_ADJUSTED_TPG_RANK):
    # absorb the FULL post-exclusion pool first, then rank top-11 by the
    # injury-adjusted expected opportunities. Donors are still only the
    # Out/IR/Doubtful removals (never a healthy rank-12 cut); caps stay
    # strictly-prior per target day; rates stay frozen. When the flag is
    # off the legacy rank-by-_den path below reproduces exactly.
    _tpg_ready = False
    if (EPA_QUALITY_USE_ADJUSTED_TPG_RANK and redistribute_phase1
            and _pre_vol is not None):
        j = j.copy()
        j["_tpg_base"] = _projected_opportunities_per_game(
            j["_den"], j["_n_games"])
        if EPA_QUALITY_QB_VOLUME_CAP:
            _qbm = j["position"].eq("QB")
            if _qbm.any():
                _grp = j.loc[_qbm].groupby(["game_id", "team"])["_tpg_base"]
                _tot = _grp.transform("sum")
                _mx = _grp.transform("max")
                _share = (_mx / _tot.where(_tot > 0)).fillna(1.0)
                j.loc[_qbm, "_tpg_base"] = (j.loc[_qbm, "_tpg_base"]
                                             * _share)
        _adj_caps: dict = {}
        _post_set_full = set(map(
            tuple, j[["game_id", "team", "player_id"]].astype(str).to_numpy()))
        _is_post_full = _pre_vol.apply(
            lambda r: (str(r["game_id"]), str(r["team"]),
                       str(r["player_id"])) in _post_set_full, axis=1)
        _donors_full = _pre_vol[~_is_post_full.to_numpy()].copy()
        _donors_full = _donors_full.rename(columns={"_tpg_pre": "_tpg"})
        j["_tpg_adj"] = j["_tpg_base"]
        for (_gid, _team), _gidx in j.groupby(["game_id", "team"]).groups.items():
            _surv = j.loc[_gidx, ["player_id", "position", "_tpg_base"]] \
                .rename(columns={"_tpg_base": "_tpg"})
            _don = _donors_full[(_donors_full["game_id"].astype(str) == str(_gid))
                                & (_donors_full["team"].astype(str) == str(_team))]
            if _don.empty:
                continue
            group_caps = phase1_caps
            if group_caps is None:
                target_day = j.loc[_gidx, "target_day"].iloc[0]
                if target_day not in _adj_caps:
                    _adj_caps[target_day] = _phase1_tpg_caps(
                        d[d["gameday"] < target_day])
                group_caps = _adj_caps[target_day]
            if spill_matrix is not None:
                _adj = _phase2_redistribute_tpg(
                    _surv, _don[["position", "_tpg"]],
                    matrix=spill_matrix, caps=group_caps,
                    qb_alpha=(phase1_alpha or {}).get("QB", 1.0)
                    if phase1_alpha else 1.0)
            else:
                _adj = _phase1_redistribute_tpg(
                    _surv, _don[["position", "_tpg"]],
                    alpha=phase1_alpha, caps=group_caps)
            j.loc[_gidx, "_tpg_adj"] = _adj.to_numpy()
        # Rank key: adjusted, falling back to base then raw window total so
        # a missing adjustment never empties a lineup. Player ID still
        # breaks workload ties deterministically.
        j["_rank_w"] = (pd.to_numeric(j["_tpg_adj"], errors="coerce")
                          .fillna(pd.to_numeric(j["_tpg_base"],
                                                errors="coerce"))
                          .fillna(pd.to_numeric(j["_den"], errors="coerce")
                                          .fillna(-1.0)))
        j = (j.sort_values(["game_id", "team", "_rank_w", "player_id"],
                           ascending=[True, True, False, True],
                           kind="mergesort")
             .assign(rn=lambda x: x.groupby(["game_id", "team"])
                     .cumcount() + 1))
        top = j[j["rn"] <= EPA_QUALITY_TOP_N].copy()
        # The weight is the same adjusted volume the cut ranked on.
        top["_tpg"] = pd.to_numeric(top["_tpg_adj"], errors="coerce") \
            .fillna(pd.to_numeric(top["_tpg_base"], errors="coerce"))
        _tpg_ready = True
    else:
        # Mirror MLB's candidate-roster -> injury filter -> lineup-rank structure:
        # after exclusions, select the team's top 11 eligible offensive players by
        # prior-window opportunities, then aggregate their ratings by position.
        # Player ID breaks workload ties deterministically.
        j = (j.sort_values(["game_id", "team", "_den", "player_id"],
                           ascending=[True, True, False, True],
                           kind="mergesort")
             .assign(rn=lambda x: x.groupby(["game_id", "team"]).cumcount() + 1))
        top = j[j["rn"] <= EPA_QUALITY_TOP_N].copy()
    if top.empty:
        return pd.DataFrame(columns=cols), d

    # Per-GAME aggregate: weight each member by his PROJECTED PER-GAME
    # opportunities and sum the products. ``_epa_per_game`` is the product
    # row (shrunk rate x projected volume); the group SUM is the team's
    # projected EPA this game. Dividing by the group's projected volume
    # would recover the old rate and is deliberately NOT done.
    #
    # The weight must be the same volume quantity the candidate cut ranked
    # on (``_den``, or the adjusted ``_tpg`` when the challenger ranked on
    # it) converted to per-game units, so the lineup that was
    # selected and the lineup that is priced agree. A member with no
    # finite shrunk rating is NaN and the sum skips it, which is the same
    # membership semantics as before: no rating, no contribution.
    # The challenger path above already set ``_tpg`` from the adjusted
    # pool volumes; skip the legacy recompute so the weight stays the
    # quantity the cut ranked on.
    if _tpg_ready:
        pass
    else:
        top["_tpg"] = _projected_opportunities_per_game(top["_den"],
                                                         top["_n_games"])
        if EPA_QUALITY_QB_VOLUME_CAP:
            # One quarterback's worth of volume, however many are in the pool.
            _qbm = top["position"].eq("QB")
            if _qbm.any():
                _grp = top.loc[_qbm].groupby(["game_id", "team"])["_tpg"]
                _tot = _grp.transform("sum")
                _mx = _grp.transform("max")
                _share = (_mx / _tot.where(_tot > 0)).fillna(1.0)
                top.loc[_qbm, "_tpg"] = top.loc[_qbm, "_tpg"] * _share
    if redistribute_phase1 and _pre_vol is not None and not _tpg_ready:
        # Caps are fitted inputs too: later player-games must not change an
        # earlier lineup. Cache the expanding, strictly-prior estimate per
        # target day; explicit caller-supplied caps remain fixed overrides.
        caps_by_day: dict = {}
        _post_set = set(map(tuple, _post_excl_vol.astype(str).to_numpy()))
        if not _post_set:  # every candidate removed: nothing to absorb with
            _post_set = set(map(tuple, top[["game_id", "team",
                                              "player_id"]].astype(str).to_numpy()))
        _is_post = _pre_vol.apply(
            lambda r: (str(r["game_id"]), str(r["team"]),
                       str(r["player_id"])) in _post_set, axis=1)
        donors_all = _pre_vol[~_is_post.to_numpy()].copy()
        donors_all = donors_all.rename(columns={"_tpg_pre": "_tpg"})
        for (_gid, _team), _gidx in top.groupby(["game_id", "team"]).groups.items():
            _surv = top.loc[_gidx, ["player_id", "position", "_tpg"]]
            _don = donors_all[(donors_all["game_id"].astype(str) == str(_gid))
                              & (donors_all["team"].astype(str) == str(_team))]
            if _don.empty:
                continue
            group_caps = phase1_caps
            if group_caps is None:
                target_day = top.loc[_gidx, "target_day"].iloc[0]
                if target_day not in caps_by_day:
                    caps_by_day[target_day] = _phase1_tpg_caps(
                        d[d["gameday"] < target_day])
                group_caps = caps_by_day[target_day]
            if spill_matrix is not None:
                adj = _phase2_redistribute_tpg(
                    _surv, _don[["position", "_tpg"]],
                    matrix=spill_matrix, caps=group_caps,
                    qb_alpha=(phase1_alpha or {}).get("QB", 1.0)
                    if phase1_alpha else 1.0)
            else:
                adj = _phase1_redistribute_tpg(
                    _surv, _don[["position", "_tpg"]],
                    alpha=phase1_alpha, caps=group_caps)
            top.loc[_gidx, "_tpg"] = adj.to_numpy()
    return top, d


def epa_quality_team_agg(history: pd.DataFrame, games: pd.DataFrame,
                         injuries: pd.DataFrame | None = None,
                         roster_unavailable: pd.DataFrame | None = None,
                         weekly_injuries: pd.DataFrame | None = None,
                         redistribute_phase1: bool = False,
                         phase1_caps: dict | None = None,
                         phase1_alpha: dict | None = None,
                         spill_matrix: dict | None = None
                         ) -> pd.DataFrame:
    """Per-(game, team, position) EPA per GAME of the projected lineup.

    Candidate pool: each team's latest player EPA rating from a game date
    strictly before the target date and within the 21-calendar-day window,
    widened to 35 days for quarterbacks so a returning starter's body of
    work survives a two-to-three-game absence (EPA_QUALITY_POOL_DAYS_QB),
    covering ordinary bye-week gaps; when that fresh window finds NOTHING
    for a (game, team) -- the season opener, where the gap runs ~188-245
    days -- a second pass carries prior-season ratings across the boundary
    (EPA_QUALITY_POOL_SEASON_DAYS), never extending a team the fresh window
    already covered.
    Only a strictly pre-kickoff Out/IR/Doubtful designation excludes the
    player; other statuses and no admissible report leave him eligible. The
    rolling player rating is computed before current-game membership filtering,
    so a current injury never erases prior-game EPA.

    The aggregate is a per-GAME total, not a rate: each eligible member's
    shrunk EPA-per-opportunity rating is multiplied by his own projected
    per-game opportunities and the group SUMS the products, giving the EPA
    the projected lineup generates in one game. Weighting by per-game
    opportunities (rather than by a rolling opportunity total and then
    normalizing by the group total) is what puts the result in per-game
    units: the multiplication by projected volume is the entire difference
    between a rate and a total, and it is also what makes the family
    responsive to projected usage rather than rating quality alone.

    A member with no admissible shrunk rating contributes nothing; a family
    with no finite-rating member is NaN, which min_count=1 preserves.

    One exception to the group sum: QB. Only one quarterback takes a team's
    snaps, but two can hold ratings inside the freshness window, so a QB row
    that summed both would forecast two offenses' worth of dropbacks. The QB
    group's projected volumes are therefore capped so they total no more than
    the group's LARGEST member's own per-game volume, each member keeping his
    proportional share (EPA_QUALITY_QB_VOLUME_CAP): the rate stays a blend of
    every eligible passer, the volume stays one team's. A singleton pool is
    unchanged by construction, and no starter identity is required.
    """
    cols = list(EPA_QUALITY_AGG_COLS)
    top, d = _lineup_pool(history, games, injuries, roster_unavailable,
                          weekly_injuries, redistribute_phase1,
                          phase1_caps, phase1_alpha, spill_matrix)
    if top.empty:
        return pd.DataFrame(columns=cols)
    priors = _position_priors_asof(d, top["target_day"])
    top = top.merge(priors, on=["target_day", "position"], how="left")
    denom = top["_den"] + top["k"]
    ok = (top["mu"].notna() & top["k"].notna() & denom.gt(0))
    top["epa_q"] = np.where(
        ok, (top["_num"] + top["mu"] * top["k"]) / denom, np.nan)
    top["_epa_per_game"] = top["_tpg"] * top["epa_q"]
    out = (top.groupby(["game_id", "team", "position"], as_index=False)
           ["_epa_per_game"].sum(min_count=1)
           .rename(columns={"_epa_per_game": "epa_q"}))
    return out[cols]


# ---------------------------------------------------------------------------
# Projected-lineup yardage family (2026-11-01 challenger, unvalidated).
# Expected team passing / rushing yards per game from the SAME structural
# pool as the EPA legs (freshness windows, season-boundary carry, three
# exclusion channels, phase-1 redistribution, QB volume cap, top-11 cut),
# priced with yardage rates instead of EPA rates. One pool, one shared _tpg
# definition; the rate is what differs. Receiving is generated as a
# diagnostic (team receiving identically equals team gross passing) and is
# never served.
# Gross-by-construction (Phase-0 probe): nflreadpy carries NO negative sack
# yardage in passing_yards (sacks are NaN); NaN->0 with the existing role
# flags yields gross yards/dropback natively, sacks contributing volume
# with 0 yards. Dual-role plays (scrambles) credit BOTH roles' yards and
# BOTH roles' opportunities -- the one deliberate fork from the EPA table,
# which counts the play once. Each family's _den ranks and weights its own
# volume, so every family stays internally coherent (the cut and the
# weights always agree).
# ---------------------------------------------------------------------------
YDS_ROLE_COLS = (("passer_player_id", "qb_dropback", "passing_yards", "pass"),
                 ("receiver_player_id", "pass_attempt", "receiving_yards", "rec"),
                 ("rusher_player_id", "rush_attempt", "rushing_yards", "rush"))
YDS_ROLES = ("pass", "rec", "rush")
YDS_ROLE_TO_BASE = {"pass": "pl_exp_pass_yds",
                    "rec": "pl_exp_rec_yds",
                    "rush": "pl_exp_rush_yds"}
YDS_ROLE_TO_SCALED = {"pass": "pl_exp_pass_yds",
                      "rec": "pl_exp_rec_yds_scaled",
                      "rush": "pl_exp_rush_yds"}
YDS_QUALITY_AGG_COLS = ["game_id", "team", "role", "yds_q"]


def yds_role_table(pbp: pd.DataFrame | None) -> pd.DataFrame:
    """Per-(game_id, team, player, role) gross yards and role opportunities.

    Each player is credited under his play role (passer -> passing_yards,
    receiver -> receiving_yards, rusher -> rushing_yards) with the matching
    opportunity flag. Null yardage is 0 gross yards (incompletions, sacks);
    a player-play under two roles credits both roles' yards and both
    opportunities, so a scramble prices the pass and the run it was.
    """
    cols = ["game_id", "team", "player_id", "role", "yds", "opp"]
    if pbp is None or "passing_yards" not in getattr(pbp, "columns", []):
        return pd.DataFrame(columns=cols)
    need = ["game_id", "posteam", "play_id"] + [
        c for triple in YDS_ROLE_COLS for c in triple[:3]]
    if any(c not in pbp.columns for c in need):
        return pd.DataFrame(columns=cols)
    p = pbp.copy()
    long: list[pd.DataFrame] = []
    for role_col, flag, val_col, role in YDS_ROLE_COLS:
        s = p[["game_id", "play_id", "posteam", role_col, flag, val_col]].rename(
            columns={role_col: "player_id", flag: "opp", val_col: "yds"})
        s["role"] = role
        s["player_id"] = s["player_id"].astype("string")
        s = s[s["player_id"].notna()
              & ~s["player_id"].isin(["", "nan", "None"])]
        long.append(s)
    if not long:
        return pd.DataFrame(columns=cols)
    L = pd.concat(long, ignore_index=True)
    L["opp"] = pd.to_numeric(L["opp"], errors="coerce").fillna(0.0)
    L["yds"] = pd.to_numeric(L["yds"], errors="coerce").fillna(0.0)
    per_play = (L.groupby(["game_id", "posteam", "player_id", "play_id",
                           "role"], as_index=False)
                .agg(yds=("yds", "sum"), opp=("opp", "max")))
    out = (per_play.groupby(["game_id", "posteam", "player_id", "role"],
                            as_index=False)
           .agg(yds=("yds", "sum"), opp=("opp", "sum"))
           .rename(columns={"posteam": "team"}))
    return out[cols]


def yds_quality_team_agg(role_hist: pd.DataFrame, player_hist: pd.DataFrame,
                         games: pd.DataFrame,
                         injuries: pd.DataFrame | None = None,
                         roster_unavailable: pd.DataFrame | None = None,
                         weekly_injuries: pd.DataFrame | None = None,
                         redistribute_phase1: bool = False,
                         phase1_caps: dict | None = None,
                         phase1_alpha: dict | None = None,
                         spill_matrix: dict | None = None
                         ) -> pd.DataFrame:
    """Per-(game, team, role) expected gross yards of the projected lineup.

    ``player_hist`` is player-grain rated history (the pool ranks and
    weights it through the shared ``_lineup_pool``); ``role_hist`` is the
    same history at (player, role) grain for rates. Adjusted player volume
    is pro-rated to roles by trailing role shares, so role volumes sum to
    the player volume the cut ranked on. Shrunk yards-per-opportunity comes
    from position priors fitted per role on strictly-prior history.
    """
    cols = list(YDS_QUALITY_AGG_COLS)
    if (role_hist is None or role_hist.empty
            or player_hist is None or player_hist.empty
            or games is None or games.empty):
        return pd.DataFrame(columns=cols)
    if "role" not in role_hist.columns:
        return pd.DataFrame(columns=cols)
    top, _d = _lineup_pool(player_hist, games, injuries, roster_unavailable,
                           weekly_injuries, redistribute_phase1,
                           phase1_caps, phase1_alpha, spill_matrix)
    if top.empty:
        return pd.DataFrame(columns=cols)
    key = top[["game_id", "team", "player_id", "history_game_id",
               "target_day", "position", "_tpg", "_den"]].copy()
    rh = role_hist[["game_id", "team", "player_id", "role",
                    "_num", "_den"]].rename(
        columns={"game_id": "history_game_id",
                 "_num": "role_num", "_den": "role_den"})
    m = key.merge(rh, on=["history_game_id", "team", "player_id"],
                  how="left")
    n_roles = (m.groupby(["game_id", "team", "player_id"])["role"]
               .transform("count"))
    pden = pd.to_numeric(m["_den"], errors="coerce")
    rden = pd.to_numeric(m["role_den"], errors="coerce").fillna(0.0)
    valid = pden.gt(0)
    share = np.where(
        valid.to_numpy(),
        (rden / pden.where(valid, 1.0)).fillna(0.0).to_numpy(),
        (1.0 / n_roles.where(n_roles.gt(0), 1)).to_numpy())
    m["_share"] = pd.Series(share, index=m.index).fillna(0.0)
    m["_tpg_role"] = (pd.to_numeric(m["_tpg"], errors="coerce")
                      * m["_share"])
    pri_frames = []
    for role in YDS_ROLES:
        h_r = (role_hist[role_hist["role"].eq(role)]
               .rename(columns={"yds": "epa"}))
        pr = _position_priors_asof(h_r, top["target_day"])
        pr["role"] = role
        pri_frames.append(pr)
    priors = pd.concat(pri_frames, ignore_index=True)
    m = m.merge(priors, on=["target_day", "position", "role"], how="left")
    denom = pd.to_numeric(m["role_den"], errors="coerce") + m["k"]
    ok = m["mu"].notna() & m["k"].notna() & denom.gt(0)
    rnum = pd.to_numeric(m["role_num"], errors="coerce")
    m["yds_q"] = np.where(ok, (rnum + m["mu"] * m["k"]) / denom, np.nan)
    m["_yds_per_game"] = m["_tpg_role"] * m["yds_q"]
    out = (m.groupby(["game_id", "team", "role"], as_index=False)
           ["_yds_per_game"].sum(min_count=1)
           .rename(columns={"_yds_per_game": "yds_q"}))
    return out[cols]


def _yds_quality_agg(games: pd.DataFrame, pbp: pd.DataFrame | None,
                     ps: pd.DataFrame | None,
                     injuries: pd.DataFrame | None,
                     roster_unavailable: pd.DataFrame | None = None,
                     weekly_injuries: pd.DataFrame | None = None,
                     redistribute_phase1: bool = False,
                     phase1_caps: dict | None = None,
                     phase1_alpha: dict | None = None,
                     spill_matrix: dict | None = None
                     ) -> pd.DataFrame:
    """Build PIT per-role yardage aggregates, degrading to NaN when play-by-play,
    player IDs/positions, or exact schedule kickoff is unavailable.
    """
    empty = pd.DataFrame(columns=YDS_QUALITY_AGG_COLS)
    obs = yds_role_table(pbp)
    if (obs.empty or ps is None
            or not {"game_id", "team", "player_id", "position"} <= set(ps.columns)
            or not {"game_id", "gameday", "gametime"} <= set(games.columns)):
        return empty
    days = games[["game_id", "gameday", "gametime"]].copy()
    days["game_id"] = days["game_id"].astype(str)
    days["gameday"] = pd.to_datetime(days["gameday"], errors="coerce").dt.normalize()
    days["kickoff_utc"] = _kickoff_utc(days)
    obs["game_id"] = obs["game_id"].astype(str)
    obs["player_id"] = obs["player_id"].astype("string").str.strip()
    obs["team"] = obs["team"].astype("string").str.strip().map(config.canonical_team)
    obs = obs.merge(days, on="game_id", how="inner", validate="many_to_one")
    pos = ps[["game_id", "team", "player_id", "position"]].copy()
    pos["game_id"] = pos["game_id"].astype(str)
    pos["team"] = pos["team"].astype("string").str.strip().map(config.canonical_team)
    pos["player_id"] = pos["player_id"].astype("string").str.strip()
    pos["position"] = _normalize_epa_lineup_positions(pos["position"])
    pos = pos.dropna(subset=["player_id", "position"])
    pos = pos[~pos["player_id"].isin(["", "nan", "none", "<na>", "null"])]
    pos = pos.drop_duplicates(["game_id", "team", "player_id"], keep="last")
    obs = obs.merge(pos, on=["game_id", "team", "player_id"],
                    how="inner", validate="many_to_one")
    obs = obs.dropna(subset=["gameday", "kickoff_utc"])
    player_obs = (obs.groupby(["game_id", "team", "player_id"],
                              as_index=False)
                  .agg(yds=("yds", "sum"), opp=("opp", "sum"),
                       position=("position", "first"),
                       gameday=("gameday", "first"),
                       kickoff_utc=("kickoff_utc", "first")))
    role_hist = epa_quality_ratings(obs, group_keys=("player_id", "role"),
                                   value_col="yds")
    player_hist = epa_quality_ratings(player_obs, value_col="yds")
    return yds_quality_team_agg(role_hist, player_hist, games, injuries,
                                roster_unavailable, weekly_injuries,
                                redistribute_phase1, phase1_caps,
                                phase1_alpha, spill_matrix)


def _attach_yds_features(df: pd.DataFrame, agg: pd.DataFrame,
                        games: pd.DataFrame) -> pd.DataFrame:
    """Serve the projected-lineup yardage columns in ONE concat (home/away/diff).

    The team lookup joins against the SCHEDULE, not df: df is the served game
    frame and is not contracted to carry home_team/away_team, so reading them
    from there would make this family depend on an incidental column.
    """
    n = len(df)
    sides: dict[str, np.ndarray] = {}
    bases = list(YDS_ROLE_TO_BASE.values())
    sched_ok = (games is not None
                and {"game_id", "home_team", "away_team"}.issubset(
                    set(games.columns)))
    if agg is None or agg.empty or not sched_ok:
        for base in bases:
            for rep in ("home", "away", "diff"):
                sides[f"{base}_{rep}"] = np.full(n, np.nan)
        return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)
    gids = df["game_id"].astype(str)
    sched = (games[["game_id", "home_team", "away_team"]].copy()
             .assign(game_id=lambda x: x["game_id"].astype(str))
             .drop_duplicates("game_id").set_index("game_id"))
    for c in ("home_team", "away_team"):
        sched[c] = sched[c].map(config.canonical_team)
    for role, base in YDS_ROLE_TO_BASE.items():
        sub = agg.loc[agg["role"] == role, ["game_id", "team", "yds_q"]]
        keyed = (sub.assign(game_id=sub["game_id"].astype(str))
                 .set_index(["game_id", "team"])["yds_q"])
        for side, team_col in (("home", "home_team"), ("away", "away_team")):
            idx = pd.MultiIndex.from_arrays(
                [gids.to_numpy(),
                 sched[team_col].reindex(gids).to_numpy()])
            sides[f"{base}_{side}"] = pd.to_numeric(
                keyed.reindex(idx), errors="coerce").to_numpy(dtype=float)
    for base in bases:
        sides[f"{base}_diff"] = sides[f"{base}_home"] - sides[f"{base}_away"]
    return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)


def _attach_yds_scaled(df: pd.DataFrame) -> pd.DataFrame:
    """Attach pace-scaled yardage legs (always-created).

    The same ``s_game`` scaler multiplies every unscaled leg on BOTH sides,
    so each scaled diff stays exactly home - away. ``s_game`` NaN propagates
    to NaN (never 1.0-filled). Unscaled legs are overwritten in place (same names since v10.1).
    """
    out = df.copy() if df is not None else pd.DataFrame()
    pairs = (list(zip(config.YDS_BASES, config.YDS_SCALED_BASES))
             + list(zip(config.YDS_DIAG_BASES, config.YDS_SCALED_DIAG_BASES)))
    for unscaled, scaled in pairs:
        for rep in ("home", "away", "diff"):
            if f"{scaled}_{rep}" not in out.columns:
                out[f"{scaled}_{rep}"] = np.nan
    if out.empty:
        return out
    s = (pd.to_numeric(out["s_game"], errors="coerce")
         if "s_game" in out.columns
         else pd.Series(np.nan, index=out.index))
    for unscaled, scaled in pairs:
        for rep in ("home", "away"):
            u = (pd.to_numeric(out[f"{unscaled}_{rep}"], errors="coerce")
                 if f"{unscaled}_{rep}" in out.columns
                 else pd.Series(np.nan, index=out.index))
            out[f"{scaled}_{rep}"] = u * s
        out[f"{scaled}_diff"] = out[f"{scaled}_home"] - out[f"{scaled}_away"]
    return out


def _epa_quality_agg(games: pd.DataFrame, pbp: pd.DataFrame | None,
                     ps: pd.DataFrame | None,
                     injuries: pd.DataFrame | None,
                     roster_unavailable: pd.DataFrame | None = None,
                     weekly_injuries: pd.DataFrame | None = None,
                     redistribute_phase1: bool = False,
                     phase1_caps: dict | None = None,
                     phase1_alpha: dict | None = None,
                     spill_matrix: dict | None = None
                     ) -> pd.DataFrame:
    """Build PIT per-position player quality aggregates, degrading to NaN
    when play-by-play, player IDs/positions, or exact schedule kickoff is
    unavailable.
    """
    empty = pd.DataFrame(columns=EPA_QUALITY_AGG_COLS)
    obs = epa_opportunity_table(pbp)
    if (obs.empty or ps is None
            or not {"game_id", "team", "player_id", "position"} <= set(ps.columns)
            or not {"game_id", "gameday", "gametime"} <= set(games.columns)):
        return empty

    days = games[["game_id", "gameday", "gametime"]].copy()
    days["game_id"] = days["game_id"].astype(str)
    days["gameday"] = pd.to_datetime(days["gameday"], errors="coerce").dt.normalize()
    days["kickoff_utc"] = _kickoff_utc(days)
    obs["game_id"] = obs["game_id"].astype(str)
    obs["player_id"] = obs["player_id"].astype("string").str.strip()
    obs["team"] = obs["team"].astype("string").str.strip().map(config.canonical_team)
    obs = obs.merge(days, on="game_id", how="inner", validate="many_to_one")
    pos = ps[["game_id", "team", "player_id", "position"]].copy()
    pos["game_id"] = pos["game_id"].astype(str)
    pos["team"] = pos["team"].astype("string").str.strip().map(config.canonical_team)
    pos["player_id"] = pos["player_id"].astype("string").str.strip()
    pos["position"] = _normalize_epa_lineup_positions(pos["position"])
    pos = pos.dropna(subset=["player_id", "position"])
    pos = pos[~pos["player_id"].isin(["", "nan", "none", "<na>", "null"])]
    pos = pos.drop_duplicates(["game_id", "team", "player_id"], keep="last")
    obs = obs.merge(pos, on=["game_id", "team", "player_id"],
                    how="inner", validate="one_to_one")
    obs = obs.dropna(subset=["gameday", "kickoff_utc"])
    history = epa_quality_ratings(obs)
    return epa_quality_team_agg(history, games, injuries, roster_unavailable,
                                weekly_injuries, redistribute_phase1,
                                phase1_caps, phase1_alpha, spill_matrix)


def _dvoa_quality_agg(games: pd.DataFrame, pbp: pd.DataFrame | None,
                      ps: pd.DataFrame | None,
                      injuries: pd.DataFrame | None,
                      roster_unavailable: pd.DataFrame | None = None,
                      weekly_injuries: pd.DataFrame | None = None,
                      redistribute_phase1: bool = False,
                      phase1_caps: dict | None = None,
                      phase1_alpha: dict | None = None,
                      spill_matrix: pd.DataFrame | None = None
                      ) -> pd.DataFrame:
    """Build PIT per-position player DVOA aggregates, degrading to NaN when
    play-by-play, player IDs/positions, or exact schedule kickoff is
    unavailable. Same shape and PIT discipline as _epa_quality_agg; the
    ``epa_q`` column carries defense-adjusted values.
    """
    empty = pd.DataFrame(columns=EPA_QUALITY_AGG_COLS)
    obs = dvoa_opportunity_table(pbp, games)
    if (obs.empty or ps is None
            or not {"game_id", "team", "player_id", "position"} <= set(ps.columns)
            or not {"game_id", "gameday", "gametime"} <= set(games.columns)):
        return empty

    days = games[["game_id", "gameday", "gametime"]].copy()
    days["game_id"] = days["game_id"].astype(str)
    days["gameday"] = pd.to_datetime(days["gameday"], errors="coerce").dt.normalize()
    days["kickoff_utc"] = _kickoff_utc(days)
    obs["game_id"] = obs["game_id"].astype(str)
    obs["player_id"] = obs["player_id"].astype("string").str.strip()
    obs["team"] = obs["team"].astype("string").str.strip().map(config.canonical_team)
    obs = obs.merge(days, on="game_id", how="inner", validate="many_to_one")
    pos = ps[["game_id", "team", "player_id", "position"]].copy()
    pos["game_id"] = pos["game_id"].astype(str)
    pos["team"] = pos["team"].astype("string").str.strip().map(config.canonical_team)
    pos["player_id"] = pos["player_id"].astype("string").str.strip()
    pos["position"] = _normalize_epa_lineup_positions(pos["position"])
    pos = pos.dropna(subset=["player_id", "position"])
    pos = pos[~pos["player_id"].isin(["", "nan", "none", "<na>", "null"])]
    pos = pos.drop_duplicates(["game_id", "team", "player_id"], keep="last")
    obs = obs.merge(pos, on=["game_id", "team", "player_id"],
                    how="inner", validate="one_to_one")
    obs = obs.dropna(subset=["gameday", "kickoff_utc"])
    history = epa_quality_ratings(obs)
    return epa_quality_team_agg(history, games, injuries, roster_unavailable,
                                weekly_injuries, redistribute_phase1,
                                phase1_caps, phase1_alpha, spill_matrix)


def _attach_dvoa_quality_features(df: pd.DataFrame, agg: pd.DataFrame,
                                  games: pd.DataFrame) -> pd.DataFrame:
    """Serve the per-position DVOA quality columns in one concat.

    Mirrors _attach_epa_quality_features; the aggregate's ``epa_q`` column
    carries defense-adjusted values here. Unscaled legs; the pace scaler
    overwrites them in place under the same clean names.
    """
    n = len(df)
    sides: dict[str, np.ndarray] = {}
    sched_ok = (games is not None
                and {"game_id", "home_team", "away_team"}.issubset(
                    set(games.columns)))
    if agg is None or agg.empty or not sched_ok:
        for metric in config.DVOA_QUALITY_BASES:
            for rep in ("home", "away", "diff"):
                sides[f"{metric}_{rep}"] = np.full(n, np.nan)
        return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)

    gids = df["game_id"].astype(str)
    sched = (games[["game_id", "home_team", "away_team"]].copy()
             .assign(game_id=lambda x: x["game_id"].astype(str))
             .drop_duplicates("game_id").set_index("game_id"))
    for c in ("home_team", "away_team"):
        sched[c] = sched[c].map(config.canonical_team)
    for metric, pos in zip(config.DVOA_QUALITY_BASES, EPA_QB_POSITIONS):
        sub = agg.loc[agg["position"] == pos, ["game_id", "team", "epa_q"]]
        keyed = (sub.assign(game_id=sub["game_id"].astype(str))
                 .set_index(["game_id", "team"])["epa_q"])
        for side, team_col in (("home", "home_team"), ("away", "away_team")):
            idx = pd.MultiIndex.from_arrays(
                [gids.to_numpy(), sched["home_team"].reindex(gids).to_numpy()
                 if side == "home"
                 else sched["away_team"].reindex(gids).to_numpy()])
            sides[f"{metric}_{side}"] = pd.to_numeric(
                keyed.reindex(idx), errors="coerce").to_numpy(dtype=float)
    for metric in config.DVOA_QUALITY_BASES:
        sides[f"{metric}_diff"] = sides[f"{metric}_home"] - sides[f"{metric}_away"]
    return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)


def _attach_dvoa_scaled(df: pd.DataFrame) -> pd.DataFrame:
    """Scale the DVOA legs by s_game in place under the clean names.

    Mirrors _attach_epa_pace_scaled for the DVOA bases: one scaler both
    sides, diff recomputed from the scaled sides, s_game NaN propagates.
    """
    out = df.copy() if df is not None else pd.DataFrame()
    for base in config.DVOA_QUALITY_BASES:
        for rep in ("home", "away", "diff"):
            if f"{base}_{rep}" not in out.columns:
                out[f"{base}_{rep}"] = np.nan
    if out.empty:
        return out
    s = (pd.to_numeric(out["s_game"], errors="coerce")
         if "s_game" in out.columns
         else pd.Series(np.nan, index=out.index))
    for base in config.DVOA_QUALITY_BASES:
        for rep in ("home", "away"):
            u = (pd.to_numeric(out[f"{base}_{rep}"], errors="coerce")
                 if f"{base}_{rep}" in out.columns
                 else pd.Series(np.nan, index=out.index))
            out[f"{base}_{rep}"] = u * s
    for base in config.DVOA_QUALITY_BASES:
        out[f"{base}_diff"] = out[f"{base}_home"] - out[f"{base}_away"]
    return out


def _attach_epa_quality_features(df: pd.DataFrame, agg: pd.DataFrame,
                                 games: pd.DataFrame) -> pd.DataFrame:
    """Serve the per-position quality columns in ONE concat (home/away/diff).

    The team lookup joins against the SCHEDULE, not df: df is the served game
    frame and is not contracted to carry home_team/away_team, so reading them
    from there would make this family depend on an incidental column.
    """
    n = len(df)
    sides: dict[str, np.ndarray] = {}
    sched_ok = (games is not None
                and {"game_id", "home_team", "away_team"}.issubset(
                    set(games.columns)))
    if agg is None or agg.empty or not sched_ok:
        for metric in EPA_QUALITY_METRICS:
            for rep in ("home", "away", "diff"):
                sides[f"{metric}_{rep}"] = np.full(n, np.nan)
        return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)

    gids = df["game_id"].astype(str)
    sched = (games[["game_id", "home_team", "away_team"]].copy()
             .assign(game_id=lambda x: x["game_id"].astype(str))
             .drop_duplicates("game_id").set_index("game_id"))
    # The lookup key is canonical while the schedule keeps its era label:
    # an OAK-era row must find the LV-keyed quality aggregate.
    for c in ("home_team", "away_team"):
        sched[c] = sched[c].map(config.canonical_team)
    for metric, pos in zip(EPA_QUALITY_METRICS, EPA_QB_POSITIONS):
        sub = agg.loc[agg["position"] == pos, ["game_id", "team", "epa_q"]]
        keyed = (sub.assign(game_id=sub["game_id"].astype(str))
                 .set_index(["game_id", "team"])["epa_q"])
        for side, team_col in (("home", "home_team"), ("away", "away_team")):
            idx = pd.MultiIndex.from_arrays(
                [gids.to_numpy(), sched["home_team"].reindex(gids).to_numpy()
                 if side == "home"
                 else sched["away_team"].reindex(gids).to_numpy()])
            sides[f"{metric}_{side}"] = pd.to_numeric(
                keyed.reindex(idx), errors="coerce").to_numpy(dtype=float)
    for metric in EPA_QUALITY_METRICS:
        sides[f"{metric}_diff"] = sides[f"{metric}_home"] - sides[f"{metric}_away"]
    return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# Weekly-report injury-share family (2026-09-27 Tier B promotion)
# ---------------------------------------------------------------------------
# (pace-projection + pace-scaled EPA live above, next to _attach_epa_quality_features)
# The served contract's injury availability signal: for each unit (ol, def)
# it reads THIS week's own team report and prices every Out / Injured
# Reserve / Doubtful row with the player's own recent unit-snap share, all
# strictly before the target week. Three definitions:
#
#   inj_<unit>_out_<rep>      count of Out/IR/Doubtful report rows
#   <unit>_snaps_lost_share   SUM of the flagged players' mean unit-snap
#                             share over HIS OWN last 8 active games
#                             (cross-team, as-of strictly before the flag
#                             week; no prior history -> 0.0, never NaN)
#   <unit>_key_out_<rep>      1 if any flagged player's mean share >= 0.60
#
# PIT rule (REPORT CYCLE): a (season, week, team) report row is pre-kickoff
# information for that team-week's game by league rule. The strict-PIT
# loader fails closed on the missing date_modified of the 2025/2026 sources,
# which would zero the family exactly where a slate needs it; the report-
# cycle join replicates the strict-PIT loader's own (team, season, week)
# join and agrees with it on >= 99% of 2016-2024 rows (pinned in
# test_production). No date guessing: a row applies only to its own
# (team, season, week) game.
INJURY_SHARE_UNIT_POSITIONS = {
    "ol": ("T", "G", "C"),
    "def": ("LB", "CB", "S", "DE", "DT", "NT", "ILB", "OLB", "MLB",
            "DB", "SAF", "SS", "FS", "DL", "EDGE"),
}
INJURY_SHARE_SNAP_PCT = {"ol": "offense_pct", "def": "defense_pct"}
INJURY_SHARE_HISTORY_WINDOW = 8   # player's last 8 ACTIVE games, cross-team
INJURY_SHARE_KEY_THRESHOLD = 0.60
# Match the named designation tokens only (plus Injured Reserve), the same
# classifier as ingestion.injury_availability_weight.
INJURY_SHARE_OUT_TOKENS = frozenset({"out", "ir", "doubtful"})

INJURY_SHARE_COLS = [
    f"{name}_{rep}"
    for base in INJURY_SHARE_UNIT_POSITIONS
    for name in (f"inj_{base}_out", f"{base}_snaps_lost_share",
                 f"{base}_key_out")
    for rep in ("home", "away", "diff")
]


def _injured_report_status(status: object) -> bool:
    """True for the Out / IR (incl. Injured Reserve) / Doubtful spellings."""
    if status is None or (isinstance(status, float) and status != status):
        return False
    tokens = re.findall(r"[a-z]+", str(status).strip().lower())
    injured_reserve = any(tokens[i:i + 2] == ["injured", "reserve"]
                          for i in range(len(tokens) - 1))
    return bool(set(tokens) & INJURY_SHARE_OUT_TOKENS) or injured_reserve


def _normalize_player_id(value) -> str | None:
    """Canonical player id, or None for the several null spellings."""
    if value is None:
        return None
    try:
        if value != value:  # NaN
            return None
    except TypeError:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>", "null"}:
        return None
    return text


def injury_share_table(snaps: pd.DataFrame | None,
                       weekly_injuries: pd.DataFrame | None,
                       crosswalk: pd.DataFrame | None,
                       roster_unavailable: pd.DataFrame | None = None,
                       weekly_rosters: pd.DataFrame | None = None
                       ) -> pd.DataFrame:
    """Per (team, game) injury-share aggregates, or an empty frame.

    Inputs are the raw snap-count cache rows (needs pfr_player_id), the raw
    weekly report rows and the GSIS->PFR crosswalk. Degrades to empty when
    pricing inputs are missing, so the served columns go NaN (unknown) in
    _attach_injury_share_features — a source outage never reads as a
    measured zero.

    2026-10-08 coverage audit, HIGH finding ("availability must distinguish
    current evidence, carry, and no source"): the table also carries ONE
    row for every team-week a feed actually SPOKE for — the raw weekly
    report has rows (``ev_report``), the roster snapshot / unavailable
    table has rows (``ev_roster``, same-week and one-week carry), or a
    priced flag row exists (``ev_flag``) — with measured-zero metrics when
    no player is flagged. A team-game with no row at all therefore means
    "no source spoke" and serves NaN downstream instead of a fabricated
    healthy zero (the audit's Week 7 case: two team-games, no report,
    no roster, no carry, yet 18 representations served as 0.0).
    """
    empty = pd.DataFrame(
        columns=["season", "week", "team"]
        + [f"inj_{u}_out" for u in INJURY_SHARE_UNIT_POSITIONS]
        + [f"{u}_snaps_lost_share" for u in INJURY_SHARE_UNIT_POSITIONS]
        + [f"{u}_key_out" for u in INJURY_SHARE_UNIT_POSITIONS]
        + ["ev_report", "ev_roster", "ev_flag"])
    metric_cols = [c for c in empty.columns
                   if c not in ("season", "week", "team")
                   and not c.startswith("ev_")]

    # ---- Presence: which team-weeks do the feeds actually speak for? ----
    def _presence(frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if (frame is None or not len(frame) or "team" not in frame.columns
                or not {"season", "week"} <= set(frame.columns)):
            return None
        k = frame[["season", "week", "team"]].copy()
        k["season"] = pd.to_numeric(k["season"], errors="coerce")
        k["week"] = pd.to_numeric(k["week"], errors="coerce")
        k["team"] = (k["team"].astype("string").str.strip().str.upper()
                     .map(config.canonical_team))
        k = k.dropna(subset=["season", "week", "team"])
        if k.empty:
            return None
        k["team"] = k["team"].astype(str)
        return k.drop_duplicates()

    _pres: list[pd.DataFrame] = []
    for _frame, _col in ((weekly_injuries, "ev_report"),
                         (weekly_rosters, "ev_roster"),
                         (roster_unavailable, "ev_roster")):
        _k = _presence(_frame)
        if _k is not None:
            _pres.append(_k.assign(**{_col: 1.0}))
    evidence: pd.DataFrame | None = None
    if _pres:
        evidence = (pd.concat(_pres, ignore_index=True)
                    .groupby(["season", "week", "team"], as_index=False)
                    .max())
        for _c in ("ev_report", "ev_roster", "ev_flag"):
            if _c not in evidence.columns:
                evidence[_c] = 0.0
            else:
                evidence[_c] = evidence[_c].fillna(0.0)

    def _finalize(res: pd.DataFrame) -> pd.DataFrame:
        """Priced flag weeks ∪ feed-evidence team-weeks, one row per key."""
        if not res.empty:
            res = res.assign(ev_report=0.0, ev_roster=0.0, ev_flag=1.0)
        if evidence is None or evidence.empty:
            base = res
        elif res.empty:
            base = evidence
        else:
            base = pd.concat([res, evidence], ignore_index=True, sort=False)
        if base is None or base.empty:
            return empty
        base = base.groupby(["season", "week", "team"], as_index=False).max()
        for c in metric_cols:
            base[c] = pd.to_numeric(base[c], errors="coerce").fillna(0.0)
        for c in ("ev_report", "ev_roster", "ev_flag"):
            base[c] = pd.to_numeric(base[c], errors="coerce").fillna(0.0)
        return base[list(empty.columns)]

    if (snaps is None or snaps.empty
            or weekly_injuries is None or weekly_injuries.empty
            or crosswalk is None or crosswalk.empty
            or not {"gsis_id", "pfr_id"} <= set(crosswalk.columns)):
        # Pricing inputs down: the family is UNKNOWN (empty table -> NaN
        # sides), never a fabricated healthy zero. Evidence presence is
        # deliberately not enough to claim a measured value here.
        return empty

    s = snaps.copy()
    s["season"] = pd.to_numeric(s["season"], errors="coerce")
    s["week"] = pd.to_numeric(s["week"], errors="coerce")
    s["team"] = s["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
    s["position"] = s["position"].astype("string").str.strip().str.upper()
    s = s.dropna(subset=["pfr_player_id", "season", "week"])
    s = s[~s["pfr_player_id"].isin(["", "nan", "none", "<na>", "null"])]
    # merge_asof requires EXACT key dtypes on both sides; parquet-backed
    # frames arrive with pandas StringDtype while dict-built frames carry
    # object, so normalize to plain object before any asof join.
    s["pfr_player_id"] = s["pfr_player_id"].astype(object)

    inj = weekly_injuries.copy()
    inj["season"] = pd.to_numeric(inj["season"], errors="coerce")
    inj["week"] = pd.to_numeric(inj["week"], errors="coerce")
    inj["team"] = inj["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
    inj["player_id"] = inj["gsis_id"].map(_normalize_player_id)
    inj = inj.dropna(subset=["player_id", "team", "season", "week"])
    inj = inj[inj["report_status"].map(_injured_report_status)]
    # The roster overlay widens the flagged set with snapshot-frozen
    # absences the report never carries (Reserve/Injured, inactive, cut).
    # Expressed in the narrow report shape, the roster rows reuse the
    # identical unit-attribution and share-pricing machinery below;
    # min(report, roster) is additive — the flag set only grows.
    if roster_unavailable is not None and not roster_unavailable.empty:
        ro = roster_unavailable.copy()
        ro["season"] = pd.to_numeric(ro["season"], errors="coerce")
        ro["week"] = pd.to_numeric(ro["week"], errors="coerce")
        ro["team"] = ro["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
        ro["player_id"] = ro["player_id"].astype("string").str.strip()
        ro = ro.dropna(subset=["season", "week", "team", "player_id"])
        ro = ro[ro["team"].ne("")]
        # Union semantics, NOT a bag union: a player Out on the report is
        # almost always also INA on the roster snapshot (measured 1499 of
        # 1502 2025 report rows overlapping), so a raw concat double-counts
        # every intersection player in inj_<unit>_out and doubles his share
        # in <unit>_snaps_lost_share. Dedup on the flag key so each player
        # is priced once; share comes from the SAME prior-snap history
        # either way, so the union row is information-identical.
        inj = pd.concat([
            inj,
            pd.DataFrame({"gsis_id": ro["player_id"],
                          "player_id": ro["player_id"],
                          "season": ro["season"],
                          "team": ro["team"],
                          "week": ro["week"],
                          "report_status": "Out"}),
        ], ignore_index=True, sort=False)
        inj = inj.drop_duplicates(["season", "week", "team", "player_id"],
                                  keep="first")
    if inj.empty:
        # No priced flags — team-weeks the feeds still spoke for are
        # measured zeros (evidence rows), not unknowns.
        return _finalize(pd.DataFrame(columns=metric_cols))
    xw = crosswalk[["gsis_id", "pfr_id"]].dropna(how="any").drop_duplicates(
        "gsis_id", keep="first")
    inj["pfr_id"] = inj["player_id"].map(
        xw.set_index("gsis_id")["pfr_id"].to_dict())
    inj = inj.dropna(subset=["pfr_id"])
    if inj.empty:
        return _finalize(pd.DataFrame(columns=metric_cols))
    inj["pfr_id"] = inj["pfr_id"].astype(object)  # asof key dtype parity
    # Report-cycle ordinal (season*30 + week; nflverse weeks never reach 30):
    # one sortable key for the asof join below. Both sides are cast int64 so
    # merge_asof sees one dtype.
    inj = inj[inj["team"].ne("")]
    inj["ord"] = (inj["season"] * 30 + inj["week"]).astype("int64")
    s["ord"] = (s["season"] * 30 + s["week"]).astype("int64")
    inj = inj.sort_values("ord", kind="mergesort")

    # Unit attribution: a report row belongs to the unit of the player's
    # most recent PRIOR active snap (the snap feed is the only position
    # source; the report feed carries none). A player with no prior active
    # snap has no attributable unit and prices 0.0 in both.
    _active = s[pd.to_numeric(s["offense_snaps"], errors="coerce").fillna(0).gt(0)
                | pd.to_numeric(s["defense_snaps"], errors="coerce").fillna(0).gt(0)]
    _pos_asof = pd.merge_asof(
        inj,
        _active[["pfr_player_id", "ord", "position"]]
        .rename(columns={"pfr_player_id": "pfr_id"})
        .sort_values("ord", kind="mergesort"),
        on="ord", by="pfr_id", direction="backward",
        allow_exact_matches=False)
    inj["unit_position"] = pd.Series(
        _pos_asof["position"].to_numpy(), index=inj.index)

    agg_parts = []
    for unit, positions in INJURY_SHARE_UNIT_POSITIONS.items():
        pct_col = INJURY_SHARE_SNAP_PCT[unit]
        snaps_col = "offense_snaps" if unit == "ol" else "defense_snaps"
        hist = s[s["position"].isin(positions)].copy()
        hist[pct_col] = pd.to_numeric(hist[pct_col], errors="coerce")
        hist[snaps_col] = pd.to_numeric(hist[snaps_col], errors="coerce")
        # ACTIVE unit snaps only: share history is priced from games the
        # player actually took the field at this unit (probe-pinned rule 2;
        # the team-window alternative measures ~0% key_out — structurally
        # blind — which is why the window is cross-team).
        hist = hist[hist[snaps_col].gt(0) & hist[pct_col].notna()]
        hist = hist[["pfr_player_id", "ord", pct_col]].sort_values(
            ["pfr_player_id", "ord"], kind="mergesort")
        if hist.empty:
            hist = hist.assign(share=pd.Series(dtype=float))
        else:
            # Mean share over HIS OWN last 8 ACTIVE games, CROSS-TEAM (no
            # team key in the grouping), min_periods=1: the first active
            # game is already a usable prior, and no prior history at all
            # prices 0.0 below — never NaN (probe-pinned rule 1; measured
            # 100% team-game coverage this way).
            hist["share"] = (hist.groupby("pfr_player_id", sort=False)
                             [pct_col].transform(
                                 lambda x: x.rolling(
                                     INJURY_SHARE_HISTORY_WINDOW,
                                     min_periods=1).mean()))
        # ASOF STRICTLY BEFORE the flag week, cross-team: the flag week's
        # own game is excluded (it has not happened when the report cycle
        # runs). A player with no prior active game gets share 0.0.
        unit_inj = inj[inj["unit_position"].isin(positions)]
        priced = pd.merge_asof(
            unit_inj,
            hist.rename(columns={"pfr_player_id": "pfr_id"})
            .sort_values("ord", kind="mergesort"),
            on="ord", by="pfr_id", direction="backward",
            allow_exact_matches=False)
        priced["share"] = pd.to_numeric(priced["share"],
                                        errors="coerce").fillna(0.0)
        grp = (priced.groupby(["season", "week", "team"], as_index=False)
               .agg(out_cnt=("share", "size"),
                    snaps_lost=("share", "sum"),
                    max_share=("share", "max")))
        grp[f"inj_{unit}_out"] = grp["out_cnt"].astype(float)
        grp[f"{unit}_snaps_lost_share"] = grp["snaps_lost"].astype(float)
        grp[f"{unit}_key_out"] = grp["max_share"].ge(
            INJURY_SHARE_KEY_THRESHOLD).astype(float)
        agg_parts.append(grp[["season", "week", "team", f"inj_{unit}_out",
                              f"{unit}_snaps_lost_share",
                              f"{unit}_key_out"]])

    res = agg_parts[0]
    for extra in agg_parts[1:]:
        res = res.merge(extra, on=["season", "week", "team"], how="outer")
    for u in INJURY_SHARE_UNIT_POSITIONS:
        for c in (f"inj_{u}_out", f"{u}_snaps_lost_share", f"{u}_key_out"):
            res[c] = pd.to_numeric(res[c], errors="coerce").fillna(0.0)
    return _finalize(res[["season", "week", "team"]
                         + [f"inj_{u}_out" for u in INJURY_SHARE_UNIT_POSITIONS]
                         + [f"{u}_snaps_lost_share" for u in INJURY_SHARE_UNIT_POSITIONS]
                         + [f"{u}_key_out" for u in INJURY_SHARE_UNIT_POSITIONS]])


def _attach_injury_share_features(df: pd.DataFrame,
                                  table: pd.DataFrame | None,
                                  games: pd.DataFrame) -> pd.DataFrame:
    """Serve the injury-share family in ONE concat (home/away/diff).

    The table is keyed (season, week, team) — the report-cycle key — and is
    joined to each side of the SCHEDULE's team-games, so the current week's
    slate rows get THIS week's report values even though snap counts only
    cover settled games. The diff is home minus away.

    Unknown, not healthy-zero (2026-10-08 coverage audit, HIGH): the table
    only holds team-weeks some feed SPOKE for (report, roster snapshot,
    one-week carry, or a priced flag — see injury_share_table's ``ev_*``
    provenance). A side with no table row — no source at all — serves NaN,
    and the diff propagates it; a row present with no flags is the measured
    0.0 it has always been. An absent source previously zero-filled, so a
    week with no report/roster/carry support (the audit's Week 7 pair)
    read as "100% covered, zero injuries" — that fabrication is gone.
    """
    n = len(df)
    sides: dict[str, np.ndarray] = {}
    sched_ok = (games is not None
                and {"game_id", "home_team", "away_team"}.issubset(
                    set(games.columns)))
    if not sched_ok or table is None or table.empty:
        for col in INJURY_SHARE_COLS:
            sides[col] = np.full(n, np.nan, dtype=float)
        return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)

    gids = df["game_id"].astype(str)
    g = (games[["game_id", "season", "week", "home_team", "away_team"]]
         .copy())
    g["game_id"] = g["game_id"].astype(str)
    g["season"] = pd.to_numeric(g["season"], errors="coerce")
    g["week"] = pd.to_numeric(g["week"], errors="coerce")
    for c in ("home_team", "away_team"):
        g[c] = g[c].astype("string").str.strip().str.upper().map(config.canonical_team)
    g = g.dropna(subset=["season", "week"])
    keyed = table.copy()
    for c in ("season", "week"):
        keyed[c] = pd.to_numeric(keyed[c], errors="coerce")
    keyed["team"] = keyed["team"].astype("string").str.strip().str.upper().map(config.canonical_team)
    keyed = keyed.dropna(subset=["season", "week"])
    for col in INJURY_SHARE_COLS:
        base = col.rsplit("_", 1)[0]
        if base not in keyed.columns:
            keyed[base] = 0.0
    # Presence (a table row exists for this side's team-game) is
    # base-independent: resolve it once per side, then every metric reads
    # it. No row = no source spoke = UNKNOWN (NaN), not 0.0.
    presence: dict[str, np.ndarray] = {}
    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        side_team = (g[["game_id", "season", "week", team_col]]
                     .rename(columns={team_col: "team"})
                     .drop_duplicates("game_id"))
        probe = side_team.merge(
            keyed, on=["season", "week", "team"], how="left",
            indicator="_src")
        have = pd.Series(
            (probe["_src"] == "both").to_numpy(dtype=float),
            index=probe["game_id"].to_numpy()).reindex(gids.to_numpy())
        presence[side] = have.fillna(0.0).to_numpy(dtype=float) > 0
    _unsupported = int((~presence["home"]).sum()
                       + (~presence["away"]).sum())
    for col in INJURY_SHARE_COLS:
        base = col.rsplit("_", 1)[0]
        for side, team_col in (("home", "home_team"), ("away", "away_team")):
            side_team = (g[["game_id", "season", "week", team_col]]
                         .rename(columns={team_col: "team"})
                         .drop_duplicates("game_id"))
            joined = side_team.merge(
                keyed, on=["season", "week", "team"], how="left")
            m = (joined.set_index("game_id")[base].reindex(gids))
            values = pd.to_numeric(m, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            sides[f"{base}_{side}"] = np.where(presence[side], values, np.nan)
        sides[col] = sides[f"{base}_home"] - sides[f"{base}_away"]
    if _unsupported:
        logger.info(
            "injury-share: %d team-game sides have no report/roster/carry "
            "evidence and serve NaN (unknown, not healthy-zero)",
            _unsupported)
    return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------
def _attach_score_ratings(
        df: pd.DataFrame,
        source: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach the adopted causal NFL offence/defence/net scoring block.

    ``source`` is the full settled feature timeline when ``df`` is a slate
    subset: the panel is fitted once on history plus the pending rows (whose
    scores are NaN and therefore never enter a fit), then mapped to ``df`` by
    game id.  The fit is causal by construction (each anchor trains strictly
    before itself), so passing the combined frame is safe.
    """
    fit_source = df if source is None else source
    if not len(fit_source):
        for column in _score_ratings.SCORE_RATING_COLS:
            df[column] = np.nan
        return df
    panel = _score_ratings.build_causal_panel(
        fit_source,
        alpha=_score_ratings.ALPHA,
        half_life_days=_score_ratings.HALF_LIFE_DAYS,
        min_train_games=_score_ratings.MIN_TRAIN_GAMES,
        blocks=_score_ratings.DESIGN_BLOCKS,
    )
    gids = fit_source["game_id"].astype(str).to_numpy()
    for column in _score_ratings.SCORE_RATING_COLS:
        values = panel[column].to_numpy() if len(panel) else np.nan
        if fit_source is df:
            df[column] = values
        else:
            df[column] = df["game_id"].astype(str).map(
                dict(zip(gids, values)))
    coverage = {c: float(df[c].notna().mean())
                for c in _score_ratings.SCORE_RATING_COLS}
    logger.info(
        "NFL score ratings: %d causal fits, %d teams, coverage %s",
        panel.attrs.get("fits", 0), panel.attrs.get("teams", 0),
        ", ".join(f"{c} {v:.1%}" for c, v in coverage.items()))
    return df


def build_game_features(games: pd.DataFrame,
                        pbp: pd.DataFrame | None = None,
                        ps: pd.DataFrame | None = None,
                        ngs: pd.DataFrame | None = None,
                        snaps: pd.DataFrame | None = None,
                        ftn: pd.DataFrame | None = None,
                        weather: pd.DataFrame | None = None,
                        injuries: pd.DataFrame | None = None,
                        weekly_injuries: pd.DataFrame | None = None,
                        crosswalk: pd.DataFrame | None = None,
                        roster_unavailable: pd.DataFrame | None = None,
                        weekly_rosters: pd.DataFrame | None = None,
                        redistribute_phase1: bool = True,
                        phase1_caps: dict | None = None,
                        phase1_alpha: dict | None = None,
                        spill_matrix: dict | None = None
                        ) -> pd.DataFrame:
    """Point-in-time feature frame for DECIDED games (one row per game).

    ``games`` must include the warmup timeline (2018+) so early games carry
    real priors; every trailing value is shifted strictly prior. ``ps``/
    ``ngs`` is an optional skill source; ``weather`` is a
    provenance-complete hourly Open-Meteo PIT table.    ``injuries`` is the
    strictly-PIT designation table from ingestion.load_injuries_pit; a
    PIT Out/IR/Doubtful report published strictly before kickoff, a weekly-
    report Out/IR/Doubtful row for the player's own team-week (the report-
    cycle channel that covers 2025/2026), or a roster-snapshot unavailability
    removes the player from the target-game projected lineup. Historical
    player-game EPA is calculated independently and is retained.

    Absent or inadmissible sources degrade their features to NaN per the
    missing-value policy. Returns the served diff features + the per-side
    values the tree view needs.
    """
    ev = compute_elo(team_events(games))
    agg = pbp_team_agg(pbp)
    ladder = team_stats_ladder(
        ev, agg,
        extra_per_game={"ps": player_stats_team_agg(ps),
                        "ngs": _align_ngs_super_bowl_weeks(ngs_team_agg(ngs), games),
                        "ftn": ftn_team_agg(ftn, pbp=pbp),
                        "sc": snap_counts_team_agg(snaps)})

    # Strip unproven schedule/legacy weather payload. Values are attached only
    # from the separately validated hourly Open-Meteo PIT provider below.
    untrusted_weather = {"temp", "wind", "temp_f", "wind_mph",
                         "is_precip", "is_snow"}
    df = games.drop(columns=[c for c in untrusted_weather
                             if c in games.columns]).copy().reset_index(drop=True)
    gids = df["game_id"]
    df["is_home"] = 1.0
    df["elo_diff"] = _home_minus_away(ladder, gids, "elo_entering")
    df["win_pct_diff"] = _home_minus_away(ladder, gids, "win_pct")
    df["rest_days_diff"] = _home_minus_away(ladder, gids, "rest_days")
    df["ewm_net_pts_diff"] = _home_minus_away(ladder, gids, "ewm_net_pts")
    df["ewm_ypp_diff"] = _home_minus_away(ladder, gids, "ewm_ypp")
    df["pace_plays_min_diff"] = _home_minus_away(ladder, gids, "pace_plays_min")
    df["rest_short_diff"] = _home_minus_away(ladder, gids, "short_rest")
    df = _attach_pbp_candidate_features(df, ladder, gids)
    if "div_game" in df.columns:
        df["div_game"] = pd.to_numeric(df["div_game"], errors="coerce")
    else:
        df["div_game"] = np.nan
    df["is_dome_home"] = _is_dome_home(df)
    df = _attach_static_team_facts(
        df, venue_timeline=games, weather=weather)

    # per-side values for the tree view (raw home/away representations)
    for side_col, lad_col in (("elo_home", "elo_entering"), ("elo_away", "elo_entering"),
                              ("win_pct_home", "win_pct"), ("win_pct_away", "win_pct"),
                              ("ewm_net_pts_home", "ewm_net_pts"),
                              ("ewm_net_pts_away", "ewm_net_pts"),
                              ("ewm_ypp_home", "ewm_ypp"), ("ewm_ypp_away", "ewm_ypp"),
                              ("rest_days_home", "rest_days"), ("rest_days_away", "rest_days"),
                              ("rest_short_home", "short_rest"),
                              ("rest_short_away", "short_rest"),
                              ("pace_plays_min_home", "pace_plays_min"),
                              ("pace_plays_min_away", "pace_plays_min")):
        home_v, away_v = _per_side(ladder, gids, lad_col)
        df[side_col] = home_v if side_col.endswith("home") else away_v

    # Standalone expected-game pace (OT-stripped regulation plays). Runs on
    # the same strictly-prior ladder as every other trailing column, before
    # the EPA attach so the scaled legs can read s_game.
    df = _attach_plays_projection(df, ladder, games)
    df = _attach_record_fields(df, ev)
    if redistribute_phase1 and phase1_alpha is None:
        phase1_alpha = dict(PHASE1_ALPHA_ADOPTED)
    df = _attach_epa_quality_features(
        df, _epa_quality_agg(games, pbp, ps, injuries, roster_unavailable,
                             weekly_injuries, redistribute_phase1,
                             phase1_caps, phase1_alpha, spill_matrix),
        games)
    # Pace EPA legs (scaled in place over the unscaled intermediates).
    df = _attach_epa_pace_scaled(df)
    # Projected-lineup DVOA (challenger): same pool as EPA, defense-adjusted
    # rates; scaled in place under the clean names, reading s_game above.
    df = _attach_dvoa_quality_features(
        df, _dvoa_quality_agg(games, pbp, ps, injuries, roster_unavailable,
                              weekly_injuries, redistribute_phase1,
                              phase1_caps, phase1_alpha, spill_matrix),
        games)
    df = _attach_dvoa_scaled(df)
    # Projected-lineup yardage: same pool as EPA, yardage rates; scaled in
    # place over the unscaled intermediates, reading s_game above.
    df = _attach_yds_features(
        df, _yds_quality_agg(games, pbp, ps, injuries, roster_unavailable,
                             weekly_injuries, redistribute_phase1,
                             phase1_caps, phase1_alpha, spill_matrix),
        games)
    df = _attach_yds_scaled(df)
    df = _drop_pace_intermediates(df)
    df = _attach_injury_share_features(
        df, injury_share_table(snaps, weekly_injuries, crosswalk,
                               roster_unavailable, weekly_rosters), games)
    # Adopted strength block (2026-11-24): fitted opponent-adjusted team
    # offence/defence.  Attached after every context/score column it reads
    # exists; the fit itself is strictly prior, so this is safe here.
    df = _attach_score_ratings(df)

    # targets (kept beside features for OOF assembly; never model inputs)
    df["margin"] = df["home_score"].astype(float) - df["away_score"].astype(float)
    df["total"] = df["home_score"].astype(float) + df["away_score"].astype(float)
    # Tie / push policy (2026-10-08 coverage audit, medium finding — the
    # policy, stated): ``home_win`` is the UNCONDITIONAL probability of a
    # decisive home win — ties label 0 (a tie is simply not a home win),
    # and the served complement ``p_away_win = 1 - p_home_win`` lives in
    # the SAME decisive-win space: neither side can "win" a tie, and the
    # residual tie mass is reported separately rather than smuggled into
    # the complement. Every consumer — training loss, OOF scoring,
    # calibration, board accuracy (a tie scores as a miss for BOTH picks)
    # — is evaluated in this one space; no consumer conditions on "no
    # tie" while another is unconditional. Elo's ``team_win`` (0.5 on a
    # tie, see team_events) is a different quantity: the expected-score
    # update space of the rating, never the served target.
    df["home_win"] = (df["margin"] > 0).astype(float)
    return df


def build_slate_features(schedule: pd.DataFrame,
                         pbp: pd.DataFrame | None,
                         ps: pd.DataFrame | None = None,
                         ngs: pd.DataFrame | None = None,
                         snaps: pd.DataFrame | None = None,
                         ftn: pd.DataFrame | None = None,
                         weather: pd.DataFrame | None = None,
                         injuries: pd.DataFrame | None = None,
                         weekly_injuries: pd.DataFrame | None = None,
                         crosswalk: pd.DataFrame | None = None,
                         roster_unavailable: pd.DataFrame | None = None,
                         weekly_rosters: pd.DataFrame | None = None,
                         history_features: pd.DataFrame | None = None,
                         serve_from=None,
                         redistribute_phase1: bool = True,
                         phase1_caps: dict | None = None,
                         phase1_alpha: dict | None = None,
                         spill_matrix: dict | None = None) -> pd.DataFrame:
    """Point-in-time feature frame for SCHEDULED (undecided) games.

    The ladder spans the full schedule timeline. A pending row's trailing
    values come only from its own strictly-prior rows; settled rows after it
    cannot leak backward (same shift(1) discipline, monotonicity asserted).
    Player EPA candidates use only prior calendar dates (conservative for
    overlapping kickoffs), and injury status is accepted only from the
    strict-PIT injury loader. ``weather`` follows the same boundary as decided
    games: forecasts and provenance must both be pre-kickoff.

    PENDING KEYING: ``serve_from`` (the run's ET date, passed by the
    pipeline) keys the serving horizon by DATE — MLB parity — instead of by
    score presence. The old both-scores-missing rule silently DROPPED every
    game that started earlier today and already carried a result (the
    2026-09-27 "Today's Games removes games that started earlier today"
    complaint): the slate shrank to the not-yet-finished games and the board
    lost them for good. With the horizon keyed by date, a same-day game's
    card serves its FROZEN PRE-GAME price (the point-in-time ladder prices
    it from strictly pre-kickoff data no matter when the run executes) with
    a truthful status/score. The PIT ladder still cannot leak: a scored row
    is target-like only for rows STRICTLY AFTER it, and the target's own
    trailing features come from its strictly-prior rows either way.
    """
    sched = schedule.copy()
    for c in ("home_score", "away_score"):
        if c in sched.columns:
            sched[c] = pd.to_numeric(sched[c], errors="coerce")
    undecided = sched["home_score"].isna() | sched["away_score"].isna()
    if serve_from is not None:
        gd = pd.to_datetime(sched["gameday"], errors="coerce")
        pending = sched[undecided | (gd >= pd.Timestamp(serve_from))]
    else:
        pending = sched[undecided]
    if pending.empty:
        return pd.DataFrame()

    # Build one chronological event ladder from the entire schedule. Elo skips
    # unsettled rows, and every trailing series shift(1)s, so a target pending
    # game cannot inherit a later decided outcome merely because that outcome
    # was present in the same schedule object.
    combined = compute_elo(team_events(sched))
    agg = pbp_team_agg(pbp)
    ladder = team_stats_ladder(
        combined, agg,
        extra_per_game={"ps": player_stats_team_agg(ps),
                        "ngs": _align_ngs_super_bowl_weeks(ngs_team_agg(ngs), sched),
                        "ftn": ftn_team_agg(ftn, pbp=pbp),
                        "sc": snap_counts_team_agg(snaps)})

    untrusted_weather = {"temp", "wind", "temp_f", "wind_mph",
                         "is_precip", "is_snow"}
    df = pending.drop(columns=[c for c in untrusted_weather
                               if c in pending.columns]).copy().reset_index(drop=True)
    # market-independence: drop any odds columns at the boundary
    for _m in ("spread_line", "total_line", "home_moneyline", "away_moneyline",
               "over_odds", "under_odds", "away_spread_odds", "home_spread_odds"):
        if _m in df.columns:
            df = df.drop(columns=_m)

    gids = df["game_id"]
    df["is_home"] = 1.0
    df["elo_diff"] = _home_minus_away(ladder, gids, "elo_entering")
    df["win_pct_diff"] = _home_minus_away(ladder, gids, "win_pct")
    df["rest_days_diff"] = _home_minus_away(ladder, gids, "rest_days")
    df["ewm_net_pts_diff"] = _home_minus_away(ladder, gids, "ewm_net_pts")
    df["ewm_ypp_diff"] = _home_minus_away(ladder, gids, "ewm_ypp")
    df["pace_plays_min_diff"] = _home_minus_away(ladder, gids, "pace_plays_min")
    df["rest_short_diff"] = _home_minus_away(ladder, gids, "short_rest")
    df = _attach_pbp_candidate_features(df, ladder, gids)
    if "div_game" in df.columns:
        df["div_game"] = pd.to_numeric(df["div_game"], errors="coerce")
    else:
        df["div_game"] = np.nan
    df["is_dome_home"] = _is_dome_home(df)
    df = _attach_static_team_facts(
        df, venue_timeline=sched, weather=weather)

    for side_col, lad_col in (("elo_home", "elo_entering"), ("elo_away", "elo_entering"),
                              ("win_pct_home", "win_pct"), ("win_pct_away", "win_pct"),
                              ("ewm_net_pts_home", "ewm_net_pts"),
                              ("ewm_net_pts_away", "ewm_net_pts"),
                              ("ewm_ypp_home", "ewm_ypp"), ("ewm_ypp_away", "ewm_ypp"),
                              ("rest_days_home", "rest_days"), ("rest_days_away", "rest_days"),
                              ("rest_short_home", "short_rest"),
                              ("rest_short_away", "short_rest"),
                              ("pace_plays_min_home", "pace_plays_min"),
                              ("pace_plays_min_away", "pace_plays_min")):
        home_v, away_v = _per_side(ladder, gids, lad_col)
        df[side_col] = home_v if side_col.endswith("home") else away_v

    df = _attach_plays_projection(df, ladder, sched)
    df = _attach_record_fields(df, combined)
    if redistribute_phase1 and phase1_alpha is None:
        phase1_alpha = dict(PHASE1_ALPHA_ADOPTED)
    df = _attach_epa_quality_features(
        df, _epa_quality_agg(sched, pbp, ps, injuries, roster_unavailable,
                             weekly_injuries, redistribute_phase1,
                             phase1_caps, phase1_alpha, spill_matrix),
        sched)
    df = _attach_epa_pace_scaled(df)
    df = _attach_dvoa_quality_features(
        df, _dvoa_quality_agg(sched, pbp, ps, injuries, roster_unavailable,
                              weekly_injuries, redistribute_phase1,
                              phase1_caps, phase1_alpha, spill_matrix),
        sched)
    df = _attach_dvoa_scaled(df)
    df = _attach_yds_features(
        df, _yds_quality_agg(sched, pbp, ps, injuries, roster_unavailable,
                             weekly_injuries, redistribute_phase1,
                             phase1_caps, phase1_alpha, spill_matrix),
        sched)
    df = _attach_yds_scaled(df)
    df = _drop_pace_intermediates(df)
    df = _attach_injury_share_features(
        df, injury_share_table(snaps, weekly_injuries, crosswalk,
                               roster_unavailable, weekly_rosters), sched)
    # Adopted strength block: fit on the settled feature timeline plus the
    # pending rows (which have NaN targets), then map back to the slate.
    if history_features is not None and len(history_features):
        source = pd.concat([history_features, df], ignore_index=True,
                           sort=False)
        df = _attach_score_ratings(df, source=source)
    else:
        df = _attach_score_ratings(df)
    return df


# ---------------------------------------------------------------------------
# Model-family feature views (deterministic ordering + dimensionality)
# ---------------------------------------------------------------------------
def linear_feature_columns(active: list[str] | None = None) -> list[str]:
    """Diff/anchor projection of the contract (linear + MLP member view).

    Routing RULE, not a second list: the linear family never sees the raw
    per-side levels (config.RAW_PER_SIDE_COLS); those exist for the tree
    members, which consume the whole contract.  All three rating diffs are
    served: the net blends the scoring components with the causal win channel
    and the pre-kickoff Elo prior, so ``off + def != net`` and the three
    columns are not collinear.
    """
    cols = config.active_moneyline_feature_cols() if active is None else list(active)
    return [c for c in cols if c not in config.TREE_ONLY_COLS]


def linear_view(df: pd.DataFrame) -> pd.DataFrame:
    """Linear/MLP matrix: pure projection of the active contract (diff view)."""
    cols = [c for c in linear_feature_columns() if c in df.columns]
    out = df.reindex(columns=cols).astype(float)
    return out


def team_category_ids(df: pd.DataFrame) -> pd.DataFrame:
    """The config.TREE_CATEGORICAL_COLS pair from home/away abbreviations.

    Stable integer IDs (config.NFL_TEAM_ID) with the reserved UNK_TEAM_ID
    slot for historical/abandoned/international/missing labels — never a
    silent alias of a real team. Tree-family context ONLY: never in
    MONEYLINE_FEATURE_COLS, never seen by the linear/MLP family.
    """
    out = pd.DataFrame(index=df.index)
    if "home_team" in df.columns:
        out["home_team_id"] = df["home_team"].map(config.team_category_id).astype("int64")
    else:
        out["home_team_id"] = config.UNK_TEAM_ID
    if "away_team" in df.columns:
        out["away_team_id"] = df["away_team"].map(config.team_category_id).astype("int64")
    else:
        out["away_team_id"] = config.UNK_TEAM_ID
    return out


def tree_numeric_columns() -> list[str]:
    """The numeric part of the tree view (the served contract projection).

    The run-line/totals regressors slice to this: LightGBM Poisson regressors
    are plain numeric models, so their numeric matrix must stay purely
    numeric (MLB parity — ScoreRegressor-equivalents there consume the
    numeric matrix, not the categorical context).
    """
    return [c for c in config.active_moneyline_feature_cols()]


def tree_view(df: pd.DataFrame) -> pd.DataFrame:
    """Tree-family matrix: the served contract + the team-ID categorical pair.

    The numeric block comes from config.MONEYLINE_FEATURE_COLS (the one
    master list — no column is synthesized here). The categorical pair is
    APPENDED after it for the tree members only, exactly like MLB's adopted
    TREE_CATEGORICAL_COLS routing: the linear/MLP family (linear_view) never
    receives these, and no view emits a duplicate. Diffs, raw per-side
    levels and the anchor all come from the master list, so the matrix is
    unique and drift-free by construction.
    """
    cols = [c for c in config.active_moneyline_feature_cols() if c in df.columns]
    out = df.reindex(columns=cols).astype(float)
    cats = team_category_ids(df)
    for c in config.TREE_CATEGORICAL_COLS:
        if c not in out.columns:
            out[c] = cats[c]
    return out


def moneyline_tree_view(df: pd.DataFrame) -> pd.DataFrame:
    """XGBoost moneyline matrix: the tree view, raw-side only under B.

    Scenario B (``config.MONEYLINE_TREE_SIDES_ONLY``, adopted 2026-12-14)
    drops every ``*_diff`` column whose ``_home`` and ``_away`` halves are
    both in the ACTIVE contract, so XGBoost reads the raw per-side
    representation instead of the same information as a home−away duplicate.
    Diffs with no side twin (``net_rating_diff`` here) stay, and the team-ID
    categorical pair stays: this is a numeric-column filter, not a new view.

    Scenario E (2026-12-16) gives LightGBM the full ``tree_view``; this
    function remains the XGBoost moneyline view. The filter reads the active
    contract at CALL time, so an adopted RFE subset is honoured.
    ``tree_view`` itself is deliberately unchanged — the run-line/distribution
    models were not retuned and keep the full view.
    """
    out = tree_view(df)
    if not getattr(config, "MONEYLINE_TREE_SIDES_ONLY", False):
        return out
    active = set(config.active_moneyline_feature_cols())
    drop = [c for c in out.columns
            if c.endswith("_diff")
            and f"{c[:-5]}_home" in active and f"{c[:-5]}_away" in active]
    return out.drop(columns=drop) if drop else out


def feature_coverage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage + missingness diagnostics per served feature."""
    rows = []
    for f in config.active_moneyline_feature_cols():
        if f not in df.columns:
            rows.append({"feature": f, "n_games": len(df),
                         "coverage_pct": 0.0, "mean": np.nan, "std": np.nan})
            continue
        v = pd.to_numeric(df[f], errors="coerce")
        rows.append({
            "feature": f, "n_games": int(len(df)),
            "coverage_pct": round(100.0 * float(v.notna().mean()), 2),
            "mean": float(v.mean()) if v.notna().any() else np.nan,
            "std": float(v.std()) if v.notna().sum() > 1 else np.nan,
        })
    return pd.DataFrame(rows)
