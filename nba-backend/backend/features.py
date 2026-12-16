"""Point-in-time NBA feature engine.

Every aggregate is built from rows strictly before its target game.  The
module accepts settled game/team/player-normalized frames and never consults a
future result while constructing a prior feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from backend import config
    from backend import nba_sources as sources
except ImportError:
    import config
    import nba_sources as sources

REQUIRED_GAME_COLS = [
    "game_id", "season", "gameday", "home_team", "away_team",
    "home_score", "away_score",
]

#: The columns the play-by-play rollup contributes to the ladder.
#:
#: This is an ALLOW-LIST, and that is the point. The rollup also re-counts the
#: box score's own columns - fga, fgm, fta, ftm, oreb, dreb, tov, pf - and those
#: counts are the cross-check, not the model's input: where they disagree the
#: box score wins, because it is a sum over player lines while the event stream
#: is a narration, and the residual differences are real (offensive rebounds
#: agree on 88 of 90 team-games, personal fouls on 60). Merging them anyway
#: would leave a noisier duplicate of every fact in the frame, one suffix away
#: from being read by a future change that does not know which one is which.
#:
#: So the rollup contributes only what an event stream knows and a box score
#: does not: where shots came from, which turnovers were live ball, how many
#: possessions ended in a foul with the shot made, and the quarter split.
#:
#: The rate denominators are on the list too, and they are the one deliberate
#: exception: a run with no team facts still needs ``fga`` to divide by. They
#: are merged with the event frame keeping the left (box-score) value on a
#: collision, so they are a fallback and not an override.
EVENT_ONLY_COLUMNS = (
    "rim_attempts", "mid_attempts", "corner_three_attempts",
    "live_turnovers", "shooting_fouls", "personal_fouls", "and_in",
    "shot_distance", "possessions",
    "q1_points", "q2_points", "q3_points", "q4_points", "ot_points",
)

#: Rate denominators, merged as a fallback when the box score has none.
EVENT_DENOMINATOR_COLUMNS = tuple(sorted(set(config.EVENT_RATE_DENOMINATORS.values())))

#: Numerator for each event rate. The denominators live in
#: ``config.EVENT_RATE_DENOMINATORS``; naming the numerators here keeps the two
#: halves of each ratio in the same place instead of spread across a config
#: module and the feature code that reads it.
_EVENT_RATE_NUMERATORS = {
    "three_rate": "fg3a",
    "rim_rate": "rim_attempts",
    "live_tov_rate": "live_turnovers",
    "and_in_rate": "and_in",
}


def team_events(games: pd.DataFrame) -> pd.DataFrame:
    """Explode game rows into one chronological row per team."""
    missing = [c for c in REQUIRED_GAME_COLS if c not in games.columns]
    if missing:
        raise ValueError(f"team_events missing columns: {missing}")
    dates = pd.to_datetime(games["gameday"], errors="coerce")
    common = {
        "game_id": games["game_id"].map(str),
        "season": games["season"],
        "gameday": dates,
        "game_type": games.get("game_type", pd.Series(config.GAME_TYPE_REG, index=games.index)),
    }
    home = pd.DataFrame({
        **common, "team": games["home_team"].astype(str),
        "opponent": games["away_team"].astype(str), "is_home": True,
        "for": pd.to_numeric(games["home_score"], errors="coerce"),
        "against": pd.to_numeric(games["away_score"], errors="coerce"),
    })
    away = pd.DataFrame({
        **common, "team": games["away_team"].astype(str),
        "opponent": games["home_team"].astype(str), "is_home": False,
        "for": pd.to_numeric(games["away_score"], errors="coerce"),
        "against": pd.to_numeric(games["home_score"], errors="coerce"),
    })
    ev = pd.concat([home, away], ignore_index=True)
    ev["net_from_team"] = ev["for"] - ev["against"]
    ev["team_win"] = np.select(
        [ev["for"] > ev["against"], ev["for"] < ev["against"]],
        [1.0, 0.0], default=np.nan,
    )
    return ev.sort_values(["gameday", "game_id", "team", "is_home"],
                          ascending=[True, True, True, False]).reset_index(drop=True)


def _elo_apply(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply Elo in game order and attach each team's entering rating.

    A game updates ratings only when both scores are known.  Rows from a
    scheduled slate never update the state, so later scheduled cards cannot
    inherit a result from another pending game.
    """
    ev = events.sort_values(["gameday", "game_id", "is_home"],
                            ascending=[True, True, False]).reset_index(drop=True)
    # Adopted 2026-10-18 (z=1.5 gate): per-game home margin, precomputed from
    # the home row so the itertuples loop never touches the "for" keyword
    # column. Unsettled games have no margin and keep the binary K.
    home_margin: dict[str, float] = {}
    if {"is_home", "for", "against"} <= set(ev.columns):
        _hm = ev[ev["is_home"].astype(bool)]
        for _g, _f, _a in zip(_hm["game_id"], _hm["for"], _hm["against"]):
            try:
                home_margin[str(_g)] = float(_f) - float(_a)
            except (TypeError, ValueError):
                continue
    ratings: dict[str, float] = {}
    entering: dict[tuple[str, str], float] = {}
    last_season: float | None = None
    for gid, grouped in ev.groupby("game_id", sort=False):
        rows = list(grouped.itertuples(index=False))
        if len(rows) < 2:
            continue
        home = next((r for r in rows if bool(getattr(r, "is_home", False))), rows[0])
        away = next((r for r in rows if not bool(getattr(r, "is_home", False))), rows[1])
        try:
            season = float(getattr(home, "season"))
        except (TypeError, ValueError):
            season = None
        if last_season is not None and season is not None and season != last_season:
            ratings = {t: r + config.ELO_REVERT_FACTOR * (config.ELO_PRIOR - r)
                       for t, r in ratings.items()}
        if season is not None:
            last_season = season
        ra = ratings.get(home.team, config.ELO_PRIOR)
        rb = ratings.get(away.team, config.ELO_PRIOR)
        exp_home = 1.0 / (1.0 + 10.0 ** ((rb - ra - config.ELO_HOME_ADV) / config.ELO_SCALE))
        exp_away = 1.0 - exp_home
        entering[(str(gid), str(home.team))] = ra
        entering[(str(gid), str(away.team))] = rb
        home_win, away_win = getattr(home, "team_win", np.nan), getattr(away, "team_win", np.nan)
        if pd.notna(home_win) and pd.notna(away_win):
            k = config.ELO_K
            if config.ELO_MARGIN_MULT:
                mov = home_margin.get(str(gid))
                if mov is not None and pd.notna(mov):
                    k = (config.ELO_K * ((abs(mov) + 3.0) ** 0.8)
                         / (7.5 + 0.006 * abs((ra + config.ELO_HOME_ADV) - rb)))
            ratings[home.team] = ra + k * (float(home_win) - exp_home)
            ratings[away.team] = rb + k * (float(away_win) - exp_away)
    ev["elo_entering"] = [entering.get((str(g), str(t)), config.ELO_PRIOR)
                          for g, t in zip(ev.game_id, ev.team)]
    return ev, ratings


def compute_elo(events: pd.DataFrame) -> pd.DataFrame:
    return _elo_apply(events)[0]


def _trailing(srt: pd.DataFrame, col: str, window: int) -> np.ndarray:
    if col not in srt:
        return np.full(len(srt), np.nan)
    settled = srt["for"].notna() & srt["against"].notna()
    post = (srt.loc[settled].groupby("team", sort=False)[col]
            .rolling(window, min_periods=1).mean()
            .reset_index(level=0, drop=True).reindex(srt.index))
    state = post.groupby(srt.team, sort=False).ffill()
    return state.groupby(srt.team, sort=False).shift(1).to_numpy(dtype=float)


def _ewm(srt: pd.DataFrame, col: str,
         halflife: float = config.EWM_HALFLIFE) -> np.ndarray:
    if col not in srt:
        return np.full(len(srt), np.nan)
    settled = srt["for"].notna() & srt["against"].notna()
    post = (srt.loc[settled].groupby("team", sort=False)[col]
            .ewm(halflife=halflife, min_periods=1, adjust=True).mean()
            .reset_index(level=0, drop=True).reindex(srt.index))
    state = post.groupby(srt.team, sort=False).ffill()
    return state.groupby(srt.team, sort=False).shift(1).to_numpy(dtype=float)


def _attach_stats(ev: pd.DataFrame, team_stats: pd.DataFrame | None) -> pd.DataFrame:
    out = ev.copy()
    if team_stats is not None and len(team_stats):
        # Only merge fact columns; dimensions such as gameday/home_team are
        # already represented by the exploded event frame.  A team frame can
        # carry both a traditional and an advanced fact family, so make
        # the key unique before joining rather than allowing a many-to-many
        # merge to duplicate a game's team event.
        stats = team_stats.copy()
        if "game_id" not in stats.columns or "team" not in stats.columns:
            return out
        stat_cols = [
            c for c in stats.columns
            if c not in {
                "game_id", "team", "gameday", "home_team", "away_team",
                "is_home", "opponent", "home_score", "away_score",
            }
        ]
        if stat_cols:
            stats = stats[["game_id", "team", *stat_cols]].copy()
            stats["game_id"] = stats["game_id"].astype(str)
            stats["team"] = stats["team"].astype(str)
            # Prefer the most complete duplicate fact row deterministically.
            quality = stats[stat_cols].notna().sum(axis=1)
            stats = (stats.assign(_quality=quality)
                     .sort_values(["game_id", "team", "_quality"], ascending=[True, True, False])
                     .drop_duplicates(["game_id", "team"], keep="first")
                     .drop(columns="_quality"))
            out = out.merge(
                stats,
                on=["game_id", "team"],
                how="left",
                validate="many_to_one",
            )
    defaults = {
        "points_for": out["for"], "points_against": out["against"],
        "net_points": out["for"] - out["against"],
        **{c: np.nan for c in (
            "off_rating", "def_rating", "pace", "efg_pct", "fg_pct",
            "three_point_pct", "free_throw_pct", "ast", "tov", "reb",
            "oreb", "dreb", "stl", "blk")},
    }
    for col, default in defaults.items():
        if col not in out:
            out[col] = default
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].fillna(pd.Series(default, index=out.index))
    # turnover_margin / rebound_margin arrive derived in the team frame
    # (``nba_sources.team_stats_from_log``) - a real count minus the
    # opponent's count in the same game. Where the source lacks the count
    # they stay NaN, which the EWM rolls over: ``min_periods=1`` yields NaN
    # until the first observation, then real values. They were once created
    # here as constant 0.0 defaults, and the drift table certified the result
    # as "0.0 vs 0.0, OK" - a feature carrying zero information, reading as
    # measured. A constant is not a default state; it is a missing one.
    # Normalize candidate metric aliases to one canonical per-team field.
    aliases = {
        "points_for_pg": "points_for", "points_against_pg": "points_against",
        "assists_per_game": "ast", "rebounds_per_game": "reb",
        "turnovers_per_game": "tov",
    }
    for canonical, source in aliases.items():
        source_values = out[source] if source in out else pd.Series(np.nan, index=out.index)
        out[canonical] = pd.to_numeric(source_values, errors="coerce")
    out["ast_per_game"] = out["ast"]
    return out


def _attach_events(ev: pd.DataFrame,
                   event_stats: pd.DataFrame | None) -> pd.DataFrame:
    """Merge the play-by-play rollup onto the event frame and derive its rates.

    The rollup is optional at construction time. Missing source facts stay
    NaN; the pipeline coverage gate refuses a wholly unavailable served family.

    The rates are computed here, on the per-game values, BEFORE any window is
    applied, so a rolling mean of a rate is a mean of rates rather than a ratio
    of means. Those are different numbers and only the first is a rate.
    """
    out = ev.copy()
    raw_columns = list(config.EVENT_TRAILING_SPECS) + list(
        config.EVENT_RATE_DENOMINATORS.values())
    if event_stats is not None and len(event_stats):
        if {"game_id", "team"}.issubset(event_stats.columns):
            extra = [c for c in dict.fromkeys(
                EVENT_ONLY_COLUMNS + EVENT_DENOMINATOR_COLUMNS)
                if c in event_stats.columns]
            if extra:
                stats = event_stats[["game_id", "team", *extra]].copy()
                stats["game_id"] = stats.game_id.astype(str)
                stats["team"] = stats.team.astype(str)
                # The rollup can carry both a traditional and an event family
                # for the same fact; keep the most complete row per team-game
                # so the join stays one-to-one.
                quality = stats[extra].notna().sum(axis=1)
                stats = (stats.assign(_q=quality)
                         .sort_values(["game_id", "team", "_q"],
                                      ascending=[True, True, False])
                         .drop_duplicates(["game_id", "team"], keep="first")
                         .drop(columns="_q"))
                out = out.merge(stats, on=["game_id", "team"], how="left",
                                validate="many_to_one",
                                suffixes=("", "_event"))
                for column in EVENT_DENOMINATOR_COLUMNS:
                    fallback = f"{column}_event"
                    if fallback in out:
                        out[column] = out[column].fillna(out[fallback])
                        out = out.drop(columns=fallback)
    # Absent rollups are unknown, not observed zero. Real rollups retain their
    # explicit zero counts. Never invent rate denominators or count facts.
    neutral = {"fga": np.nan, "possessions": np.nan, "shot_distance": np.nan}
    for column in raw_columns:
        if column not in out:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column, default in neutral.items():
        if column not in out:
            out[column] = default
    for rate, denominator in config.EVENT_RATE_DENOMINATORS.items():
        numerator = _EVENT_RATE_NUMERATORS[rate]
        num = (pd.to_numeric(out[numerator], errors="coerce")
               if numerator in out else pd.Series(np.nan, index=out.index))
        den = (pd.to_numeric(out[denominator], errors="coerce")
               if denominator in out else pd.Series(np.nan, index=out.index))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[rate] = np.where(den > 0, num / den, np.nan)
    return out


def team_stats_ladder(events: pd.DataFrame,
                      team_stats: pd.DataFrame | None = None,
                      event_stats: pd.DataFrame | None = None
                      ) -> pd.DataFrame:
    """Build per-team trailing state, sorted chronologically."""
    ev = _attach_stats(events, team_stats)
    ev = _attach_events(ev, event_stats)
    srt = ev.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    # Preserve actual observation coverage before rolling. Missing event rows
    # must not be forward-filled into fresh per-game measurements.
    event_columns = [c for c in srt.columns
                     if c in config.EVENT_TRAILING_SPECS
                     or c in config.EVENT_RATE_DENOMINATORS
                     or c in set(config.EVENT_RATE_DENOMINATORS.values())
                     or c in {"rim_attempts", "mid_attempts",
                              "corner_three_attempts", "live_turnovers",
                              "and_in", "shooting_fouls", "avg_shot_distance",
                              "possessions", "q4_points", "ot_points"}]
    if event_columns:
        observed = srt[event_columns].notna()
        # Missing games are not repeated measurements. EWM handles NaNs;
        # preserve source absence rather than feeding a carried fact back in.
        # Diagnostic flags never enter model matrices. A trailing value may
        # remain available across a gap without claiming a fresh observation.
        for column in event_columns:
            srt[f"_measured_{column}"] = observed[column].astype("float64")
    srt["elo_entering"] = pd.to_numeric(srt["elo_entering"], errors="coerce")
    srt["win_pct"] = _trailing(srt, "team_win", config.WINPCT_WINDOW)
    settled = srt["for"].notna() & srt["against"].notna()
    prior_date = (srt.gameday.where(settled).groupby(srt.team, sort=False)
                  .ffill().groupby(srt.team, sort=False).shift())
    srt["rest_days"] = (srt["gameday"] - prior_date).dt.total_seconds() / 86400.0
    srt["back_to_back"] = np.where(srt.rest_days.notna(),
                                    (srt.rest_days <= 1).astype(float), np.nan)
    srt["ewm_net_points"] = _ewm(srt, "net_points")
    srt["ewm_off_rating"] = _ewm(srt, "off_rating")
    srt["ewm_def_rating"] = _ewm(srt, "def_rating")
    srt["ewm_pace"] = _ewm(srt, "pace")
    srt["ewm_efg_pct"] = _ewm(srt, "efg_pct")
    srt["ewm_turnover_margin"] = _ewm(srt, "turnover_margin")
    srt["ewm_rebound_margin"] = _ewm(srt, "rebound_margin")
    srt["ewm_ast_per_game"] = _ewm(srt, "ast_per_game")
    # Allowed-side form (TRIAL ONLY - the paired-form arms read these; the
    # served contract does not). Each is the EWM of a real opponent-side
    # measurement from the same prior games: allowed eFG%/3P%/FT% from the
    # opponent's shooting line, forced turnovers from the opponent's
    # giveaways, conceded rebounds from the opponent's boards. Own-side
    # counterparts already exist (ewm_efg_pct, the nba_* EWM candidates),
    # so the arms pair them rather than re-deriving them here.
    srt["ewm_efg_against"] = _ewm(srt, "opp_efg_pct")
    srt["ewm_three_against"] = _ewm(srt, "opp_three_point_pct")
    srt["ewm_ft_against"] = _ewm(srt, "opp_free_throw_pct")
    srt["ewm_tov_forced"] = _ewm(srt, "opp_tov")
    srt["ewm_reb_against"] = _ewm(srt, "opp_reb")
    for metric, windows in config.TEAM_CANDIDATE_TRAILING_SPECS.items():
        if metric not in srt:
            srt[metric] = np.nan
        for window in windows:
            col = f"{metric}_{window}"
            srt[col] = (_ewm(srt, metric) if window == "ewm"
                        else _trailing(srt, metric, config.PBP_ROLL_WINDOW))
    # The play-by-play contribution, read over the same EWM machinery the
    # box-score features use. ``shot_distance`` arrives as the rollup's
    # per-game mean rather than as a sum, which is why it is excluded from the
    # sum-aggregated list above and read here.
    for metric, window in config.EVENT_TRAILING_SPECS.items():
        if metric not in srt:
            srt[metric] = np.nan
        srt[f"{metric}_{window}"] = (_ewm(srt, metric)
                                     if window == "ewm"
                                     else _trailing(srt, metric,
                                                    config.PBP_ROLL_WINDOW))
    # Provenance for the published EWM columns. _ewm shifts by one team-game
    # (the value excludes the current game), so the value a contract row reads
    # consumed the PREVIOUS team-game's raw input. The flag inherits that
    # shift: ``_measured_<metric>_ewm`` is 1 only where the published EWM's
    # newest input was a genuine observation - the honest notion of "this
    # row's event profile is fresh" rather than a decaying carry.
    for metric, window in config.EVENT_TRAILING_SPECS.items():
        raw_flag = f"_measured_{metric}"
        if raw_flag in srt:
            srt[f"_measured_{metric}_{window}"] = (
                srt.groupby("team", sort=False)[raw_flag].shift(1))
    return srt


def _side(ladder: pd.DataFrame, ids: pd.Index, col: str, home: bool) -> np.ndarray:
    if col not in ladder:
        return np.full(len(ids), np.nan)
    mask = ladder.is_home if home else ~ladder.is_home
    side = ladder.loc[mask, ["game_id", col]].drop_duplicates("game_id").set_index("game_id")[col]
    return side.reindex(ids).to_numpy(dtype=float)


def _measured_flag(ladder: pd.DataFrame, ids: pd.Index, col: str,
                   home: bool) -> np.ndarray | None:
    """The ladder's 0/1 observation flag for ``col``, on the contract grain.

    Returns None when the column never forward-fills and so has no provenance
    - consumers then treat every non-null value as measured, which stays true
    in that case. A diff's flag is the product of its sides' flags: computed
    where the caller needs one, via ``h * a``.
    """
    flag_col = f"_measured_{col}"
    if flag_col not in ladder:
        return None
    return _side(ladder, ids, flag_col, home)


def _diff(ladder: pd.DataFrame, ids: pd.Index, col: str) -> np.ndarray:
    return _side(ladder, ids, col, True) - _side(ladder, ids, col, False)


def _prior_records(events: pd.DataFrame) -> dict[tuple[str, str], str]:
    counts: dict[str, list[int]] = {}
    result: dict[tuple[str, str], str] = {}
    if events is None or events.empty or not {"gameday", "game_id", "team"}.issubset(events.columns):
        return result
    ev = events.sort_values(["gameday", "game_id"])
    for gid, grouped in ev.groupby("game_id", sort=False):
        rows = list(grouped.itertuples(index=False))
        for row in rows:
            result[(str(gid), str(row.team))] = (
                f"{counts.get(row.team, [0, 0])[0]}-{counts.get(row.team, [0, 0])[1]}")
        for row in rows:
            if pd.notna(getattr(row, "team_win", np.nan)):
                rec = counts.setdefault(row.team, [0, 0])
                if float(row.team_win) >= 0.5:
                    rec[0] += 1
                else:
                    rec[1] += 1
    return result


def _attach_contract(df: pd.DataFrame, ladder: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    ids = out.game_id.astype(str)
    # Every contract column is built as a value first and attached in ONE
    # ``pd.concat(axis=1)``. Growing the frame one ``insert`` at a time
    # fragments pandas' internal blocks: past roughly a hundred columns every
    # further write logged a PerformanceWarning on Kaggle and the writes got
    # slower. The concat produces the identical frame — same columns, same
    # order, same dtypes — without the block explosion.
    new: dict[str, object] = {}
    # Elo/win% are RETIRED from the served contract in v3.6 (the B arm), but
    # still built: historical frames, rollback trials and legacy diagnostics
    # need them. tree_view/linear_view select only active columns, so they
    # cannot leak into a production matrix.
    new["elo_diff"] = _diff(ladder, ids, "elo_entering")
    new["win_pct_diff"] = _diff(ladder, ids, "win_pct")
    new["rest_days_diff"] = _diff(ladder, ids, "rest_days")
    new["back_to_back_diff"] = _diff(ladder, ids, "back_to_back")
    for base in ("ewm_net_points", "ewm_off_rating", "ewm_def_rating",
                 "ewm_pace", "ewm_efg_pct", "ewm_turnover_margin",
                 "ewm_rebound_margin", "ewm_ast_per_game"):
        new[f"{base}_diff"] = _diff(ladder, ids, base)
    for col, side in (("elo_entering", "elo"), ("win_pct", "win_pct"),
                      ("ewm_off_rating", "ewm_off_rating"),
                      ("ewm_def_rating", "ewm_def_rating"), ("rest_days", "rest_days")):
        new[f"{side}_home"] = _side(ladder, ids, col, True)
        new[f"{side}_away"] = _side(ladder, ids, col, False)
    # The remaining diff families publish their sides too; config.PER_SIDE_SOURCES
    # owns the mapping so the builder, the contract and the provenance map
    # cannot drift apart. Each pair's difference is the ``*_diff`` column built
    # above from the SAME ladder column, so ``diff == home - away`` holds by
    # construction rather than by coincidence.
    for ladder_col, stem in config.PER_SIDE_SOURCES.items():
        new[f"{stem}_home"] = _side(ladder, ids, ladder_col, True)
        new[f"{stem}_away"] = _side(ladder, ids, ladder_col, False)
    new["is_home"] = 1.0
    raw_type = out.get("game_type", pd.Series(config.GAME_TYPE_REG, index=out.index))
    type_num = pd.to_numeric(raw_type, errors="coerce")
    type_text = raw_type.astype("string").str.lower()
    new["is_playoffs"] = ((type_num == config.GAME_TYPE_POST) |
                          type_text.str.contains("play|post", regex=True, na=False)).astype(float)
    for metric, windows in config.TEAM_CANDIDATE_TRAILING_SPECS.items():
        for window in windows:
            col = f"{metric}_{window}"
            h, a = _side(ladder, ids, col, True), _side(ladder, ids, col, False)
            new[f"{col}_diff"] = h - a
            new[f"{col}_home"] = h
            new[f"{col}_away"] = a
    # Paired-form trial family (TRIAL ONLY - attached for the A/B arms, never
    # in MONEYLINE_FEATURE_COLS until a walk-forward verdict clears the 2.5
    # gate). The diff serves every member; the raw sides are tree-only via
    # RAW_PER_SIDE_COLS, matching every other paired level in this contract.
    for base in ("ewm_efg_against", "ewm_three_against", "ewm_ft_against",
                 "ewm_tov_forced", "ewm_reb_against"):
        new[f"{base}_diff"] = _diff(ladder, ids, base)
        new[f"{base}_home"] = _side(ladder, ids, base, True)
        new[f"{base}_away"] = _side(ladder, ids, base, False)
    # The play-by-play contribution: every event feature is a home-minus-away
    # difference of the same trailing statistic, which is the form the rest of
    # the contract uses and the form a level feature must not take. The window
    # is part of how the ladder reads the metric, not part of the feature's
    # name, so the contract column is ``event_<metric>_diff`` and the config
    # declaration and this line cannot drift apart.
    for metric, window in config.EVENT_TRAILING_SPECS.items():
        new[f"event_{metric}_diff"] = _diff(ladder, ids, f"{metric}_{window}")
    # Forward-fill provenance, on the contract grain and by the same naming
    # rule as the ladder: ``_measured_<feature>`` is 1 where the contract's
    # value is a real observation and 0 where it is a carry of the team's
    # previous profile. Sides AND their diffs are flagged (a diff counts as
    # measured only where BOTH sides were), so monitoring can distinguish
    # "the model saw a fresh measurement" from "the model saw last week's
    # profile again" - the distinction the 13:29 run's 99.6% frame-wide
    # coverage flattened away, because a frozen ffill constant is not a
    # measurement no matter how non-null it looks. No value changes: the
    # model trains and serves on exactly the numbers it always did. The
    # flags are names the feature views never select, so they cannot leak
    # into a matrix (tree_view/linear_view pick strictly from the active
    # contract columns).
    for metric, window in config.EVENT_TRAILING_SPECS.items():
        stem = config.PER_SIDE_SOURCES.get(f"{metric}_ewm")
        if stem is None:
            continue
        h = _measured_flag(ladder, ids, f"{metric}_{window}", True)
        a = _measured_flag(ladder, ids, f"{metric}_{window}", False)
        if h is None or a is None:
            continue
        new[f"_measured_{stem}_home"] = h
        new[f"_measured_{stem}_away"] = a
        # A diff counts as measured only where BOTH sides were; NaN propagates
        # and reads as unmeasured, which is the safe direction.
        new[f"_measured_{stem}_diff"] = h * a
    for col in config.MONEYLINE_FEATURE_COLS:
        if col not in out and col not in new:
            new[col] = np.nan
    extra = pd.DataFrame(new, index=out.index)
    # A caller may hand in a frame that already carries one of these names.
    # The old assignment semantics let the freshly computed value win, so the
    # stale column is dropped here rather than surviving the concat.
    overwritten = [c for c in extra.columns if c in out.columns]
    if overwritten:
        out = out.drop(columns=overwritten)
    return pd.concat([out, extra], axis=1)


def _records_for(out: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    # Same one-concat discipline as _attach_contract: the frame arrives
    # block-heavy and two more inserts would re-fragment it.
    if out is None or out.empty or events is None or events.empty:
        if out is not None and not out.empty:
            return pd.concat(
                [out, pd.DataFrame({"home_record": "", "away_record": ""},
                                   index=out.index)], axis=1)
        return out
    records = _prior_records(events)
    extra = pd.DataFrame(
        {"home_record": [records.get((str(g), str(h)), "")
                         for g, h in zip(out.game_id, out.home_team)],
         "away_record": [records.get((str(g), str(a)), "")
                         for g, a in zip(out.game_id, out.away_team)]},
        index=out.index)
    stale = [c for c in extra.columns if c in out.columns]
    if stale:
        out = out.drop(columns=stale)
    return pd.concat([out, extra], axis=1)


def build_game_features(games: pd.DataFrame,
                        team_stats: pd.DataFrame | None = None,
                        event_stats: pd.DataFrame | None = None
                        ) -> pd.DataFrame:
    ev = compute_elo(team_events(games))
    ladder = team_stats_ladder(ev, team_stats, event_stats)
    out = _attach_contract(games.copy(), ladder)
    out = _records_for(out, ev)
    out["home_score"] = pd.to_numeric(out.get("home_score"), errors="coerce")
    out["away_score"] = pd.to_numeric(out.get("away_score"), errors="coerce")
    out["margin"] = out.home_score - out.away_score
    out["total"] = out.home_score + out.away_score
    out["home_win"] = np.where(out.margin > 0, 1.0,
                               np.where(out.margin < 0, 0.0, np.nan))
    return out


def build_slate_features(schedule: pd.DataFrame,
                         team_stats: pd.DataFrame | None = None,
                         event_stats: pd.DataFrame | None = None
                         ) -> pd.DataFrame:
    sched = schedule.copy()
    for col in ("home_score", "away_score"):
        if col not in sched:
            sched[col] = np.nan
        sched[col] = pd.to_numeric(sched[col], errors="coerce")
    pending = sched[sched.home_score.isna() | sched.away_score.isna()].copy()
    # A postponed game is neither decided nor upcoming, and MLB's decided-frame
    # rule says so in one line: "postponements and pregame rows are excluded."
    # Left in ``pending`` it is indistinguishable from a real upcoming game, so
    # a slate fills with games nobody is going to play and the board stops
    # showing tonight. When ESPN reschedules it the event keeps its id and
    # moves to the new date, so it re-enters here on the day it is played.
    if "game_status_detail" in pending.columns and len(pending):
        detail = pending.game_status_detail.astype(str).str.lower()
        postponed = detail.map(sources.is_postponed_detail)
        if postponed.any():
            sched = sched[~(sched.index.isin(pending.index[postponed]))].copy()
            pending = pending[~postponed].copy()
    # MLB parity (2026-10-31): a game already underway STAYS in the slate.
    # The ingestion door nulls running scores, so an underway row prices
    # from strictly pre-tip features exactly like a pre-game row; serving
    # labels it Live (never Scheduled), the writers' tipoff lock keeps the
    # last pre-tip probabilities across re-runs, and the state-keyed
    # outcome guards keep it out of the decided frame until it finishes.
    # (The 2026-10-22 exclusion this replaces mistook deletion for honesty:
    # the board lost tipped games entirely. Correct labeling - the MLB/NFL/
    # NHL structure - keeps the full slate visible without minting fake
    # pre-game predictions.)
    if pending.empty:
        return pd.DataFrame()
    # One chronological engine for history and slate: season reversion and
    # earlier missing finals cannot be bypassed by assigning final ratings.
    combined = compute_elo(team_events(sched))
    ladder = team_stats_ladder(combined, team_stats, event_stats)
    out = _attach_contract(pending, ladder)
    out = _records_for(out, combined)
    out["home_score"] = np.nan
    out["away_score"] = np.nan
    out["margin"] = np.nan
    out["total"] = np.nan
    out["home_win"] = np.nan
    return out


def linear_feature_columns(active: list[str] | None = None) -> list[str]:
    cols = config.active_moneyline_feature_cols() if active is None else list(active)
    return [c for c in cols if c not in config.RAW_PER_SIDE_COLS]


def linear_view(df: pd.DataFrame) -> pd.DataFrame:
    cols = linear_feature_columns()
    return df.reindex(columns=cols).astype(float)


def sched_density_features(games: pd.DataFrame) -> pd.DataFrame:
    """Schedule-density columns from the schedule alone (TRIAL ONLY).

    Pure function of (game_id, gameday, home_team, away_team): for each
    side, the 3-in-4 / 4-in-6 density flags count that team's games on the
    strictly-prior 3 / 5 calendar days (so the game itself completes the
    3rd-in-4 / 4th-in-6), and the road-trip leg counts the visitor's
    trailing run of consecutive away games plus itself (home sides are
    definitionally trip 0, so no home level exists). Team keys are the
    frame's own home/away values, so both sides of every game share one
    domain; seasons are never crossed by special case because every count
    reads strictly-prior rows only. Returns one row per input game with
    ``game_id`` plus ``config.SCHED_DENSITY_COLS``. Nothing calls this in
    production until a walk-forward verdict clears the 2.5 gate.
    """
    out = pd.DataFrame({"game_id": games["game_id"].astype(str).to_numpy()})
    for col in config.SCHED_DENSITY_COLS:
        out[col] = np.nan
    if not len(games):
        return out
    day = pd.to_datetime(games["gameday"], errors="coerce")
    home = games["home_team"].astype(str)
    away = games["away_team"].astype(str)
    # Per-team chronological ledgers: sorted unique dates plus, per date,
    # whether the team was away (a team plays at most once per day).
    dates: dict[str, list] = {}
    was_away: dict[str, dict] = {}
    order = np.argsort(day.fillna(pd.Timestamp.min).to_numpy(), kind="stable")
    for i in order:
        d = day.iloc[i]
        if pd.isna(d):
            continue
        d = d.normalize()
        for team, is_aw in ((home.iloc[i], False), (away.iloc[i], True)):
            if d not in was_away.setdefault(team, {}):
                dates.setdefault(team, []).append(d)
            was_away[team][d] = was_away[team].get(d, False) or is_aw
    for team, ds in dates.items():
        ds.sort()

    def prior_dates(team: str, gday, n_days: int) -> int:
        ds = dates.get(team, [])
        lo = gday - pd.Timedelta(days=n_days)
        return sum(1 for d in ds if lo <= d < gday)

    def trip_no(team: str, gday, is_aw: bool) -> int:
        if not is_aw:
            return 0
        ds = dates.get(team, [])
        run = 0
        for d in reversed(ds):
            if d >= gday or not was_away[team].get(d, False):
                if d < gday:
                    break
                continue
            run += 1
        return run + 1

    f3h, f3a, f4h, f4a, trh, tra = [], [], [], [], [], []
    for i in range(len(games)):
        d = day.iloc[i]
        if pd.isna(d):
            f3h.append(np.nan); f3a.append(np.nan)
            f4h.append(np.nan); f4a.append(np.nan)
            trh.append(np.nan); tra.append(np.nan)
            continue
        d = d.normalize()
        h, a = home.iloc[i], away.iloc[i]
        h3 = prior_dates(h, d, 3) >= 2
        a3 = prior_dates(a, d, 3) >= 2
        h4 = prior_dates(h, d, 5) >= 3
        a4 = prior_dates(a, d, 5) >= 3
        f3h.append(float(h3)); f3a.append(float(a3))
        f4h.append(float(h4)); f4a.append(float(a4))
        trh.append(0.0); tra.append(float(trip_no(a, d, True)))
    out["sched_3in4_home"] = f3h
    out["sched_3in4_away"] = f3a
    out["sched_3in4_diff"] = np.subtract(f3h, f3a)
    out["sched_4in6_home"] = f4h
    out["sched_4in6_away"] = f4a
    out["sched_4in6_diff"] = np.subtract(f4h, f4a)
    out["sched_trip_away"] = tra
    out["sched_trip_diff"] = np.subtract(trh, tra)
    return out


def team_category_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    home = df.get("home_team", pd.Series("", index=df.index))
    away = df.get("away_team", pd.Series("", index=df.index))
    out["home_team_id"] = home.map(config.team_category_id).astype("int64")
    out["away_team_id"] = away.map(config.team_category_id).astype("int64")
    return out


def tree_view(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in config.active_moneyline_feature_cols()]
    out = df.reindex(columns=cols).astype(float)
    cats = team_category_ids(df)
    categories = list(range(config.UNK_TEAM_ID + 1))
    for col in config.TREE_CATEGORICAL_COLS:
        # Fixed categories make serving independent of the slate's team set.
        out[col] = pd.Categorical(cats[col], categories=categories)
    return out


def moneyline_tree_cols() -> list[str]:
    """The NUMERIC columns of the XGBoost moneyline tree matrix, in contract order.

    Scenario B (``config.MONEYLINE_TREE_SIDES_ONLY``): the active contract
    minus every ``*_diff`` whose ``_home`` and ``_away`` halves are both
    active. Under scenario E (2026-12-16) this raw-side view belongs to
    XGBoost only; LightGBM consumes the full ``tree_view``.

    Derived from ``config.active_moneyline_feature_cols()`` at CALL time, so
    the tree models and every other view read the same single production
    feature set. There is no separate tree feature list: this is the one
    derivation, and ``moneyline_tree_view`` slices the frame with it.
    """
    cols = list(config.active_moneyline_feature_cols())
    if not getattr(config, "MONEYLINE_TREE_SIDES_ONLY", False):
        return cols
    active = set(cols)
    return [c for c in cols
            if not (c.endswith("_diff")
                    and f"{c[:-5]}_home" in active
                    and f"{c[:-5]}_away" in active)]


def moneyline_tree_view(df: pd.DataFrame) -> pd.DataFrame:
    """The XGBoost moneyline matrix (scenario B, adopted 2026-12-14).

    Raw per-side columns only: every ``*_diff`` whose ``_home`` and ``_away``
    halves are both in the ACTIVE contract is dropped, because the tree can
    form that comparison itself from the two levels. Diffs with no published
    side pair stay. The team-ID categoricals stay. ``config.
    MONEYLINE_TREE_SIDES_ONLY = False`` restores the full tree view.

    Scenario E (2026-12-16) gives LightGBM the full ``tree_view``; this
    function remains the XGBoost moneyline view. The filter reads the active
    contract at CALL time (not import time), so an adopted RFE subset is
    honoured. Run-line / score models keep ``tree_view`` — they were not
    retuned under B/E.
    """
    out = tree_view(df)
    keep = set(moneyline_tree_cols()) | set(config.TREE_CATEGORICAL_COLS)
    return out[[c for c in out.columns if c in keep]]


def feature_coverage_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in config.active_moneyline_feature_cols():
        values = pd.to_numeric(df[feature], errors="coerce") if feature in df else pd.Series(dtype=float)
        flag = (pd.to_numeric(df[f"_measured_{feature}"], errors="coerce")
                if f"_measured_{feature}" in df else None)
        notna = values.notna()
        n_measured = int((notna & (flag > 0)).sum()) if flag is not None else int(notna.sum())
        rows.append({
            "feature": feature, "n_games": int(len(df)),
            "coverage_pct": round(100 * float(values.notna().mean()), 2) if len(values) else 0.0,
            "n_measured": n_measured,
            "n_carried": int(notna.sum()) - n_measured,
            "mean": float(values.mean()) if len(values) and values.notna().any() else np.nan,
            "std": float(values.std()) if len(values) and values.notna().sum() > 1 else np.nan,
        })
    return pd.DataFrame(rows)
