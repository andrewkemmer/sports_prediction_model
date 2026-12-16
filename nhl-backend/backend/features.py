"""Authoritative point-in-time NHL feature engine.

Structural mirror of the NFL features.py (which mirrors MLB). Single owner
of every production feature; the models consume frames built here and
nowhere else.

LEAKAGE CONTRACT (enforced structurally and asserted):
  feature(game_t) = f(information available STRICTLY BEFORE game_t)

- Elo: iterated strictly chronologically; each row's ``elo_entering`` is the
  team's rating at puck drop (updated only after that game settles); home
  advantage is added to the home team's expected-win computation; 1/3 revert
  toward the prior is applied at each season boundary.
- Trailing windowed / EWM statistics: computed per team over its own games
  in chronological order, then ``shift(1)`` — the current and all future
  games are excluded from a row's own value.
- Goalie rolling stats: per-goalie, over that goalie's own prior STARTS this
  season (shift(1)); the expected starter at game t is the team's most
  frequent STARTER entering t — resolved strictly prior.
- Game facts (playoffs flag, rest days) are static pre-game facts.

Model-family representations:
  - linear view: difference features + the constant ``is_home`` anchor
  - tree view: differences + raw home/away side values + the team-ID
    categorical pair (config.TREE_CATEGORICAL_COLS)
All views are deterministic in ordering and dimensionality.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

try:
    from backend import config
    from backend import ingestion
    from backend import injury_stints
    from backend import player_ratings as _pr
    from backend import team_goal_ratings as _goal_ratings
except ImportError:
    import config
    import ingestion
    import injury_stints
    import player_ratings as _pr
    import team_goal_ratings as _goal_ratings

logger = logging.getLogger(__name__)

# Content-keyed repeat suppression (2026-10-06 NHL log review; MLB's
# _log_resolved_view idiom): the Phase-3 decided-pool build and the
# Phase-11 slate build run the SAME loaders over the same caches, so these
# lines printed TWICE per run, byte-identical both times — a reader could
# not tell whether the second block was new evidence or a replay (11 such
# lines in the 2026-10-06 run log, including the UNPOPULATED lineup
# WARNING). Keyed on the RENDERED message, not a call counter: a loader
# whose numbers change between calls logs again as a distinct line at its
# own level; only the byte-identical repeat drops to DEBUG.
_LOG_ONCE_SEEN: set[str] = set()


def _log_once(level: int, msg: str, *args) -> None:
    """Emit ``msg % args`` at ``level`` once per distinct rendered text.

    First occurrence logs at ``level`` (so the UNPOPULATED warning stays
    loud); an identical repeat drops to DEBUG (no args → logging never
    %-formats, so a rendered text containing '%72.8' is safe).
    """
    text = msg % args if args else str(msg)
    if text in _LOG_ONCE_SEEN:
        logger.debug("%s", text)
        return
    _LOG_ONCE_SEEN.add(text)
    logger.log(level, text)

# ---------------------------------------------------------------------------
# Events: long-form (team, game) view
# ---------------------------------------------------------------------------
REQUIRED_GAME_COLS = ["game_id", "season", "gameday", "home_team",
                      "away_team", "home_score", "away_score"]


def team_events(games: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, game) with team-perspective scores."""
    missing = [c for c in REQUIRED_GAME_COLS if c not in games.columns]
    if missing:
        raise ValueError(f"team_events: missing columns {missing}")
    gd = pd.to_datetime(games["gameday"], errors="coerce")
    home = pd.DataFrame({
        "game_id": games["game_id"], "season": games["season"],
        "gameday": gd,
        "team": games["home_team"], "opponent": games["away_team"],
        "is_home": True,
        "for": pd.to_numeric(games["home_score"], errors="coerce"),
        "against": pd.to_numeric(games["away_score"], errors="coerce"),
    })
    away = pd.DataFrame({
        "game_id": games["game_id"], "season": games["season"],
        "gameday": gd,
        "team": games["away_team"], "opponent": games["home_team"],
        "is_home": False,
        "for": pd.to_numeric(games["away_score"], errors="coerce"),
        "against": pd.to_numeric(games["home_score"], errors="coerce"),
    })
    ev = pd.concat([home, away], ignore_index=True)
    ev["net_from_team"] = ev["for"] - ev["against"]
    # No ties in the shootout era: OT/SO decided games award the W.
    # An UNDECIDED row (missing score) is NaN, never 0.5: a fabricated half-
    # win is a result that never happened, and the slate frame's trailing
    # win% window counts it — a team's SECOND pending game used to read a
    # phantom .500 tie from the first (2026-10-07 feature review). Ties with
    # real equal scores keep 0.5; rolling/ewm skip NaN, so undecided rows
    # simply drop out of every trailing stat.
    ev["team_win"] = np.select(
        [ev["for"] > ev["against"], ev["for"] < ev["against"]],
        [1.0, 0.0], default=0.5)
    ev.loc[ev["for"].isna() | ev["against"].isna(), "team_win"] = np.nan
    ev["goal_share"] = ev["for"] / (ev["for"] + ev["against"]).replace(0, np.nan)
    return ev


# ---------------------------------------------------------------------------
# Elo — pre-game entering rating, updated only after a game settles
# ---------------------------------------------------------------------------
def _season_boundary(prev_season: object, season: object) -> bool:
    try:
        return prev_season is not None and int(prev_season) != int(season)
    except (TypeError, ValueError):
        return False


def _elo_apply(events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Iterated Elo with MLB semantics: K=20, home advantage 65 (added to the
    home side's expected win), 400-point scale, and a 1/3 revert toward the
    prior at each season boundary. Since the 2026-10-20 adoption (z=1.5 gate)
    the per-game K carries the cross-sport margin-of-victory multiplier
    (config.ELO_MARGIN_MULT; False restores the binary update)."""
    K, prior, scale = config.ELO_K, config.ELO_PRIOR, config.ELO_SCALE
    home_adv = getattr(config, "ELO_HOME_ADV", 0.0)
    revert = getattr(config, "ELO_REVERT_FACTOR", 0.0)
    ev = events.sort_values(["gameday", "game_id", "is_home"]).reset_index(drop=True)
    # Adopted 2026-10-20 (z=1.5 gate): per-game home margin, precomputed from
    # the home row so the itertuples loop never touches the "for" keyword
    # column. Unsettled games have no margin and keep the binary K.
    home_margin: dict = {}
    if {"is_home", "for", "against"} <= set(ev.columns):
        _hm = ev[ev["is_home"].astype(bool)]
        for _g, _f, _a in zip(_hm["game_id"], _hm["for"], _hm["against"]):
            try:
                home_margin[_g] = float(_f) - float(_a)
            except (TypeError, ValueError):
                continue
    rating: dict = {}
    entering: dict = {}
    last_season: object = None
    for game_id, rows in ev.groupby("game_id", sort=False):
        a, b = list(rows.itertuples(index=False))[:2]
        season = getattr(a, "season", None)
        if _season_boundary(last_season, season):
            for t in rating:
                rating[t] = rating[t] + revert * (prior - rating[t])
        last_season = season
        ra = rating.get(a.team, prior)
        rb = rating.get(b.team, prior)
        # Home advantage enters the home team's expected-win expression.
        if a.is_home:
            exp_a = 1.0 / (1.0 + 10.0 ** ((rb - home_adv - ra) / scale))
        else:
            exp_a = 1.0 / (1.0 + 10.0 ** ((rb + home_adv - ra) / scale))
        exp_b = 1.0 - exp_a
        entering[(game_id, a.team)] = ra
        entering[(game_id, b.team)] = rb
        # Pending games may enter the slate timeline for season reversion,
        # but never update skill with a fabricated half-win.
        settled = rows[["for", "against"]].notna().all().all()
        k = K
        if settled and config.ELO_MARGIN_MULT:
            mov = home_margin.get(game_id)
            if mov is not None and pd.notna(mov):
                h_elo, a_elo = (ra, rb) if a.is_home else (rb, ra)
                k = (K * ((abs(mov) + 3.0) ** 0.8)
                     / (7.5 + 0.006 * abs((h_elo + home_adv) - a_elo)))
        rating[a.team] = ra + k * (a.team_win - exp_a) if settled else ra
        rating[b.team] = rb + k * (b.team_win - exp_b) if settled else rb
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
    # Unplayed schedule rows are query points, not statistical observations:
    # they must neither evict settled games nor advance the EWM clock.
    settled = srt["for"].notna() & srt["against"].notna()
    post = (srt.loc[settled].groupby("team", sort=False)[value_col]
            .rolling(window, min_periods=1).mean()
            .reset_index(level=0, drop=True).reindex(srt.index))
    last_settled = (pd.Series(srt.index, index=srt.index).where(settled)
                    .groupby(srt.team, sort=False).ffill())
    state = pd.Series(post.reindex(last_settled).to_numpy(), index=srt.index)
    return state.groupby(srt.team, sort=False).shift(1).to_numpy()


def _trailing_ewm(srt: pd.DataFrame, value_col: str, halflife: float) -> np.ndarray:
    settled = srt["for"].notna() & srt["against"].notna()
    post = (srt.loc[settled].groupby("team", sort=False)[value_col]
            .ewm(halflife=halflife, min_periods=1).mean()
            .reset_index(level=0, drop=True).reindex(srt.index))
    last_settled = (pd.Series(srt.index, index=srt.index).where(settled)
                    .groupby(srt.team, sort=False).ffill())
    state = pd.Series(post.reindex(last_settled).to_numpy(), index=srt.index)
    return state.groupby(srt.team, sort=False).shift(1).to_numpy()


def _trailing_pooled_ratio(srt: pd.DataFrame, num_col: str, den_col: str,
                           window: int) -> np.ndarray:
    """Strictly-prior ``sum(num) / sum(den)`` over each team's last ``window``.

    Pooling the COUNTS rather than averaging per-game rates is both the
    statistically correct aggregate (volume-weighted) and the one that
    survives a zero-denominator game: averaging per-game rates drops any game
    where the team had no opportunity, so a team whose recent games happened
    to contain one such game got an empty window and a null feature. Here that
    game contributes 0 to both sums and leaves the window intact.

    A window whose total opportunities are still zero stays NaN — there is
    genuinely no conversion rate to report, and that is honest.
    """
    def _rolled(col: str) -> pd.Series:
        settled = srt["for"].notna() & srt["against"].notna()
        post = (srt.loc[settled].groupby("team", sort=False)[col]
                .rolling(window, min_periods=1).sum()
                .reset_index(level=0, drop=True).reindex(srt.index))
        last_settled = (pd.Series(srt.index, index=srt.index).where(settled)
                        .groupby(srt.team, sort=False).ffill())
        state = pd.Series(post.reindex(last_settled).to_numpy(), index=srt.index)
        return state.groupby(srt.team, sort=False).shift(1)
    # A partial observation must contribute neither count: retaining only
    # its denominator biases the pooled rate as if unknown wins were zero.
    srt = srt.copy()
    paired = srt[[num_col, den_col]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    srt.loc[~paired, [num_col, den_col]] = np.nan
    num = pd.to_numeric(_rolled(num_col), errors="coerce")
    den = pd.to_numeric(_rolled(den_col), errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den.replace(0, np.nan)
    return out.to_numpy(float)


# Per-game metrics whose trailing value is a ratio and must therefore be
# POOLED over the window instead of averaged across games. The per-game
# ``pp_success_rate`` is undefined whenever a team had no power play, which
# made the rolling mean of it a hole rather than a rate.
NHL_POOLED_RATIO_SPECS: dict[str, tuple[str, str]] = {
    "pp_success_rate": ("pp_goals_pg", "pp_attempts_pg"),
    "faceoff_win_pct": ("faceoff_wins_pg", "faceoff_attempts_pg"),
}


# Trailing-window spec for the candidate-pool metrics: per-game metric -> the
# ladder suffixes it is served at. DECLARED ONCE in config
# (TEAM_CANDIDATE_TRAILING_SPECS — the same declaration that names the RFE
# candidates) and pulled here; every derivation rides the shared
# _trailing_ewm / _trailing_per_team primitives so the shift(1) leakage
# discipline is inherited, not reimplemented.
NHL_TRAILING_SPECS: dict[str, tuple[str, ...]] = {
    **config.TEAM_CANDIDATE_TRAILING_SPECS,
}

# Served base features (config.MONEYLINE_FEATURE_COLS) that are a trailing
# flat window over a boxscore per-team metric. Maps the contract name to the
# ladder column it reads; both ride _trailing_per_team with shift(1).
NHL_SERVED_ROLL_SPECS: dict[str, str] = {
    "shots_for_per_game_diff": "sog_pg",
    "shots_against_per_game_diff": "shots_against_pg",
    "pp_success_diff": "pp_success_rate",
    "faceoff_win_diff": "faceoff_win_pct",
}
NHL_SERVED_ROLL_METRICS: tuple[str, ...] = tuple(
    dict.fromkeys(NHL_SERVED_ROLL_SPECS.values()))


# Boxscore rollup column -> the ladder metric it feeds. The candidate pool
# (TEAM_CANDIDATE_TRAILING_SPECS) names per-game metrics like ``sog_pg``;
# ingestion emits ONE wide row per game with ``home_``/``away_`` prefixed
# columns. This table is the ONLY place that unwraps the prefixes, so the
# ladder keeps consuming plain per-team metric names. ``opp_sog`` resolves to
# the OPPONENT's SOG, which is the team's true shots-against total (a single
# goalie line misses relief appearances).
BOXSCORE_TEAM_METRICS: dict[str, str] = {
    "sog": "sog_pg",
    "opp_sog": "shots_against_pg",
    "pp_goals": "pp_goals_pg",
    "pp_opportunities": "pp_attempts_pg",
    "faceoff_wins": "faceoff_wins_pg",
    "faceoff_attempts": "faceoff_attempts_pg",
    "pim": "pim_pg",
    "hits": "hits_pg",
    "blocked": "blocked_shots_pg",
    "giveaways": "giveaways_pg",
    "takeaways": "takeaways_pg",
}


def team_game_rollup(games: pd.DataFrame,
                     boxscores: pd.DataFrame | None) -> pd.DataFrame:
    """The per-(game_id, team) boxscore aggregate the ladder merges in.

    ``boxscores`` is one WIDE row per game (``home_sog``/``away_sog``/...);
    this unpivots it to one row per (game_id, team) under the plain metric
    names the ladder's trailing specs declare. Goals for/against come from
    the settled ``games`` frame (already loaded), not the boxscore, so the
    rollup carries only boxscore-sourced facts plus the opponent's SOG
    (that IS ``shots against`` — the team's own goalie line records shots
    faced by ONE goalie, which is not the team's total when a relief
    appearance happens).

    Boxscore-only metrics (PP, faceoff, PIM, hits, ...) still degrade to
    all-NaN when a game has no boxscore row — the score feed does not carry
    them. The shots family (``sog_pg`` / ``shots_against_pg``) does NOT: the
    settled ``games`` frame carries byte-identical team SOG, so it is used as
    a fallback and those features never silently vanish on a boxscore gap.
    """
    g = games.copy()
    g["game_id"] = g["game_id"].astype(str)
    # Settled frame has one row per game; keep the last write.
    g = g.drop_duplicates(subset=["game_id"], keep="last")
    ids = g["game_id"].to_numpy()

    bs = pd.DataFrame(columns=["game_id"])
    if boxscores is not None and len(boxscores) and "game_id" in boxscores.columns:
        bs = boxscores.copy()
        bs["game_id"] = bs["game_id"].astype(str)
        # Last write wins; the loader concatenates one row per game already.
        bs = bs.drop_duplicates(subset=["game_id"], keep="last")
    bsidx = bs.set_index("game_id") if len(bs) else None

    frames: list[pd.DataFrame] = []
    for side in ("home", "away"):
        data: dict[str, np.ndarray] = {"game_id": ids}
        for src, metric in BOXSCORE_TEAM_METRICS.items():
            if src == "opp_sog":
                other = "away" if side == "home" else "home"
                col = f"{other}_sog"
            else:
                col = f"{side}_{src}"
            if bsidx is not None and col in bsidx.columns:
                v = pd.to_numeric(
                    bsidx[col], errors="coerce"
                ).reindex(ids).to_numpy(dtype=float)
            else:
                v = np.full(len(ids), np.nan)
            # Shots-for/against fall back to the settled games frame's SOG so a
            # missing boxscore never drops these two served features.
            if src in ("sog", "opp_sog") and col in g.columns:
                fb = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
                v = np.where(np.isnan(v), fb, v)
            data[metric] = v
        long = pd.DataFrame(data)
        long["team"] = (g[f"{side}_team"].to_numpy()
                        if f"{side}_team" in g.columns else None)
        frames.append(long)
    roll = pd.concat(frames, ignore_index=True)
    roll = roll.dropna(subset=["team"])
    # Per-game power-play rate: goals / opportunities. A game with zero PP
    # opportunities has NO conversion rate (you cannot convert zero chances),
    # so it stays undefined rather than being scored as a 0% conversion. The
    # SERVED trailing feature does not average these per-game rates; it pools
    # the counts (NHL_POOLED_RATIO_SPECS), so a zero-opportunity game costs
    # nothing instead of voiding the whole window.
    if "pp_attempts_pg" in roll.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = roll["pp_goals_pg"] / roll["pp_attempts_pg"].replace(0, np.nan)
        roll["pp_success_rate"] = rate.where(np.isfinite(rate))
    if "faceoff_attempts_pg" in roll.columns:
        roll["faceoff_win_pct"] = (roll["faceoff_wins_pg"]
                                  / roll["faceoff_attempts_pg"].replace(0, np.nan))
    return roll.reset_index(drop=True)


# ---------------------------------------------------------------------------
# The ladder — team state + trailing stats, one row per (game_id, team)
# ---------------------------------------------------------------------------
def team_stats_ladder(events: pd.DataFrame,
                      team_game_agg: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-(game_id, team) point-in-time state: elo_entering, win_pct,
    rest_days, ewm_net_goals, ewm_goal_share, ga_per_game, short_rest/back-
    to-back + the candidate-pool trailing metrics — every trailing value
    strictly-prior (asserted)."""
    ev = events.copy()
    if team_game_agg is not None and len(team_game_agg):
        agg_cols = [c for c in team_game_agg.columns
                    if c not in ("game_id", "team")]
        ev = ev.merge(team_game_agg[["game_id", "team"] + agg_cols],
                      on=["game_id", "team"], how="left")

    srt = ev.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)

    # LEAKAGE GATE: gameday strictly increasing within each team
    diffs = srt.groupby("team", sort=False)["gameday"].diff()
    bad = srt.loc[(diffs.notna()) & (diffs <= pd.Timedelta(0))]
    if len(bad):
        raise AssertionError(
            f"team_stats_ladder: team gameday not strictly increasing "
            f"({len(bad)} rows) — trailing features could leak")

    srt["elo_entering"] = srt["elo_entering"].astype(float)
    srt["win_pct"] = _trailing_per_team(srt, "team_win", config.WINPCT_WINDOW)
    srt["rest_days"] = srt.groupby("team", sort=False)["gameday"].diff().dt.days
    srt["back_to_back"] = np.where(
        srt["rest_days"].notna(), (srt["rest_days"] <= 1).astype(float), np.nan)
    srt["ewm_net_goals"] = _trailing_ewm(srt, "net_from_team", config.EWM_HALFLIFE)
    srt["ewm_goal_share"] = _trailing_ewm(srt, "goal_share", config.EWM_HALFLIFE)
    srt["ga_per_game"] = _trailing_per_team(srt, "against", config.GOALS_AGAINST_WINDOW)

    # Candidate-pool trailing metrics (the family prefix makes the served
    # names nhl_<metric>_<window>_<rep>). Absent source columns are all-NaN
    # per-game and degrade to all-NaN trailing (never fabricated).
    # ``goal_diff_pg`` is the one candidate whose per-game value is already on
    # the events frame under a different name; alias it here so the declared
    # spec finds a source (it was otherwise a permanently all-NaN candidate
    # silently occupying a slot in the RFE trial space).
    if "goal_diff_pg" not in srt.columns and "net_from_team" in srt.columns:
        srt["goal_diff_pg"] = pd.to_numeric(srt["net_from_team"], errors="coerce")
    for metric, windows in NHL_TRAILING_SPECS.items():
        if metric not in srt.columns:
            for w in windows:
                srt[f"{metric}_{w}"] = np.nan
            continue
        for w in windows:
            if w == "ewm":
                srt[f"{metric}_{w}"] = _trailing_ewm(srt, metric,
                                                     config.EWM_HALFLIFE)
            else:
                srt[f"{metric}_{w}"] = _trailing_per_team(
                    srt, metric, config.PBP_ROLL_WINDOW)

    # The four boxscore-derived diffs named in the MONEYLINE contract are
    # served as a trailing flat window (manifest: rolling(5) of the per-game
    # value, strictly prior). They ride the SAME primitives, so the shift(1)
    # discipline is inherited rather than reimplemented. Declared separately
    # from NHL_TRAILING_SPECS so the RFE trial space is not widened.
    for metric in NHL_SERVED_ROLL_METRICS:
        col = f"{metric}_roll"
        num, den = NHL_POOLED_RATIO_SPECS.get(metric, (None, None))
        if num is not None and num in srt.columns and den in srt.columns:
            srt[col] = _trailing_pooled_ratio(srt, num, den, config.PBP_ROLL_WINDOW)
            continue
        if col in srt.columns:
            continue  # already derived by the candidate loop above
        srt[col] = _trailing_per_team(srt, metric, config.PBP_ROLL_WINDOW) \
            if metric in srt.columns else np.nan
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
# Goalie rolling state — per-goalie, per-start, strictly-prior
# ---------------------------------------------------------------------------

def _combined_exclusions(
    ratings: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """The combined availability table: the Out/IR/Doubtful injury-snapshot
    replay plus the non-medical leave-ledger replay, returned WITH the
    per-source provenance dict so the pool path can gate each layer on its
    own PIT contract. The ledger's window_end is its reviewed-as-of stamp,
    not a capture instant, so the two layers must never be freshness-gated
    as one.

    The goalie family consumes the frame directly: its strict-start
    predicate (announcement/capture strictly before puck drop) is the PIT
    protection there, and the snapshot-lag decay already stops stale injury
    rows from binding while durable leave rows close only on their recorded
    return. The pool path additionally enforces bind+fresh per source
    before any candidate is removed.
    """
    stints, sources = _load_injury_stints(ratings)
    events = ingestion.load_leave_events()
    leaves, laudit = injury_stints.build_leave_stints(events, ratings)

    # Third channel: PIT pre-game projected lineups (backfilled historical
    # absence events). Same stints contract, same exclusion predicate, so
    # the historical repull excludes players structurally identically to the
    # prediction slate. Absent artifact -> channel is unpopulated, not an
    # error, and never read as "everyone healthy".
    #
    # 2026-10-05 run-log review: "unpopulated" used to be SILENT — the
    # populated branch logged an interval count and the absent branch logged
    # nothing at all, so the production log (2026-10-05, zero occurrences of
    # "pre-game lineup channel") could not distinguish "channel healthy, no
    # absences" from "channel dead, artifact never backfilled". The gap must
    # be as loud as the coverage gate it mirrors: log the unpopulated state
    # with the artifact name so a reviewer sees WHICH input is missing.
    pregame = None
    _pregame_loaded = False
    try:
        try:  # pragma: no cover - import shape depends on run context
            from . import pit_availability
        except Exception:  # noqa: BLE001
            # master_pipeline puts the backend/ dir itself on sys.path and
            # imports this module as top-level ``features`` (no package), so
            # the relative import above raises "no known parent package" and
            # the flat import is the one that resolves there. Without this
            # fallback the channel was silently dead in every production run.
            import pit_availability  # type: ignore
        pregame = pit_availability.load_pregame_stints(ratings)
        _pregame_loaded = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("pre-game availability channel unavailable (%s)", exc)
    if pregame is not None and len(pregame):
        sources["pregame_lineups"] = {
            "stints": pregame,
            "window_end": pregame.attrs.get("window_end"),
            "snapshot_based": True,
            "snapshot_history": bool(pregame.attrs.get("snapshot_times")),
            "snapshot_times": list(pregame.attrs.get("snapshot_times", [])),
        }
        logger.info("pre-game lineup channel: %d interval(s)", len(pregame))
    elif _pregame_loaded:
        # Loaded fine, replayed nothing: the frozen backfill is absent or
        # empty. The other channels (espn, leave_events) still bind, so the
        # pool is NOT fabricated — but the historical absence gap this
        # channel exists to close is open, and the log must say so.
        # Once per distinct content (Phase 11's slate build re-runs this
        # loader): the byte-identical repeat drops to DEBUG, the warning
        # itself stays loud on first sight.
        _log_once(
            logging.WARNING,
            "pre-game lineup channel: UNPOPULATED — 0 interval(s); the "
            "frozen backfill artifact (%s) is absent or empty, so the "
            "historical pl_* availability gap stays OPEN in production. "
            "Absences read as 'no absences known', never as healthy; espn "
            "and leave_events channels are unaffected.",
            pit_availability.PREGAME_AVAILABILITY_ARTIFACT)
    if len(leaves):
        sources["leave_events"] = {
            "stints": leaves,
            "window_end": leaves.attrs.get("window_end"),
            "snapshot_based": True,
            "snapshot_history": bool(leaves.attrs.get("snapshot_times")),
            "snapshot_times": list(leaves.attrs.get("snapshot_times", [])),
        }
        _log_once(logging.INFO, "leave channel: %d interval(s) (%d resolved by id, "
                  "%d by name, %d unresolved; ledger as-of %s)",
                  laudit.get("intervals", 0),
                  laudit.get("resolved_by_id", 0),
                  laudit.get("resolved_by_name", 0),
                  laudit.get("unresolved", 0),
                  leaves.attrs.get("window_end"))
    else:
        logger.info("leave channel: no intervals (ledger absent/empty — "
                    "no leave is known, which is not an outage)")
    _frames = [stints, leaves]
    if pregame is not None and len(pregame):
        _frames.append(pregame)
    return injury_stints.combine_stints(*_frames), sources


def _nhl_season_of(gameday) -> float:
    """Season START-year of a gameday (July boundary — config.current_nhl_season).

    The calendar fallback for frames whose ``season`` cell is absent or
    unparseable, so a start can always be scoped to the season it happened
    in. 2026-10-03 -> 2026, 2026-04-15 -> 2025.
    """
    ts = pd.to_datetime(gameday, errors="coerce")
    if pd.isna(ts):
        return float("nan")
    return float(ts.year) - (1.0 if int(ts.month) < 7 else 0.0)


def goalie_state(boxscores: pd.DataFrame | None,
                 games: pd.DataFrame,
                 team_source: pd.DataFrame | None = None,
                 stints: pd.DataFrame | None = None,
                 rosters: pd.DataFrame | None = None,
                 confirmed: pd.DataFrame | dict | None = None,
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-goalie rolling SV% / GAA state + per-game expected-starter frame.

    ``boxscores`` carries one row per game (the ingestion rollup: decision
    goalie id/name, per-goalie goals/shots against, and TOI). The per-start
    save fraction for a goalie = 1 - (goals against / shots against), and
    per-start GAA = goals against / (TOI minutes / 60).

    Two distinct statistics leave this function, and they are deliberately
    not the same number:

    * MODEL form (``goalie_sv_pct_*`` / ``goalie_gaa_*``): the goalie's own
      per-start save fraction / GAA, shifted strictly prior on HIS start
      timeline, then EWM'd over the SEASON's starts (halflife =
      EWM_HALFLIFE starts — the manifest's "season-to-date rolling EWM").
    * SERVING contract (``g_*_sv_pct`` / ``g_*_gaa`` — the game-card
      ``SV% · GAA`` pair, the pitcher ERA · K/9 analog, display only like
      NFL's QB enrichment): the expected starter's SEASON-TO-DATE,
      strictly-prior pooled line (1 - sum(GA) / sum(SA),
      sum(GA) / (sum(TOI)/60)) — the number a reader compares against the
      league's own season table. Served as NaN when the pick has no starts
      this season yet.

    The EXPECTED STARTER entering game t is the AVAILABLE goalie with the
    most STARTS for that team strictly before t WITHIN t's SEASON
    (season-to-date workload) — UNLESS a PIT-confirmed starter exists for
    (t, side): the preview's first-listed goalie, frozen strictly pre-game
    and bound to exactly t, jumps the workload queue (still gated on
    availability, so a scratched confirmed man honestly falls back). The
    confirmation table is the frozen ``nhl_pregame_goalie_starters``
    artifact, loaded identically for decided history and the scheduled
    slate — one rule, one source, both paths. Everything else is resolved
    purely from prior starts, never from game t's own boxscore, so the same
    rule serves decided history and a scheduled slate alike. Scoping the
    vote to t's season is what keeps a
    prior-season workhorse (129 career starts, 0 this season) from being
    served as tonight's starter over the goalies the team is actually using
    (the 2026-10-04 FLA@ANA card named S. Bobrovsky over Markstrom/Schmid
    exactly this way). A team with no start this season yet resolves honest
    NaN (the manifest's opening-night unknown starter), never last season's
    workhorse. Workload votes count only this team's starts; a strictly-prior
    start for another team or a fresh pregame roster capture can exclude a
    departed goalie. Season quality still follows the player across clubs.

    Returns (per_game_frame, ladder_frame):
      per_game_frame: one row per game with the HOME/AWAY side's expected
        starter's form (``goalie_*``), season line (``g_*``) and name (NaN
        when unresolvable — honest degradation, the MLB TBD-pitcher analog).
      ladder_frame: per-(game_id, team) goalie starts state (for the
        workload diff and the goalie-matchup artifact).
    """
    per_game = pd.DataFrame(index=games.index)
    cols = ["goalie_sv_pct_home", "goalie_sv_pct_away",
            "goalie_gaa_home", "goalie_gaa_away",
            "goalie_starts_home", "goalie_starts_away",
            "g_home_name", "g_away_name",
            "g_home_sv_pct", "g_away_sv_pct",
            "g_home_gaa", "g_away_gaa", "g_home_starts", "g_away_starts"]
    if boxscores is None or boxscores.empty or "game_id" not in boxscores.columns:
        for c in cols:
            per_game[c] = np.nan
        return per_game, pd.DataFrame(columns=["game_id", "team", "goalie_id",
                                               "goalie_name", "prior_starts"])

    bs = boxscores.copy()
    bs["game_id"] = bs["game_id"].astype(str)

    # Long-form per-start rows: (game_id, team, goalie_id, name, goals_against,
    # shots_faced, toi_min, gameday, season).
    starts = []

    def _goalie_id(value) -> str:
        # Nullable numeric IDs can become floats in parquet/pandas; "123.0"
        # must still join the roster's central-id string "123".
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            return text[:-2]
        return text

    # Season start-year per game, resolved from the frames' own ``season``
    # cells (authoritative) with the July-boundary calendar rule as fallback.
    season_by_game: dict[str, object] = {}
    for _src in (team_source, games):
        if _src is not None and "season" in getattr(_src, "columns", ()):
            for _g, _s in zip(_src["game_id"].astype(str), _src["season"]):
                season_by_game.setdefault(_g, _s)
    # The gameday lookup MUST span every boxscored game, not just the rows
    # being emitted. ``build_slate_features`` emits only pending games, so a
    # map built from ``games`` alone would date no historical start at all —
    # every start would be NaT, the strictly-prior scan would find nothing,
    # and the whole goalie family would silently serve null. ``team_source``
    # is the full schedule there, so union it over ``games``.
    gdate: dict[str, object] = {}
    for _src in (team_source, games):
        if _src is not None and "gameday" in getattr(_src, "columns", ()):
            for _g, _d in zip(_src["game_id"].astype(str), _src["gameday"]):
                gdate.setdefault(_g, _d)
    for r in bs.itertuples(index=False):
        gid = str(getattr(r, "game_id", ""))
        gd = gdate.get(gid) if hasattr(gdate, "get") else None
        for side in ("home", "away"):
            g_id = getattr(r, f"{side}_goalie_id", None)
            if g_id is None or (isinstance(g_id, float) and pd.isna(g_id)):
                continue
            ga = getattr(r, f"{side}_goals_against", None)
            shots = getattr(r, f"{side}_shots_against", None)
            toi = getattr(r, f"{side}_goalie_toi", None)
            try:
                ga = float(ga)
            except (TypeError, ValueError):
                ga = float("nan")
            try:
                shots = float(shots)
            except (TypeError, ValueError):
                shots = float("nan")
            try:
                toi_min = float(toi)
            except (TypeError, ValueError):
                toi_min = float("nan")
            if not (np.isfinite(toi_min) and toi_min >= config.MIN_GOALIE_TOI_MINUTES):
                ga = shots = toi_min = float("nan")
            seas = season_by_game.get(gid)
            if seas is None or (isinstance(seas, float) and pd.isna(seas)):
                seas = _nhl_season_of(gd)
            starts.append({
                "game_id": gid, "team": side, "goalie_id": _goalie_id(g_id),
                "goalie_name": str(getattr(r, f"{side}_goalie_name", "") or ""),
                "goals_against": ga,
                "shots_faced": shots,
                "toi_min": toi_min,
                "gameday": pd.to_datetime(gd, errors="coerce"),
                "season": seas,
            })
    st = pd.DataFrame(starts)
    if st.empty:
        for c in cols:
            per_game[c] = np.nan
        return per_game, pd.DataFrame(columns=["game_id", "team", "goalie_id",
                                               "goalie_name", "prior_starts"])
    # Per-side team abbreviations (starts carry 'home'/'away' placeholders).
    # ``team_source`` must cover EVERY game in ``boxscores``, not just the rows
    # being emitted: the slate builder emits only pending games but is fed the
    # whole decided boxscore set, so resolving the map from the emitted frame
    # alone would leave every historical start keyed 'home'/'away' and the
    # expected-starter lookup would find nothing.
    _tsrc = team_source if team_source is not None else games
    teams_by_game: dict[tuple[str, str], str] = {}
    if "home_team" in _tsrc.columns:
        for r in _tsrc.itertuples(index=False):
            gid = str(getattr(r, "game_id", ""))
            teams_by_game[(gid, "home")] = str(getattr(r, "home_team", ""))
            teams_by_game[(gid, "away")] = str(getattr(r, "away_team", ""))
    st["team_abbr"] = [teams_by_game.get((str(g), side), side)
                       for g, side in zip(st["game_id"], st["team"])]
    st.loc[st["team_abbr"].isin(["home", "away"]), "team_abbr"] = np.nan

    # Per-start save fraction + GAA (per 60 min).
    st["save_fraction"] = 1.0 - (st["goals_against"] / st["shots_faced"].replace(0, np.nan))
    st["gaa_game"] = st["goals_against"] / (st["toi_min"] / 60.0).replace(0, np.nan)
    # Only a genuine start (TOI >= MIN_GOALIE_TOI_MINUTES) counts toward
    # workload; a short relief appearance is neither a start nor evidence of
    # starter status.
    st["is_start"] = (pd.to_numeric(st["toi_min"], errors="coerce")
                      >= config.MIN_GOALIE_TOI_MINUTES)

    st = st.sort_values(["goalie_id", "gameday", "game_id"]).reset_index(drop=True)
    st["prior_starts"] = st.groupby("goalie_id").cumcount()
    # The form EWM runs over the goalie's starts WITHIN THE SEASON (the
    # manifest's "decaying (halflife=3 starts) over the season's starts"):
    # a career-window EWM rates a January target off three-year-old starts,
    # which is the same staleness the season-scoped workload vote removes.
    st["sv_pct"] = st.groupby(["goalie_id", "season"], sort=False)["save_fraction"].transform(
        lambda s: s.ewm(halflife=config.EWM_HALFLIFE, min_periods=1).mean().shift(1)
    )
    st["gaa"] = st.groupby(["goalie_id", "season"], sort=False)["gaa_game"].transform(
        lambda s: s.ewm(halflife=config.EWM_HALFLIFE, min_periods=1).mean().shift(1)
    )
    # Quality ENTERING THE NEXT game: the same EWM over this goalie's season
    # starts THROUGH this one. Used to report the expected starter of a LATER
    # game so his most recent start stays inside the window (the ``shift(1)``
    # columns above would drop it).
    st["sv_pct_incl"] = st.groupby(["goalie_id", "season"], sort=False)["save_fraction"].transform(
        lambda s: s.ewm(halflife=config.EWM_HALFLIFE, min_periods=1).mean()
    )
    st["gaa_incl"] = st.groupby(["goalie_id", "season"], sort=False)["gaa_game"].transform(
        lambda s: s.ewm(halflife=config.EWM_HALFLIFE, min_periods=1).mean()
    )

    # ---------------------------------------------------------------------
    # EXPECTED STARTER, resolved from STRICTLY-PRIOR workload AND
    # STRICTLY-PRIOR availability.
    #
    # The expected starter entering game t is the AVAILABLE goalie with the
    # most starts for that team BEFORE t — availability resolved strictly
    # prior to ``when`` from the combined Out/IR/Doubtful injury replay and
    # the non-medical leave ledger, never from game t's own boxscore. This
    # is deliberately NOT the decision goalie recorded in game t's own
    # boxscore: that identity is only knowable after the game, so selecting
    # on it leaked current-game information into a pre-game feature, AND it
    # could not resolve at all for a scheduled game (no boxscore exists
    # yet), which left every goalie feature 100% null on the slate the
    # model actually predicts.
    #
    # Only genuine starts count (TOI >= MIN_GOALIE_TOI_MINUTES): a short
    # relief appearance is not a start and must not win the workload vote.
    # Ties break on the most recent start, then goalie id, so the choice is
    # deterministic.
    # ---------------------------------------------------------------------
    _starts = st[st["is_start"]].copy()
    g_dates: dict[str, np.ndarray] = {}
    g_sv: dict[str, np.ndarray] = {}
    g_gaa: dict[str, np.ndarray] = {}
    g_season: dict[str, np.ndarray] = {}
    g_ga: dict[str, np.ndarray] = {}
    g_sa: dict[str, np.ndarray] = {}
    g_toi: dict[str, np.ndarray] = {}
    g_names: dict[str, list[str]] = {}
    g_teams: dict[str, np.ndarray] = {}
    for gid_, grp in _starts.groupby("goalie_id", sort=False):
        grp = grp.sort_values(["gameday", "game_id"])
        g_dates[gid_] = grp["gameday"].to_numpy(dtype="datetime64[ns]")
        g_sv[gid_] = pd.to_numeric(grp["sv_pct_incl"], errors="coerce").to_numpy(float)
        g_gaa[gid_] = pd.to_numeric(grp["gaa_incl"], errors="coerce").to_numpy(float)
        g_season[gid_] = pd.to_numeric(grp["season"], errors="coerce").to_numpy(float)
        g_ga[gid_] = pd.to_numeric(grp["goals_against"], errors="coerce").to_numpy(float)
        g_sa[gid_] = pd.to_numeric(grp["shots_faced"], errors="coerce").to_numpy(float)
        g_toi[gid_] = pd.to_numeric(grp["toi_min"], errors="coerce").to_numpy(float)
        g_names[gid_] = [str(x or "") for x in grp["goalie_name"]]
        g_teams[gid_] = grp["team_abbr"].to_numpy()
    # Candidate workload is TEAM/season-specific, not all-club career starts.
    team_goals: dict[str, list[tuple[np.datetime64, str, float]]] = {}
    for r in _starts.sort_values(["gameday", "game_id"]).itertuples(index=False):
        team_goals.setdefault(str(r.team_abbr), []).append(
            (pd.Timestamp(r.gameday).to_datetime64(), str(r.goalie_id), float(r.season)))

    roster_snapshots: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    if rosters is not None and {"player_id", "team", "snapshot_at"} <= set(rosters.columns):
        snap = rosters.copy()
        snap["snapshot_at"] = pd.to_datetime(snap["snapshot_at"], errors="coerce", utc=True)
        snap = snap.dropna(subset=["snapshot_at", "player_id", "team"])
        snap["player_id"] = snap["player_id"].map(_goalie_id)
        roster_snapshots = list(snap.groupby("snapshot_at", sort=True))

    # Per-capture membership, flattened ONCE (2026-10-13 run-log review): the
    # body below used to run ``rows["player_id"].astype(str) == gid_`` (plus
    # two more full-column astype passes for the team sets) for every goalie
    # candidate of every game — pandas work on a frame that never changes
    # within a run. The dicts are exactly those three expressions, evaluated
    # once each; capture-time eligibility and every branch are unchanged.
    _roster_views: list[tuple[pd.Timestamp, dict, frozenset, bool]] = []
    for _at, _rows in roster_snapshots:
        _members: dict[str, set] = {}
        for _pid, _team in zip(_rows["player_id"].astype(str),
                               _rows["team"].astype(str)):
            _members.setdefault(_pid, set()).add(_team)
        _roster_views.append((_at, _members,
                              frozenset(_rows["team"].astype(str)),
                              ("complete" in _rows.columns
                               and bool(_rows["complete"].eq(True).all()))))

    def _roster_allows(gid_: str, team: str, decision) -> bool:
        # Capture-time membership: later snapshots cannot rewrite history.
        cut = pd.to_datetime(decision, errors="coerce", utc=True)
        if pd.isna(cut):
            return True  # unknown membership is not proof of an exclusion
        eligible = [view for view in _roster_views
                    if view[0] < cut and cut - view[0] <= pd.Timedelta(hours=ingestion.ROSTER_CACHE_TTL_HOURS)]
        if not eligible:
            return True
        _, members, team_set, complete = eligible[-1]
        memberships = members.get(gid_, set())
        if memberships:
            return memberships == {team}
        # Incomplete captures support positive knowledge only. Absence is an
        # exclusion only in a complete capture of this team's roster.
        return not (complete and team in team_set)

    # ---------------------------------------------------------------------
    # AVAILABILITY GATE — strictly prior, never inferred from appearances.
    #
    # ``stints`` is the combined exclusion table (Out/IR/Doubtful injury
    # snapshot replay + the non-medical leave ledger replay, both carrying
    # announcement/capture timestamps in ``snapshot_times``). A goalie with
    # a known-prior exclusion cannot win the workload vote for ``when``;
    # the vote itself is unchanged and the fallback follows the same
    # opportunity order over the remaining goalies, so a sidelined
    # starter's backup is served with HIS OWN strictly-prior form — an
    # unavailable man's stats are never served. Pre-archive history stays
    # honestly unresolved (NaN) rather than inferred healthy.
    # ---------------------------------------------------------------------
    _ids: list[str] = (list(stints[injury_stints.OUT_PLAYER].astype(str).unique())
                       if stints is not None and len(stints) else [])
    # One grouping + one name index, reused by every availability probe below
    # (2026-10-13 run-log review): _goalie_excluded used to re-filter the
    # whole stints frame for every candidate of every game — hundreds of
    # pandas scans per call, each deep-copying frame.attrs through
    # __finalize__ — which is the silent window between "team roster snapshot
    # applied" and "injury source 'espn': N stints bound" in the run log.
    # Neither index changes what is looked up; they only stop recomputing it.
    _by_player = injury_stints.stints_by_player(stints)
    # One parse of the fixed snapshot sequence for every goalie probe below
    # (2026-10-26 run-log review): is_unavailable re-scanned ~4,500 instants
    # per probe; the array answers the identical latest-prior-snapshot.
    _snap_ns = injury_stints.snapshot_ns_array(
        stints.attrs.get("snapshot_times", ())
        if stints is not None else ())
    _names_by_pid: dict[str, list[str]] = {}
    for _pid in _ids:
        _rows = _by_player.get(_pid)
        if _rows is None or "player_name" not in _rows.columns:
            continue
        _names = _rows["player_name"].dropna().unique()
        if len(_names):
            _names_by_pid[_pid] = [str(x) for x in _names]
    # Surname inverted name index (2026-10-19 run-log review): the name
    # fallback below used to re-normalise and re-compare all ~553 exclusion
    # identities for every goalie candidate of every game (~10ms a probe,
    # minutes a run). Normalising each exclusion name once and indexing by
    # surname makes every probe a dict lookup applying the SAME predicate
    # and the SAME uniqueness rule — byte-identical verdicts, ~1/500 the
    # string work.
    _exact_name_to_pids: dict[str, set[str]] = {}
    _surname_to_names: dict[str, list[tuple[str, str]]] = {}
    for _pid, _nms in _names_by_pid.items():
        for _nm in _nms:
            _norm = injury_stints.normalise_player_name(_nm)
            if not _norm:
                continue
            _exact_name_to_pids.setdefault(_norm, set()).add(_pid)
            _surname_to_names.setdefault(_norm.split()[-1], []).append((_pid, _norm))

    def _goalie_excluded(gid_: str, cut, name: str) -> bool:
        """Is THIS goalie known unavailable at ``cut`` (strictly prior)?

        Identity resolves by direct goalie id first, then by the boxscore's
        abbreviated name ("C. Hellebuyck") against the exclusion rows'
        full names through the same normalised bridge.
        """
        if stints is None or not len(stints):
            return False
        if gid_ in _ids:
            return bool(injury_stints.is_unavailable(
                stints, gid_, pd.Timestamp(cut), strict_start=True,
                by_player=_by_player, snapshot_ns=_snap_ns))
        nm = name
        if not nm:
            return False
        # Collect every exclusion id whose full name matches the boxscore's
        # abbreviated name. An initial ("C. Hellebuyck") is inherently
        # ambiguous, so the match must be UNIQUE before any exclusion acts —
        # the same wrong-person-is-worse-than-no-exclusion rule the bridge
        # applies to ambiguous names. Two matches on one surname+initial:
        # nobody is benched on a guess.
        # Same verdicts as the old scan via names_match_player: the boxscore
        # side is normalised once per probe, the exclusion side once per run
        # above. Exact normalised names hit directly; only same-surname rows
        # can satisfy the initial-plus-surname rule — every (pid, name) the
        # old scan could collect is still collected, so the uniqueness rule
        # (exactly one pid, else nobody benched on a guess) is unchanged.
        _norm_nm = injury_stints.normalise_player_name(nm)
        if not _norm_nm:
            return False
        hits: set[str] = set(_exact_name_to_pids.get(_norm_nm, ()))
        _parts = _norm_nm.split()
        if len(_parts) >= 2:
            for _pid_c, _norm_full in _surname_to_names.get(_parts[-1], ()):
                if _pid_c in hits:
                    continue
                _full_parts = _norm_full.split()
                if len(_full_parts) >= 2:
                    _fa, _fb = _parts[0], _full_parts[0]
                    if ((len(_fa) == 1 and _fb.startswith(_fa))
                            or (len(_fb) == 1 and _fa.startswith(_fb))):
                        hits.add(_pid_c)
        if len(hits) != 1:
            return False
        return bool(injury_stints.is_unavailable(
            stints, next(iter(hits)), pd.Timestamp(cut), strict_start=True,
            by_player=_by_player, snapshot_ns=_snap_ns))

    # ------------------------------------------------------------------
    # PIT-CONFIRMED STARTERS (preview goalie order, game-scoped).
    #
    # ``confirmed`` is the frozen ``nhl_pregame_goalie_starters`` table
    # (or a {(game_id, side): starter_name} dict in tests). ``None`` loads
    # the artifact here, inside the function, so the decided-history path
    # and the slate path resolve confirmations through the identical
    # source with zero call-site divergence. A confirmation binds exactly
    # one (game_id, side); the announcement < puck-drop gate already held
    # at freeze time, and is re-checked against the game's own start below.
    # ------------------------------------------------------------------
    _confirmed: dict[tuple[str, str], tuple[str, object]] = {}
    try:
        _conf_src = confirmed
        if _conf_src is None:
            try:
                from . import pit_availability as _pa
            except Exception:  # noqa: BLE001
                import pit_availability as _pa  # type: ignore
            _conf_src = _pa.load_confirmed_goalies()
        if isinstance(_conf_src, pd.DataFrame) and len(_conf_src):
            for _r in _conf_src.itertuples(index=False):
                _gid = str(getattr(_r, "game_id", "") or "")
                _side = str(getattr(_r, "side", "") or "")
                _nm = str(getattr(_r, "starter_name", "") or "")
                if _gid and _side and _nm:
                    _confirmed.setdefault(
                        (_gid, _side),
                        (_nm, getattr(_r, "announced_at_utc", None)))
        elif isinstance(_conf_src, dict):
            for (_kg, _ks), _vn in _conf_src.items():
                if _vn:
                    _confirmed.setdefault((str(_kg), str(_ks)),
                                          (str(_vn), None))
    except Exception:  # noqa: BLE001
        _confirmed = {}

    def _confirmed_starter(game_id, side, decision):
        """The PIT-confirmed starter name for (game, side), or None."""
        hit = _confirmed.get((str(game_id), str(side)))
        if not hit:
            return None
        name, announced = hit
        if announced is not None and decision is not None:
            try:
                if pd.Timestamp(announced) >= pd.Timestamp(decision):
                    return None
            except Exception:  # noqa: BLE001
                pass
        return name

    def _name_bridges(cand: str, conf: str) -> bool:
        """Does the boxscore name resolve to the preview's confirmed name?

        Exact normalised match, else initial-plus-surname ("J. Dobes" ==
        "Jakub Dobes"). The uniqueness rule lives with the caller: among a
        team's 2-3 candidates the bridge must hit exactly one, else nobody
        jumps the queue on a guess.
        """
        a = injury_stints.normalise_player_name(cand)
        b = injury_stints.normalise_player_name(conf)
        if not a or not b:
            return False
        if a == b:
            return True
        pa_ = a.split()
        pb_ = b.split()
        if len(pa_) < 2 or len(pb_) < 2 or pa_[-1] != pb_[-1]:
            return False
        fa, fb = pa_[0], pb_[0]
        return ((len(fa) == 1 and fb.startswith(fa))
                or (len(fb) == 1 and fa.startswith(fb)))

    def _season_line(gid_: str, seas: float, n_before: int) -> tuple[float, float, float]:
        """(sv_pct, gaa, starts) of ``gid_`` in season ``seas`` over his
        strictly-prior start prefix — pooled counts, so the line a reader
        compares against the league's season table is the season line."""
        if not (isinstance(seas, float) and np.isfinite(seas)):
            return np.nan, np.nan, 0.0
        mask = g_season[gid_][:n_before] == seas
        n_season = int(np.count_nonzero(mask))
        if n_season <= 0:
            return np.nan, np.nan, 0.0
        ga = np.nansum(g_ga[gid_][:n_before][mask])
        sa = np.nansum(g_sa[gid_][:n_before][mask])
        toi = np.nansum(g_toi[gid_][:n_before][mask])
        sv = 1.0 - (ga / sa) if sa > 0 else np.nan
        gaa = ga / (toi / 60.0) if toi > 0 else np.nan
        return float(sv), float(gaa), float(n_season)

    def _expected(team: str, when, seas=float("nan"), decision=None,
                  game_id=None, side=None):
        """(name, form_sv, form_gaa, season_sv, season_gaa, season_starts) of
        the AVAILABLE expected starter entering ``when`` for ``team``.

        A PIT-confirmed starter for (game_id, side) jumps the workload
        queue (still availability-gated); otherwise the strictly-prior
        SEASON-scoped workload vote (most starts in t's own season before
        t), gated by strictly-prior availability; the fallback follows the
        same opportunity order over the remaining goalies. A team with no
        start this season yet (opening night) resolves honest NaN — the
        manifest's "opening-night unknown starter" — rather than naming
        last season's workhorse who may not even be on the roster anymore.
        Every candidate excluded -> honest NaN.
        """
        entries = team_goals.get(str(team) or "")
        if not entries or when is None or pd.isna(when):
            return "", np.nan, np.nan, np.nan, np.nan, np.nan
        cut = pd.Timestamp(when).to_datetime64()
        workload: dict[str, tuple[int, np.datetime64]] = {}
        for day, gid_, start_season in entries:
            if day < cut and start_season == seas:
                count, _ = workload.get(gid_, (0, day))
                workload[gid_] = (count + 1, day)
        candidates: list[tuple[tuple, str, int]] = []
        for gid_, (count, last_day) in workload.items():
            n_before = int(np.searchsorted(g_dates[gid_], cut, side="left"))
            # A prior observed start for a different club is positive evidence
            # of a move. It never proves health and never reads tonight's line.
            if n_before <= 0 or g_teams[gid_][n_before - 1] != team:
                continue
            if not _roster_allows(gid_, team, decision):
                continue
            candidates.append(((count, last_day, gid_), gid_, n_before))
        # Opportunity order: most season starts first, then recency, then id.
        candidates.sort(key=lambda c: c[0], reverse=True)
        order = candidates
        if game_id is not None and side is not None:
            conf = _confirmed_starter(game_id, side, decision)
            if conf is not None:
                hits = [c for c in candidates
                        if _name_bridges(g_names[c[1]][c[2] - 1], conf)]
                if len(hits) == 1:
                    # The confirmed man jumps the queue; the loop below
                    # still gates him on availability, so a scratched
                    # confirmed starter honestly falls back to the vote.
                    order = hits + [c for c in candidates if c != hits[0]]
        for _, gid_, n_before in order:
            name = g_names[gid_][n_before - 1]
            exclusion_cut = injury_stints._utc_naive(decision) if decision is not None else pd.NaT
            if pd.isna(exclusion_cut):
                exclusion_cut = pd.Timestamp(cut)
            if _goalie_excluded(gid_, exclusion_cut, name):
                continue
            s_sv, s_gaa, n_season = _season_line(gid_, seas, n_before)
            return (name,
                    float(g_sv[gid_][n_before - 1]),
                    float(g_gaa[gid_][n_before - 1]),
                    s_sv, s_gaa, n_season)
        # No available candidate (or none resolvable): honest NaN.
        return "", np.nan, np.nan, np.nan, np.nan, np.nan

    ladder_rows = []
    for side in ("home", "away"):
        f_sv, f_gaa, names = [], [], []
        s_sv, s_gaa, s_starts = [], [], []
        for r in games.itertuples(index=False):
            gid = str(getattr(r, "game_id", ""))
            team = str(getattr(r, f"{side}_team", "") or "")
            when = pd.to_datetime(getattr(r, "gameday", None), errors="coerce")
            seas_num = pd.to_numeric(getattr(r, "season", None), errors="coerce")
            seas = float(seas_num) if pd.notna(seas_num) else _nhl_season_of(when)
            nm_, form_sv, form_gaa, ss, sg, ns = _expected(
                team, when, seas, getattr(r, "start_time_utc", None),
                gid, side)
            f_sv.append(form_sv); f_gaa.append(form_gaa); names.append(nm_)
            s_sv.append(ss); s_gaa.append(sg); s_starts.append(ns)
            if pd.notna(ns):
                ladder_rows.append({"game_id": gid, "team": team,
                                    "goalie_starts": ns})
        # MODEL features: the expected starter's strictly-prior season-scoped
        # EWM form and season-to-date starts (the workload/experience diff).
        per_game[f"goalie_sv_pct_{side}"] = f_sv
        per_game[f"goalie_gaa_{side}"] = f_gaa
        per_game[f"goalie_starts_{side}"] = s_starts
        # SERVING contract (the game-card pair, display only): his
        # SEASON-TO-DATE pooled line — the number a reader compares against
        # the league's own season table.
        per_game[f"g_{side}_name"] = names
        per_game[f"g_{side}_sv_pct"] = s_sv
        per_game[f"g_{side}_gaa"] = s_gaa
        per_game[f"g_{side}_starts"] = s_starts
    ladder = pd.DataFrame(ladder_rows, columns=["game_id", "team", "goalie_starts"])
    return per_game, ladder


# ---------------------------------------------------------------------------
# Candidate-pool serving (shared by the decided and slate builders)
# ---------------------------------------------------------------------------
def _attach_candidate_features(df: pd.DataFrame, ladder: pd.DataFrame,
                               gids: pd.Index) -> pd.DataFrame:
    """Serve every trailing candidate family onto a game frame.

    Every NHL_TRAILING_SPECS metric appears exactly once per representation —
    the home−away diff and the raw per-side levels — under its family prefix
    (config.CANDIDATE_FAMILIES; config.NHL_CANDIDATE_COLS is derived from the
    same specs). Columns the ladder could not derive are all-NaN. One concat
    (pandas fragmentation otherwise degrades every later operation).
    """
    if not NHL_TRAILING_SPECS:
        return df
    sides: dict[str, np.ndarray] = {}
    for metric, windows in NHL_TRAILING_SPECS.items():
        for w in windows:
            col = f"{metric}_{w}"
            home_v, away_v = _per_side(ladder, gids, col)
            sides[f"nhl_{col}_diff"] = home_v - away_v
            sides[f"nhl_{col}_home"] = home_v
            sides[f"nhl_{col}_away"] = away_v
    return pd.concat([df, pd.DataFrame(sides, index=df.index)], axis=1)


def _record_frame(events: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team): the record that team ENTERED the game
    with, CURRENT-SEASON scoped (MLB ``compute_season_records`` / NFL
    ``features._record_frame`` parity — records reset across the
    offseason): the cumulative counter is grouped by (team, season) and
    taken strictly prior (the row's own flag subtracted), so a season
    opener reads 0-0 instead of the franchise's multi-season tally — the
    unseasoned groupby printed career numbers like ``102-76`` on the game
    cards, and a game's own result never enters its own record. Ties are
    never counted (no ties in the shootout era; a 0.5 flag is an
    undecided row and contributes to neither counter).
    """
    cols = ["game_id", "team", "record"]
    if events is None or not len(events):
        return pd.DataFrame(columns=cols)
    srt = events.sort_values(["gameday", "game_id"]).copy()
    groups = [srt["team"], srt["season"]]
    flags = pd.to_numeric(srt["team_win"], errors="coerce")
    win = (flags == 1.0).astype(float)
    loss = (flags == 0.0).astype(float)
    prior_w = win.groupby(groups, sort=False).cumsum() - win
    prior_l = loss.groupby(groups, sort=False).cumsum() - loss
    srt["record"] = [f"{int(w)}-{int(l)}" for w, l in zip(prior_w, prior_l)]
    return srt[cols].reset_index(drop=True)


def _attach_records(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Attach each row's entering current-season W-L record (keyed by
    game_id + team). A missing entry renders quiet (never fabricated)."""
    out = df.copy()
    rec = _record_frame(events)
    if rec.empty or "game_id" not in out.columns:
        return out
    key = (rec.astype({"game_id": str})
           .drop_duplicates(["game_id", "team"])
           .set_index(["game_id", "team"])["record"])
    for side in ("home", "away"):
        idx = pd.MultiIndex.from_arrays([
            out["game_id"].astype(str), out[f"{side}_team"].astype(str)])
        out[f"{side}_record"] = key.reindex(idx).to_numpy()
    return out


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Player pool: the 3 shipped rollup XPM columns
# ---------------------------------------------------------------------------
#: Situation code -> metric label. The pool aggregates on the raw situation
#: code; the feature name uses the metric, matching the rating table's labels.
#: SITUATION-FIRST, because that is the direction the pool is keyed on.
#:
#: Production ratings carry ONE synthetic situation (scenario F, adopted
#: 2026-11-23): EVO+PPO+PK summed inside each player-game, rated as XPM. The
#: split labels remain mapped so a split ratings table (the unit fixtures and
#: the historical arm frames) still produces its own columns.
_SITUATION_METRIC = {"5on5": "EVO", "5on4": "PPO", "4on5": "PK",
                     _pr.SITUATION_COMBINED: "XPM"}

#: Metrics whose position pools are collapsed to one column per
#: representation. Production's combined XPM pool is position-free (scenario
#: B, adopted 2026-11-23); split labels keep their position columns for the
#: unit fixtures and historical arm frames.
_POSITION_ROLLUP = {"XPM"}

PLAYER_POOL_POSITIONS = ("C", "L", "R", "D")

#: Position prior for a side with no pool row. NEVER 0: "unknown" must not read
#: as "no offence", which would tell the model the side is deliberately inert.
_POSITION_PRIOR = {
    "EVO": {"C": 0.660, "L": 0.721, "R": 0.698, "D": 0.169},
    "PPO": {"C": 1.581, "L": 1.627, "R": 1.518, "D": 0.630},
}
# Re-measured 2026-09-27 from the v1.1 game-grain pool distribution (2,792
# decided games, the run's own coverage table): the retired constants were on
# the old season-grain scale (12x off for EVO centers) and ranked positions
# wrongly. The prior is the all-teams position mean; per-game team spread is
# the feature, the prior only seeds the season-opener fallback slate.

#: The SHIPPED produced set, in canonical order. A pool built from split
#: ratings emits that table's position columns instead (EVO/PPO/PK);
#: production's combined ratings table emits exactly these 3 rolled XPM
#: columns (the unweighted C/L/R/D mean).
PLAYER_POOL_COLS = [
    f"pl_{metric.lower()}_{rep}"
    for metric in ("XPM",)
    for rep in ("away", "home", "diff")
]

#: Served individual-xG triplet: same four-situation bucket, window and
#: position rollup as the adopted XPM pool, rated on ``I_F_xGoals``.
PLAYER_POOL_XG_COLS = list(config.NHL_PLAYER_XG_COLS)

#: Receipt for the injury flag. NOT a model input. Zero means a covered,
#: timestamped report window with no removals; NaN means report coverage or an
#: exact pregame decision timestamp is unavailable.
PLAYER_POOL_DIAGNOSTIC_COLS = [
    "pl_il_out_fraction",
    # Rolled pool receipts: fraction of the four position pools that fell back
    # to the measured prior. NOT model inputs; monitoring uses them so a
    # position-free column can still report measured coverage honestly.
    *[f"pl_xpm_{rep}_default" for rep in ("away", "home", "diff")],
]

#: Same receipts for the trial xG pool; monitoring-only, never model inputs.
PLAYER_POOL_XG_DIAGNOSTIC_COLS = [
    *[f"pl_xg_{rep}_default" for rep in ("away", "home", "diff")],
]


def add_player_pool_features(
    games: pd.DataFrame,
    *,
    player_ratings: pd.DataFrame | None = None,
    stints: pd.DataFrame | None = None,
    stints_sources: dict | None = None,
    pool_metric: str | None = None,
) -> pd.DataFrame:
    """Attach the MLB-structural player-pool columns.

    Four position pools x three representations for every split situation
    label the ratings table carries. Production ratings are the combined
    EVO+PPO+PK bucket, rolled up to three position-free ``pl_xpm_*`` columns
    (the unweighted C/L/R/D mean); a split ratings table still emits its
    EVO/PPO/PK position columns, which is how the unit fixtures and
    historical arm frames are exercised. Structurally this
    mirrors MLB's ``batter_shifted`` -> ``batter_rolling`` -> ``batter_ratings``
    -> ``lineup_pool`` -> ``lineup_agg`` sequence: game-grain player stats,
    trailing 30 played games, one most-recent pregame rate per player, exact
    binary injury exclusion, and the mean of the surviving roster. A player's
    rating remains unchanged on all of his prior games; injury affects only the
    target game's candidate-pool membership. Hockey retains every eligible
    skater rather than MLB's top-nine cut.

    Ratings and target games join by team and source-game date < target-game
    date. Injury status is replayed from complete ESPN snapshots and only exact
    Out / Injured Reserve / IR / Doubtful remove a candidate. Snapshot capture
    must be strictly earlier than the exact puck-drop timestamp; unknown
    history is never inferred as healthy, and postgame snapshots cannot alter
    the game's pool. Boxscore appearance/nonappearance is not injury evidence.

    ``pool_metric`` is an experiment-only override. The shipped call leaves it
    ``None`` (the situation->metric map above); ``add_expected_goals_features``
    passes ``"XG"`` to build the individual-xG triplet from a combined xG
    ratings table without touching the adopted XPM columns.
    """
    situation_metric = (_SITUATION_METRIC if pool_metric is None
                        else {_pr.SITUATION_COMBINED: pool_metric})
    position_rollup = (_POSITION_ROLLUP if pool_metric is None
                       else {pool_metric})
    position_prior = _POSITION_PRIOR if pool_metric is None else {}
    date_col = "gameday" if "gameday" in games.columns else "game_date"
    df = games.copy().reset_index(drop=True)
    # Normalise ONCE and use the converted series everywhere. Reaching for
    # df[date_col].dt later assumes the caller handed us datetimes, and a
    # string-typed date column raises deep inside a MultiIndex reindex where
    # the cause is three lines away from the mistake.
    d = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    df["_d"] = d

    if "season" not in df.columns:
        df["_season"] = d.dt.year
    else:
        df["_season"] = pd.to_numeric(df["season"], errors="coerce")
    # MLB's grid: SELECT DISTINCT game_date, team, over BOTH sides of the sheet.
    #
    # The season MUST be renamed to `season`, not left as `_season`. The pool
    # expansion and the appearance derivation both take a games frame that
    # "already carries a season column" as authoritative and fall back to
    # `game_date.dt.year` when they do not see one -- and the calendar year is
    # not the season. A game on 2025-01-15 is season 2024; read as 2025 it
    # looks for a rating stamped 2025-04-17, which is three months in its
    # future, so the served-recency filter drops it and that side has no pool
    # at all.
    #
    # That is not a missing feature, it is a MISSING FEATURE THAT LOOKS LIKE
    # A DELIBERATE ONE: from January to March every side in the league fell
    # back to the position prior, every pl_* column froze at its prior,
    # and the injury flag had no pool to remove anyone from -- so the flag read
    # as 0% covered for four months of every season while October to December
    # looked perfectly healthy.
    grid_cols = ["_d", "_season"] + [
        c for c in ("game_id", "start_time_utc") if c in df.columns]
    game_grid = df[grid_cols].rename(columns={"_d": "game_date",
                                               "_season": "season"})
    grid = pd.concat([
        game_grid.assign(team=df["home_team"].to_numpy()),
        game_grid.assign(team=df["away_team"].to_numpy()),
    ], ignore_index=True).dropna(subset=["game_date"]).drop_duplicates()

    if player_ratings is None:
        player_ratings = _load_player_ratings()
    sources = None
    if stints is None:
        stints, sources = _load_injury_stints(player_ratings, grid, games)
    if stints_sources:
        # A pre-combined availability table (shared with the goalie family)
        # arrives with per-source provenance: the gate below covers every
        # layer it carries, each on its own PIT contract.
        sources = dict(stints_sources)

    if sources is None and stints is not None and len(stints):
        # Explicitly supplied intervals still need capture provenance; a
        # caller-provided ad-hoc report-date table cannot bypass the PIT gate.
        stints.attrs["snapshot_times"] = list(
            stints.attrs.get("snapshot_times", []))

    il_bound = False
    accepted_snapshot_times: list[pd.Timestamp] = []
    if sources is not None:
        # Gate each captured feed on its own provenance, including a valid
        # all-clear archive with zero open injury intervals. Only snapshots
        # from a source that passes the PIT checks count as known coverage.
        gated = []
        for name, src in sources.items():
            part = src.get("stints")
            if part is None:
                continue
            try:
                injury_stints.assert_pit(
                    player_ratings, part, decided_max_date=d.max(),
                    window_end=src.get("window_end"),
                    snapshot_based=bool(src.get("snapshot_based")))
                gated.append(part)
                if len(part):
                    il_bound = True
                accepted_snapshot_times.extend(
                    injury_stints._utc_naive(t)
                    for t in src.get("snapshot_times", [])
                    if pd.notna(injury_stints._utc_naive(t)))
                _log_once(logging.INFO,
                          "injury source %r: %d stints bound through %s",
                          name, len(part), src.get("window_end"))
            except injury_stints.PitViolation as exc:
                logger.warning(
                    "injury source %r dropped; the unfiltered pool is used "
                    "for it: %s", name, exc)
        stints = pd.concat(gated, ignore_index=True) if gated else pd.DataFrame()
        stints.attrs["snapshot_based"] = bool(accepted_snapshot_times)
        stints.attrs["snapshot_history"] = bool(accepted_snapshot_times)
        stints.attrs["snapshot_times"] = accepted_snapshot_times
    elif stints is not None and len(stints):
        # A caller that passed its own stints keeps the single-source gate.
        try:
            injury_stints.assert_pit(
                player_ratings, stints, decided_max_date=d.max(),
                window_end=stints.attrs.get("window_end"),
                snapshot_based=bool(stints.attrs.get("snapshot_based")))
            il_bound = True
            accepted_snapshot_times = [
                injury_stints._utc_naive(t)
                for t in stints.attrs.get("snapshot_times", [])
                if pd.notna(injury_stints._utc_naive(t))]
        except injury_stints.PitViolation as exc:
            logger.warning(
                "IL filter falling back to the unfiltered pool: %s", exc)
            stints = None

    if not accepted_snapshot_times and stints is not None:
        accepted_snapshot_times = [
            injury_stints._utc_naive(t)
            for t in stints.attrs.get("snapshot_times", [])
            if pd.notna(injury_stints._utc_naive(t))]
    accepted_snapshot_times = sorted(set(accepted_snapshot_times))
    snapshot_coverage = bool(accepted_snapshot_times)

    # Keep provenance on the combined frame: pandas concat does not preserve
    # DataFrame.attrs, and the pool predicate needs strict snapshot semantics.
    if stints is not None and snapshot_coverage:
        stints.attrs["snapshot_based"] = True
        stints.attrs["snapshot_history"] = True
        stints.attrs["snapshot_times"] = accepted_snapshot_times

    # The build below is the longest silent stretch left in Phase 3: the
    # 2026-10-13 log went 195 s with no output between the last injury-source
    # line and the receipt at the end of this function (473 s on the same
    # span before the run-time review, which also collapsed a 1,651 s silence
    # just above it). Work with no line at all is indistinguishable from a
    # hung kernel, so the side-dates about to be expanded are stated BEFORE
    # the work starts.
    # Name the metric being built: each feature build runs this twice (the
    # shipped XPM pool, then the xG pool), and identical counts otherwise
    # make the two blocks indistinguishable in the log.
    _pool_label = (pool_metric or "XPM")
    logger.info("player pool build (%s): %d side-date(s), %d injury "
                "interval(s) -> healthy-pool rates", _pool_label, len(grid),
                0 if stints is None else len(stints))
    # The pool consumes the rate arm the rating builder selected
    # (final_rate_per60 = raw under the shipped scenario F). Split fixtures
    # that carry only shrunk_rate_per60 keep the historical default.
    rate_col = (_pr.OUT_FINAL_RATE
                if _pr.OUT_FINAL_RATE in player_ratings.columns
                else _pr.OUT_SHRUNK_RATE)
    pool, audit = injury_stints.team_game_rates(
        player_ratings, stints=stints, games=grid, rate_col=rate_col,
        rosters=_load_team_rosters(grid))
    if not len(pool):
        logger.warning("player pool produced no rows; every side falls back "
                       "to the position prior")
        pool = pd.DataFrame(columns=["_pd", "team", "position", "metric",
                                     "rate", "n_players"])

    pool = pool.rename(columns={"game_date": "_pd"}) \
        if "game_date" in pool.columns else pool
    if len(pool):
        pool["metric"] = pool["situation"].map(situation_metric)

    hk = pd.MultiIndex.from_arrays([df["_d"], df["home_team"]])
    ak = pd.MultiIndex.from_arrays([df["_d"], df["away_team"]])

    # The active situation map is keyed situation -> metric, so the loop variables
    # are (situation, metric) in that order. Getting this backwards silently
    # matched NOTHING: every group lookup came back empty, the pool columns
    # were never created, and the feature contract reported them as
    # uncovered. That is the failure mode to fear here -- not a crash, a
    # contract that quietly loses its served columns.

    # Coverage provenance: which sides were served the position prior because
    # the pool had NO row for them. Non-null pl_* is not proof of measured
    # coverage (2026-10-06 audit §E) — the run log states the fallback count
    # so a silent pool outage reads as one, and monitoring.coverage excludes
    # those values from pct_measured.
    fb_home = np.zeros(len(df), dtype=bool)
    fb_away = np.zeros(len(df), dtype=bool)
    # XPM (the combined pool) has no hardcoded no-pool prior; use this run's
    # measured all-teams position mean, matching the six-arm arm-F build.
    # EVO/PPO keep their constants for the split fixtures.
    measured_prior = (
        pool.groupby(["metric", "position"])["rate"].mean().to_dict()
        if len(pool) else {}
    )
    present = set(pool["situation"].dropna()) if len(pool) else set()
    metrics = [metric for sit, metric in situation_metric.items()
               if sit in present]
    if not metrics:
        # No pool rows at all: still emit the shipped contract seeded from the
        # prior rather than silently dropping the three columns.
        metrics = [pool_metric
                   or _pr.SITUATION_LABELS[_pr.SITUATION_COMBINED]]
    for metric in metrics:
        tag = metric.lower()
        rolled = metric in position_rollup
        agg_home = np.zeros(len(df), dtype=float)
        agg_away = np.zeros(len(df), dtype=float)
        agg_diff = np.zeros(len(df), dtype=float)
        default_home = np.zeros(len(df), dtype=float)
        default_away = np.zeros(len(df), dtype=float)
        n_positions = 0
        for pos in PLAYER_POOL_POSITIONS:
            # An unknown side gets the position prior, never NaN and never 0.
            # NaN would read as "no data about this side" to a coverage audit
            # and as "uninformative" to a tree; 0 would read as "deliberately
            # inert". The prior is the measured default and says neither.
            if metric in position_prior:
                prior = position_prior[metric][pos]
            else:
                prior = measured_prior.get((metric, pos))
                if prior is None or not np.isfinite(prior):
                    vals = [v for (m, _p), v in measured_prior.items()
                            if m == metric and np.isfinite(v)]
                    prior = float(np.mean(vals)) if vals else 0.0
            h = np.full(len(df), prior, dtype=float)
            a = np.full(len(df), prior, dtype=float)
            sel = pool[(pool["metric"] == metric) & (pool["position"] == pos)] \
                if len(pool) else pool
            if len(sel):
                r = sel.set_index(["_pd", "team"])["rate"]
                miss_h = np.isnan(r.reindex(hk).to_numpy(dtype=float))
                miss_a = np.isnan(r.reindex(ak).to_numpy(dtype=float))
                h = np.where(miss_h, prior, r.reindex(hk).to_numpy(dtype=float))
                a = np.where(miss_a, prior, r.reindex(ak).to_numpy(dtype=float))
            else:
                miss_h = np.ones(len(df), dtype=bool)
                miss_a = np.ones(len(df), dtype=bool)
            fb_home |= miss_h
            fb_away |= miss_a
            if rolled:
                agg_home += h
                agg_away += a
                agg_diff += h - a
                default_home += miss_h
                default_away += miss_a
                n_positions += 1
            else:
                df[f"pl_{tag}_{pos.lower()}_away"] = a
                df[f"pl_{tag}_{pos.lower()}_home"] = h
                df[f"pl_{tag}_{pos.lower()}_diff"] = h - a
        if rolled:
            # Position-free rollup: the unweighted mean of the four
            # position-level pool values, kept in per-60 units. Same rule as
            # the adopted B experiment, so diff = mean(home - away) exactly.
            denom = float(n_positions) if n_positions else 1.0
            df[f"pl_{tag}_away"] = agg_away / denom
            df[f"pl_{tag}_home"] = agg_home / denom
            df[f"pl_{tag}_diff"] = agg_diff / denom
            # Coverage receipt, not a feature: 0.0 means every position was
            # measured, 1.0 means every position fell back to its prior.
            df[f"pl_{tag}_away_default"] = default_away / denom
            df[f"pl_{tag}_home_default"] = default_home / denom
            df[f"pl_{tag}_diff_default"] = (
                (default_home + default_away) / (2.0 * denom))

    # Visible receipt for the flag, NOT a model input (MLB applies a flag and
    # emits no injury column). Unknown report periods remain NaN rather than
    # looking like confirmed full availability. PER GAME, because the question
    # it answers is "how much of tonight's pool survived the injury filter";
    # a frame total
    # answers a different one: a single number repeated on every row, which is
    # a receipt wearing a feature's clothes.
    #
    # ``n_unavailable`` is a per-SIDE count carried on each of that side's
    # situation x position groups, so it is read with ``max`` and not summed:
    # summing it multiplies it by the number of buckets and reports 85% removed
    # when the true figure is 51%. ``n_players`` IS a per-group count and is
    # summed. Getting that distinction wrong makes a working filter look like a
    # catastrophe, which is its own kind of bug.
    removed = 0.0
    if len(pool):
        per_side = pool.groupby([pool["_pd"], pool["team"]], dropna=False).agg(
            kept=("n_players", "sum"), out=("n_unavailable", "max"))
        share = (per_side["out"]
                 / per_side["kept"].add(per_side["out"]).replace(0.0, np.nan))
        per_game = share.groupby(level=0).mean()
        measured = d.map(per_game)
        removed = float(per_side["out"].sum())
    else:
        measured = pd.Series(np.nan, index=df.index, dtype=float)

    if snapshot_coverage and "snapshot_times" not in stints.attrs:
        snapshot_coverage = False

    if snapshot_coverage:
        # A zero removal is evidence only after at least one complete snapshot
        # was captured before puck drop. Before the archive begins (or when its
        # last known state is too old), keep the diagnostic unknown rather than
        # presenting missing injury history as proof that every player was fit.
        decisions = ([injury_stints._utc_naive(t) for t in df["start_time_utc"]]
                     if "start_time_utc" in df.columns
                     else [pd.NaT] * len(df))
        covered = []
        for decision in decisions:
            known = [captured for captured in accepted_snapshot_times
                     if captured < decision]
            covered.append(bool(
                known and (decision - known[-1]).total_seconds()
                <= injury_stints.STINT_MAX_LAG_DAYS * 86400))
        df["pl_il_out_fraction"] = np.where(
            covered, measured.fillna(0.0).to_numpy(dtype=float), np.nan)
    else:
        df["pl_il_out_fraction"] = np.nan
    logger.info("player pool (%s): %d rows, %d stints, %d player-removals across "
                "%d sides, il_bound=%s, roster: %d covered game(s) "
                "(-%d leavers +%d joiners), wrong-team guard dropped %d, "
                "%d/%d side(s) served >=1 position prior (no pool row)",
                _pool_label, len(pool),
                0 if stints is None else len(stints), int(removed),
                len(pool[["_pd", "team"]].drop_duplicates()) if len(pool) else 0,
                il_bound, audit.get("roster_covered_games", 0),
                audit.get("roster_dropped_players", 0),
                audit.get("roster_added_players", 0),
                audit.get("dropped_wrong_team", 0),
                int(fb_home.sum() + fb_away.sum()), int(2 * len(df)))
    return df.drop(columns=["_d", "_season"])


def add_expected_goals_features(
    games: pd.DataFrame,
    *,
    player_ratings: pd.DataFrame | None = None,
    stints: pd.DataFrame | None = None,
    stints_sources: dict | None = None,
) -> pd.DataFrame:
    """Attach the served individual-xG pool triplet.

    ``player_ratings`` must come from :func:`load_xg_player_ratings` (one
    combined situation over the same four states as XPM, metric ``xg``). The
    resulting ``pl_xg_{away,home,diff}`` columns are additive to the shipped
    XPM triplet; this function never writes or drops ``pl_xpm_*``. Like the
    adopted pool, each representation is the unweighted mean of the four
    position rates and ``diff`` is exactly ``home - away``.
    """
    if player_ratings is None:
        player_ratings = load_xg_player_ratings()
    return add_player_pool_features(
        games, player_ratings=player_ratings, stints=stints,
        stints_sources=stints_sources, pool_metric="XG")


def _load_team_rosters(grid: pd.DataFrame | None) -> pd.DataFrame | None:
    """Captured roster membership (player → team) for pool gating.

    One capture per TTL window (ingestion.ROSTER_CACHE_TTL_HOURS); the pool
    applies it only to games whose puck drop is strictly later than the
    capture, so a stale or partial capture merely covers fewer games. Any
    fetch failure falls back to row-keyed membership — the team-change guard
    in ``_expand_to_games`` still binds — and is never fabricated.
    """
    if grid is None or not len(grid) or "team" not in grid.columns:
        return None
    teams = sorted({str(t) for t in grid["team"].dropna().unique()})
    try:
        rosters = ingestion.load_team_roster_snapshot(teams)
    except Exception as exc:  # noqa: BLE001
        logger.warning("team roster snapshot unavailable (%s); pool membership "
                       "stays row-keyed with the team-change guard", exc)
        return None
    if rosters is None or not len(rosters):
        return None
    _log_once(logging.INFO,
              "team roster snapshot applied: %d player-team row(s) through "
              "%s", len(rosters),
              pd.to_datetime(rosters["snapshot_at"], errors="coerce")
              .max())
    return rosters


def _load_player_ratings(
    metric: str | None = None,
    *,
    combine: bool | None = None,
    require_onice: bool | None = None,
) -> pd.DataFrame:
    """MoneyPuck skater game logs -> a trailing player rating.

    The shipped call (no arguments) builds the combined trailing XPM rating:
    the four source situations (5on5, 5on4, 4on5 and `other` -- the all-in
    bucket adopted 2026-11-23) are summed inside each player-game and rated
    once (scenario F), raw trailing-30 rate. The rated
    value follows ``player_ratings.NHL_PLAYER_METRIC`` (``'xpm'`` default,
    ``'xg'`` legacy). ``combine`` and ``require_onice`` are explicit so the
    trial xG pool can use the same combined construction while keeping the
    shipped path's defaults unchanged.
    """
    metric = _pr.NHL_PLAYER_METRIC if metric is None else metric
    if combine is None:
        combine = metric == _pr.METRIC_XPM
    if require_onice is None:
        # xpm always needs the pair; a combined xG build reuses the same v4
        # cache so a warm host does not trigger the legacy v3 download.
        require_onice = (metric == _pr.METRIC_XPM) or combine
    try:
        games = ingestion.load_moneypuck_player_games(
            seasons=list(config.player_rating_seasons()), use_cache=True,
            require_onice=require_onice)
    except Exception as exc:  # noqa: BLE001
        logger.warning("player ratings unavailable (%s); pool columns use "
                       "position priors", exc)
        return pd.DataFrame()
    if games is None or not len(games):
        logger.warning("MoneyPuck player-game history unavailable; player-pool "
                       "columns use position priors")
        return pd.DataFrame()

    # Both combined served buckets (XPM and individual XG) opt `other` in
    # (all-in). A split build keeps the three tracked states so every label
    # maps to a metric and the split arms stay comparable.
    situations = (tuple(config.PLAYER_RATING_SITUATIONS) if combine
                  else _pr.SITUATIONS)
    games = games[games.situation.isin(situations)].copy()
    source_rows = len(games)
    frame = pd.DataFrame({
        "player_id": games.playerId.astype(str), "player_name": games.name,
        "team": games.playerTeam.map(config.canonical_team),
        "position": games.position, "situation": games.situation,
        "season": pd.to_numeric(games.season, errors="coerce"),
        "game_id": games.gameId.astype(str),
        "game_date": pd.to_datetime(
            games.gameDate.astype(str), format="%Y%m%d", errors="coerce"),
        "xg": pd.to_numeric(games["I_F_xGoals"], errors="coerce"),
        "ice_seconds": pd.to_numeric(games.icetime, errors="coerce"),
        # Guarded: offline stubs and hand-built frames may carry no on-ice
        # pair. Under the shipped 'xg' metric prepare ignores these entirely;
        # under 'xpm' a missing pair drops rows through the bad-values gate
        # (audited), never silently zeroes them.
        "onice_for": pd.to_numeric(games["OnIce_F_xGoals"], errors="coerce")
        if "OnIce_F_xGoals" in games.columns else np.nan,
        "onice_against": pd.to_numeric(games["OnIce_A_xGoals"], errors="coerce")
        if "OnIce_A_xGoals" in games.columns else np.nan,
    })
    # One rating per player-game: the selected situations are summed before
    # the rolling window (the six-arm arm-F construction, extended with
    # `other`). `all` is never in the source filter, so it cannot double count.
    if combine:
        frame = _pr.combine_situations(frame, situations=situations)
        _log_once(logging.INFO,
                  "player ratings: combined %s inside each player-game "
                  "(%d source rows -> %d player-games)",
                  _pr.SITUATION_COMBINED, source_rows, len(frame))
    ratings, audit = _pr.build_player_ratings(
        frame, id_col="player_id", window=config.PLAYER_RATING_PRIOR_ROWS,
        metric=metric, rate_arm=_pr.NHL_RATE_ARM)
    _log_once(logging.INFO, "player ratings: %d raw game rows -> %d rolling rows across "
              "%d players (%d bad/dropped source rows)",
              len(frame), len(ratings), ratings["player_id"].nunique()
              if len(ratings) else 0,
              int(audit.get("dropped_bad_values", 0)
                  + audit.get("dropped_unknown_position", 0)
                  + audit.get("dropped_bad_situation", 0)))
    _log_once(logging.INFO, "player rating shrinkage arm: %s (k = %.2f * mean "
              "prior-season ice time per position/situation)",
              audit.get("shrink_arm", _pr.NHL_SHRINK_ARM),
              float(audit.get("shrink_fraction_of_season",
                              _pr.SHRINK_FRACTION_OF_SEASON)))
    _log_once(logging.INFO, "player rating metric: %s (xg = individual "
              "offense; xpm = on-ice expected differential, signed); "
              "pool structure: %s; served rate: %s",
              audit.get("metric", metric),
              "combined" if combine else "split",
              audit.get("rate_arm", _pr.NHL_RATE_ARM))
    return ratings


def load_xg_player_ratings() -> pd.DataFrame:
    """Served individual-xG ratings, combined exactly like shipped XPM.

    Uses ``I_F_xGoals`` per player-game over the same four situations
    (5on5+5on4+4on5+other) and the raw trailing-30 rate. This is the ratings
    table for :func:`add_expected_goals_features`, which the frame build
    attaches beside the adopted XPM pool.
    """
    return _load_player_ratings(
        metric=_pr.METRIC_XG, combine=True, require_onice=True)


def _load_injury_stints(ratings: pd.DataFrame | None = None,
                        grid: pd.DataFrame | None = None,
                        games: pd.DataFrame | None = None
                        ) -> tuple[pd.DataFrame, dict | None]:
    """Load the report-snapshot injury intervals used by the player pool.

    Boxscore appearances are intentionally not consulted: participation does
    not distinguish injury from healthy scratch, roster turnover, or other
    reasons for not dressing. ESPN snapshots are timestamped when captured and
    replayed as complete status states, with Out/IR/Doubtful intervals only.
    """
    stints, snapshot_at = _load_espn_stints(ratings)
    if snapshot_at is None:
        return pd.DataFrame(), {}
    snapshot_times = list(stints.attrs.get("snapshot_times", []))
    stints.attrs["snapshot_based"] = True
    stints.attrs["snapshot_history"] = bool(snapshot_times)
    stints.attrs["window_end"] = snapshot_at
    sources = {
        "espn": {
            "stints": stints,
            "window_end": snapshot_at,
            "snapshot_based": True,
            "snapshot_history": bool(snapshot_times),
            "snapshot_times": snapshot_times,
        }
    }
    return stints, sources


def _load_espn_stints(ratings: pd.DataFrame | None
                      ) -> tuple[pd.DataFrame, object]:
    """Replay captured ESPN status snapshots into rating-ID injury intervals.

    Legacy rows carrying only a provider ``report_date`` or a calendar-day
    ``snapshot_date`` are not accepted: neither proves the status was known by
    puck drop. A successful empty snapshot is retained by ingestion as a marker
    row so it can clear prior Out/IR states.
    """
    try:
        reports = ingestion.load_espn_injuries(use_cache=True, snapshot=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("injury report unavailable (%s)", exc)
        return pd.DataFrame(), None
    if reports is None:
        logger.warning("ESPN injury archive: no captured history available "
                       "anywhere (no machine-local snapshots and no repo "
                       "artifact) — injury exclusions are OFF, not empty")
        return pd.DataFrame(), None
    if not len(reports) or "snapshot_at" not in reports.columns:
        logger.warning("ESPN injury archive: captured history carries no "
                       "snapshot timestamps — ignoring report-date-only rows")
        return pd.DataFrame(), None

    reports = reports.copy()
    reports["_snapshot_at"] = pd.to_datetime(
        reports["snapshot_at"], errors="coerce", utc=True).dt.tz_localize(None)
    reports = reports.dropna(subset=["_snapshot_at"])
    if not len(reports):
        logger.warning("ESPN injury archive has no captured timestamps; "
                       "ignoring report-date-only history")
        return pd.DataFrame(), None
    fetch_date = reports["_snapshot_at"].max()
    reports["snapshot_at"] = reports["_snapshot_at"]
    reports = reports.drop(columns=["_snapshot_at"])
    if "snapshot_marker" not in reports.columns:
        reports["snapshot_marker"] = False
    reports["snapshot_marker"] = reports["snapshot_marker"].fillna(False).astype(bool)

    snapshot_times = sorted(pd.Timestamp(t) for t in reports["snapshot_at"].dropna().unique())
    if snapshot_times:
        _log_once(
            logging.INFO,
            "ESPN injury archive: %d row(s) over %d captured snapshot(s), "
            "window %s .. %s — exclusions can bind only on games after the "
            "first captured snapshot", len(reports), len(snapshot_times),
            snapshot_times[0], snapshot_times[-1])
    markers = reports[reports["snapshot_marker"]].copy()
    actual = reports[~reports["snapshot_marker"]].copy()
    ratings_by_name = ratings
    if (ratings_by_name is not None and len(ratings_by_name)
            and "player_name" not in ratings_by_name.columns
            and "name" in ratings_by_name.columns):
        ratings_by_name = ratings_by_name.rename(columns={"name": "player_name"})
    if len(actual):
        if "player_id" not in actual.columns:
            return pd.DataFrame(), None
        actual[injury_stints.OUT_PLAYER] = actual["player_id"].astype(str)
        if ratings_by_name is not None and len(ratings_by_name):
            actual, maudit = injury_stints.map_reports_to_rating_ids(
                actual, ratings_by_name)
            _log_once(logging.INFO,
                      "injury id bridge: %d/%d reports matched (%.1f%%), "
                      "%d ambiguous, %d unmatched",
                      maudit["matched"], maudit["report_rows"],
                      100.0 * maudit["match_rate"], maudit["ambiguous"],
                      maudit["unmatched"])
    reports = pd.concat([actual, markers], ignore_index=True, sort=False)
    stints, audit = injury_stints.build_stint_intervals(reports)
    stints.attrs["snapshot_based"] = bool(audit.get("snapshot_based"))
    stints.attrs["window_end"] = fetch_date
    stints.attrs["snapshot_times"] = snapshot_times
    return stints, fetch_date


def _attach_goal_ratings(df: pd.DataFrame,
                         history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach the adopted causal team goal-rating block (G3S240).

    ``history`` is the full settled timeline when ``df`` is a slate subset:
    the panel is fitted once on history and the values are then mapped to
    ``df``'s games by id.  The fit is causal by construction (each weekly
    anchor trains strictly before itself), so passing the full frame is safe.
    """
    source = df if history is None else history
    # G3S240's exact design: opponent-goalie + prior-season nuisance blocks,
    # NOT the module's full components block. The A/B this adoption rests on
    # measured this configuration at alpha 50 / 240 days; the defaults must
    # not silently re-introduce the discarded own-offence block.
    panel = _goal_ratings.build_causal_panel(
        source, blocks=("opp_goalie", "prior"),
        alpha=_goal_ratings.ALPHA,
        half_life_days=_goal_ratings.HALF_LIFE_DAYS)
    gids = source["game_id"].astype(str).to_numpy()
    for column in _goal_ratings.GOAL_RATING_COLS:
        values = panel[column].to_numpy()
        if source is df:
            df[column] = values
        else:
            df[column] = df["game_id"].astype(str).map(
                dict(zip(gids, values)))
    return df


def build_game_features(games: pd.DataFrame,
                        boxscores: pd.DataFrame | None = None,
                        player_ratings: pd.DataFrame | None = None,
                        stints: pd.DataFrame | None = None,
                        stints_sources: dict | None = None) -> pd.DataFrame:
    """Point-in-time feature frame for DECIDED games (one row per game).

    ``games`` must include the full settled timeline so early games carry
    real priors; every trailing value is shifted strictly prior. Returns the
    served diff features + the per-side values the tree view needs.
    """
    ev = compute_elo(team_events(games))
    ladder = team_stats_ladder(ev, team_game_rollup(games, boxscores))

    df = games.copy().reset_index(drop=True)
    gids = df["game_id"]
    df["is_home"] = 1.0
    df["elo_diff"] = _home_minus_away(ladder, gids, "elo_entering")
    df["win_pct_diff"] = _home_minus_away(ladder, gids, "win_pct")
    df["rest_days_diff"] = _home_minus_away(ladder, gids, "rest_days")
    df["ewm_net_goals_diff"] = _home_minus_away(ladder, gids, "ewm_net_goals")
    df["ewm_goal_share_diff"] = _home_minus_away(ladder, gids, "ewm_goal_share")
    df["ga_per_game_diff"] = _home_minus_away(ladder, gids, "ga_per_game")
    df["back_to_back_diff"] = _home_minus_away(ladder, gids, "back_to_back")
    for served, metric in NHL_SERVED_ROLL_SPECS.items():
        df[served] = _home_minus_away(ladder, gids, f"{metric}_roll")
    df = _attach_candidate_features(df, ladder, gids)

    # One availability table for both consumers (goalie family + pl_* pool).
    # A caller-supplied stints frame keeps its single-source contract.
    if player_ratings is None:
        player_ratings = _load_player_ratings()
    if stints is None:
        combined_excl, availability_sources = _combined_exclusions(
            player_ratings)
    else:
        # A caller that passes the combined table may also pass its
        # per-source provenance so the pool path keeps the per-source PIT
        # gate; without it the single-source gate applies (legacy).
        combined_excl, availability_sources = stints, stints_sources

    # Goalie rolling state (per-goalie strictly-prior EWMs).
    roster_grid = pd.DataFrame({"team": pd.concat(
        [df["home_team"], df["away_team"]], ignore_index=True)})
    goalie_frame, goalie_ladder = goalie_state(
        boxscores, df, stints=combined_excl, rosters=_load_team_rosters(roster_grid))
    for c in goalie_frame.columns:
        if c not in df.columns:
            df[c] = goalie_frame[c].to_numpy()
    df["goalie_sv_pct_diff"] = (df.get("goalie_sv_pct_home", pd.Series(np.nan, index=df.index))
                                - df.get("goalie_sv_pct_away", pd.Series(np.nan, index=df.index)))
    df["goalie_gaa_diff"] = (df.get("goalie_gaa_home", pd.Series(np.nan, index=df.index))
                             - df.get("goalie_gaa_away", pd.Series(np.nan, index=df.index)))
    df["goalie_starts_diff"] = (df.get("goalie_starts_home", pd.Series(np.nan, index=df.index))
                                - df.get("goalie_starts_away", pd.Series(np.nan, index=df.index)))

    # Game-level facts.
    if "game_type" in df.columns:
        df["is_playoffs"] = (pd.to_numeric(df["game_type"], errors="coerce")
                             == config.GAME_TYPE_POST).astype(float)
    else:
        df["is_playoffs"] = 0.0

    # Per-side values for the tree view (raw home/away representations).
    # Every served diff's level halves: the ladder-state family reads its
    # base column, the boxscore-roll family reads the SAME ``_roll`` column
    # the diff does (a per-side level is that side's trailing window, and
    # home - away of the two levels is exactly the served diff).
    # goalie_starts_home/away are already on the frame from goalie_state
    # (all-NaN when there is no boxscore coverage).
    for side_col, lad_col in (("elo_home", "elo_entering"), ("elo_away", "elo_entering"),
                              ("win_pct_home", "win_pct"), ("win_pct_away", "win_pct"),
                              ("ewm_net_goals_home", "ewm_net_goals"),
                              ("ewm_net_goals_away", "ewm_net_goals"),
                              ("ewm_goal_share_home", "ewm_goal_share"),
                              ("ewm_goal_share_away", "ewm_goal_share"),
                              ("rest_days_home", "rest_days"),
                              ("rest_days_away", "rest_days"),
                              ("ga_per_game_home", "ga_per_game"),
                              ("ga_per_game_away", "ga_per_game"),
                              ("shots_for_per_game_home", "sog_pg_roll"),
                              ("shots_for_per_game_away", "sog_pg_roll"),
                              ("shots_against_per_game_home", "shots_against_pg_roll"),
                              ("shots_against_per_game_away", "shots_against_pg_roll"),
                              ("pp_success_home", "pp_success_rate_roll"),
                              ("pp_success_away", "pp_success_rate_roll"),
                              ("faceoff_win_home", "faceoff_win_pct_roll"),
                              ("faceoff_win_away", "faceoff_win_pct_roll"),
                              ("back_to_back_home", "back_to_back"),
                              ("back_to_back_away", "back_to_back")):
        home_v, away_v = _per_side(ladder, gids, lad_col)
        df[side_col] = home_v if side_col.endswith("home") else away_v

    # Adopted strength block (G3S240): attached after every context column it
    # consumes exists (is_playoffs, rest_days, back_to_back, goalie state).
    # Fitting earlier would silently zero the missing context instead.
    df = _attach_goal_ratings(df)

    df = _attach_records(df, ev)

    # Player-pool features (MLB's roster -> injury flag -> healthy-pool mean).
    df = add_player_pool_features(df, player_ratings=player_ratings,
                                  stints=combined_excl,
                                  stints_sources=availability_sources)
    # Individual-xG pool (served since 2026-11-23): the same four-situation
    # construction, rated on I_F_xGoals and attached additively.
    df = add_expected_goals_features(
        df, player_ratings=load_xg_player_ratings(),
        stints=combined_excl, stints_sources=availability_sources)

    # Targets (kept beside features for OOF assembly; never model inputs).
    df["margin"] = pd.to_numeric(df["home_score"], errors="coerce") \
        - pd.to_numeric(df["away_score"], errors="coerce")
    df["total"] = pd.to_numeric(df["home_score"], errors="coerce") \
        + pd.to_numeric(df["away_score"], errors="coerce")
    df["home_win"] = (df["margin"] > 0).astype(float)
    return df


def build_slate_features(schedule: pd.DataFrame,
                         boxscores: pd.DataFrame | None = None,
                         player_ratings: pd.DataFrame | None = None,
                         stints: pd.DataFrame | None = None) -> pd.DataFrame:
    """Point-in-time feature frame for SCHEDULED (undecided) games.

    The ladder spans the full decided timeline; the scheduled rows are the
    latest events so their trailing stats come from strictly-prior decided
    games only (same shift(1) discipline, monotonicity still asserted).
    """
    sched = schedule.copy()
    for c in ("home_score", "away_score"):
        if c in sched.columns:
            sched[c] = pd.to_numeric(sched[c], errors="coerce")
    pending = sched[sched["home_score"].isna() | sched["away_score"].isna()]
    if pending.empty:
        return pd.DataFrame()

    # Shared historical/serving Elo path: pending rows carry entering skill
    # and season reversion but never update ratings with an unplayed result.
    combined, _ = _elo_apply(team_events(sched))
    ladder = team_stats_ladder(combined, team_game_rollup(sched, boxscores))

    df = pending.copy().reset_index(drop=True)
    # market-independence: drop any odds columns at the boundary
    for _m in ("spread_line", "total_line", "home_moneyline", "away_moneyline",
               "over_odds", "under_odds"):
        if _m in df.columns:
            df = df.drop(columns=_m)

    gids = df["game_id"]
    df["is_home"] = 1.0
    df["elo_diff"] = _home_minus_away(ladder, gids, "elo_entering")
    df["win_pct_diff"] = _home_minus_away(ladder, gids, "win_pct")
    df["rest_days_diff"] = _home_minus_away(ladder, gids, "rest_days")
    df["ewm_net_goals_diff"] = _home_minus_away(ladder, gids, "ewm_net_goals")
    df["ewm_goal_share_diff"] = _home_minus_away(ladder, gids, "ewm_goal_share")
    df["ga_per_game_diff"] = _home_minus_away(ladder, gids, "ga_per_game")
    df["back_to_back_diff"] = _home_minus_away(ladder, gids, "back_to_back")
    for served, metric in NHL_SERVED_ROLL_SPECS.items():
        df[served] = _home_minus_away(ladder, gids, f"{metric}_roll")
    df = _attach_candidate_features(df, ladder, gids)

    # Goalie state: the expected starter is resolved from PRIOR starts only
    # (the same rule the history path uses); boxscores for pending games do
    # not exist yet, so this is built from the decided timeline. ``sched`` is
    # the team-map source because it covers every boxscored game, not just the
    # pending rows being emitted. Availability table shared with the pool
    # path below (one replay, one gate).
    if player_ratings is None:
        player_ratings = _load_player_ratings()
    if stints is None:
        combined_excl, availability_sources = _combined_exclusions(
            player_ratings)
    else:
        combined_excl, availability_sources = stints, None
    roster_grid = pd.DataFrame({"team": pd.concat(
        [df["home_team"], df["away_team"]], ignore_index=True)})
    # Compute the per-game goalie state over the FULL schedule once.  The
    # pending rows need it for serving and the goal-rating panel needs the
    # same columns on the settled history; resolving it twice would let the
    # two consumers disagree about a starter.
    goalie_all, goalie_ladder = goalie_state(
        boxscores, sched, sched, stints=combined_excl,
        rosters=_load_team_rosters(roster_grid))
    _goalie_ids = sched["game_id"].astype(str)
    for c in goalie_all.columns:
        sched[c] = goalie_all[c].to_numpy()
        df[c] = df["game_id"].astype(str).map(
            dict(zip(_goalie_ids, sched[c])))
    df["goalie_sv_pct_diff"] = (df.get("goalie_sv_pct_home", pd.Series(np.nan, index=df.index))
                                - df.get("goalie_sv_pct_away", pd.Series(np.nan, index=df.index)))
    df["goalie_gaa_diff"] = (df.get("goalie_gaa_home", pd.Series(np.nan, index=df.index))
                             - df.get("goalie_gaa_away", pd.Series(np.nan, index=df.index)))
    df["goalie_starts_diff"] = (df.get("goalie_starts_home", pd.Series(np.nan, index=df.index))
                                - df.get("goalie_starts_away", pd.Series(np.nan, index=df.index)))

    if "game_type" in df.columns:
        df["is_playoffs"] = (pd.to_numeric(df["game_type"], errors="coerce")
                             == config.GAME_TYPE_POST).astype(float)
    else:
        df["is_playoffs"] = 0.0

    # Per-side values for the tree view — the SAME level-twins block the
    # decided builder serves, so the serving slate carries every raw half.
    for side_col, lad_col in (("elo_home", "elo_entering"), ("elo_away", "elo_entering"),
                              ("win_pct_home", "win_pct"), ("win_pct_away", "win_pct"),
                              ("ewm_net_goals_home", "ewm_net_goals"),
                              ("ewm_net_goals_away", "ewm_net_goals"),
                              ("ewm_goal_share_home", "ewm_goal_share"),
                              ("ewm_goal_share_away", "ewm_goal_share"),
                              ("rest_days_home", "rest_days"),
                              ("rest_days_away", "rest_days"),
                              ("ga_per_game_home", "ga_per_game"),
                              ("ga_per_game_away", "ga_per_game"),
                              ("shots_for_per_game_home", "sog_pg_roll"),
                              ("shots_for_per_game_away", "sog_pg_roll"),
                              ("shots_against_per_game_home", "shots_against_pg_roll"),
                              ("shots_against_per_game_away", "shots_against_pg_roll"),
                              ("pp_success_home", "pp_success_rate_roll"),
                              ("pp_success_away", "pp_success_rate_roll"),
                              ("faceoff_win_home", "faceoff_win_pct_roll"),
                              ("faceoff_win_away", "faceoff_win_pct_roll"),
                              ("back_to_back_home", "back_to_back"),
                              ("back_to_back_away", "back_to_back")):
        home_v, away_v = _per_side(ladder, gids, lad_col)
        df[side_col] = home_v if side_col.endswith("home") else away_v

    # Adopted strength block: fit the panel on the settled schedule, then map
    # to the pending rows.  Pending rows carry no target and never enter a fit.
    # Attached after the context block so is_playoffs/rest/back-to-back exist.
    df = _attach_goal_ratings(df, history=sched)

    # Records come from the COMBINED frame, not decided-only: a pending
    # game's key exists there, and ``_record_frame`` reads its entering W-L
    # from the strictly-prior decided rows (undecided rows contribute 0-0).
    # Keying on decided game_ids alone left every pending game_id missing
    # the reindex — the 2026-10-06/07 moneyline JSONs shipped
    # "home_record": null for the whole board.
    df = _attach_records(df, combined)

    # The slate is what production actually SHIPS for upcoming games, so the
    # player pool has to be attached here too. Leaving it on the decided-frame
    # path only would make the contract name columns the slate frame never
    # produces -- reported as STARVED/absent_column, which is a wiring defect
    # and not a coverage measurement.
    df = add_player_pool_features(df, player_ratings=player_ratings,
                                  stints=combined_excl,
                                  stints_sources=availability_sources)
    # Individual-xG pool (served since 2026-11-23): the same four-situation
    # construction, rated on I_F_xGoals and attached additively.
    df = add_expected_goals_features(
        df, player_ratings=load_xg_player_ratings(),
        stints=combined_excl, stints_sources=availability_sources)
    return df


# ---------------------------------------------------------------------------
# Model-family feature views (deterministic ordering + dimensionality)
# ---------------------------------------------------------------------------
def linear_feature_columns(active: list[str] | None = None) -> list[str]:
    """Diff/anchor projection of the contract (linear member view).

    Routing RULE, not a second list: the linear family never sees the raw
    per-side levels (config.RAW_PER_SIDE_COLS) — those exist for the tree
    members, which consume the whole contract.
    """
    cols = config.active_moneyline_feature_cols() if active is None else list(active)
    return [c for c in cols if c not in config.RAW_PER_SIDE_COLS]


def linear_view(df: pd.DataFrame) -> pd.DataFrame:
    """Linear matrix: pure projection of the active contract (diff view)."""
    cols = [c for c in linear_feature_columns() if c in df.columns]
    return df.reindex(columns=cols).astype(float)


def team_category_ids(df: pd.DataFrame) -> pd.DataFrame:
    """The config.TREE_CATEGORICAL_COLS pair from home/away abbreviations.

    Stable integer IDs (config.NHL_TEAM_ID) with the reserved UNK_TEAM_ID
    slot for historical/missing labels — never a silent alias of a real
    team. Tree-family context ONLY: never in MONEYLINE_FEATURE_COLS, never
    seen by the linear family.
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
    numeric (MLB parity — the run-engine regressors there consume the numeric
    matrix, not the categorical context).
    """
    return [c for c in config.active_moneyline_feature_cols()]


def tree_view(df: pd.DataFrame) -> pd.DataFrame:
    """Tree-family matrix: the served contract + the team-ID categorical pair.

    The numeric block comes from config.MONEYLINE_FEATURE_COLS (the one
    master list — no column is synthesized here). The categorical pair is
    APPENDED after it for the tree members only, exactly like MLB's adopted
    TREE_CATEGORICAL_COLS routing: the linear family (linear_view) never
    receives these, and no view emits a duplicate.
    """
    cols = [c for c in config.active_moneyline_feature_cols() if c in df.columns]
    out = df.reindex(columns=cols).astype(float)
    cats = team_category_ids(df)
    for c in config.TREE_CATEGORICAL_COLS:
        if c not in out.columns:
            out[c] = cats[c]
    return out


def moneyline_tree_view(df: pd.DataFrame) -> pd.DataFrame:
    """XGBoost moneyline tree matrix (scenario B): raw per-side levels only.

    Same frame as ``tree_view`` minus every ``*_diff`` whose ``_home`` AND
    ``_away`` halves are both in the ACTIVE contract (resolved at call time,
    so an adopted RFE subset is handled). The XGBoost member then reads the
    two sides and lets the split build the contrast; a diff whose halves are
    not both served (the fitted off/def/net rating block) stays, because
    nothing replaces it. Team-ID categoricals stay. Returns the plain
    ``tree_view`` when ``config.MONEYLINE_TREE_SIDES_ONLY`` is False.

    Scenario E (2026-12-16) gives LightGBM the full ``tree_view``; this
    function remains the XGBoost moneyline view. The Elastic Net never comes
    here, and the run-line/totals models keep the full tree view
    (sides_only=False).
    """
    out = tree_view(df)
    if not getattr(config, "MONEYLINE_TREE_SIDES_ONLY", False):
        return out
    active = set(config.active_moneyline_feature_cols())
    drop = [c for c in out.columns
            if c.endswith("_diff")
            and f"{c[:-5]}_home" in active
            and f"{c[:-5]}_away" in active]
    return out.drop(columns=drop) if drop else out


_POOL_ROLLED_COLS = frozenset(PLAYER_POOL_COLS + PLAYER_POOL_XG_COLS)


def _pool_default_fraction(df: pd.DataFrame, f: str) -> pd.Series | None:
    """Receipt series for a rolled ``pl_*`` column: the fraction of position
    pools that fell back to the prior (> 0 means not measured). None when
    the frame carries no receipt for ``f``."""
    receipt = f"{f}_default"
    if receipt in df.columns:
        return pd.to_numeric(df[receipt], errors="coerce")
    return None


def feature_coverage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage + missingness diagnostics per served feature.

    ``coverage_pct`` is the share of non-null values. For the rolled pool
    columns the builder never emits null — a side with no pool row is filled
    with the position prior — so ``coverage_pct`` reads 100 there by
    construction and says nothing about measurement. ``measured_pct`` uses
    the builder's own receipts: a value counts as measured only when its
    receipt is 0. The Phase-14 monitor reports the same distinction; this
    table must not contradict it.
    """
    rows = []
    for f in config.active_moneyline_feature_cols():
        if f not in df.columns:
            rows.append({"feature": f, "n_games": len(df),
                         "coverage_pct": 0.0, "measured_pct": 0.0,
                         "mean": np.nan, "std": np.nan})
            continue
        v = pd.to_numeric(df[f], errors="coerce")
        receipt = _pool_default_fraction(df, f) if f in _POOL_ROLLED_COLS else None
        if receipt is not None:
            measured = v.notna() & (receipt.fillna(1.0) <= 0)
            measured_pct = round(100.0 * float(measured.mean()), 2)
        else:
            measured_pct = round(100.0 * float(v.notna().mean()), 2)
        rows.append({
            "feature": f, "n_games": int(len(df)),
            "coverage_pct": round(100.0 * float(v.notna().mean()), 2),
            "measured_pct": measured_pct,
            "mean": float(v.mean()) if v.notna().any() else np.nan,
            "std": float(v.std()) if v.notna().sum() > 1 else np.nan,
        })
    return pd.DataFrame(rows)
