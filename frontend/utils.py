"""Shared frontend helpers.

This module is the single place the four pages talk to the artifact sink
(``data_delivery``). It reads artifacts from **raw.githubusercontent.com**
URLs when a repo is configured, and transparently falls back to the real
committed ``data_delivery`` artifacts in the local repo (not bundled
samples) so the app always renders, even offline or before the first
Colab push.

Only pandas / requests / altair / streamlit are used — no sklearn, xgboost,
lightgbm, or shap (heavy ML stays in the backend).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from sports_config import (
    DEFAULT_SPORT,
    SPORTS,
    artifact_patterns,
    normalize_sport_key,
    resolve_sport,
)

# frontend/ lives at the repository root (multi-sport restructure, Phase B),
# so parents[1] of this module IS the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
# Per-sport artifact sink: {repo_root}/{sport.repo_subdir}/data_delivery.
# repo_subdir is BOTH the GitHub raw-URL prefix and the local fallback dir,
# so flipping it (Phase C: mlb-backend -> mlb-backend) moves the
# fetcher and the committed-artifact fallback atomically.
_REPO_SUBDIR = SPORTS[DEFAULT_SPORT]["repo_subdir"]
LOCAL_DATA_DIR = REPO_ROOT / _REPO_SUBDIR / "data_delivery"
# Artifacts live under {sport}/data_delivery/ inside the GitHub repo
REPO_SUBDIR = _REPO_SUBDIR

PRIMARY = "#10B981"      # emerald accent
BLUE = "#3B82F6"
RED = "#EF4444"
AMBER = "#F59E0B"
SLATE = "#94A3B8"
TEXT = "#E2E8F0"
CARD_BG = "#131B2E"
BORDER = "#1E293B"
PAGE_BG = "#0A1128"


# ---------------------------------------------------------------------------
# Repo / source configuration (session state, set by Home.py)
# ---------------------------------------------------------------------------

def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def get_source_config() -> dict:
    """Return the current GitHub source config from session state or env."""
    return {
        "owner": st.session_state.get("gh_owner", "") or _env("GITHUB_OWNER"),
        "repo": st.session_state.get("gh_repo", "") or _env("GITHUB_REPO"),
        "branch": st.session_state.get("gh_branch", "") or _env("GITHUB_BRANCH") or "main",
    }


# Last-resort artifact source: the repo this frontend ships in. Used ONLY
# when no GITHUB_OWNER/GITHUB_REPO source is configured AND a local read
# failed — the committed frozen store must stay reachable even on an
# unconfigured host, so a host-local miss can never silently swap in the
# OOF re-price. A configured source always wins.
_FALLBACK_SOURCE = {"owner": "andrewkemmer", "repo": "sports_prediction_model",
                    "branch": "main"}


def _source_cfg() -> dict:
    """``get_source_config()`` with this repo as the last-resort source."""
    cfg = dict(get_source_config())
    if not (cfg.get("owner") and cfg.get("repo")):
        cfg = dict(_FALLBACK_SOURCE)
    if not cfg.get("branch"):
        cfg["branch"] = "main"
    return cfg


def source_label() -> str:
    cfg = get_source_config()
    if cfg["owner"] and cfg["repo"]:
        return f"GitHub raw · {cfg['owner']}/{cfg['repo']}@{cfg['branch']}"
    return "Local committed artifacts (no GitHub repo configured)"


# ---------------------------------------------------------------------------
# Sport state (single source of truth)
# ---------------------------------------------------------------------------

def get_sport() -> str:
    """The active sport key (normalized, always a valid SPORTS entry).

    Single source of truth for the app: reads ``st.session_state["sport"]``
    (set by the sidebar sport selector, persisted across reruns) and
    normalizes through the registry so every loader/page resolves the same
    value — never a hardcoded sport downstream. Missing/None/unknown falls
    back to DEFAULT_SPORT (MLB) so a nav rerun never KeyErrors.
    """
    return normalize_sport_key(st.session_state.get("sport", DEFAULT_SPORT))


def sport_config() -> dict:
    """The resolving config dict for the active sport (registry entry)."""
    return resolve_sport(get_sport())


# ---------------------------------------------------------------------------
# Team names + display-column normalization
# ---------------------------------------------------------------------------

MLB_TEAM_NAMES = {
    "NYY": "New York Yankees", "BOS": "Boston Red Sox", "TB": "Tampa Bay Rays",
    "TOR": "Toronto Blue Jays", "BAL": "Baltimore Orioles", "CLE": "Cleveland Guardians",
    "DET": "Detroit Tigers", "MIN": "Minnesota Twins", "CWS": "Chicago White Sox",
    "KC": "Kansas City Royals", "HOU": "Houston Astros", "SEA": "Seattle Mariners",
    "TEX": "Texas Rangers", "LAA": "Los Angeles Angels", "ATH": "Athletics",
    "OAK": "Oakland Athletics", "ATL": "Atlanta Braves", "PHI": "Philadelphia Phillies",
    "NYM": "New York Mets", "MIA": "Miami Marlins", "WSH": "Washington Nationals",
    "MIL": "Milwaukee Brewers", "CHC": "Chicago Cubs", "STL": "St. Louis Cardinals",
    "PIT": "Pittsburgh Pirates", "CIN": "Cincinnati Reds", "LAD": "Los Angeles Dodgers",
    "SD": "San Diego Padres", "SF": "San Francisco Giants", "AZ": "Arizona Diamondbacks",
    "ARI": "Arizona Diamondbacks", "COL": "Colorado Rockies",
}

# NFL full names, keyed by the codes the nflverse artifacts actually ship.
# Every pair below is taken verbatim from the committed board snapshots
# (nfl_board_<date>.csv / nfl_moneyline_v1_*.json home_team_name), so the
# card renders the same string the pipeline publishes. Without this map
# ``normalize_games`` filled NFL rows from MLB_TEAM_NAMES and an archive
# card read "Arizona Diamondbacks" / "Kansas City Royals" for ARI / KC
# (the frozen card store carries no *_team_name columns).
NFL_TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}

# NHL full names, keyed by the codes the committed NHL artifacts ship
# (nhl_moneyline_v1_* home_team / nhl_production_cards_history.csv). The
# frozen store has no *_team_name columns, so the archive card resolves its
# display name through this map — falling through to MLB_TEAM_NAMES made a
# PHI card read "Philadelphia Phillies". UTA is the Utah Mammoth (the
# artifact's own home_team_name says "Mammoth").
NHL_TEAM_NAMES = {
    "ANA": "Anaheim Ducks", "BOS": "Boston Bruins", "BUF": "Buffalo Sabres",
    "CAR": "Carolina Hurricanes", "CBJ": "Columbus Blue Jackets",
    "CGY": "Calgary Flames", "CHI": "Chicago Blackhawks",
    "COL": "Colorado Avalanche", "DAL": "Dallas Stars",
    "DET": "Detroit Red Wings", "EDM": "Edmonton Oilers",
    "FLA": "Florida Panthers", "LAK": "Los Angeles Kings",
    "MIN": "Minnesota Wild", "MTL": "Montreal Canadiens",
    "NJD": "New Jersey Devils", "NSH": "Nashville Predators",
    "NYI": "New York Islanders", "NYR": "New York Rangers",
    "OTT": "Ottawa Senators", "PHI": "Philadelphia Flyers",
    "PIT": "Pittsburgh Penguins", "SEA": "Seattle Kraken",
    "SJS": "San Jose Sharks", "STL": "St. Louis Blues",
    "TBL": "Tampa Bay Lightning", "TOR": "Toronto Maple Leafs",
    "UTA": "Utah Mammoth", "VAN": "Vancouver Canucks",
    "VGK": "Vegas Golden Knights", "WSH": "Washington Capitals",
    "WPG": "Winnipeg Jets",
}


def _team_name_map(sport: str) -> dict[str, str]:
    """Sport-dispatched abbreviation → full-name map for ``normalize_games``.

    NBA, NFL and NHL ship their own maps; everything else keeps the MLB map
    it rendered with before this dispatch existed (codes the chosen map
    lacks already fall back to the bare abbreviation, never a fabricated
    name). NHL's map is required because the frozen card store carries no
    ``*_team_name`` columns — without it an NHL archive card filled PHI from
    MLB_TEAM_NAMES and rendered "Philadelphia Phillies" for the Flyers.
    """
    if sport == "nfl":
        return NFL_TEAM_NAMES
    if sport == "nba":
        return NBA_TEAM_NAMES
    if sport == "nhl":
        return NHL_TEAM_NAMES
    return MLB_TEAM_NAMES


COIN_FLIP_THRESHOLD = 0.02   # |p − 0.5| below this → coin flip
UPSET_PROB_THRESHOLD = 0.35  # winner's model prob below this → upset


def _is_evening_start(iso) -> bool:
    """True if the game starts at 7 PM ET or later."""
    ts = _parse_start_time_utc(iso)
    if ts is None:
        return False
    return ts.astimezone(ZoneInfo("America/New_York")).hour >= 19


def normalize_games(df: pd.DataFrame, sport: str | None = None) -> pd.DataFrame:
    """Derive every display column the dashboard cards expect.

    ``sport`` optionally pins the sport of the DATA being normalized (the
    loaders know it); when omitted the active session sport is used, as
    before. Pinning matters for name-map dispatch: an NHL frame normalized
    under a default MLB session must still resolve NHL team names.

    The training pipeline emits a compact per-game CSV (probabilities,
    market lines, model pick, outcome). This fills the presentation-layer
    gaps so pages never KeyError on missing columns:

      game_status     Final when an outcome exists, otherwise Live
      evening_game    starts 7 PM ET or later
      day_game        inverse of evening_game
      *_team_name     full names from abbreviations
      model_correct   pick matched the actual result (final games)
      is_upset        winner's model probability ≤ 35%
      is_coin_flip    |p − 0.5| < 2 pts or no pick
      home/away_score merged from game_level_features.csv when absent
      final_inning    empty (inning detail not in pipeline artifacts yet)
    """
    df = df.copy()
    active_sport = normalize_sport_key(sport) if sport else get_sport()

    # Reconcile stale boards against authoritative finals FIRST, so the
    # derived win/status/grading columns below are computed from real results
    # (todays_games_<date>.csv is a point-in-time snapshot -- a day's later
    # games can still say 'pre'/'in' at 0-0 even after they are final).
    # NBA archives have their own result facts; consulting MLB's
    # ``game_level_features.csv`` here can only cross-bind an unrelated game
    # id. Existing sports retain the original reconciliation path unchanged.
    if active_sport != "nba":
        df = _reconcile_board_finals(df)

    # Outcome flag: 1.0 home won, 0.0 away won, NaN no result yet
    win = pd.to_numeric(df.get("home_win"), errors="coerce")

    if "game_status" not in df.columns:
        # Prefer the authoritative ESPN game_state when present ("post" =
        # Final, "in" = Live, "pre" = Scheduled). When absent (e.g.
        # archive views rebuilt from prediction history), fall back to
        # the legacy heuristic: home_win notnull → Final, else Live.
        gs = df.get("game_state")
        if gs is not None and gs.notna().any():
            _MAP = {"post": "Final", "in": "Live", "pre": "Scheduled"}
            status = gs.map(_MAP).fillna("Live")
        else:
            status = win.notna().map({True: "Final", False: "Live"})
            if "start_time_utc" in df.columns:
                starts = pd.to_datetime(df["start_time_utc"], errors="coerce", utc=True)
                status = status.mask(
                    starts > pd.Timestamp.now(tz="UTC"), "Scheduled"
                )
        df["game_status"] = status

    if "evening_game" not in df.columns and "start_time_utc" in df.columns:
        df["evening_game"] = df["start_time_utc"].map(_is_evening_start)
    if "day_game" not in df.columns and "evening_game" in df.columns:
        df["day_game"] = ~df["evening_game"].astype(bool)

    for abbr_col, name_col in (("home_team", "home_team_name"),
                               ("away_team", "away_team_name")):
        if name_col not in df.columns and abbr_col in df.columns:
            names = _team_name_map(active_sport)
            df[name_col] = df[abbr_col].map(names).fillna("")

    if "final_inning" not in df.columns:
        df["final_inning"] = ""

    # Model pick + correctness
    if "model_pick" not in df.columns:
        ph = pd.to_numeric(df.get("home_win_prob_model"), errors="coerce")
        df["model_pick"] = ""
        df.loc[ph >= 0.5, "model_pick"] = df.loc[ph >= 0.5, "home_team"]
        df.loc[ph < 0.5, "model_pick"] = df.loc[ph < 0.5, "away_team"]
    pick = df["model_pick"].fillna("").astype(str)

    actual = pd.Series(pd.NA, index=df.index, dtype="object")
    finished = win.notna()
    actual = actual.mask(finished & (win == 1), df["home_team"])
    actual = actual.mask(finished & (win == 0), df["away_team"])
    if "model_correct" not in df.columns:
        df["model_correct"] = finished & (pick == actual)

    probs = pd.to_numeric(df.get("home_win_prob_model"), errors="coerce")
    winner_prob = probs.where(actual == df["home_team"], 1 - probs)
    if "is_upset" not in df.columns:
        df["is_upset"] = finished & (winner_prob <= UPSET_PROB_THRESHOLD)
    if "is_coin_flip" not in df.columns:
        df["is_coin_flip"] = (pick == "") | (
            (probs - 0.5).abs() < COIN_FLIP_THRESHOLD
        )

    # Fill missing final scores from game_level_features.csv (keyed by game_id)
    if "game_id" in df.columns and active_sport != "nba":
        scores = _load_scores()
        if not scores.empty:
            df = df.merge(scores, on="game_id", how="left", suffixes=("", "_feat"))
            for col in ("home_score", "away_score"):
                if f"{col}_feat" in df.columns:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
                            pd.to_numeric(df[f"{col}_feat"], errors="coerce"))
                    else:
                        df[col] = df[f"{col}_feat"]
                    df.drop(columns=[f"{col}_feat"], inplace=True)
        # Defensive net: never let a duplicated game_id reach the card loop,
        # where the same keyed selectbox would be emitted twice.
        if "game_id" in df.columns:
            df = df.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)

    return df


@st.cache_data(ttl=300, show_spinner=False)
def _load_scores() -> pd.DataFrame:
    """Per-game final scores from game_level_features.csv (optional merge).

    Returns a two-column frame keyed by game_id ('YYYYMMDD_AWAY@HOME');
    empty frame when the artifact is unavailable. Cached 300s (was 3600):
    an hour-long cache served pre-push score vintages alongside post-push
    calibration after every pipeline run — the mixed-vintage "erroneous
    values" on the dashboards. Misses are short-cached by the fetch layer.
    """
    cfg = get_source_config()
    data, src = _fetch_bytes("game_level_features.csv", **cfg)
    if data is None:
        return pd.DataFrame(columns=["game_id", "home_score", "away_score"])
    try:
        gl = pd.read_csv(io.BytesIO(data),
                         usecols=lambda c: c in ("game_pk", "game_date",
                                                 "home_team", "away_team",
                                                 "home_score", "away_score"))
        d = pd.to_datetime(gl["game_date"], errors="coerce").dt.strftime("%Y%m%d")
        gl["game_id"] = d + "_" + gl["away_team"].astype(str) + "@" + gl["home_team"].astype(str)
        # game_level_features can carry duplicate (game, date) rows; a one-per-
        # game scores frame is required so the leaky left-merge in normalize_games
        # never EXPLODES a todays_games row into duplicates (which crashed the
        # per-card keyed selectboxes). Keep the last occurrence.
        gl = gl.drop_duplicates(subset=["game_id"], keep="last")
        return gl[["game_id", "home_score", "away_score"]]
    except Exception:
        return pd.DataFrame(columns=["game_id", "home_score", "away_score"])


# ---------------------------------------------------------------------------
# Final-result reconciliation (stale-board fix)
# ---------------------------------------------------------------------------

# Team-abbreviation aliases that differ between artifacts (StatsAPI vs ESPN,
# historic renames). Normalized so a board row and a game_level_features row
# for the same game always join.
_TEAM_ALIAS = {
    "CWS": "CWS", "CHW": "CWS",
    "ARI": "ARI", "AZ": "ARI",
    "OAK": "OAK", "ATH": "OAK",
    "TB": "TB", "TBA": "TB",
}


def _normalize_team(code) -> str:
    """Canonical team code used to match the same game across artifacts (they
    spell teams differently: CHW vs CWS, AZ vs ARI, ATH vs OAK). Unknown codes
    pass through uppercased/stripped (best-effort), never None."""
    if code is None:
        return ""
    c = str(code).strip().upper()
    return _TEAM_ALIAS.get(c, c)


def _game_date_compact(d) -> str:
    """YYYY-MM-DD (or any leading-date form) -> YYYYMMDD, else ''."""
    try:
        s = str(d).strip()
        if len(s) >= 10 and s[4:5] == "-":
            return s[:10].replace("-", "")
    except Exception:
        pass
    return ""


@st.cache_data(ttl=300, show_spinner=False)
def _load_final_results() -> pd.DataFrame:
    """Authoritative final scores/results from game_level_features.csv (the
    decided frame). Carries the per-leg game_pk so doubleheader identity
    survives; empty frame when the artifact is unavailable. Cached 300s
    (was 3600) so post-push results replace pre-push vintages within
    minutes, not an hour."""
    cfg = get_source_config()
    data, _src = _fetch_bytes("game_level_features.csv", **cfg)
    cols = ["game_pk", "game_date", "home_team", "away_team",
            "home_score", "away_score", "home_win"]
    if data is None:
        return pd.DataFrame(columns=cols)
    try:
        return pd.read_csv(io.BytesIO(data), usecols=lambda c: c in cols)
    except Exception:
        return pd.DataFrame(columns=cols)


def _leg_eq(a, b) -> bool:
    try:
        return bool(pd.notna(a) and pd.notna(b) and float(a) == float(b))
    except (TypeError, ValueError):
        return False


def _authority_by_key(gl: pd.DataFrame) -> dict:
    """Authority lookup: (YYYYMMDD, norm_home, norm_away) -> ordered list of
    leg row dicts (1 or 2 for a doubleheader), ordered by game_pk."""
    keyed: dict = {}
    for _, r in gl.iterrows():
        key = (_game_date_compact(r.get("game_date")),
               _normalize_team(r.get("home_team")),
               _normalize_team(r.get("away_team")))
        if not key[0]:
            continue
        keyed.setdefault(key, []).append({
            "game_pk": r.get("game_pk"),
            "home_score": r.get("home_score"),
            "away_score": r.get("away_score"),
            "home_win": r.get("home_win"),
        })
    for legs in keyed.values():
        def _pk(leg):
            try:
                return int(leg["game_pk"])
            except (TypeError, ValueError):
                return 0
        legs.sort(key=_pk)
    return keyed


def _board_rows_by_key(df: pd.DataFrame) -> dict:
    """Board row indices grouped by (date, home, away), in board order."""
    by_key: dict = {}
    for idx, row in df.iterrows():
        key = (_game_date_compact(row.get("game_date")),
               _normalize_team(row.get("home_team")),
               _normalize_team(row.get("away_team")))
        if not key[0]:
            continue
        by_key.setdefault(key, []).append(idx)
    return by_key


def _apply_leg(frame: pd.DataFrame, idx, leg) -> None:
    """Write one authoritative leg's result onto a board row and mark it Final."""
    hs = pd.to_numeric(leg["home_score"], errors="coerce")
    as_ = pd.to_numeric(leg["away_score"], errors="coerce")
    frame.at[idx, "home_score"] = hs
    frame.at[idx, "away_score"] = as_
    if pd.notna(hs) and pd.notna(as_) and "total_runs" in frame.columns:
        frame.at[idx, "total_runs"] = float(hs) + float(as_)
    frame.at[idx, "home_win"] = leg["home_win"]
    if "game_state" in frame.columns:
        frame.at[idx, "game_state"] = "post"
    if "game_status" in frame.columns:
        frame.at[idx, "game_status"] = "Final"


def _reconcile_board_finals(df: pd.DataFrame,
                            finals: pd.DataFrame = None) -> pd.DataFrame:
    """Overlay authoritative final results onto a possibly-stale board frame.

    todays_games_<date>.csv is a point-in-time snapshot: a day's later games
    can still say 'pre'/'in' at 0-0 even after they are final in
    game_level_features.csv. For every board game with an authoritative result
    we set home_score/away_score/home_win/total_runs and flip game_state to
    'post' (so normalize_games grades it Final). A genuinely still-scheduled
    future game has NO result in the decided frame and is left untouched --
    never fabricated.

    Doubleheaders carry one row per leg (distinct game_pk). If the board
    already holds a real captured final for one leg that uniquely equals one
    authority leg, that leg is anchored and the sibling gets the other;
    otherwise legs are matched deterministically by game_pk order (best-effort,
    documented) so both legs always surface a score.
    """
    if df is None or df.empty or "home_team" not in df.columns:
        return df
    if finals is None:
        finals = _load_final_results()
    if finals is None or finals.empty:
        return df

    out = df.copy()
    authority = _authority_by_key(finals)
    for key, board_rows in _board_rows_by_key(out).items():
        legs = authority.get(key)
        if not legs:
            continue  # no authoritative result in the decided frame -> keep pre/live
        if len(board_rows) == 1:
            _apply_leg(out, board_rows[0], legs[0])
            continue
        # Doubleheader: match both board rows to the two authority legs.
        assigned = {}
        # 1) Anchor rows that already captured a real final to the exact leg.
        for bi in board_rows:
            hs = pd.to_numeric(out.at[bi, "home_score"]
                               if "home_score" in out.columns else None,
                               errors="coerce")
            as_ = pd.to_numeric(out.at[bi, "away_score"]
                               if "away_score" in out.columns else None,
                               errors="coerce")
            if pd.notna(hs) and pd.notna(as_) and not (hs == 0 and as_ == 0):
                for li, leg in enumerate(legs):
                    if li in assigned.values():
                        continue
                    if _leg_eq(leg["home_score"], hs) and _leg_eq(leg["away_score"], as_):
                        assigned[bi] = li
                        break
        # 2) Assign any remaining rows to any remaining legs by order.
        for bi in board_rows:
            if bi in assigned:
                continue
            for li in range(len(legs)):
                if li in assigned.values():
                    continue
                assigned[bi] = li
                break
        for bi, li in assigned.items():
            _apply_leg(out, bi, legs[li])
    return out


# ---------------------------------------------------------------------------
# Artifact loading (GitHub raw -> local committed-artifact fallback)
# ---------------------------------------------------------------------------

def _data_dir(sport=None) -> Path:
    """The active sport's ``data_delivery`` dir (resolved via the registry),
    so loaders read the RIGHT sport's artifacts regardless of sport."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    return REPO_ROOT / resolve_sport(s)["repo_subdir"] / "data_delivery"


def _raw_url(relpath: str, owner: str, repo: str, branch: str, sport=None) -> str:
    """Return the raw.githubusercontent.com URL that _fetch_bytes would try,
    using the active sport's repo subdir."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    subdir = resolve_sport(s)["repo_subdir"]
    if owner and repo:
        return (f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}"
                f"/{subdir}/data_delivery/{relpath}")
    return f"<local:{_data_dir(s) / relpath}>"


# How long a FAILED artifact fetch may be remembered (seconds). The 2026-09-14
# post-push outage: the old single ttl=300 cache pinned a transient raw-CDN
# 404 (fresh push listed before raw serves it) as "missing" for five minutes,
# so every page rendered its dead-end empty state until an app reboot. A miss
# must heal on the order of seconds; a hit may stay cached for minutes.
_NEG_TTL_SECONDS = 20


class _ArtifactMiss(Exception):
    """Internal control flow: the artifact is unavailable right now. Never
    shown to users; raised so the POSITIVE cache never stores a miss."""


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_bytes_positive(relpath: str, sport: str, owner: str, repo: str,
                          branch: str, cache_buster: str = ""):
    """POSITIVE-only artifact fetch cache (sport is in the cache key).

    Returns ``(bytes, source)`` on success and RAISES :class:`_ArtifactMiss`
    on a miss — a failed fetch is never stored here, so a transient raw-CDN
    404 during a push window can only be remembered by the short negative
    cache below, never by this five-minute one."""
    s = normalize_sport_key(sport)
    subdir = resolve_sport(s)["repo_subdir"]
    dd = REPO_ROOT / subdir / "data_delivery"
    if owner and repo:
        url = (f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}"
               f"/{subdir}/data_delivery/{relpath}")
        try:
            resp = requests.get(url, timeout=15)
            if resp.ok:
                return resp.content, "github"
        except requests.RequestException:
            pass
    local = dd / relpath
    if local.exists():
        return local.read_bytes(), "local"
    raise _ArtifactMiss(relpath)


@st.cache_data(ttl=_NEG_TTL_SECONDS, show_spinner=False)
def _fetch_bytes_with_negative_cache(relpath: str, sport: str, owner: str,
                                     repo: str, branch: str,
                                     cache_buster: str = ""):
    """The caller-facing fetch: successes live 300s (positive cache), misses
    only :data:`_NEG_TTL_SECONDS` (this cache). During a post-push CDN-lag
    window a miss self-heals within seconds instead of pinning the dead-end
    empty state for the full five minutes (the 2026-09-14 outage)."""
    try:
        return _fetch_bytes_positive(relpath, sport, owner, repo, branch, cache_buster)
    except _ArtifactMiss:
        return None, "missing"


def _fetch_bytes(relpath: str, owner: str, repo: str, branch: str,
                 sport=None, cache_buster: str = ""):
    """Fetch one artifact for the active sport (or ``sport`` when given).
    Returns (bytes | None, source); the sport is resolved here and forwarded
    to the cached impl so the cache key is sport-specific."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    local = REPO_ROOT / resolve_sport(s)["repo_subdir"] / "data_delivery" / relpath
    try:
        local_stamp = str(local.stat().st_mtime_ns)
    except OSError:
        local_stamp = "missing"
    # Remote raw files can be replaced under the same filename after a push;
    # include a short resolver epoch so the latest artifact cannot remain in
    # the five-minute positive cache after delivery.
    effective_buster = f"{local_stamp}:{cache_buster or int(time.time() // 30)}"
    return _fetch_bytes_with_negative_cache(
        relpath, s, owner, repo, branch, effective_buster)


@st.cache_data(ttl=300, show_spinner=False)
def available_dates(owner: str, repo: str, branch: str,
                    sport=None) -> list[str]:
    """All artifact dates (YYYYMMDD), newest first, for the ACTIVE sport.
    Resolves the sport here and delegates to the sport-keyed cached impl so
    MLB and NFL date sets never collide in the cache."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    return _available_dates_cached(s, owner, repo, branch)


@st.cache_data(ttl=300, show_spinner=False)
def _available_dates_cached(sport: str, owner: str, repo: str,
                            branch: str) -> list[str]:
    """Per-sport artifact dates (cache key includes ``sport``):
    MLB enumerates todays_games_*.csv + merges calibration ``daily`` and
    prediction-history game dates; NFL/NHL enumerate the dated moneyline /
    calibration / prediction-history families."""
    s = normalize_sport_key(sport)
    subdir = resolve_sport(s)["repo_subdir"]
    dd_dir = REPO_ROOT / subdir / "data_delivery"
    dates: set[str] = set()

    if s == "mlb":
        # Calendar-first contents set (rate-limit aware + raw probes of the
        # last 4 ET days — see _contents_todays_dates).
        dates.update(_contents_todays_dates(owner, repo, branch))
        for p in dd_dir.glob("todays_games_*.csv"):
            dates.add(p.name[len("todays_games_"):-len(".csv")])

        # Merge walk-forward calibration days so history stays selectable even
        # when only one todays_games snapshot exists in the repo.
        if dates:
            try:
                cal_bytes, _ = _fetch_bytes(
                    f"calibration_{max(dates)}.json",
                    owner=owner, repo=repo, branch=branch, sport="mlb")
                if cal_bytes:
                    for entry in json.loads(cal_bytes).get("daily", []):
                        d = str(entry.get("date", ""))
                        if len(d) == 8 and d.isdigit():
                            dates.add(d)
            except (ValueError, TypeError, KeyError):
                pass
        # Merge per-game prediction-history dates so ANY past date that has
        # predictions is navigable on Today's Games.
        if dates:
            try:
                hist_bytes, _ = _fetch_bytes(
                    f"predictions_history_{max(dates)}.csv",
                    owner=owner, repo=repo, branch=branch, sport="mlb")
                if hist_bytes:
                    hist = pd.read_csv(io.BytesIO(hist_bytes), usecols=["game_date"])
                    for d in hist["game_date"].dropna().astype(str):
                        d = d.replace("-", "")
                        if len(d) == 8 and d.isdigit():
                            dates.add(d)
            except (ValueError, TypeError, KeyError, pd.errors.EmptyDataError):
                pass
        return sorted(dates, reverse=True)

    # NFL/NHL: the named dated families the calibration/history/monitor/
    # markets pages use (the run-engine slate-serve families included so
    # the Totals & Run Lines page resolves its latest artifact date).
    if s == "nhl":
        prefixes = [("nhl_moneyline_v1_", ".json"), ("nhl_calibration_", ".json"),
                    ("nhl_predictions_history_", ".csv"), ("nhl_model_monitor_", ".json"),
                    ("nhl_power_rankings_", ".csv"),
                    ("nhl_run_engine_markets_", ".csv"),
                    ("nhl_run_engine_monitor_", ".json")]
    elif s == "nba":
        prefixes = [("nba_moneyline_v1_", ".json"), ("nba_calibration_", ".json"),
                    ("nba_predictions_history_", ".csv"), ("nba_model_monitor_", ".json"),
                    ("nba_power_rankings_", ".csv"),
                    ("nba_run_engine_markets_", ".csv"),
                    ("nba_run_engine_monitor_", ".json")]
    else:
        prefixes = [("nfl_moneyline_v1_", ".json"), ("nfl_calibration_", ".json"),
                    ("nfl_predictions_history_", ".csv"), ("nfl_model_monitor_", ".json"),
                    ("nfl_power_rankings_", ".csv"),
                    ("nfl_run_engine_markets_", ".csv"),
                    ("nfl_run_engine_monitor_", ".json")]
    if owner and repo:
        # Rate-limit aware listing (shared helper): a 403/429 degrades this
        # family set but is retried once, logged loudly, and never mistaken
        # for an empty repo (local-dir merge below still applies).
        for item in _contents_listing(owner, repo, subdir):
            name = item.get("name", "")
            for pfx, ext in prefixes:
                if name.startswith(pfx) and name.endswith(ext):
                    core = name[len(pfx):-len(ext)]
                    if len(core) == 8 and core.isdigit():
                        dates.add(core)
                    break
    for pfx, ext in prefixes:
        for p in dd_dir.glob(f"{pfx}*{ext}"):
            dates.update(_stamp_suffixes(p))
    return sorted(dates, reverse=True)


def _pick_date(date_str: str) -> str:
    """UNVERIFIED union-date picker (legacy). Only still used by
    ``load_prediction_history``; every family page resolved through
    ``_pick_artifact_date`` instead, which VERIFY-then-falls-back per
    family — the union's newest entry can carry no artifact for the family
    being fetched (the 2026-09-13/14 desync class)."""
    dates = available_dates(**get_source_config())
    if date_str and date_str in dates:
        return date_str
    if dates:
        return dates[0]
    return "20260809"  # last committed artifact date


def _pick_artifact_date(date_str: str, prefix: str) -> str:
    """Find the best date for an artifact file ``{prefix}_{date}.ext``.

    Verify-then-fallback: NEVER trust the union date set for a family.

    ``available_dates()`` is a UNION across families (boards ∪ calibration
    ``daily`` ∪ prediction-history game dates), so its newest entry can
    carry NO artifact for this particular family — a fresh push read
    through a lagging raw-CDN edge (the contents API lists the file, raw
    404s for minutes), retention pruning a family the union still lists,
    or a partial run shipping one family but not another. Returning that
    newest union date unverified made the ``{prefix}_{date}`` fetch come
    back None and every family-tracked page (Calibration / Model Monitor /
    Power Rankings) render its 'no artifacts found' empty state with data
    plainly committed one day earlier (the 2026-09-13 deployed regression:
    'No calibration artifacts found for 20260907 or any recent date').

    Resolution order — the first date whose artifact ACTUALLY fetches wins:
      1. the requested date;
      2. the few calendar days AROUND today (ET) — +2..-3, newest first —
         the pipeline's own dated naming (artifacts carry the run's
         TARGET/slate date, normally TOMORROW, while retention keeps ~10
         days of older snapshots), healing a stale/lagging union date set
         without ever preferring a retained older snapshot over the
         current production files;
      3. the union set, newest first (bounded probes — retention keeps
         ~1-3 days per family, so a real hit sits near the top);
      4. the family's own enumerated dates (``_family_dated_dates``), for
         a union that lags the family (rate-limited contents API while
         the family has fresh reachable files).
    Returns the requested date (or the 20260809 placeholder) when nothing
    resolves — the caller renders its honest missing-artifact state.
    """
    cfg = get_source_config()
    # 1) The requested date — .json first (calibration/monitor), then .csv.
    if date_str:
        for ext in (".json", ".csv"):
            if _fetch_bytes(f"{prefix}_{date_str}{ext}", **cfg)[0] is not None:
                return date_str

    # 2) Calendar days around today (ET), NEWEST FIRST: +2..-3. The
    # pipeline dates artifacts by its target/slate date — normally TOMORROW
    # (an Oct 2 ET run ships *_20261003.*) — while retention keeps ~10 days
    # of older snapshots. The old walk only looked BACKWARD from today, so
    # on 2026-10-02 it hit the retained pre-change 20261001 snapshot before
    # ever probing the current 20261003 files (Model Monitor rendered the
    # superseded lineup_woba rows a day after the RE24 swap shipped).
    # Newest-first inside the window = current production always wins over
    # a stale same-week hit. Independent of any enumeration, so a stale
    # union can never hide a family artifact that raw.githubusercontent
    # still serves.
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
    try:
        base = datetime.strptime(today, "%Y%m%d").date()
        calendar_dates = [(base + timedelta(days=off)).strftime("%Y%m%d")
                          for off in (2, 1, 0, -1, -2, -3)]
    except ValueError:
        calendar_dates = []
    for cand in calendar_dates:
        if cand == date_str:
            continue
        for ext in (".json", ".csv"):
            if _fetch_bytes(f"{prefix}_{cand}{ext}", **cfg)[0] is not None:
                return cand

    # 3) Union set, newest first, bounded: a family hit is always near the
    # newest end (retention windows are 1-3 days), so capping the probes
    # keeps the miss path cheap even on a season-long union list.
    dates = available_dates(**cfg)
    for cand in dates[:10]:
        if cand == date_str:
            continue
        for ext in (".json", ".csv"):
            if _fetch_bytes(f"{prefix}_{cand}{ext}", **cfg)[0] is not None:
                return cand

    # 4) The family's own enumerated dates (contents API + local dir).
    for cand in _family_dated_dates(
            get_sport(), [(prefix, ".json"), (prefix, ".csv")])[:10]:
        if cand == date_str:
            continue
        for ext in (".json", ".csv"):
            if _fetch_bytes(f"{prefix}_{cand}{ext}", **cfg)[0] is not None:
                return cand

    return date_str or "20260809"


# ==========================================================================
# Artifact resolver (sport → data_delivery dir + artifact family)
# ==========================================================================

def _latest_artifact_path(sport_dir: Path, pattern: str) -> Optional[Path]:
    """Newest file matching ``pattern`` under ``sport_dir``.

    Prefers the newest embedded YYYYMMDD suffix (the pipeline's dating
    convention); falls back to newest by mtime. None when no file matches.
    """
    cands = sorted(sport_dir.glob(pattern))
    if not cands:
        return None
    dated = [p for p in cands if _stamp_suffixes(p)]
    if dated:
        return max(dated, key=lambda p: max(_stamp_suffixes(p)))
    return max(cands, key=lambda p: p.stat().st_mtime)


def resolve_sport_artifact(sport: str | None, family: str) -> Optional[Path]:
    """Latest committed artifact path for a sport/artifact-family, or None.

    Resolves the sport to its ``data_delivery`` dir + the family's glob
    pattern from the registry and returns the newest dated file. Seasons the
    loader/adapter layer so every page reads through the same resolver — no
    hardcoded paths or per-sport branching in the pages.
    """
    s = normalize_sport_key(sport if sport is not None else get_sport())
    pat = artifact_patterns(s).get(family)
    if not pat:
        return None
    sport_dir = REPO_ROOT / resolve_sport(s)["repo_subdir"] / "data_delivery"
    if not sport_dir.is_dir():
        return None
    return _latest_artifact_path(sport_dir, pat)


def latest_artifact_date(sport: str | None, family: str) -> Optional[str]:
    """Newest YYYYMMDD date (as a string) available for a family, or None."""
    path = resolve_sport_artifact(sport, family)
    if path is None:
        return None
    stamps = _stamp_suffixes(path)
    return max(stamps) if stamps else None


# ==========================================================================
# Per-sport VALID game dates (the boards a user can land on)
# ==========================================================================

_CONTENTS_LOG = logging.getLogger("utils.contents")


def _contents_listing(owner: str, repo: str, subdir: str) -> list[dict]:
    """One GitHub contents-API listing of ``{subdir}/data_delivery`` with
    rate-limit awareness.

    The unauthenticated contents API allows 60 requests/hour PER IP — and on
    Streamlit Cloud that IP is shared across many apps, so 403/429s are a
    routine post-push condition, not an edge case. A limited (or failed)
    listing is retried once after 1s, then logged LOUDLY and returned as []
    — it must never be mistaken for an empty repo. Callers merge local-dir
    and calendar-day sources, so a limited listing degrades navigation
    breadth, never correctness."""
    if not (owner and repo):
        return []
    api = (f"https://api.github.com/repos/{owner}/{repo}/contents"
           f"/{subdir}/data_delivery")
    for attempt in (1, 2):
        try:
            resp = requests.get(api, timeout=15)
            if resp.ok:
                return resp.json()
            if resp.status_code in (403, 429) and attempt == 1:
                _CONTENTS_LOG.warning(
                    "GitHub contents API rate-limited (HTTP %s) for %s/%s — "
                    "retrying once, then degrading to local/calendar sources",
                    resp.status_code, owner, repo)
                time.sleep(1.0)
                continue
            _CONTENTS_LOG.warning("GitHub contents listing HTTP %s for %s/%s",
                                  resp.status_code, owner, repo)
            return []
        except requests.RequestException as exc:
            if attempt == 1:
                time.sleep(1.0)
                continue
            _CONTENTS_LOG.warning("GitHub contents listing failed for %s/%s: %s",
                                  owner, repo, exc)
            return []
    return []


def _calendar_day_candidates(days: int = 4) -> list[str]:
    """The last ``days`` ET calendar dates (today first) as YYYYMMDD — the
    pipeline's own dated-naming window, independent of any listing."""
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
    try:
        base = datetime.strptime(today, "%Y%m%d").date()
    except ValueError:
        return []
    return [(base - timedelta(days=i)).strftime("%Y%m%d")
            for i in range(days)]


@st.cache_data(ttl=300, show_spinner=False)
def _contents_todays_dates(owner: str, repo: str, branch: str) -> tuple[str, ...]:
    """todays_games_*.csv dates listed by the GitHub contents API, MERGED
    with direct raw-file probes of the last 4 ET calendar days (calendar-
    first: today is navigable the moment raw serves the file, even while the
    contents listing is rate-limited or lagging the push — the 2026-09-14
    outage class). Empty only when genuinely nothing is reachable — callers
    also merge the local dir."""
    dates: set[str] = set()
    for item in _contents_listing(owner, repo, REPO_SUBDIR):
        name = item.get("name", "")
        if name.startswith("todays_games_") and name.endswith(".csv"):
            d = name[len("todays_games_"):-len(".csv")]
            if len(d) == 8 and d.isdigit():
                dates.add(d)
    for cand in _calendar_day_candidates():
        if _fetch_bytes(f"todays_games_{cand}.csv", owner=owner, repo=repo,
                        branch=branch, sport="mlb")[0] is not None:
            dates.add(cand)
    return tuple(sorted(dates))


@st.cache_data(ttl=300, show_spinner=False)
def _mlb_history_dates(owner: str, repo: str, branch: str,
                       max_snapshot: str | None) -> tuple[str, ...]:
    """Walk-forward dates a Today's Games board can be REBUILT for (cached):
    calibration ``daily`` entries + per-game prediction-history ``game_date``
    values, keyed off the newest todays_games snapshot. Missing/unparseable
    artifacts → (). This restores season-long date navigation that the
    todays_games-artifact-only set dropped."""
    if not max_snapshot:
        return ()
    dates: set[str] = set()
    try:
        cal, _ = _fetch_bytes(f"calibration_{max_snapshot}.json",
                              owner=owner, repo=repo, branch=branch)
        if cal:
            for entry in json.loads(cal).get("daily", []):
                d = str(entry.get("date", ""))
                if len(d) == 8 and d.isdigit():
                    dates.add(d)
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        pass
    try:
        hist, _ = _fetch_bytes(f"predictions_history_{max_snapshot}.csv",
                               owner=owner, repo=repo, branch=branch)
        if hist:
            h = pd.read_csv(io.BytesIO(hist), usecols=["game_date"])
            for d in h["game_date"].dropna().astype(str):
                d = d.replace("-", "")
                if len(d) == 8 and d.isdigit():
                    dates.add(d)
    except (ValueError, TypeError, KeyError, pd.errors.EmptyDataError):
        pass
    return tuple(sorted(dates))


def _distinct_game_dates(frame: pd.DataFrame) -> list[str]:
    """Distinct ``game_date`` values in a game frame, as YYYYMMDD, newest first.

    NFL valid dates are the DISTINCT per-game ``game_date`` values in the
    moneyline ``games[]`` array (NOT the artifact filename date). Empty frame
    / no game_date column / aggregate-only record → []. A datetime-stamped
    value ('2026-09-20 00:00:00' — the serving layer's pandas datetime
    stringification) normalizes to its leading date so the board never
    blanks out on the timestamp suffix.
    """
    if frame is None or frame.empty or "game_date" not in frame.columns:
        return []
    out: set[str] = set()
    for v in frame["game_date"].dropna().astype(str):
        v = v.strip()
        if len(v) >= 10 and v[4:5] == "-" and v[:10].replace("-", "").isdigit():
            out.add(v[:10].replace("-", ""))
        elif len(v) == 8 and v.isdigit():
            out.add(v)
    return sorted(out, reverse=True)


def _mlb_retention_window(days: int = 10) -> set[str]:
    """The ROLLING RETENTION WINDOW as YYYYMMDD strings: today (ET) ..
    today−``days`` — the same anchor convention the backend's blanket
    window uses (retention_policy.py rev 2 anchors on today ET). Pure and
    test-importable; never raises (a clock/timezone failure degrades to an
    empty set, which callers must treat as "no filter")."""
    try:
        today = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
        base = datetime.strptime(today, "%Y%m%d").date()
        return {(base - timedelta(days=i)).strftime("%Y%m%d")
                for i in range(days + 1)}
    except (ValueError, OSError):
        return set()


def _served_date_retention_window(board_dates, history_dates=(),
                                  days: int = 10) -> set[str]:
    """The ROLLING RETENTION WINDOW for the sports whose board is not
    same-day (NBA, NHL): anchored on the newest date the board can SERVE
    rather than on today.

    The anchor is the one place these boards cannot copy MLB verbatim, and it is
    not a preference - it is what the published data does. MLB's boards are
    same-day slates, so "today" and "the newest board" are the same day and the
    two conventions cannot disagree. The NBA and NHL runs publish the slate they
    are ABOUT TO PLAY.

    - NBA, measured on the deployed branch at 2026-09-26: the moneyline is
      ``slate_date 2026-10-20`` (24 days ahead) while the newest played game in
      the retained history is ``2026-06-13`` (105 days behind), because the
      season does not exist between them.
    - NHL, measured on the deployed branch at 2026-09-26: the moneyline slate is
      ``2026-09-29`` (3 days ahead) while the newest decided game in the
      retained history is ``2026-06-14`` (104 days behind) - the season is over
      and the October slate has not opened.

    A today-anchored window would hold neither, and the board would render empty
    for the whole offseason and pre-season - a functional change to a page that
    is supposed to keep working.

    Anchoring on the newest served date is MLB's own rule read precisely: MLB
    keeps "the run's anchor date and the 10 days before it", and for MLB the
    run's anchor IS the newest slate, so newest-served == anchor. The identity
    holds for the NBA too, and it buys a guarantee MLB's version does not spell
    out: the newest date is inside its own window by construction, so the
    truncation can never empty the board it is applied to.

    The production slate wins the anchor over history on purpose. If a run ever
    published history for a date past its own slate, anchoring on the raw
    maximum would push the slate out of the window and land the board on an
    archive card - the exact failure this exists to prevent.

    Returns an empty set when there is nothing to anchor on; callers must
    treat that as "no filter", the same contract as the MLB window.
    """
    def _parse(values) -> list[str]:
        out = []
        for value in values or ():
            text = str(value)
            if len(text) != 8 or not text.isdigit():
                continue
            try:
                datetime.strptime(text, "%Y%m%d")
            except ValueError:
                continue
            out.append(text)
        return out

    anchor_pool = _parse(board_dates) or _parse(history_dates)
    if not anchor_pool:
        return set()
    base = datetime.strptime(max(anchor_pool), "%Y%m%d").date()
    return {(base - timedelta(days=i)).strftime("%Y%m%d")
            for i in range(days + 1)}


# The NBA window was the first implementation and is still referenced by name
# from the NBA test module; the sport-neutral name is the same function. Kept
# as an explicit alias so nothing that pins the old name breaks.
_nba_retention_window = _served_date_retention_window


def _valid_dates_impl(sport_key: str, contents_dates, local_dir,
                      nfl_frame: pd.DataFrame, history_dates=(),
                      board_dates=()) -> list[str]:
    """Pure per-sport valid-date derivation (testable without Streamlit/net).

    MLB: a date is valid when a ``todays_games_<YYYYMMDD>.csv`` board exists
    (contents listing + local dir) OR the walk-forward history can rebuild it
    from calibration ``daily`` entries / prediction-history game dates
    (``history_dates``) — then floored at the ROLLING 10-DAY RETENTION
    WINDOW (today ET −10; retention_policy.py rev 2 anchors the backend on
    the same ET day). The floor only, never an upper bound: MLB runs publish
    TOMORROW's slate (the run's target date), so the current production
    board is future-dated and must stay offered — the old closed window
    dropped every tomorrow-dated board and pinned the rail on a retained
    older snapshot (2026-10-02: valid dates stopped at 20261001 while the
    RE24 run had shipped todays_games_20261003). Historical dates outside
    the window are never offered, so the calendar, date rail, prev/next
    stepping and the board render gate all expose exactly the rolling
    window plus the live future slate. NFL: distinct ``game_date`` from the
    moneyline ``games[]`` frame. Missing/empty artifacts → [] (graceful).

    NBA/NHL: same two sources (the current moneyline slate + the retained
    prediction history), bounded to their own rolling 10-day window — anchored
    on the newest served date, not on today, because both publish a future
    slate. That bound is the whole of it: the board's own render gate already
    refuses a date outside ``valid``, so a date that is no longer served can
    never reach a card by any path, and in particular can no longer be served
    as an OOF-rebuilt archive card for a date whose published prediction has
    aged out. For the NHL this is also the retention-policy parity ask: MLB
    bounds its offered dates to the 10-day window, and the NHL's retained
    ``nhl_predictions_history_*`` spans the whole decided population
    (2024-11-05 .. 2026-06-14 as of 2026-09-26), so without the bound the date
    rail offered 321 OOF dates and every one of them could be rendered as an
    OOF-rebuilt card."""
    s = normalize_sport_key(sport_key)
    if s in ("nfl", "nhl", "nba"):
        dates = set(_distinct_game_dates(nfl_frame))
        if s in ("nfl", "nhl", "nba"):
            # The dated board family IS a date source for both (MLB parity:
            # a dated member carrying a published slate defines a navigable
            # window day; the board-supported families already hold these
            # dates in retention). The NHL needs it as much as the NFL: its
            # strict current-slate resolver rejects a record the moment
            # slate_date < today ET and prediction history only gains a game
            # day when a later run republishes decided rows — so after
            # midnight ET the archive date fell out of BOTH date sources and
            # the rail skipped it (2026-10-08: "no slate predictions for
            # Oct 7" while nhl_moneyline_v1_20261007.json was committed with
            # 3 priced games). NBA keeps its own union in the wrapper and
            # passes no board_dates.
            dates.update(board_dates or ())
        dates.update(history_dates or ())
        if s in ("nba", "nhl"):
            window = _served_date_retention_window(
                _distinct_game_dates(nfl_frame), dates)
            if window:
                dates &= window
        return sorted(dates, reverse=True)
    dates = set(contents_dates or ())
    dates.update(history_dates or ())
    for p in Path(local_dir).glob("todays_games_*.csv"):
        d = p.name[len("todays_games_"):-len(".csv")]
        if len(d) == 8 and d.isdigit():
            dates.add(d)
    # Rolling 10-day retention FLOOR (today ET −10) — mirrors the backend's
    # blanket window (retention_policy.py rev 2), whose anchor is the same
    # ET day. Boards older than the window are pruned by Phase 6, so a date
    # below the floor has no board to render; keeping it would only offer a
    # dead-end. Only the FLOOR applies, never an upper bound: MLB runs
    # publish TOMORROW's slate (the run's target date), so the current
    # production board is future-dated — the old closed window dropped every
    # tomorrow-dated board and pinned the date rail on a retained older
    # snapshot (2026-10-02: valid dates stopped at 20261001 while the RE24
    # run had shipped todays_games_20261003). MLB-only: the NFL branch above
    # is untouched.
    window = _mlb_retention_window()
    if window:
        floor = min(window)
        dates = {d for d in dates if d >= floor}
    return sorted(dates, reverse=True)


@st.cache_data(ttl=120, show_spinner=False)
def valid_dates(sport_key: str | None = None) -> tuple[str, ...]:
    """Valid game dates (YYYYMMDD, newest first) for a sport — the boards a
    user can actually land on, cached so per-rerun enumeration is cheap.

    MLB: ``todays_games_YYYYMMDD.csv`` artifacts (contents API + local).
    NFL/NHL: distinct per-game ``game_date`` from the resolved moneyline
    ``games[]`` array (empty when the shipped record is aggregate-only)."""
    s = normalize_sport_key(sport_key if sport_key is not None else get_sport())
    cfg = get_source_config()
    contents = _contents_todays_dates(**cfg) if s == "mlb" else ()
    if s == "nhl":
        # NHL date navigation is split by design: the strict current-slate
        # resolver supplies the live/future board date, while prediction
        # history supplies archive dates only.  Neither an OOF/history row
        # nor a malformed moneyline record can become a current date here.
        board_frame = load_nhl_moneyline("nhl")
        history_frame = load_nfl_prediction_history("nhl")
    elif s == "nfl":
        board_frame = load_nfl_moneyline("nfl")
        history_frame = load_nfl_prediction_history("nfl")
    elif s == "nba":
        board_frame = load_nba_moneyline("nba")
        history_frame = load_nba_prediction_history("nba")
    else:
        board_frame = pd.DataFrame()
        history_frame = pd.DataFrame()
    history_dates = _distinct_game_dates(history_frame)
    if s == "nba":
        # A moneyline record can be a current slate while its retained
        # history spans older dates.  Include the union of both sources so
        # the NBA date rail never loses a valid historical game day.
        history_dates = sorted(set(history_dates) | set(_distinct_game_dates(board_frame)),
                               reverse=True)
    snap = set(contents)
    for p in LOCAL_DATA_DIR.glob("todays_games_*.csv"):
        d = p.name[len("todays_games_"):-len(".csv")]
        if len(d) == 8 and d.isdigit():
            snap.add(d)
    max_snap = max(snap) if snap else None
    history = (_mlb_history_dates(cfg["owner"], cfg["repo"], cfg["branch"],
                                  max_snap) if s == "mlb" else ())
    board_family_dates: set[str] = set()
    if s == "nfl":
        # Dated ``nfl_board_<date>.csv`` snapshots are a date source (MLB
        # parity: the board family defines the navigable window; the
        # backend's board-supported retention families hold these dates).
        # Fold the WHOLE family, not just the newest file: NFL slates are
        # sparse (Sun/Mon/Thu), so the newest committed board is routinely
        # a FUTURE slate while an off-day's retained snapshot is still
        # inside the retention window — a newest-only read dropped that
        # date from the rail (2026-09-30 board-render smoke regression).
        # load_nfl_board_games resolves date-exactly per date, so every
        # dated member carrying rows is a genuinely navigable day.
        _pat = artifact_patterns("nfl").get("nfl_board_csv")
        _sport_dir = (REPO_ROOT / resolve_sport("nfl")["repo_subdir"]
                      / "data_delivery")
        if _pat and _sport_dir.is_dir():
            for _bp in sorted(_sport_dir.glob(_pat)):
                try:
                    _b = pd.read_csv(_bp, usecols=["game_date"])
                except Exception:
                    continue
                board_family_dates |= {
                    str(v).replace("-", "")[:8]
                    for v in _b["game_date"].dropna().astype(str)}
    if s == "nhl":
        # The DATED slate + priced-markets families are a date source for
        # the NHL (the NFL dated-board parity above): the strict
        # current-slate resolver drops a record once slate_date is past in
        # ET, and prediction history only gains a game day when a later
        # run republishes decided rows for it — without this fold the
        # archive date fell out of BOTH sources after midnight ET and the
        # rail skipped the day entirely (2026-10-08: "no slate predictions
        # for Oct 7" while nhl_moneyline_v1_20261007.json +
        # nhl_run_engine_markets_20261007.csv sat committed with 3 priced
        # games). Every dated member is a genuinely navigable archive day;
        # _valid_dates_impl's 10-day retention window still bounds the
        # rail, so old slates age out exactly as before.
        board_family_dates |= set(_family_dated_dates(
            "nhl", [("nhl_moneyline_v1_", ".json"),
                    ("nhl_run_engine_markets_", ".csv")], cfg))
    if s == "nba":
        # The DATED moneyline family is a date source for the NBA (the NHL
        # parity above): the newest-record resolver only covers the current
        # slate, and prediction history only gains a game day when a later
        # run republishes decided rows for it — without this fold an archive
        # date can fall out of both sources while its dated publication is
        # still inside retention. Every dated member is a genuinely
        # navigable archive day; _valid_dates_impl's rolling 10-day window
        # still bounds the rail, so old slates age out exactly as before.
        board_family_dates |= set(_family_dated_dates(
            "nba", [("nba_moneyline_v1_", ".json")], cfg))
    return tuple(_valid_dates_impl(
        s, contents, LOCAL_DATA_DIR, board_frame,
        list(history or ()) + list(history_dates),
        board_dates=board_family_dates))


def nearest_valid_date(valid: list[str] | tuple[str, ...],
                       target: str | None = None) -> Optional[str]:
    """The valid date closest to ``target`` (default: today in America/New_York).

    Ties break to the LATER date: when today sits exactly between two
    artifacts (2026-10-02 ET, between the Oct 1 and Oct 3 snapshots), the
    default landing must be current production — the newest artifact —
    never a retained older snapshot. Returns None when ``valid`` is empty
    or has no parseable dates — callers fall back to a placeholder / empty
    state.
    """
    vs = sorted({d for d in valid if len(str(d)) == 8 and str(d).isdigit()})
    if not vs:
        return None
    if target is None:
        from datetime import datetime as _dt
        from zoneinfo import ZoneInfo as _ZI
        target = _dt.now(_ZI("America/New_York")).strftime("%Y%m%d")
    base = datetime.strptime(str(target)[:8], "%Y%m%d")
    best, best_gap = None, None
    for d in vs:
        dt = datetime.strptime(d, "%Y%m%d")
        gap = abs((dt - base).days)
        if best_gap is None or gap < best_gap or (gap == best_gap and d > best):
            best, best_gap = d, gap
    return best


# ==========================================================================
# NFL adapter — nfl_moneyline_v1_*.json → the shared card DataFrame contract
# ==========================================================================

# The moneyline/card DataFrame contract the UI already expects (the column
# set ``todays_games_*.csv`` + ``normalize_games`` produce for a card). NFL
# adapters emit this exact schema; MLB-only fields (pitchers, run engine,
# venue, records) are left null/absent rather than fabricated.
NFL_CARD_COLUMNS = [
    "game_id", "home_team", "away_team", "home_win_prob_model",
    "away_win_prob_model", "home_record", "away_record", "edge_home",
    "edge_away", "start_time_utc", "venue", "model_pick", "home_score",
    "away_score", "game_status", "game_date", "home_team_name",
    "away_team_name",
]


def _nl(row: dict) -> Optional[float]:
    """Safely coerce a numeric field, tolerating ''/None/strings."""
    if row in (None, ""):
        return None
    try:
        v = float(row)
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # NaN → None


def _norm_game_date(v) -> str:
    """Game date as ``YYYY-MM-DD`` (its leading date token).

    The serving layer can emit a pandas datetime stringification
    (``'2026-09-20 00:00:00'``) when the slate frame carries datetimes —
    the timestamp suffix would otherwise break the board's date filter
    (``str.replace("-", "")`` equality) and every ``game_date[:10]``
    matcher. Compact ``YYYYMMDD`` normalizes too; anything unparseable
    passes through untouched (never fabricated).
    """
    s = str(v or "").strip()
    if len(s) >= 10 and s[4:5] == "-" and s[:10].replace("-", "").isdigit():
        return s[:10]
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


def _repair_start_iso(v) -> str:
    """Repair the hybrid datetime stamp the serving layer can emit.

    When ``game_date`` arrives as a datetime, serving concatenates it with
    the real kickoff time producing ``'2026-09-20 00:00:00T13:00:00Z'`` —
    unparseable by ``datetime.fromisoformat`` (kickoff renders 12:00 AM ET
    and the day/evening pill mislabels). The embedded gametime wins; the
    stray midnight prefix is dropped. Already-clean stamps pass through.
    """
    s = str(v or "").strip()
    m = re.match(
        r"^(\d{4}-\d{2}-\d{2})[ T]00:00:00T(\d{2}:\d{2})(:\d{2})?Z?$", s)
    if m:
        return f"{m.group(1)}T{m.group(2)}{m.group(3) or ''}Z"
    return s


def nfl_moneyline_to_frame(data) -> pd.DataFrame:
    """Adapt an ``nfl_moneyline_v1_*.json`` record into the shared card frame.

    The canonical per-game list is read from ``games`` (or ``predictions``);
    each entry maps onto the MLB moneyline/card contract. Where MLB fields
    don't exist for NFL (pitchers, run-engine projection, venue, records) the
    columns are present but null — never fabricated. When the record carries
    no per-game list (the current v1 is an aggregate/calibration record), the
    frame is returned empty WITH the full column schema so downstream card
    code never KeyErrors. Explicit schema is pinned by a fixture test.
    """
    if not isinstance(data, dict):
        return pd.DataFrame(columns=NFL_CARD_COLUMNS)
    rows = data.get("games") or data.get("predictions") or []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        home = str(r.get("home_team", "") or "").strip()
        away = str(r.get("away_team", "") or "").strip()
        ph = _nl(r.get("home_win_prob", r.get("home_win_prob_model",
                                                r.get("p_home"))))
        if ph is None and _nl(r.get("away_win_prob")) is not None:
            ph = 1.0 - _nl(r.get("away_win_prob"))
        if ph is not None:
            ph = min(1.0, max(0.0, ph))
        pa = None if ph is None else 1.0 - ph
        game_id = r.get("game_id") or r.get("game_pk") or ""
        game_date = _norm_game_date(r.get("game_date") or r.get("gameday") or "")
        if not game_id and (home or away):
            game_id = f"{game_date.replace('-', '')}_{away}@{home}"

        hs, as_ = _nl(r.get("home_score")), _nl(r.get("away_score"))
        status = r.get("game_status") or r.get("game_state")
        if not status:
            status = "Final" if (hs is not None and as_ is not None) else "Scheduled"
        status = {"post": "Final", "in": "Live", "pre": "Scheduled"}.get(
            str(status).lower(), str(status).title())

        pick = r.get("model_pick") or (home if (ph is not None and ph >= 0.5) else away)
        out.append({
            "game_id": game_id,
            "home_team": home,
            "away_team": away,
            "home_win_prob_model": ph,
            "away_win_prob_model": pa,
            "home_record": r.get("home_record"),
            "away_record": r.get("away_record"),
            "edge_home": _nl(r.get("edge_home")),
            "edge_away": _nl(r.get("edge_away")),
            "start_time_utc": _repair_start_iso(r.get("start_time_utc"))
            or (f"{game_date}T00:00:00Z" if game_date else ""),
            "venue": r.get("venue") or r.get("stadium") or r.get("roof") or "",
            "model_pick": pick or "",
            "home_score": hs,
            "away_score": as_,
            "game_status": status,
            "game_date": game_date,
            "home_team_name": r.get("home_team_name") or "",
            "away_team_name": r.get("away_team_name") or "",
        })
    return pd.DataFrame(out, columns=NFL_CARD_COLUMNS)


def load_nfl_board_games(date_str: str) -> pd.DataFrame:
    """NFL game board for a date — the MLB ``todays_games_<date>.csv``
    structural twin resolution (dated snapshot FIRST, then archive stores).

    Resolution order (mirrors the MLB loader exactly):
      1. DATED BOARD SNAPSHOT: ``nfl_board_<date>.csv`` — the pipeline's
         per-date serving snapshot with the frozen pre-game price and a
         truthful status/score (a started game is IN the snapshot, priced
         before kickoff — never removed). Returned through the moneyline
         adapter; game_status 'pre'/'Live'/'Final' maps exactly like MLB's
         game_state.
      2. CURRENT SLATE: the newest moneyline v1 games[] (today's snapshot
         survives even while today's dated file is missing).
      3. FROZEN STORE ARCHIVE: production-as-published first-publication
         prices for a past date — never an OOF re-price.
      4. OOF history fallback for the pre-store seeding window ONLY. This
         is the structural alignment the task required: NFL is now
         store-first exactly like MLB, and an OOF walk-forward re-price is
         never surfaced as a production prediction for any date the serving
         horizon already covered (2026-09-27 forward).
    Missing everything → empty frame (the page renders its honest state).
    """
    requested = str(date_str or "").replace("-", "")
    if requested:
        # One dated file per game date (MLB parity): resolve the requested
        # date's OWN snapshot directly — the newest member is only a 
        # candidate for that date, never a proxy for other dates.
        cfg = get_source_config()
        raw, _src = _fetch_bytes(f"nfl_board_{requested}.csv",
                                 sport="nfl", **cfg)
        if raw is not None:
            try:
                df = pd.read_csv(io.BytesIO(raw), dtype={"game_id": str})
            except Exception:
                df = pd.DataFrame()
            if not df.empty and "game_date" in df.columns:
                gd = df["game_date"].dropna().astype(str).str.replace("-", "")
                day = df[gd == requested]
                if not day.empty:
                    return _attach_nfl_season_records(nfl_moneyline_to_frame(
                        {"games": day.to_dict("records")}))
    current = load_nfl_moneyline("nfl")
    if not current.empty:
        dates = set(_distinct_game_dates(current))
        if not requested or requested in dates:
            return current
        if requested not in dates:
            current = current[current.game_date.astype(str).str.replace("-", "")
                              == requested]
            if not current.empty:
                return current
    try:
        frozen = _cards_store_to_board_frame(_load_cards_store("nfl"),
                                             requested, sport="nfl")
    except Exception:
        frozen = pd.DataFrame()
    if not frozen.empty:
        return _attach_nfl_season_records(frozen)
    return _attach_nfl_season_records(
        _history_to_board_frame(load_nfl_prediction_history("nfl"), requested))


def load_nfl_moneyline(sport: str | None = "nfl") -> pd.DataFrame:
    """Load the latest NFL moneyline v1 artifact through the adapter.

    NHL callers historically reused this entry point; route that sport
    through its strict current-slate resolver while leaving NFL behavior
    unchanged."""
    if normalize_sport_key(sport or "nfl") == "nhl":
        return load_nhl_moneyline("nhl")
    path = resolve_sport_artifact(sport or "nfl", "moneyline_json")
    if path is None:
        return pd.DataFrame(columns=NFL_CARD_COLUMNS)
    try:
        data = json.loads(path.read_text())
    except Exception:
        return pd.DataFrame(columns=NFL_CARD_COLUMNS)
    return _attach_nfl_season_records(nfl_moneyline_to_frame(data))


def load_nfl_moneyline_record(sport: str | None = "nfl") -> dict:
    """Load the newest NFL moneyline v1 JSON as its RAW dict record.

    The Calibration page reads the aggregate sections (pooled/sealed metrics,
    verdict, slate, members, adaptive weights) directly off this dict; the
    card adapter (``load_nfl_moneyline``) stays the games[] → DataFrame path.
    Missing / invalid / non-dict → {} (never raises).  NHL's shared raw
    fallback uses the same strict current-slate contract as its card path.
    """
    if normalize_sport_key(sport or "nfl") == "nhl":
        return load_nhl_moneyline_record("nhl")
    path = resolve_sport_artifact(sport or "nfl", "moneyline_json")
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text())
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def load_nfl_prediction_history(sport: str | None = "nfl") -> pd.DataFrame:
    """Load a v1 sport's dated prediction-history CSV or moneyline fallback.

    The dated CSV is the authoritative archive.  Resolution works for local
    committed files and raw GitHub files; a local path is never treated as a
    remote path.  Scheduled rows without an outcome are excluded from the
    fallback record, while a valid CSV is returned unchanged so calibrated
    and raw columns remain available to the shared calibration page.
    """
    cols = ["game_date", "home_team", "away_team", "home_win_prob_model",
            "away_win_prob_model", "model_pick", "home_score", "away_score",
            "actual_winner", "correct"]
    s = normalize_sport_key(sport or "nfl")
    cfg = get_source_config()
    pattern = f"{s}_predictions_history_"
    local_path = resolve_sport_artifact(s, "predictions_history_csv")
    dates = _family_dated_dates(s, [(pattern, ".csv")], cfg)
    if local_path is not None:
        dates = sorted(set(dates) | _stamp_suffixes(local_path), reverse=True)
    else:
        dates = sorted(set(dates), reverse=True)

    for date_str in dates:
        raw = None
        if local_path is not None and date_str in _stamp_suffixes(local_path):
            try:
                raw = local_path.read_bytes()
            except OSError:
                raw = None
        if raw is None:
            raw, _src = _fetch_bytes(f"{pattern}{date_str}.csv", **cfg, sport=s)
        if raw is None:
            continue
        try:
            hist = pd.read_csv(io.BytesIO(raw))
        except (ValueError, pd.errors.EmptyDataError):
            continue
        if hist.empty:
            continue
        out = hist.copy()
        if "home_win_prob_model" in out:
            out["home_win_prob_model"] = pd.to_numeric(
                out["home_win_prob_model"], errors="coerce")
        if "home_win_prob_model_calibrated" in out:
            out["home_win_prob_model_calibrated"] = pd.to_numeric(
                out["home_win_prob_model_calibrated"], errors="coerce")
        return out

    # Older deployments may only have the current moneyline record.  Keep
    # this fallback shared by NFL/NHL/NBA; scheduled games remain excluded.
    rec = load_nfl_moneyline_record(sport)
    if not rec:
        return pd.DataFrame(columns=cols)
    rows = rec.get("games") or rec.get("predictions") or rec.get("oof_games") or []
    out = []
    for game in rows:
        if not isinstance(game, dict):
            continue
        home = str(game.get("home_team", "") or "").strip()
        away = str(game.get("away_team", "") or "").strip()
        hs, as_ = _nl(game.get("home_score")), _nl(game.get("away_score"))
        hw = game.get("home_win")
        if hw is None:
            if hs is None or as_ is None:
                continue
            hw = 1.0 if hs > as_ else 0.0
        else:
            try:
                hw = 1.0 if float(hw) == 1.0 else 0.0
            except (TypeError, ValueError):
                continue
        ph = _nl(game.get("home_win_prob"))
        if ph is None:
            ph = _nl(game.get("home_win_prob_model"))
        pa = None if ph is None else 1.0 - ph
        pick = str(game.get("model_pick") or "").strip()
        if not pick and ph is not None:
            pick = home if ph >= 0.5 else away
        winner = home if hw == 1.0 else away
        out.append({
            "game_date": game.get("game_date", ""),
            "home_team": home,
            "away_team": away,
            "home_win_prob_model": ph,
            "away_win_prob_model": pa,
            "model_pick": pick,
            "home_score": hs,
            "away_score": as_,
            "actual_winner": winner,
            "correct": bool(pick and pick == winner),
        })
    return pd.DataFrame(out, columns=cols)


def load_todays_games(date_str: str, sport: str | None = None) -> pd.DataFrame:
    """Game board for a date, dispatched on the active sport (default).

    MLB (default): byte-identical to today — fetches ``todays_games_<date>.csv``
    through ``normalize_games``. NFL: adapts the latest moneyline v1 JSON
    through the resolver/adapter (no MLB CSV exists). NHL: resolves the
    ``nhl_moneyline_v1_*.json`` record — the current-slate path adapts the
    moneyline ``games[]``; a past date rebuilds from the frozen production
    card store (the v1-history path, since no ``todays_games_*.csv`` board
    exists for NHL). Any sport other than MLB/NFL/NHL degrades to the MLB
    path (safe fallback)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    if s == "nfl":
        return load_nfl_board_games(date_str)
    if s == "nhl":
        return load_nhl_board_games(date_str)
    if s == "nba":
        current = load_nba_moneyline("nba")
        if not current.empty:
            # Do not silently show a different slate when a caller asks for
            # an unavailable date.  The dedicated NBA page resolves its own
            # archive path explicitly; this shared loader is for today's
            # board only.
            requested = str(date_str or "").replace("-", "")
            dates = set(_distinct_game_dates(current))
            if requested and requested not in dates:
                return pd.DataFrame(columns=NBA_CARD_COLUMNS)
            if requested:
                return current[current.game_date.astype(str).str.replace("-", "") == requested]
            return current
        return current
    cfg = get_source_config()
    # VERIFY-then-fallback on the board's OWN family (never the union date
    # set): after a fresh push the union's newest entry can be a
    # calibration/history-only date with no board file, which made this
    # fetch return None and the page hit its dead-end recovery walk (the
    # 2026-09-14 "No game board exists" outage). Same contract the
    # Calibration/Model Monitor/Power Rankings pages already use.
    picked = _pick_artifact_date(date_str, "todays_games")
    # DATE HONESTY (2026-09-24 regression): the nearest-date fallback must
    # never surface ANOTHER date's board under this date's header. A stale
    # selected_date (Sep 1) silently rendered Sep 23's snapshot — scores,
    # picks, run-engine boxes and SHAP expanders all from the wrong day
    # (the SHAP labels gave it away: 20260923_WSH@DET under a September 1
    # header). Return empty so the page's own recovery/archive paths take
    # over with honest labeling; the board family is the ONE family where a
    # substitution is user-visible as mislabeled content (Calibration/
    # Monitor/Power Rankings keep their documented newest-fallback).
    if picked != date_str:
        import logging
        logging.getLogger("utils.todays_games").warning(
            "Board date honesty: no todays_games artifact for %s (nearest "
            "fallback resolved %s) — returning empty rather than serving "
            "another date's board", date_str, picked)
        return pd.DataFrame()
    data, src = _fetch_bytes(f"todays_games_{picked}.csv", **cfg)
    st.session_state["data_source"] = src
    if data is None:
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(data))
    for col in ["home_team_name", "away_team_name", "model_pick", "final_inning", "venue"]:
        if col in df.columns:
            df[col] = df[col].fillna("")
    # ROW-LEVEL DATE HONESTY (2026-09-28 regression): the 0928 board
    # shipped 15 rows dated 0925/0926 under its own header (a stale-clone
    # run recycled decided games as the slate). The FILENAME matching the
    # date is not enough — rows must prove it too. Filter here so even a
    # polluted artifact can never feed decided foreign-date rows into the
    # cards or the accuracy badge; the honest result is the rows that
    # genuinely belong to the date (an off-day board renders empty).
    if "game_date" in df.columns:
        _want = (str(date_str)[:4] + "-" + str(date_str)[4:6] + "-"
                 + str(date_str)[6:8])
        _row_dates = df["game_date"].astype(str).str.slice(0, 10)
        _foreign = _row_dates != _want
        if bool(_foreign.any()):
            import logging
            logging.getLogger("utils.todays_games").warning(
                "Board row-date honesty: %d of %d row(s) in "
                "todays_games_%s.csv are not dated %s (%s) — dropping them "
                "rather than rendering mislabeled games",
                int(_foreign.sum()), len(df), date_str, _want,
                sorted(set(_row_dates[_foreign])))
            df = df.loc[~_foreign].copy()
    return normalize_games(df)


def board_snapshot_exists_but_empty(date_str: str,
                                      sport: str | None = None) -> bool:
    """True when the board snapshot for ``date_str`` resolves but ships zero rows.

    A header-only ``todays_games_<date>.csv`` is the pipeline's honest
    off-day signal ("never recycling decided games as today's slate") — a
    real answer, not a fetch failure. Callers use this to skip the
    CDN-lag recovery walk for such dates: walking would resurrect another
    date's (possibly already-decided) board under this date's header
    (2026-10-25 walked to the 10-23 pre-game slate). A missing artifact
    (None bytes), an unreadable file, or any data row all return False —
    only a resolved-but-empty snapshot counts as an off-day."""
    if normalize_sport_key(sport if sport is not None else get_sport()) != "mlb":
        return False
    cfg = get_source_config()
    try:
        data, _src = _fetch_bytes(f"todays_games_{date_str}.csv", **cfg)
    except Exception:
        return False
    if data is None:
        return False
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception:
        return False
    return len(df) == 0


def load_run_engine_markets(date_str: str,
                             sport: str | None = None) -> pd.DataFrame:
    """Run-engine markets artifact for a date; empty frame when missing.

    MLB-only (run-engine); any other sport (NFL) returns an empty frame —
    the run-engine slate is a MLB artifact family. Mirrors markets._load_markets
    (bare filename — _fetch_bytes prepends the repo subdir + data_delivery/).
    Today's Games joins slate rows by game_id == game_pk to enrich the cards;
    missing/stale artifacts degrade to an empty frame with a loud log line,
    never fabricated data.
    """
    if normalize_sport_key(sport if sport is not None else get_sport()) != "mlb":
        return pd.DataFrame()
    import logging
    _log = logging.getLogger("utils.run_engine")
    fname = f"run_engine_markets_{date_str}.csv"
    cfg = get_source_config()
    try:
        raw, src = _fetch_bytes(fname, **cfg)
    except Exception as exc:
        url = _raw_url(fname, **cfg)
        _log.error("Run-engine markets fetch exception for %s (%s): %s",
                   fname, url, exc)
        return pd.DataFrame()
    if raw is None:
        url = _raw_url(fname, **cfg)
        _log.warning("Run-engine markets artifact not found: %s (URL: %s, "
                     "source: %s)", fname, url, src)
        return pd.DataFrame()
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        _log.error("Run-engine markets CSV parse failed for %s: %s", fname, exc)
        return pd.DataFrame()


def _family_dated_dates(sport: str | None,
                        prefixes: list[tuple[str, str]],
                        source_cfg: dict | None = None) -> list[str]:
    """Union of YYYYMMDD dates (newest first) across dated artifact
    families for a sport.

    ``prefixes`` is a list of (filename_prefix, extension) pairs (e.g.
    [("run_engine_markets_", ".csv")]). Enumerates the GitHub
    data_delivery contents API (when a repo is configured) plus the local
    committed dir — the same fetch semantics as ``available_dates()``,
    scoped to exactly the families the caller reads. A page whose
    artifacts ship on their own cadence therefore never inherits a date
    from an unrelated family (``available_dates()`` builds its union from
    todays_games_* / calibration_* / predictions_history_* and never
    enumerates the run-engine families). Returns [] when nothing resolves
    (no owner/repo AND an empty or missing local dir)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    subdir = resolve_sport(s)["repo_subdir"]
    cfg = source_cfg if source_cfg is not None else get_source_config()
    dates: set[str] = set()
    # isinstance guard: under streamlit-stubbed test imports the source
    # config carries MagicMock values (truthy but not strings) — never let
    # those trigger a real contents-API request.
    if (isinstance(cfg.get("owner"), str) and isinstance(cfg.get("repo"), str)
            and cfg["owner"] and cfg["repo"]):
        for item in _contents_listing(cfg["owner"], cfg["repo"], subdir):
            name = str(item.get("name", ""))
            for pfx, ext in prefixes:
                if name.startswith(pfx) and name.endswith(ext):
                    core = name[len(pfx):-len(ext)]
                    if len(core) == 8 and core.isdigit():
                        dates.add(core)
                    break
    dd = REPO_ROOT / subdir / "data_delivery"
    if dd.is_dir():
        for pfx, ext in prefixes:
            for p in dd.glob(f"{pfx}*{ext}"):
                dates |= _stamp_suffixes(p)
    return sorted(dates, reverse=True)


def _run_engine_family_dates(sport: str | None = None, family: str = "markets_csv",
                             board_family: str | None = None) -> list[str]:
    """Available YYYYMMDD dates (newest first) for a sport's run-engine family.

    Enumerates the GitHub data_delivery contents API (when a repo is
    configured) plus the local dir, exactly like the MLB per-sport loaders
    — the family name/pattern maps to ``markets_csv`` /
    ``markets_monitor_json`` in the registry. ``board_family`` optionally
    unions a board-family pattern (NHL moneyline snapshots carry a full
    date's grid under the moneyline filename — see
    ``load_nhl_run_engine_markets``) so a slate-only date still resolves.

    Kept as ``_nfl_run_engine_family_dates`` alias for compatibility."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    pat = artifact_patterns(s).get(family)
    prefix, ext = None, None
    if family == "markets_csv":
        prefix, ext = (("run_engine_markets_", ".csv") if s == "mlb"
                       else ("nfl_run_engine_markets_", ".csv") if s == "nfl"
                       else ("nhl_run_engine_markets_", ".csv") if s == "nhl"
                       else ("nba_run_engine_markets_", ".csv"))
    elif family == "markets_monitor_json":
        prefix, ext = (("run_engine_monitor_", ".json") if s == "mlb"
                       else ("nfl_run_engine_monitor_", ".json") if s == "nfl"
                       else ("nhl_run_engine_monitor_", ".json") if s == "nhl"
                       else ("nba_run_engine_monitor_", ".json"))
    if not pat or not prefix:
        return []
    families = [(prefix, ext)]
    if s == "nhl" and board_family:
        bpat = artifact_patterns(s).get(board_family)
        if bpat and "*." in bpat:
            families.append((bpat.split("*")[0], ".json"))
    return _family_dated_dates(s, families)


def _nfl_run_engine_family_dates(sport: str | None, family: str) -> list[str]:
    """NFL-only compatibility shim: delegates to ``_run_engine_family_dates``."""
    return _run_engine_family_dates(sport, family, board_family=None)


def run_engine_page_dates(owner: str = "", repo: str = "",
                          branch: str = "main",
                          sport: str | None = None) -> list[str]:
    """Newest-first YYYYMMDD dates for the run-engine Totals & Run Lines
    page: the union of the page's OWN artifact families
    (``run_engine_markets_*.csv`` + ``run_engine_monitor_*.json`` on MLB;
    the ``nfl_run_engine_*`` twins on NFL; the ``nhl_run_engine_*`` twins
    UNION the dated ``nhl_moneyline_v1_*`` board, which carries the NHL
    markets grid).

    ``available_dates()`` builds its union from todays_games_*,
    calibration_* and predictions_history_* and NEVER enumerates the
    run-engine families — when one of those ships a date whose run-engine
    files are absent or late, its dates[0] points at a day the page cannot
    render. Resolving from this page's own families makes the pick
    drift-proof. Empty when nothing resolves (offline / empty local) —
    callers fall back to ``available_dates()`` so the documented warning
    path still fires instead of a crash.

    Not st.cache_data-wrapped (unlike ``available_dates``): the only
    caller is the markets page's module-level pick, and the isinstance
    guard in ``_family_dated_dates`` keeps it inert under streamlit-
    stubbed test imports."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    if s == "nfl":
        prefixes = [("nfl_run_engine_markets_", ".csv"),
                    ("nfl_run_engine_monitor_", ".json")]
    elif s == "nhl":
        # The NHL serving layer writes the markets grid under the dated
        # moneyline-v1 filename — union that board family so a slate-only
        # date still resolves for the Totals & Run Lines page.
        prefixes = [("nhl_run_engine_markets_", ".csv"),
                    ("nhl_run_engine_monitor_", ".json"),
                    ("nhl_moneyline_v1_", ".json")]
    elif s == "nba":
        prefixes = [("nba_run_engine_markets_", ".csv"),
                    ("nba_run_engine_monitor_", ".json")]
    else:
        prefixes = [("run_engine_markets_", ".csv"),
                    ("run_engine_monitor_", ".json")]
    return _family_dated_dates(
        s, prefixes, {"owner": owner, "repo": repo, "branch": branch})


def load_latest_mlb_run_engine_markets(
        sport: str | None = "mlb") -> tuple[pd.DataFrame, str | None]:
    """Return the newest reachable MLB markets artifact with usable OOF rows.

    The Totals & Run Lines page is an OOF performance view. Its date picker
    must therefore validate the artifact itself rather than trusting a mixed
    date union containing monitor-only or stale snapshots. A valid artifact
    has the Phase-3 ``kind`` column, at least one OOF row, game dates, and the
    core total-probability columns. The returned date is the artifact's actual
    filename date and is displayed by the page for provenance.
    """
    if normalize_sport_key(sport) != "mlb":
        return pd.DataFrame(), None
    cfg = get_source_config()
    dates = run_engine_page_dates(**cfg, sport="mlb")
    resolver_buster = str(int(time.time() // 30))
    for d in dates:
        raw, _src = _fetch_bytes(f"run_engine_markets_{d}.csv",
                                 **cfg, sport="mlb", cache_buster=resolver_buster)
        if raw is None:
            continue
        try:
            frame = pd.read_csv(io.BytesIO(raw))
        except Exception:
            continue
        required = {"kind", "game_date", "game_pk", "p_over_8_0", "p_under_8_0"}
        if not required.issubset(frame.columns):
            continue
        oof = frame[frame["kind"].eq("oof")].copy()
        if oof.empty or oof["game_date"].isna().all():
            continue
        # Validate the persisted contract when present. A metadata file with
        # an explicit misalignment is never eligible, even if its CSV happens
        # to have a plausible schema and row count.
        meta_raw, _ = _fetch_bytes(
            f"run_engine_markets_{d}.meta.json", **cfg, sport="mlb",
            cache_buster=resolver_buster)
        if meta_raw is not None:
            try:
                contract = json.loads(meta_raw).get("artifact_contract") or {}
                if contract.get("alignment_status") not in (None, "aligned"):
                    continue
            except (TypeError, ValueError, json.JSONDecodeError):
                continue

        # Validate the companion score artifact too. This catches the exact
        # historical failure where an older OOF score file and market file
        # shared a row count but carried different expected runs.
        oof_raw, _ = _fetch_bytes(
            f"run_engine_oof_{d}.csv", **cfg, sport="mlb",
            cache_buster=resolver_buster)
        if oof_raw is None:
            continue
        try:
            score = pd.read_csv(io.BytesIO(oof_raw))
            if not {"game_pk", "game_date", "home_expected_runs",
                    "away_expected_runs"}.issubset(score.columns):
                continue
            score["_key"] = score["game_pk"].map(_artifact_key)
            oof["_key"] = oof["game_pk"].map(_artifact_key)
            left = score.drop_duplicates("_key").set_index("_key")
            right = oof.drop_duplicates("_key").set_index("_key")
            common = left.index.intersection(right.index)
            left_dates = pd.to_datetime(left.loc[common, "game_date"], errors="coerce")
            right_dates = pd.to_datetime(right.loc[common, "game_date"], errors="coerce")
            if (len(common) != len(left) or len(common) != len(right)
                    or not left_dates.reset_index(drop=True).equals(
                        right_dates.reset_index(drop=True))
                    or not np.allclose(
                        pd.to_numeric(left.loc[common, "home_expected_runs"]),
                        pd.to_numeric(right.loc[common, "home_expected_runs"]),
                        atol=1e-8)
                    or not np.allclose(
                        pd.to_numeric(left.loc[common, "away_expected_runs"]),
                        pd.to_numeric(right.loc[common, "away_expected_runs"]),
                        atol=1e-8)):
                continue
        except Exception:
            continue
        return frame, d
    return pd.DataFrame(), None


def _artifact_key(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def _run_engine_grid_usable(frame: pd.DataFrame, sport_key: str) -> bool:
    """True when a markets frame's ``kind='slate'`` rows carry the sport's
    COMPLETE MC grid (no null spread/total columns) — the gate that keeps
    a null-grid snapshot from rendering NaN% on a card.

    NFL grid: spreads −14..+14 (labels m14..m1, 0, 1..14) + totals 24..66.
    NHL grid: spreads −8..+8 + totals 5/6/7 with pushes in the
    ``p_push_total_{U}`` namespace — the serving layer's own published
    contract (serving.write_markets_csv). NHL standalone CSVs carry the
    NHL grid, not the NFL one — the NHL serving layer ships its grid in
    the moneyline-v1 board, handled by ``load_nhl_run_engine_markets``.
    Never raises: a malformed frame is simply unusable.
    """
    if frame is None or not len(frame):
        return False
    try:
        slate = frame[frame.get("kind", pd.Series(dtype=str)).eq("slate")]
        required = []
        if sport_key == "nhl":
            for line in range(-8, 9):
                label = f"m{-line}" if line < 0 else str(line)
                required.extend([f"p_home_cover_{label}", f"p_push_{label}"])
            for line in (5, 6, 7):
                required.extend([f"p_over_{line}", f"p_under_{line}",
                                 f"p_push_total_{line}"])
        else:
            for line in range(-14, 15):
                label = f"m{-line}" if line < 0 else str(line)
                required.extend([f"p_home_cover_{label}", f"p_push_{label}"])
            for line in range(24, 67):
                # Totals pushes ride the totals namespace. Requiring the
                # legacy ``p_push_<U>`` name here marked every post-split NFL
                # artifact unusable (the writer stopped shipping
                # p_push_31..66), and on the +24..+30 overlap that shared
                # name is the MARGIN family's. Resolve the canonical name
                # whenever the artifact ships it filled; keep the legacy dup
                # as the pre-split vintage alias.
                push = f"p_push_total_{line}"
                if push not in slate.columns or slate[push].isna().all():
                    push = f"p_push_{line}"
                required.extend([f"p_over_{line}", f"p_under_{line}", push])
        return bool(len(slate)
                    and all(c in slate.columns for c in required)
                    and not slate[required].isna().any().any())
    except Exception:
        return False


def _load_dated_markets_frame(prefix: str, date_str: str, cfg: dict,
                              sport_key: str) -> tuple[pd.DataFrame, str | None]:
    """THIS date's published run-engine slate — the archive card's dated
    markets load (MLB ``_build_slate_map`` parity), never a newest-first walk.

    Candidates: the exact date's artifact first (the game-day run — the
    final pre-kickoff pricing), then the ±1-day artifact window MLB's
    resolver admits (a later run may price the slate pre-game; a GMT-
    rollover sibling may carry it), in that order. Every candidate is
    restricted to its ``kind='slate'`` rows whose ``gameday`` IS the
    requested date, because:

      * the files also carry ``kind='oof'`` rows for the SAME game ids at
        re-priced values, and they sort FIRST in the file — an unfiltered
        frame would price the card with the OOF re-price;
      * a distant run can never bind: the window is ±1 day and the gameday
        must match (the 2026-09-23 regression — a Sep 11 board rendering
        Sep 22 prices — is structurally impossible here).

    Each candidate must pass the complete-grid gate; a missing / null-grid
    file moves to the next candidate, ending in (empty, None) — the card
    then renders its quiet 'unavailable' strip, never fabricated values.
    """
    d0 = str(date_str or "").replace("-", "")
    if len(d0) != 8 or not d0.isdigit():
        return pd.DataFrame(), None
    gameday = f"{d0[:4]}-{d0[4:6]}-{d0[6:8]}"
    try:
        base = datetime.strptime(d0, "%Y%m%d").date()
    except ValueError:
        base = None
    near = [d0]
    if base is not None:
        near += [(base + timedelta(days=1)).strftime("%Y%m%d"),
                 (base - timedelta(days=1)).strftime("%Y%m%d")]
    for d in near:
        try:
            raw, _src = _fetch_bytes(f"{prefix}_{d}.csv", **cfg, sport=sport_key)
        except Exception:
            continue
        if raw is None:
            continue
        try:
            frame = pd.read_csv(io.BytesIO(raw))
        except Exception:
            continue
        if "kind" in frame.columns:
            frame = frame[frame["kind"].astype(str) == "slate"]
        if frame.empty or "gameday" not in frame.columns:
            continue
        frame = frame[frame["gameday"].astype(str).str[:10] == gameday]
        if frame.empty:
            continue
        if _run_engine_grid_usable(frame, sport_key):
            return frame, d
    return pd.DataFrame(), None


def load_nfl_run_engine_markets(sport: str | None = "nfl",
                                date_str: str | None = None) -> tuple[pd.DataFrame, str | None]:
    """Newest NFL run-engine slate-serve markets artifact + its YYYYMMDD date.

    Walks the family dates (newest first) and fetches the CSV through the
    shared GitHub raw / local fallback (bare filename — the repo subdir +
    data_delivery/ prefix is applied internally, so the same source config
    serves MLB and NFL artifacts). Returns (empty frame, None) when no
    artifact is reachable — never fabricated. The MLB-only
    ``load_run_engine_markets`` stays untouched (the run-engine slate is a
    per-sport family: MLB ``run_engine_markets_*``, NFL
    ``nfl_run_engine_markets_*``, NHL ``nhl_run_engine_markets_*``).
    NHL additionally accepts the serving layer's board-carried grid (the
    markets rows written under ``nhl_moneyline_v1_<date>.json``) when no
    standalone NHL markets CSV exists — same columns, different vessel.

    ``date_str`` (MLB ``_build_slate_map`` parity): resolve THAT date's
    published slate through ``_load_dated_markets_frame`` instead of the
    newest-first walk — the archive card's dated run-engine load, so
    historical cards carry their own date's totals/run-line distribution
    (with the per-card toggles) and can never bind a later run's prices.
    """
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    prefix = "nfl_run_engine_markets" if s == "nfl" else "nhl_run_engine_markets"
    if date_str:
        frame, d = _load_dated_markets_frame(prefix, date_str, cfg, s)
        if not frame.empty:
            return frame, d
        # Board-carried grid fallback: the dated moneyline record's own
        # ``markets`` rows for this date (same columns, different vessel).
        d0 = str(date_str or "").replace("-", "")
        if s == "nhl" and len(d0) == 8 and d0.isdigit():
            gameday = f"{d0[:4]}-{d0[4:6]}-{d0[6:8]}"
            raw, _src = _fetch_bytes(f"nhl_moneyline_v1_{d0}.json", **cfg, sport=s)
            if raw is not None:
                try:
                    rec = json.loads(raw)
                except Exception:
                    rec = None
                rows = rec.get("markets") if isinstance(rec, dict) else None
                if isinstance(rows, list) and rows:
                    grid = pd.DataFrame([r for r in rows if isinstance(r, dict)])
                    if len(grid) and "gameday" in grid.columns:
                        grid = grid[grid["gameday"].astype(str).str[:10] == gameday]
                    if len(grid) and "kind" in grid.columns:
                        grid = grid[grid["kind"].astype(str) == "slate"]
                    if len(grid):
                        return grid, d0
        return pd.DataFrame(), None
    for d in _run_engine_family_dates(s, "markets_csv"):
        raw, _src = _fetch_bytes(f"{prefix}_{d}.csv", **cfg, sport=s)
        if raw is None:
            continue
        try:
            frame = pd.read_csv(io.BytesIO(raw))
            # A markets file is usable for Today's Games only when its current
            # slate rows carry the complete MC grid. Older pipeline runs can
            # contain the file but have null negative spread columns; skip
            # those snapshots so the board never renders NaN% (see
            # _run_engine_grid_usable for both grids' contracts).
            if _run_engine_grid_usable(frame, s):
                return frame, d
        except Exception:
            continue
    return pd.DataFrame(), None


def load_nhl_run_engine_markets(sport: str | None = "nhl",
                                date_str: str | None = None) -> tuple[pd.DataFrame, str | None]:
    """Newest NHL run-engine slate-serve markets artifact + its date.

    ``date_str`` (MLB ``_build_slate_map`` / NFL archive parity): resolve
    THIS date's published ``kind='slate'`` rows through
    ``_load_dated_markets_frame`` (never a newest-first walk), so an archive
    card carries its own date's totals/run-line distribution with the
    per-card toggles and can never bind a later run's OOF re-price.

    The NHL serving layer writes the markets grid under the dated
    ``nhl_moneyline_v1_<date>.json`` board filename, so this loader reads
    that record's ``markets`` rows (falling back to a standalone
    ``nhl_run_engine_markets_<date>.csv`` when one exists) and returns the
    same (frame, date) contract as ``load_nfl_run_engine_markets`` — a
    frame that may be empty (no standalone artifact AND no board-carried
    grid) but never fabricated."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    # 1) Standalone markets CSV, exactly the NFL contract. ``date_str`` is
    # FORWARDED: the shared loader's dated path resolves THIS date's
    # ``kind='slate'`` rows (CSV first, board-carried record grid as its
    # NHL fallback) and never a newest-first walk — an archive card must
    # bind its own date's published distribution, and a miss stays a miss.
    frame, d = load_nfl_run_engine_markets(s, date_str)
    if not frame.empty:
        return frame, d
    if date_str:
        # DATED request: never fall through to the newest-first walk below
        # (that would price the archive card with a later run's grid).
        return pd.DataFrame(), None
    # 2) Board-carried grid: the moneyline-v1 record's markets rows.
    for bd in _run_engine_family_dates(s, "markets_csv", "moneyline_json"):
        raw, _src = _fetch_bytes(f"nhl_moneyline_v1_{bd}.json", **cfg, sport=s)
        if raw is None:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        rows = rec.get("markets") if isinstance(rec, dict) else None
        if isinstance(rows, list) and rows:
            return pd.DataFrame([r for r in rows if isinstance(r, dict)]), bd
    return pd.DataFrame(), None


# The QB-matchup card contract (the NFL substitute for MLB's starting-pitcher
# matchup card; NHL's substitute is the starting-goalie card below): one row
# per board game, twin per-side stat blocks. Stats the emitter cannot resolve
# (no published QB1 / no prior starts) stay None —
# the card renders those as '—', never fabricated.
NFL_QB_MATCHUP_COLUMNS = [
    "game_id", "gameday", "home_team", "away_team",
    "qb_home_name", "qb_home_rating", "qb_home_td_per_game",
    "qb_home_cmp_pct", "qb_home_yards_per_attempt", "qb_home_ints",
    "qb_away_name", "qb_away_rating", "qb_away_td_per_game",
    "qb_away_cmp_pct", "qb_away_yards_per_attempt", "qb_away_ints",
]


def _nfl_qb_matchup_family_dates(sport: str | None = None) -> list[str]:
    """Available YYYYMMDD dates (newest first) for a sport's QB/goalie
    matchup family — same enumeration path as the run-engine families
    (``nfl_qb_matchup_*`` on NFL; ``nhl_goalie_matchup_*`` on NHL)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    prefix, ext = (("nfl_qb_matchup_", ".json") if s == "nfl"
                   else ("nhl_goalie_matchup_", ".json"))
    return _family_dated_dates(s, [(prefix, ext)])


def load_nfl_qb_matchup(sport: str | None = "nfl",
                        date_str: str | None = None) -> pd.DataFrame:
    """Newest starting-QB matchup record as a per-game frame.

    NFL: reads the newest ``nfl_qb_matchup_*.json``; NHL: resolves the
    ``nhl_goalie_matchup_*`` family into the same shared twin-stat card
    frame (see ``load_nhl_goalie_matchup``). Reads through the shared fetch
    fallback and flattens the twin per-side stat blocks into one row per
    game (columns pinned by ``NFL_QB_MATCHUP_COLUMNS``). Missing/invalid →
    empty frame WITH the full schema (never fabricated), exactly like the
    moneyline adapter.

    ``date_str`` (MLB history parity): resolve THAT date's record only —
    the archive card's twin of MLB's dated ``sp_*`` card fields. A
    missing date file degrades to the empty frame (the quiet '—' boxes),
    never another date's starters; the default keeps the current-slate
    newest-family behavior.
    """
    s = normalize_sport_key(sport if sport is not None else get_sport())
    if s == "nhl":
        return load_nhl_goalie_matchup(s, date_str=date_str)
    cols = NFL_QB_MATCHUP_COLUMNS
    cfg = get_source_config()
    dates = ([str(date_str).replace("-", "")] if date_str
             else _nfl_qb_matchup_family_dates(s))
    for d in dates:
        raw, _src = _fetch_bytes(f"nfl_qb_matchup_{d}.json", **cfg, sport=s)
        if raw is None:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        games = rec.get("games") if isinstance(rec, dict) else None
        if not isinstance(games, list):
            continue
        out = []
        for g in games:
            if not isinstance(g, dict):
                continue
            # The emitter (serving.write_qb_matchup_json) writes FLAT
            # qb_<side>_<field> columns; accept the nested per-side block
            # form too so older/alternate emitters still resolve.
            def _q(side: str, field: str):
                block = g.get(side)
                if isinstance(block, dict):
                    return block.get(field)
                return g.get(f"{side}_{field}")
            out.append({
                "game_id": str(g.get("game_id", "") or ""),
                "gameday": str(g.get("gameday", "") or ""),
                "home_team": str(g.get("home_team", "") or ""),
                "away_team": str(g.get("away_team", "") or ""),
                "qb_home_name": _q("qb_home", "name") or "",
                "qb_home_rating": _q("qb_home", "rating"),
                "qb_home_td_per_game": _q("qb_home", "td_per_game"),
                "qb_home_cmp_pct": _q("qb_home", "cmp_pct"),
                "qb_home_yards_per_attempt": _q("qb_home", "yards_per_attempt"),
                "qb_home_ints": _q("qb_home", "ints"),
                "qb_away_name": _q("qb_away", "name") or "",
                "qb_away_rating": _q("qb_away", "rating"),
                "qb_away_td_per_game": _q("qb_away", "td_per_game"),
                "qb_away_cmp_pct": _q("qb_away", "cmp_pct"),
                "qb_away_yards_per_attempt": _q("qb_away", "yards_per_attempt"),
                "qb_away_ints": _q("qb_away", "ints"),
            })
        return pd.DataFrame(out, columns=cols)
    return pd.DataFrame(columns=cols)


def load_nfl_run_engine_monitor(sport: str | None = "nfl") -> dict | None:
    """Newest NFL run-engine monitor JSON (``nfl_run_engine_monitor_*.json``).

    Walks the family dates (newest first) and parses the JSON through the
    shared fetch fallback. Returns None when missing/unparseable — the page
    then shows the honest artifact-missing state (never fabricated
    calibration)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    for d in _nfl_run_engine_family_dates(s, "markets_monitor_json"):
        raw, _src = _fetch_bytes(f"nfl_run_engine_monitor_{d}.json",
                                 **cfg, sport=s)
        if raw is None:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        return data if isinstance(data, dict) else None
    return None


def load_nfl_run_engine_monitor_series(
        sport: str | None = "nfl",
        max_files: int = 30) -> list[dict]:
    """All dated NFL run-engine monitor dicts, NEWEST first (bounded).

    Walks the ``nfl_run_engine_monitor_*`` family dates (newest first)
    and parses each JSON through the shared fetch fallback — the
    accumulating slate-history fold (``nfl_market_diagnostics
    .fold_slate_history``) needs EVERY dated monitor, not just the
    newest. Returns [] when none parse (the page then renders MLB's
    first-build empty-state wording — never fabricated). ``max_files``
    bounds the walk so a long history stays cheap."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    out: list[dict] = []
    for d in _nfl_run_engine_family_dates(s, "markets_monitor_json"):
        raw, _src = _fetch_bytes(f"nfl_run_engine_monitor_{d}.json",
                                 **cfg, sport=s)
        if raw is None:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        if isinstance(data, dict):
            out.append(data)
        if len(out) >= max_files:
            break
    return out


def load_prediction_history(date_str: str,
                            sport: str | None = None) -> pd.DataFrame:
    """Per-game walk-forward predictions + results (Calibration page table).

    Sport-dispatched: MLB reads ``predictions_history_*.csv``; NFL/NHL/NBA read
    ``{sport}_predictions_history_*.csv``. All carry the same per-game contract
    (home_win_prob_model / correct / actual_winner / game_status ...)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    prefix = {"mlb": "predictions_history", "nfl": "nfl_predictions_history",
              "nhl": "nhl_predictions_history", "nba": "nba_predictions_history"}.get(
                  s, "predictions_history")
    cfg = get_source_config()
    picked = _pick_artifact_date(date_str, prefix)
    data, src = _fetch_bytes(f"{prefix}_{picked}.csv",
                             **cfg, sport=s)
    st.session_state["data_source"] = src
    st.session_state["prediction_history_date"] = picked
    if data is None:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(data))


@st.cache_data(ttl=300, show_spinner=False)
def _history_for_date(date_str: str, owner: str, repo: str, branch: str) -> bytes | None:
    """Latest predictions_history CSV bytes containing rows for ``date_str``.

    Walk-forward history covers EVERY past game, so it can reconstruct a
    simplified board for dates whose full todays_games snapshot is gone.
    """
    dates = sorted(available_dates(owner=owner, repo=repo, branch=branch))
    # Newest artifacts first; fall back to progressively older histories so a
    # pruned repo still serves deep-past dates.
    for cand in reversed(dates):
        data, _ = _fetch_bytes(f"predictions_history_{cand}.csv",
                               owner=owner, repo=repo, branch=branch)
        if data is None:
            continue
        try:
            hist = pd.read_csv(io.BytesIO(data), usecols=["game_date"])
        except (ValueError, pd.errors.EmptyDataError):
            continue
        gd = hist["game_date"].dropna().astype(str).str.replace("-", "")
        if date_str in set(gd):
            return data
    return None


def _store_from_bytes(raw: bytes) -> pd.DataFrame:
    """Parse + schema-validate store bytes; empty frame on any problem so
    the caller can decide whether another source is worth trying."""
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype={"game_id": str})
    except Exception:
        return pd.DataFrame()
    if df.empty or "game_id" not in df.columns or "p_home_win" not in df.columns:
        return pd.DataFrame()
    df["p_home_win"] = pd.to_numeric(df["p_home_win"], errors="coerce")
    df["p_away_win"] = pd.to_numeric(df.get("p_away_win"), errors="coerce")
    return df


def _load_cards_store(sport: str | None = None) -> pd.DataFrame:
    """The frozen first-publication card store (MLB parity with the
    adopted totals-history store): every game's PRODUCTION prediction,
    priced once at publication and never mutated. Historical cards serve
    from this store so they can never revert to OOF re-prices. Resolves
    the store path through the active sport's registry subdir
    (``{sport}_production_cards_history.csv``); keep
    ``_load_nfl_cards_store`` as an NFL-compatible alias.

    READ ORDER (2026-10-05, Oct-4 archive review): the local file first,
    then the COMMITTED bytes through the GitHub-raw-first fetch. A failed
    or absent local read used to return an empty frame, which the history
    loader silently replaced with the OOF re-price — under a banner
    promising the frozen store — so a host-local miss now self-heals.
    Only when neither source has the store (the pre-seed state) does the
    caller see an empty frame.
    """
    s = normalize_sport_key(sport if sport is not None else get_sport())
    relpath = f"{s}_production_cards_history.csv"
    path = REPO_ROOT / resolve_sport(s)["repo_subdir"] / "data_delivery" / relpath
    if path.exists():
        try:
            parsed = _store_from_bytes(path.read_bytes())
        except OSError:
            parsed = pd.DataFrame()
        if not parsed.empty:
            return parsed
    # Local missing / unreadable / schema-bad → the committed store.
    try:
        remote, _src = _fetch_bytes(relpath, **_source_cfg(), sport=s)
    except Exception:
        remote = None
    return _store_from_bytes(remote) if remote else pd.DataFrame()


def _load_nfl_cards_store() -> pd.DataFrame:
    """NFL-only compatibility shim: delegates to ``_load_cards_store``."""
    return _load_cards_store("nfl")


def _attach_season_records(df: pd.DataFrame,
                           store: pd.DataFrame | None = None,
                           sport: str = "nfl") -> pd.DataFrame:
    """Attach each team's CURRENT-SEASON entering W-L record to a v1
    card frame (MLB ``compute_season_records`` parity: the record each team
    carried INTO the game — wins/losses of its OWN season only, strictly
    prior, resetting across the offseason, ties as the third counter).

    Sport-shared (NFL/NHL/NBA): only the season calendar differs — NFL
    seasons run Sep→Jan/Feb, NHL seasons run Oct→Jun (the July boundary
    ``features._nhl_season_of`` uses), NBA seasons run Oct→Jun (the
    October boundary), so a Jan game belongs to the prior season on all
    three.

    Why the card derives it here: the delivered board/moneyline artifacts
    carry the backend's multi-season cumulative tally (a career number like
    ``69-97-2`` from the unseasoned record counter) and the frozen store
    ships no record columns at all, so neither source can render a season
    record honestly. The store's decided results are the authority: a game
    the store knows uses the store's own stamp for the point-in-time cut;
    a game it has not seen yet still gets its entering record from the
    results strictly before its game date. A missing season/team/date keeps
    the frame's existing value — never fabricated, never raised.
    """
    if df is None or df.empty or "game_id" not in df.columns:
        return df
    if store is None:
        try:
            store = _load_cards_store(sport)
        except Exception:
            store = pd.DataFrame()
    need = {"game_id", "game_date", "home_team", "away_team",
            "home_score", "away_score"}
    if store is None or store.empty or not need.issubset(store.columns):
        return df

    def _season_of(gid, gdate):
        head = str(gid or "").split("_", 1)[0]
        if head.isdigit() and len(head) == 4:
            return int(head)
        try:
            stamp = pd.Timestamp(str(gdate))
        except Exception:
            return None
        if pd.isna(stamp):
            return None
        if sport == "nhl":
            # NHL seasons run Oct→Jun (July boundary — the same rule as
            # ``features._nhl_season_of``): a June game belongs to the
            # season that STARTED the prior calendar year. The key is the
            # season start year, matching NHL game ids (2026… = 2026-27).
            return int(stamp.year) - (1 if int(stamp.month) < 7 else 0)
        if sport == "nba":
            # NBA seasons run Oct→Jun (October boundary): an Oct–Dec game
            # belongs to the season starting that year (2026-27 → 2026),
            # a Jan–Jun game to the season that started the prior year.
            # No NBA games fall in the Jul–Sep offseason window.
            return int(stamp.year) if int(stamp.month) >= 10 else int(stamp.year) - 1
        # NFL seasons run Sep→Jan/Feb: a Jan/Feb game belongs to the PRIOR
        # season (the same offseason-reset rule MLB applies by year).
        return int(stamp.year) if stamp.month >= 9 else int(stamp.year) - 1

    def _fmt(w, l, t):
        return f"{w}-{l}" if t == 0 else f"{w}-{l}-{t}"

    s = store[~store["game_id"].astype(str).duplicated(keep="first")]
    gdts = pd.to_datetime(s["game_date"], errors="coerce")
    shs = pd.to_numeric(s["home_score"], errors="coerce")
    sas = pd.to_numeric(s["away_score"], errors="coerce")
    # (season, team) -> ordered [(stamp, "W"|"L"|"T")] over DECIDED rows;
    # the store's own stamp per game id (the PIT cut for known games).
    idx: dict = {}
    store_date: dict = {}
    for gid, gdt, ht, at, h, a in zip(s["game_id"], gdts, s["home_team"],
                                      s["away_team"], shs, sas):
        gid = str(gid)
        store_date.setdefault(gid, gdt)
        season = _season_of(gid, gdt)
        if season is None or pd.isna(gdt) or pd.isna(h) or pd.isna(a):
            continue  # undecided rows never count and never cut a window
        if h > a:
            pair = ((ht, "W"), (at, "L"))
        elif a > h:
            pair = ((ht, "L"), (at, "W"))
        else:
            pair = ((ht, "T"), (at, "T"))
        for team, res in pair:
            if team is None or (isinstance(team, float) and pd.isna(team)):
                continue
            idx.setdefault((season, str(team)), []).append((gdt, res))
    for rows in idx.values():
        rows.sort(key=lambda x: x[0])

    def _entering(season, team, asof):
        if season is None or asof is None or pd.isna(asof):
            return None
        if team is None or (isinstance(team, float) and pd.isna(team)):
            return None
        rows = idx.get((season, str(team)))
        if rows is None:
            return "0-0"  # no decided games for this team, this season
        w = l = t = 0
        for d, res in rows:
            if d >= asof:
                break  # strictly before this game (stamps sorted)
            if res == "W":
                w += 1
            elif res == "L":
                l += 1
            else:
                t += 1
        return _fmt(w, l, t)

    out = df.copy()
    prev_h = out["home_record"] if "home_record" in out.columns \
        else pd.Series([None] * len(out), index=out.index)
    prev_a = out["away_record"] if "away_record" in out.columns \
        else pd.Series([None] * len(out), index=out.index)
    gdates = out["game_date"] if "game_date" in out.columns \
        else pd.Series([None] * len(out), index=out.index)
    new_h, new_a = [], []
    for gid, gd, ht, at in zip(out["game_id"], gdates,
                               out["home_team"], out["away_team"]):
        asof = store_date.get(str(gid))
        if asof is None or pd.isna(asof):
            try:
                asof = pd.to_datetime(gd, errors="coerce")
            except Exception:
                asof = None
        season = _season_of(gid, asof)
        new_h.append(_entering(season, ht, asof))
        new_a.append(_entering(season, at, asof))
    hs_s = pd.Series(new_h, index=out.index, dtype="object")
    as_s = pd.Series(new_a, index=out.index, dtype="object")
    out["home_record"] = hs_s.where(hs_s.notna(), prev_h)
    out["away_record"] = as_s.where(as_s.notna(), prev_a)
    return out


def _attach_nfl_season_records(df: pd.DataFrame,
                               store: pd.DataFrame | None = None) -> pd.DataFrame:
    """NFL call-site wrapper for the shared season-record attach."""
    return _attach_season_records(df, store=store, sport="nfl")


def _attach_nhl_season_records(df: pd.DataFrame,
                               store: pd.DataFrame | None = None) -> pd.DataFrame:
    """NHL call-site wrapper for the shared season-record attach (the
    game-card record is the team's CURRENT-SEASON entering W-L — never the
    artifact's multi-season career tally)."""
    return _attach_season_records(df, store=store, sport="nhl")


def _attach_nba_season_records(df: pd.DataFrame,
                               store: pd.DataFrame | None = None) -> pd.DataFrame:
    """NBA call-site wrapper for the shared season-record attach (the
    game-card record is the team's CURRENT-SEASON entering W-L — never the
    artifact's multi-season career tally from the backend's unseasoned
    ``_prior_records`` counter)."""
    return _attach_season_records(df, store=store, sport="nba")


def _cards_store_to_board_frame(store: pd.DataFrame,
                                date_str: str,
                                sport: str | None = None) -> pd.DataFrame:
    """Frozen-store rows for ``date_str`` reshaped into card columns.

    p_home_win IS the production-as-published probability — it maps onto the
    card contract verbatim (no re-pricing, no OOF substitution).

    RESULT + GRADE (2026-10-05 archive review): the store carries the final
    score and the AUTHORITATIVE first-published grade in ``correct`` but
    ships ``home_win`` NaN — ``normalize_games`` then derives
    ``model_correct`` from a result it cannot see and every archive card
    rendered "X MISS" (13 MISS pills + 12 "X <winner> Won — Model picked
    <winner>" banners on a card the store grades 10–4 correct). Deriving
    ``home_win`` from the score and carrying ``correct`` through as
    ``model_correct`` lets the card show the grade it was published with.
    """
    if store is None or store.empty:
        return pd.DataFrame()
    gd = store["game_date"].dropna().astype(str).str.replace("-", "")
    day = store[gd == date_str].copy()
    if day.empty:
        return pd.DataFrame()
    day["home_win_prob_model"] = day["p_home_win"]
    day["away_win_prob_model"] = day.get(
        "p_away_win", (1.0 - day["p_home_win"]).clip(0, 1))
    if "game_status" not in day.columns:
        day["game_status"] = "Final"
    if {"home_score", "away_score"}.issubset(day.columns):
        hs = pd.to_numeric(day["home_score"], errors="coerce")
        as_ = pd.to_numeric(day["away_score"], errors="coerce")
        decided = hs.notna() & as_.notna()
        home_win = pd.Series(float("nan"), index=day.index, dtype="float64")
        home_win[decided & (hs > as_)] = 1.0
        home_win[decided & (as_ > hs)] = 0.0
        home_win[decided & (hs == as_)] = 0.5   # decided tie, never "no result"
        day["home_win"] = home_win
    if "model_correct" not in day.columns and "correct" in day.columns:
        day["model_correct"] = day["correct"].map(_correct_bool)
    return normalize_games(day, sport=sport)


def _history_to_board_frame(hist: pd.DataFrame, date_str: str,
                            sport: str | None = None) -> pd.DataFrame:
    """Convert retained prediction history rows into board-card columns.

    History stores both raw and prequential deployed probabilities. Cards use
    the deployed value; the raw value remains available to diagnostics and is
    never substituted into the displayed pick probability.
    """
    if hist is None or hist.empty or "game_date" not in hist.columns:
        return pd.DataFrame()
    gd = hist["game_date"].dropna().astype(str).str.replace("-", "")
    day = hist[gd == date_str].copy()
    if day.empty:
        return pd.DataFrame()
    raw = pd.to_numeric(day["home_win_prob_model"], errors="coerce")
    deployed = pd.to_numeric(
        day.get("home_win_prob_model_calibrated", day["home_win_prob_model"]),
        errors="coerce")
    day["home_win_prob_model_raw"] = raw
    day["home_win_prob_model"] = deployed.fillna(raw)
    day["away_win_prob_model"] = (1.0 - day["home_win_prob_model"]).clip(0, 1)
    day["model_correct"] = (
        day["correct"].astype(str).str.lower().isin(("true", "1", "1.0", "yes"))
        if "correct" in day.columns else False
    )
    return normalize_games(day, sport=sport)


def load_history_games_v1(date_str: str,
                          sport: str | None = None) -> pd.DataFrame:
    """Rebuild a v1-sport (NFL/NHL) historical card board for a past date.

    FROZEN STORE FIRST: cards serve the production-as-published prediction
    (priced once at publication, never mutated — the MLB adopted pattern).
    The OOF history CSV is only a fallback while the store is absent
    (pre-seed state); it is never allowed to overwrite frozen picks.
    ``load_nfl_history_games`` stays as an NFL-compatible alias."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    store = None
    try:
        store = _load_cards_store(s)
        frozen = _cards_store_to_board_frame(store, date_str, sport=s)
    except Exception:
        store, frozen = None, pd.DataFrame()
    if frozen.empty:
        # A stale or unreadable LOCAL checkout must heal through the
        # committed store bytes (GitHub-raw-first) BEFORE the OOF
        # fallback ever runs — the archive banner promises the frozen
        # store, so a host-local miss may never silently serve an OOF
        # re-price for a date the store covers.
        try:
            remote, _src = _fetch_bytes(
                f"{s}_production_cards_history.csv", **_source_cfg(), sport=s)
            rstore = _store_from_bytes(remote) if remote else pd.DataFrame()
            rframe = _cards_store_to_board_frame(rstore, date_str, sport=s)
            if not rframe.empty:
                store, frozen = rstore, rframe
        except Exception:
            pass
    if frozen.empty:
        frozen = _history_to_board_frame(load_nfl_prediction_history(s),
                                         date_str, sport=s)
    # NFL/NHL/NBA cards render the store-derived current-season entering
    # record (MLB compute_season_records parity); the MLB v1 family keeps
    # its artifact's own record columns.
    if s == "nba":
        # The frozen NBA first-publication store never mutates with final
        # scores, so on its own every historical card also reads 0-0. Prefer
        # the retained prediction history (settled scores) as the record
        # authority; fall back to the production store when unusable.
        try:
            _rec = _nba_record_store()
        except Exception:
            _rec = None
        if _rec is not None:
            store = _rec
    return (_attach_season_records(frozen, store=store, sport=s)
            if s in ("nfl", "nhl", "nba") else frozen)


def load_nfl_history_games(date_str: str) -> pd.DataFrame:
    """Rebuild an NFL historical card board for a past date.

    NFL-only compatibility shim: delegates to ``load_history_games_v1``
    (the shared frozen-store-first v1-history path, now used by NHL too)."""
    return load_history_games_v1(date_str, "nfl")


def load_history_games(date_str: str) -> pd.DataFrame:
    """Rebuild a simplified MLB game board for a past date from history."""
    cfg = get_source_config()
    data = _history_for_date(date_str, **cfg)
    if data is None:
        return pd.DataFrame()
    hist = pd.read_csv(io.BytesIO(data))
    df = _history_to_board_frame(hist, date_str)
    st.session_state["data_source"] = "history"
    return df


def load_power_rankings(date_str: str,
                         sport: str | None = None) -> pd.DataFrame:
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    # Sport-specific prefix: MLB ``power_rankings_*.csv``, NFL/NHL
    # ``{sport}_power_rankings_*.csv`` (same shared page, same 1-based rank
    # shape).
    prefix = {"mlb": "power_rankings", "nfl": "nfl_power_rankings",
              "nhl": "nhl_power_rankings", "nba": "nba_power_rankings"}.get(s, "power_rankings")
    picked = _pick_artifact_date(date_str, prefix)
    data, src = _fetch_bytes(f"{prefix}_{picked}.csv", **cfg, sport=s)
    st.session_state["data_source"] = src
    st.session_state["power_rankings_date"] = picked
    if data is None:
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(data))
    # Backend writes wins/losses; page reads w/l — accept either spelling.
    if "w" not in df.columns and "wins" in df.columns:
        df["w"] = df["wins"]
    if "l" not in df.columns and "losses" in df.columns:
        df["l"] = df["losses"]
    return df


def load_rl_calibration() -> dict:
    """Latest committed run-line calibration record
    (run_line_calibration_*.json) — the gate evidence behind the per-card
    run-line selector. {} when missing (frontend then renders lines as
    'unverified')."""
    cfg = get_source_config()
    dates = available_dates(**cfg)
    if not dates:
        return {}
    date_str = dates[0]
    data, _src = _fetch_bytes(f"run_line_calibration_{date_str}.json", **cfg)
    if data is None:
        return {}
    try:
        return json.loads(data)
    except Exception:
        return {}


def load_calibration(date_str: str, use_daily: bool = True,
                      sport: str | None = None) -> dict:
    """The latest Calibration record for the active sport.

    Sport-dispatched: MLB ``calibration_*.json``; NFL ``nfl_calibration_*.json``;
    NHL ``nhl_calibration_*.json`` (identical shapes, so the shared page
    renders all three with one code path)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    prefix = {"mlb": "calibration", "nfl": "nfl_calibration",
              "nhl": "nhl_calibration", "nba": "nba_calibration"}.get(s, "calibration")
    cfg = get_source_config()
    picked = _pick_artifact_date(date_str, prefix)
    data, src = _fetch_bytes(f"{prefix}_{picked}.json", **cfg, sport=s)
    st.session_state["data_source"] = src
    if data is None:
        return {}
    return _normalize_calibration(json.loads(data), picked,
                                  use_daily=use_daily, sport=s)


def _correct_bool(v) -> bool:
    """Coerce a history ``correct`` cell (True/False/1/0 strings) to bool."""
    return str(v).strip().lower() in ("true", "1", "1.0", "yes")


def _record_from_history(hist: pd.DataFrame) -> dict | None:
    """Today's-record from a decided per-game prediction history: every row
    is a real predicted-vs-actual game that counts toward the summary card.
    None when there is no usable history (page then keeps its defaults)."""
    if hist is None or hist.empty or "correct" not in hist.columns:
        return None
    ok = hist["correct"].map(_correct_bool)
    completed = int(len(ok))
    wins = int(ok.sum())
    return {"wins": wins, "losses": completed - wins, "completed": completed}


def _upsets_from_history(hist: pd.DataFrame) -> list[dict]:
    """Upsets from a decided history: a game where the winner's model
    probability <= UPSET_PROB_THRESHOLD (the same rule the board path uses)."""
    if hist is None or hist.empty:
        return []
    ph = pd.to_numeric(hist.get("home_win_prob_model"), errors="coerce")
    winner, home = hist.get("actual_winner"), hist.get("home_team")
    if ph is None or winner is None or home is None:
        return []
    is_home_w = (winner.astype(str) == home.astype(str))
    prob = ph.where(is_home_w, 1.0 - ph)
    up = hist[prob.notna() & (prob <= UPSET_PROB_THRESHOLD)]
    return [{"team": str(r["actual_winner"]), "prob": float(prob.loc[i])}
            for i, r in up.iterrows()]


def _normalize_calibration(cal: dict, date_str: str, use_daily: bool = True,
                           sport: str | None = None) -> dict:
    """Map the pipeline's calibration JSON onto the Calibration page's schema.

    Pipeline emits:  metrics{auc,brier,logloss,ece}, calibration_buckets[],
                     daily[{date,n_games,wins,losses,metrics{},buckets[]}].
    Page reads:      kpis{auc_roc,brier_score,log_loss,cal_error},
                     calibration_curve[], confidence[{bucket,count,accuracy_pct}],
                     today_record{wins,losses,completed}, upsets[{team,prob}].

    With ``use_daily=True``, a per-day walk-forward entry matching
    ``date_str`` replaces the pooled view (strict point-in-time view for
    that day, used by Today's Games). With ``use_daily=False`` the pooled
    latest snapshot is always shown (Calibration tab behavior).
    """
    cal["_artifact_date"] = date_str
    # Prefer the per-day walk-forward entry when one matches the selected
    # date: it is the strict point-in-time predicted-vs-actual view for
    # that day (fold trained only on prior games).
    day = next((d for d in cal.get("daily", [])
                if str(d.get("date")) == str(date_str)), None)
    if day and use_daily:
        cal["metrics"] = day.get("metrics", {})
        if day.get("buckets"):
            cal["calibration_buckets"] = day["buckets"]
            cal.pop("calibration_curve", None)
        cal["today_record"] = {
            "wins": int(day.get("wins", 0) or 0),
            "losses": int(day.get("losses", 0) or 0),
            "completed": int(day.get("n_games", 0) or 0),
        }

    m = cal.get("metrics", {})

    # MLB presentation precision: the MLB emitter rounds every metric to 4
    # decimals before persisting, so the shared KPI cards render "0.5697".
    # The NFL emitter persists full float precision, which rendered as
    # "0.6910276523909135". Round at the loader so BOTH artifacts present
    # identically without touching either backend's stored values.
    def _r4(v):
        try:
            return round(float(v), 4) if v is not None else None
        except (TypeError, ValueError):
            return v

    cal.setdefault("kpis", {
        "auc_roc": _r4(m.get("auc")),
        "brier_score": _r4(m.get("brier")),
        "log_loss": _r4(m.get("logloss")),
        "cal_error": _r4(m.get("ece")),
        # Per-day post-hoc twins (present when the daily row carries the
        # prequential calibrated metrics).
        "cal_error_calibrated": _r4(m.get("ece_calibrated")),
        "log_loss_calibrated": _r4(m.get("logloss_calibrated")),
        "brier_calibrated": _r4(m.get("brier_calibrated")),
    })

    curve = cal.get("calibration_curve") or cal.get("calibration_buckets") or []
    # Legacy NFL bucket rows (mean_pred / n, no gap) are normalized onto the
    # MLB presentation contract so the shared page renders both sports and
    # both artifact vintages through one code path. Gap is derived from the
    # row's own values - never fabricated.
    norm_curve = []
    for b in curve:
        if not isinstance(b, dict):
            continue
        row = dict(b)
        if "mean_predicted" not in row and "mean_pred" in row:
            row["mean_predicted"] = row["mean_pred"]
        if "count" not in row and "n" in row:
            row["count"] = row["n"]
        if "gap" not in row:
            try:
                row["gap"] = round(
                    float(row["mean_predicted"]) - float(row["mean_actual"]), 4)
            except (KeyError, TypeError, ValueError):
                row["gap"] = None
        norm_curve.append(row)
    curve = norm_curve
    cal["calibration_curve"] = curve

    if not cal.get("confidence"):
        cal["confidence"] = [
            {"bucket": b.get("bucket"),
             "count": b.get("count", 0),
             "accuracy_pct": round(float(b.get("mean_actual") or 0) * 100, 1)}
            for b in curve
        ]

    # Today's Record + upsets. MLB derives them from the day's board CSV
    # (real outcomes for THAT day only). NFL follows the same semantic rule:
    # the 2026 board is scheduled ahead (no decided games for the board
    # date), so the day's record is legitimately 0-0 with no upsets — the
    # lifetime OOF history is never presented as "today". It feeds the
    # chart/reliability/history sections (lifetime by design on both
    # sports) but NOT the summary card.
    if normalize_sport_key(sport if sport is not None else get_sport()) in ("nfl", "nba"):
        cal.setdefault("today_record",
                       {"wins": 0, "losses": 0, "completed": 0})
        cal.setdefault("upsets", [])
        return cal

    try:
        games = load_todays_games(date_str)
    except Exception:
        games = pd.DataFrame()
    if not games.empty:
        win = pd.to_numeric(games.get("home_win"), errors="coerce")
        finished = games[win.notna()]
        completed = len(finished)
        wins = (int(finished["model_correct"].astype(bool).sum())
                if "model_correct" in finished else 0)
        cal.setdefault("today_record",
                       {"wins": wins, "losses": completed - wins,
                        "completed": completed})
        if not cal.get("upsets") and "is_upset" in games.columns:
            probs = pd.to_numeric(games.get("home_win_prob_model"), errors="coerce")
            ups = []
            for idx, row in games[games["is_upset"].fillna(False)].iterrows():
                home_won = win.loc[idx] == 1
                team = row.get("home_team") if home_won else row.get("away_team")
                p = probs.loc[idx] if home_won else 1 - probs.loc[idx]
                ups.append({"team": team,
                            "prob": float(p) if pd.notna(p) else 0.0})
            cal["upsets"] = ups
    return cal


def load_model_monitor(date_str: str,
                        sport: str | None = None) -> dict:
    """Sport-dispatched model-monitor record. MLB ``model_monitor_*.json``;
    NFL/NHL ``{sport}_model_monitor_*.json`` (the same MLB-shaped schema emitted
    by nfl_monitor.build_model_monitor / the NHL monitor writer), so the shared
    Model Monitor page runs all sports unchanged."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    prefix = {"mlb": "model_monitor", "nfl": "nfl_model_monitor",
              "nhl": "nhl_model_monitor", "nba": "nba_model_monitor"}.get(s, "model_monitor")
    cfg = get_source_config()
    picked = _pick_artifact_date(date_str, prefix)
    data, src = _fetch_bytes(f"{prefix}_{picked}.json", **cfg, sport=s)
    st.session_state["data_source"] = src
    # Which artifact this load actually serves, plus the newest one that
    # resolves — the Model Monitor header prints both so neither a stale
    # session date nor a silent verify-then-fallback can present an older
    # artifact as current (2026-10-03: a session pinned to 20261001 served
    # a pl_*-free monitor with no on-page date context at all, and the
    # pl_xwoba rows looked missing from the ARTIFACTS). The newest probe
    # walks the union newest-first but only above ``picked`` (normally all
    # skipped — zero extra fetches on a current session).
    st.session_state["monitor_served_date"] = picked
    newest = picked
    for cand in available_dates(**cfg)[:10]:
        if cand <= newest:
            continue
        if _fetch_bytes(f"{prefix}_{cand}.json", **cfg, sport=s)[0] is not None:
            newest = cand
            break  # union is newest-first: the first hit is the newest
    st.session_state["monitor_newest_date"] = newest
    if data is None:
        return {}
    return json.loads(data)


def load_model_monitor_version_history(sport: str | None,
                                       served: dict,
                                       as_of: str,
                                       limit: int = 20) -> list[dict]:
    """Rolling Model Version History, folded across the dated monitor family.

    MLB's ``model_monitor_*.json`` carries its rolling history inline (its
    backend merges ``model_version_history.json``), but the published
    ``nfl_model_monitor_*.json`` artifacts each carry ONE run's row — the
    emitter's rolling block ships from the next pipeline run, and delivered
    artifacts stay as delivered — so the table read as "missing records"
    beside MLB's rolling 20. This fold (the
    ``load_nfl_run_engine_monitor_series`` pattern applied to the monitor
    family) recovers every record the family still carries:

    * rows merge by ``version`` (the served artifact's copy wins — the
      screen shows that artifact),
    * a record dated after ``as_of`` (the SERVED artifact's date) is never
      pulled in from the future,
    * the result is oldest-first and capped at ``limit`` — the exact
      presentation MLB's emitter ships (20 rows).

    Records survive retention because each new artifact embeds the rows
    this fold recovered."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    prefix = {"mlb": "model_monitor", "nfl": "nfl_model_monitor",
              "nhl": "nhl_model_monitor", "nba": "nba_model_monitor"}.get(
                  s, "model_monitor")

    def _iso(v) -> str:
        t = str(v or "").replace("-", "")
        return (f"{t[:4]}-{t[4:6]}-{t[6:8]}"
                if len(t) >= 8 and t[:8].isdigit() else str(v or ""))

    served_rows = [r for r in (served.get("version_history") or [])
                   if isinstance(r, dict)]
    cutoff = _iso(as_of)
    as_of_compact = cutoff.replace("-", "")

    def _key(row: dict):
        return str(row.get("version") or
                   (row.get("date"), str(row.get("weights"))))

    merged: dict = {}
    cfg = get_source_config()
    # Newest-first walk (bounded): the first artifact to carry a version
    # wins among the family copies. Local reads and fetch misses are cached
    # by _fetch_bytes, so the walk is cheap on reruns.
    family_dates = [d for d in _family_dated_dates(s, [(prefix, ".json")])[:25]
                    if d != as_of_compact]
    for d in family_dates:
        raw, _src = _fetch_bytes(f"{prefix}_{d}.json", **cfg, sport=s)
        if raw is None:
            continue
        try:
            prior = json.loads(raw)
        except (TypeError, ValueError):
            continue
        for row in (prior.get("version_history") or []):
            if not isinstance(row, dict):
                continue
            rd = _iso(row.get("date"))
            if not rd or not cutoff or rd > cutoff:
                continue
            merged.setdefault(_key(row), row)
    for row in served_rows:  # the artifact on screen wins its versions
        merged[_key(row)] = row
    ordered = sorted(merged.values(),
                     key=lambda r: (_iso(r.get("date")),
                                    str(r.get("version") or "")))
    return ordered[-limit:]


def load_shap(game_id: str, date_str: str,
              sport: str | None = None,
              legacy_id: str | None = None) -> pd.DataFrame:
    """Per-game SHAP attributions (feature, shap_value, signed_effect,
    perspective_team) — MLB ``shap_game_<game_id>.csv`` where game_id is
    ``YYYYMMDD_AWAY@HOME``; NBA uses the identical convention since
    2026-10-31 (``shap_game_20261030_CHA@WAS.csv``). NFL/NHL emit the same
    schema as ``{sport}_shap_game_<game_id>.csv`` (game_id namespaces differ,
    so the sport prefix prevents cross-sport collisions). ``legacy_id`` is
    the pre-rename NBA ESPN-numeric id: when the MLB-style file misses, the
    loader falls back to ``nba_shap_game_<legacy_id>.csv`` so history cards
    keep their expanders until retention ages those files out."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    prefix = {"mlb": "shap_game", "nfl": "nfl_shap_game",
              "nhl": "nhl_shap_game", "nba": "shap_game"}.get(s, "shap_game")
    cfg = get_source_config()
    # Serve the game's OWN dated file only. SHAP files embed their date in
    # the game_id, so a date-rewritten id would silently attribute a
    # DIFFERENT game's predictions to this card (2026-09-23: a Sep 11
    # card showing `20260922_TB@NYY` attributions). Falls back ±1 day for
    # the GMT-rollover evening game, nothing further.
    data, _ = _fetch_bytes(f"{prefix}_{game_id}.csv", **cfg, sport=s)
    if data is not None:
        return pd.read_csv(io.BytesIO(data))
    m = re.match(r"^(\d{8})(.*)$", str(game_id))
    if m:
        d0 = m.group(1)
        for dd in (str(int(d0) + 1), str(int(d0) - 1)):
            new_gid = dd + m.group(2)
            data, _ = _fetch_bytes(f"{prefix}_{new_gid}.csv", **cfg, sport=s)
            if data is not None:
                return pd.read_csv(io.BytesIO(data))
    if s == "nba" and legacy_id:
        data, _ = _fetch_bytes(f"nba_shap_game_{legacy_id}.csv",
                               **cfg, sport=s)
        if data is not None:
            return pd.read_csv(io.BytesIO(data))
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def parse_date(date_str: str) -> date:
    return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))


def format_date_long(date_str: str) -> str:
    d = parse_date(date_str)
    return f"{d.strftime('%A, %B')} {d.day}, {d.year}"


def format_date_short(date_str: str) -> str:
    d = parse_date(date_str)
    return f"{d.strftime('%b')} {d.day}, {d.year}"


def _parse_start_time_utc(value) -> datetime | None:
    """Parse a kickoff value as a UTC instant, or return ``None``.

    Artifact writers use UTC ISO strings, while a few historical paths have
    emitted offset-bearing or space-separated timestamps.  Naive values are
    interpreted as UTC, matching the serving contract.  Date-only values are
    deliberately rejected: they cannot distinguish a real kickoff from a
    missing-time placeholder.
    """
    raw = _repair_start_iso(value)
    if not raw or ("T" not in raw and " " not in raw):
        return None
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ZoneInfo("UTC"))
        return ts.astimezone(ZoneInfo("UTC"))
    except (TypeError, ValueError, OverflowError):
        return None


def _start_time_et_date(value) -> date | None:
    """Return the Eastern calendar date for a UTC kickoff instant."""
    ts = _parse_start_time_utc(value)
    if ts is None:
        return None
    return ts.astimezone(ZoneInfo("America/New_York")).date()


def start_time_et(iso_utc: str) -> str:
    """Convert a UTC ISO timestamp to an Eastern wall-clock label."""
    ts = _parse_start_time_utc(iso_utc)
    if ts is None:
        return ""
    et = ts.astimezone(ZoneInfo("America/New_York"))
    hour = et.hour % 12 or 12
    return f"{hour}:{et.strftime('%M')} {et.strftime('%p')} ET"


def arrow_nav(dates: list[str]) -> None:
    """Render ◀ date ▶ navigation over the available artifact dates."""
    dates = sorted(dates)
    if not dates:
        st.session_state["selected_date"] = "20260809"
        return
    current = st.session_state.get("selected_date", dates[-1])
    if current not in dates:
        current = dates[-1]
    idx = dates.index(current)
    c1, c2, c3 = st.columns([1, 3, 1])
    with c1:
        if st.button("◀", key="prev_day", help="Previous day", use_container_width=True):
            st.session_state["selected_date"] = dates[max(0, idx - 1)]
            st.rerun()
    with c2:
        st.markdown(
            f"<div style='text-align:center;font-size:1.05rem;font-weight:600;color:{TEXT};"
            f"padding:0.45rem 0;border:1px solid {BORDER};border-radius:10px;background:{CARD_BG};'>"
            f"{format_date_long(current)}</div>",
            unsafe_allow_html=True,
        )
    with c3:
        if st.button("▶", key="next_day", help="Next day", use_container_width=True):
            st.session_state["selected_date"] = dates[min(len(dates) - 1, idx + 1)]
            st.rerun()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def pct(x, digits: int = 0) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    # NaN is an absent CSV cell (pandas reads a blank cell as NaN) — render
    # the same em-dash as every other missing value here, never the literal
    # 'nan%'. Same convention as the weight/drift tables in markets.py.
    if v != v:
        return "—"
    return f"{v * 100:.{digits}f}%"


def american(odds) -> str:
    try:
        v = int(odds)
        return f"{v:+d}"
    except (TypeError, ValueError):
        return "—"


def edge_str(edge) -> str:
    try:
        return f"{float(edge):+.2f}"
    except (TypeError, ValueError):
        return "+0.00"


def edge_color(edge) -> str:
    try:
        v = float(edge)
    except (TypeError, ValueError):
        return SLATE
    if v > 0.001:
        return PRIMARY
    if v < -0.001:
        return RED
    return BLUE


def record_pct(w: int, l: int) -> str:
    total = w + l
    return f"{w / total:.3f}" if total else ".000"


# ---------------------------------------------------------------------------
# Altair dark theme
# ---------------------------------------------------------------------------

def _fb_theme():
    return {
        "config": {
            "background": "transparent",
            "view": {"stroke": "transparent", "continuousWidth": 400, "continuousHeight": 260},
            "axis": {
                "labelColor": SLATE, "titleColor": TEXT, "gridColor": BORDER,
                "domainColor": "#334155", "tickColor": "#334155", "labelFontSize": 11,
            },
            "legend": {"labelColor": SLATE, "titleColor": TEXT, "labelFontSize": 11},
            "title": {"color": TEXT, "fontSize": 15, "anchor": "start"},
            "range": {"category": [BLUE, PRIMARY, AMBER, "#A78BFA", RED]},
        }
    }


alt.themes.register("fb_dark", _fb_theme)
alt.themes.enable("fb_dark")


def show_chart(chart: alt.Chart) -> None:
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:  # older Streamlit
        st.altair_chart(chart, use_container_width=True)


def shap_chart(shap_df: pd.DataFrame, max_features: int = 12) -> alt.Chart:
    """Horizontal SHAP bar chart: green positive bars, red negative bars,
    signed value labels, sorted by |value| descending."""
    d = shap_df.copy()
    if d.empty:
        return None
    d = d[d["shap_value"].notna()].copy()
    d["abs"] = d["shap_value"].abs()
    d = d.sort_values("abs", ascending=False).head(max_features).reset_index(drop=True)
    d["label"] = d["shap_value"].map(lambda v: f"{v:+.2f}")

    # Explicit shared x-domain avoids Vega-Lite "Infinite extent" warnings
    # from empty per-layer scale extents in layered charts.
    pad = max(0.005, float(d["shap_value"].abs().max()) * 0.08)
    domain = [float(d["shap_value"].min()) - pad, float(d["shap_value"].max()) + pad]
    x_enc = alt.X("shap_value:Q", title="SHAP value (favored team's win probability)", scale=alt.Scale(domain=domain))

    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        x=x_enc,
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=170)),
        color=alt.condition("datum.shap_value >= 0", alt.value(PRIMARY), alt.value(RED)),
    )
    pos_data, neg_data = d[d["shap_value"] >= 0], d[d["shap_value"] < 0]
    layers = [bars]
    if not pos_data.empty:
        layers.append(
            alt.Chart(pos_data)
            .mark_text(dx=5, align="left", color="#34D399", fontSize=11)
            .encode(x=x_enc, y=alt.Y("feature:N", sort=None), text="label:N")
        )
    if not neg_data.empty:
        layers.append(
            alt.Chart(neg_data)
            .mark_text(dx=-5, align="right", color="#F87171", fontSize=11)
            .encode(x=x_enc, y=alt.Y("feature:N", sort=None), text="label:N")
        )
    return alt.layer(*layers).properties(height=max(120, 26 * len(d)))


# ---------------------------------------------------------------------------
# Shared page chrome (CSS)
# ---------------------------------------------------------------------------

def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {PAGE_BG}; }}
        .block-container {{ padding-top: 1.4rem; }}
        .fb-card {{
            background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 14px;
            padding: 14px 16px 12px; margin-bottom: 12px;
        }}
        .fb-top {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }}
        .fb-top .spacer {{ flex: 1; }}
        .fb-tag {{ color: {SLATE}; font-size: 0.78rem; }}
        .fb-pill {{ border-radius: 999px; padding: 2px 9px; font-size: 0.72rem; font-weight: 700; white-space: nowrap; }}
        .fb-pill.correct {{ background: rgba(16,185,129,.15); color: #34D399; }}
        .fb-pill.miss {{ background: rgba(239,68,68,.15); color: #F87171; }}
        .fb-pill.final {{ background: rgba(59,130,246,.15); color: #93C5FD; }}
        .fb-pill.upset {{ background: rgba(245,158,11,.18); color: #FBBF24; }}
        .fb-pill.coinflip {{ background: rgba(250,204,21,.18); color: #FDE047; }}
        .fb-pill.live {{ background: rgba(239,68,68,.18); color: #F87171; }}
        .fb-pill.pick {{ background: rgba(59,130,246,.9); color: #fff; }}
        .fb-score {{ display: flex; align-items: center; justify-content: center; gap: 26px; margin: 6px 0 4px; }}
        .fb-score .side {{ text-align: center; }}
        .fb-score .num-wrap {{ display: flex; align-items: center; justify-content: center; }}
        .fb-score .win-bar {{ width: 4px; border-radius: 3px; height: 26px; margin-right: 7px; }}
        .fb-score .num {{ font-size: 2.1rem; font-weight: 800; line-height: 1; color: {TEXT}; }}
        .fb-score .abbr {{ color: {SLATE}; font-size: 0.8rem; letter-spacing: 1px; }}
        .fb-score .mid {{ color: {SLATE}; font-size: 0.95rem; font-weight: 600; }}
        .fb-team {{ display: flex; align-items: center; gap: 8px; margin: 7px 0 3px; }}
        .fb-accent {{ width: 4px; border-radius: 3px; align-self: stretch; min-height: 26px; }}
        .fb-team .name {{ font-weight: 700; color: {TEXT}; }}
        .fb-team .sub {{ color: {SLATE}; font-size: 0.8rem; }}
        .fb-team .pct {{ margin-left: auto; font-weight: 800; font-size: 1.05rem; }}
        .fb-bar {{ height: 7px; border-radius: 5px; background: #0F172A; overflow: hidden; display: flex; margin: 3px 0 2px; }}
        .fb-bar .fill {{ height: 100%; }}
        .fb-pregame {{ text-align: center; color: #64748B; font-size: 0.78rem; margin: 6px 0 8px; }}
        .fb-pitchers {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 4px 0; }}
        .fb-pitcher {{ background: #0F172A; border: 1px solid {BORDER}; border-radius: 9px; padding: 7px 9px; }}
        .fb-pitcher .pname {{ font-weight: 700; color: {TEXT}; font-size: 0.86rem; }}
        .fb-pitcher .pstats {{ color: {SLATE}; font-size: 0.76rem; margin-top: 2px; }}
        .fb-venue {{ color: {SLATE}; font-size: 0.8rem; margin: 6px 0 2px; }}
        .fb-runengine {{ display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: center; background: #0F172A; border: 1px solid {BORDER}; border-radius: 9px; padding: 7px 10px; margin: 2px 0 8px; color: {TEXT}; font-size: 0.8rem; }}
        .fb-runengine .re-label {{ color: {AMBER}; font-size: 0.68rem; font-weight: 800; letter-spacing: 1px; }}
        .fb-runengine .re-na {{ color: {SLATE}; font-style: italic; }}
        .fb-banner {{ border-radius: 10px; padding: 8px 12px; text-align: center; font-size: 0.85rem; font-weight: 700; }}
        .fb-banner.green {{ background: rgba(16,185,129,.12); border: 1px solid rgba(16,185,129,.45); color: #34D399; }}
        .fb-banner.red {{ background: rgba(239,68,68,.10); border: 1px solid rgba(239,68,68,.45); color: #F87171; }}
        .fb-banner.amber {{ background: rgba(250,204,21,.10); border: 1px solid rgba(250,204,21,.5); color: #FDE047; }}
        .fb-banner.blue {{ background: rgba(59,130,246,.10); border: 1px solid rgba(59,130,246,.45); color: #93C5FD; }}
        .fb-kpi {{ background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px; text-align: center; }}
        .fb-kpi .label {{ color: {SLATE}; font-size: 0.72rem; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; }}
        .fb-kpi .value {{ font-size: 1.9rem; font-weight: 800; margin: 4px 0 2px; }}
        .fb-kpi .cap {{ color: {SLATE}; font-size: 0.72rem; }}
        .fb-box {{ background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 12px; padding: 12px 16px; }}
        .fb-status-pill {{ border-radius: 999px; padding: 1px 10px; font-size: 0.72rem; font-weight: 700; }}
        .fb-status-pill.ok {{ background: rgba(16,185,129,.15); color: #34D399; }}
        .fb-status-pill.warn {{ background: rgba(245,158,11,.15); color: #FBBF24; }}
        .fb-status-pill.alert {{ background: rgba(239,68,68,.15); color: #F87171; }}
        table.fb-table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
        table.fb-table th {{ text-align: left; color: {SLATE}; font-size: 0.72rem; letter-spacing: 1px; text-transform: uppercase; padding: 8px 10px; border-bottom: 1px solid {BORDER}; }}
        table.fb-table td {{ padding: 8px 10px; border-bottom: 1px solid rgba(30,41,59,.6); color: {TEXT}; }}
        table.fb-table tr:nth-child(even) td {{ background: rgba(30,41,59,.25); }}
        .fb-accent-cell {{ display: inline-flex; align-items: center; gap: 8px; }}
        .fb-accent-line {{ width: 4px; border-radius: 3px; height: 20px; display: inline-block; }}
        /* Branding above the dashboard list: Streamlit renders the sidebar
           page list (stSidebarNav) ABOVE user sidebar content by default.
           Flip the flex order so the brand header (stSidebarUserContent's
           first block) sits above every dashboard choice on load. */
        [data-testid="stSidebarContent"] {{ display: flex; flex-direction: column; }}
        [data-testid="stSidebarHeader"] {{ order: 1; flex-shrink: 0; }}
        [data-testid="stSidebarUserContent"] {{ order: 2; flex-shrink: 0; }}
        [data-testid="stSidebarNav"] {{ order: 3; flex-shrink: 0; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header() -> None:
    """The app's single branding/logo block, rendered at the top of the
    sidebar ABOVE the dashboard page list.

    Streamlit stacks the sidebar page list (``stSidebarNav``) above user
    sidebar content by default, so the sidebar reorder CSS in ``inject_css``
    flips the flex order: header -> brand block -> page list. Title/subtitle
    come from the ACTIVE sport's registry entry (``sport_config()``), so a
    new sport needs zero UI-code changes here. MLB renders byte-identically
    to the pre-registry header ("⚾ MLB Predictions" / "MLB betting model
    dashboard").
    """
    cfg = sport_config()
    st.markdown(
        f"<div style='font-size:1.25rem;font-weight:800;color:#E2E8F0;'>"
        f"{cfg['emoji']} {cfg['title']}</div>"
        f"<div style='color:#64748B;font-size:0.8rem;margin-bottom:10px;'>"
        f"{cfg['subtitle']}</div>",
        unsafe_allow_html=True,
    )


def render_source_note() -> None:
    """Empty-state note shown ONLY when the selected sport ships no committed
    artifacts at all (defensive; the pipeline always commits a snapshot). The
    former fetch-failure warning caption is gone — the sidebar instead shows a
    sport-aware "Last updated" line via ``render_last_updated``.
    """
    src = st.session_state.get("data_source", "")
    if src == "missing" and not list(LOCAL_DATA_DIR.glob("todays_games_*.csv")):
        st.caption("⚠️ No artifacts found")


def _full_run_timestamp(d: dict) -> Optional[datetime]:
    """Parse a full-run timestamp off a sport JSON record (e.g.
    ``margin_reliability_*.json`` carries ``generated``), or None."""
    for key in ("generated", "created_utc", "timestamp", "run_time",
                "created_at"):
        raw = d.get(key)
        if not raw:
            continue
        try:
            return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            continue
    return None


def _stamp_suffixes(path: Path) -> set[str]:
    """Any trailing YYYYMMDD suffix(es) on a dated artifact filename."""
    m = re.search(r"_(\d{8})$", path.stem)
    return {m.group(1)} if m else set()


def _max_stamp(paths) -> Optional[str]:
    """The newest YYYYMMDD suffix across the given artifact paths, or None."""
    stamps: set[str] = set()
    for p in paths:
        stamps |= _stamp_suffixes(p)
    return max(stamps) if stamps else None


def _is_snapshot_record(name: str) -> bool:
    """True when ``name`` is a PRIMARY data-snapshot JSON record.

    Only a sport's primary snapshot families carry the data refresh — the
    pipeline output the sidebar reports (MLB: ``calibration_``,
    ``model_monitor_``, ``run_engine_monitor_``, ``run_engine_markets_``
    meta; NFL: ``nfl_moneyline_v1_``, ``nfl_feature_v1_``; NHL:
    ``nhl_moneyline_v1_``, ``nhl_feature_v1_``, ``nhl_run_engine_monitor_``,
    ``nhl_run_engine_markets_``). Stand-alone
    read-only diagnostics — ``margin_reliability_*``, ``deep_over_recheck_*``,
    ``*_cull_diagnostic_*``, ``rolling_brier_*``, ``features_metadata_*`` —
    are EXCLUDED: their ``generated`` field records when the analysis was
    authored, NOT when the pipeline refreshed predictions, so trusting it
    makes the sidebar 'Last updated' drift from the actual data snapshot
    (this is the 2026-08-30 stale-time root cause).
    """
    return name.startswith((
        "calibration_", "model_monitor_", "run_engine_monitor_",
        "run_engine_markets_", "nfl_moneyline_v1_", "nfl_feature_v1_",
        "nhl_moneyline_v1_", "nhl_feature_v1_", "nhl_run_engine_monitor_",
        "nhl_run_engine_markets_", "nba_moneyline_v1_", "nba_feature_v1_",
        "nba_run_engine_monitor_", "nba_run_engine_markets_",
    ))


def _is_snapshot_artifact(name: str) -> bool:
    """True when ``name`` is one of a sport's PRIMARY data-snapshot artifacts.

    ``_is_snapshot_record`` covers the JSON record families (their
    ``created_utc``/``generated`` set the sidebar time); this adds the dated
    ``todays_games_*`` / ``predictions_history_*`` CSV snapshot artifacts (and
    their sport-prefixed twins) so their file mtime can stand in for
    freshness too. Stand-alone diagnostics
    are excluded (their mtime is likewise never the data refresh)."""
    return _is_snapshot_record(name) or name.startswith((
        "todays_games_", "predictions_history_",
        "nfl_predictions_history_", "nhl_predictions_history_",
        "nfl_power_rankings_", "nhl_power_rankings_", "nba_predictions_history_",
        "nba_power_rankings_",
    ))


def _mtime_utc(p: Path) -> Optional[datetime]:
    """A Path's file mtime as a timezone-aware UTC datetime, or None."""
    try:
        return datetime.fromtimestamp(p.stat().st_mtime,
                                      tz=ZoneInfo("UTC"))
    except (OSError, ValueError):
        return None


def _snapshot_dated_paths(sport_dir: Path) -> list[Path]:
    """Dated PRIMARY snapshot artifact files (csv+json) under ``sport_dir``."""
    return [p for p in list(sport_dir.glob("*.csv"))
            + list(sport_dir.glob("*.json"))
            if _stamp_suffixes(p) and _is_snapshot_artifact(p.name)]


def _last_refresh_for_dir(sport_dir: Path) -> Optional[datetime]:
    """Newest refresh datetime for one sport's committed ``data_delivery`` dir.

    Unified single-source logic shared by every sport so the sidebar renders
    the SAME full Eastern timestamp format everywhere (NFL kept as-is):
    (1) newest full-run timestamp on any PRIMARY snapshot JSON record
    (``created_utc``/``generated`` — e.g. NFL ``nfl_moneyline_v1_*``;
    diagnostics are excluded by ``_is_snapshot_record``), else
    (2) the newest PRIMARY snapshot artifact's FILE MTIME (MLB's CSV
    artifacts carry no ``created_utc``, so mtime is its freshness proxy),
    else (3) fall back to the strict date-only YYYYMMDD suffix. Returns None
    when the dir carries no dated snapshot artifacts.
    """
    best_full: Optional[datetime] = None
    for p in sport_dir.glob("*_*.json"):
        if not _is_snapshot_record(p.name):
            continue
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        ts = _full_run_timestamp(obj) if isinstance(obj, dict) else None
        if ts and (best_full is None or ts > best_full):
            best_full = ts
    if best_full is not None:
        return best_full

    # No persisted run time (MLB artifacts are date-stamped CSVs): use the
    # newest snapshot artifact's file mtime so MLB shows a full Eastern
    # timestamp, exactly like NFL's created_utc path.
    mts = [_mtime_utc(p) for p in _snapshot_dated_paths(sport_dir)]
    mts = [t for t in mts if t is not None]
    if mts:
        return max(mts)

    market = _max_stamp(sport_dir.glob("run_engine_markets_*.csv"))
    if market:
        return datetime.strptime(market, "%Y%m%d")
    for pat in ("todays_games_*.csv", "predictions_history_*.csv",
                "calibration_*.json", "model_monitor_*.json"):
        s = _max_stamp(sport_dir.glob(pat))
        if s:
            return datetime.strptime(s, "%Y%m%d")
    stamps: set[str] = set()
    for p in list(sport_dir.glob("*.csv")) + list(sport_dir.glob("*.json")):
        stamps |= _stamp_suffixes(p)
    if stamps:
        return datetime.strptime(max(stamps), "%Y%m%d")
    return None


# Eastern US timezone for the sidebar 'Last updated' line. Resolved via
# zoneinfo (never a hardcoded offset) so DST is automatic: EDT (UTC-4) in
# daylight time, EST (UTC-5) in standard time.
_EASTERN_ZONE = ZoneInfo("America/New_York")


def _is_date_only(dt: datetime) -> bool:
    """True when a refresh value is a date-only artifact (no time component).

    The ``run_engine_markets_*_YYYYMMDD`` suffix path (and similar dated
    filenames) carries only a date — parsed as a naive midnight. A naive
    datetime at 00:00:00 is the date-only marker; the formatter then keeps
    the date-only display and does NOT fabricate a time."""
    return (dt.tzinfo is None and dt.hour == 0 and dt.minute == 0
            and dt.second == 0 and dt.microsecond == 0)


def _to_eastern(dt: datetime) -> datetime:
    """Convert a refresh datetime to Eastern US time, DST-aware via zoneinfo.

    Naive timestamps are assumed to be UTC first (the Kaggle/Colab pipeline
    writes naive UTC ``generated``/``created_utc`` values), then converted.
    ``%Z`` on the result yields EDT or EST depending on the calendar date."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(_EASTERN_ZONE)


def _format_refresh(dt: Optional[datetime]) -> str:
    """Display string for a refresh time.

    Full timestamps render in Eastern US time with seconds + tz abbreviation,
    e.g. 'Aug 30, 2026, 10:05:00 PM EDT'. Date-only artifacts (no time
    component) keep the plain date 'Aug 30, 2026' — a time is never
    fabricated. Missing → 'Last updated: —'."""
    if dt is None:
        return "Last updated: —"
    if _is_date_only(dt):
        return "Last updated: " + dt.strftime("%b %d, %Y")
    et = _to_eastern(dt)
    hour = et.hour % 12 or 12
    ampm = "AM" if et.hour < 12 else "PM"
    return (f"Last updated: {et:%b} {et.day}, {et.year}, "
            f"{hour}:{et:%M}:{et:%S} {ampm} {et:%Z}")


def last_refresh_time(sport_key: str | None = None) -> str:
    """Sport-aware 'Last updated' string for the sidebar.

    Resolves the selected sport to its committed ``data_delivery`` snapshot
    and reports the newest refresh time (see ``_last_refresh_for_dir``).
    Defaults to the active sport (``get_sport``). Reads only committed
    artifacts — the same snapshot the sidebar serves regardless of
    GitHub-vs-local fetch. Missing/empty → 'Last updated: —'.
    """
    s = normalize_sport_key(sport_key if sport_key is not None else get_sport())
    cfg = resolve_sport(s)
    sport_dir = REPO_ROOT / cfg["repo_subdir"] / "data_delivery"
    if not sport_dir.is_dir():
        return _format_refresh(None)
    return _format_refresh(_last_refresh_for_dir(sport_dir))


def render_last_updated(sport_key: str | None = None) -> None:
    """Small muted 'Last updated' caption in the sidebar, wired to the active
    sport toggle so it resolves that sport's artifact set."""
    st.caption(last_refresh_time(sport_key))


# ---------------------------------------------------------------------------
# Feature descriptions (Model Monitor PSI table)
# ---------------------------------------------------------------------------

FEATURE_DESCRIPTIONS = {
    # 1. Baseline
    "is_home": "Always 1 — anchors the ~53% MLB home-field win advantage",
    # 2–4. Core pre-game diffs (home − away; positive = home advantage)
    "win_pct_diff": "Home win% − away win% (smoothed to .500 early season)",
    "elo_diff": "Home Elo − away Elo (skill-gap anchor, updated each game)",
    "rest_days_diff": "Home rest days − away rest days (schedule fatigue)",
    # 5–8. SP season-to-date + last-5-start diffs
    "sp_xfip_diff": "Home SP season-to-date xFIP − away SP",
    # 2026-10-09 Scenario C: the SP ERA family became point-in-time xFIP, so
    # the served diff is sp_xfip_5g_diff (expected ERA, shrunk recent form).
    "sp_xfip_5g_diff": "Home SP recent xFIP − away SP (shrunk recent form)",
    "sp_k9_diff": "Home SP season-to-date K/9 − away SP",
    "sp_k9_5g_diff": "Home SP last-5-start K/9 − away SP (recent form)",
    # 7–9. SP trailing-3-game stuff diffs
    "sp_fbvelo_diff": "Home SP fastball velo (last 3 starts) − away SP (mph)",
    "sp_fbpct_diff": "Home SP fastball usage (last 3 starts) − away SP",
    "sp_whiff_diff": "Home SP whiff rate (last 3 starts) − away SP",
    # 10–11. SP xwOBA diffs (contact quality allowed)
    "sp_xwoba_diff": "Home SP last-6-start xwOBA allowed − away SP",
    "sp_xwoba_vs_l_diff": "Home SP xwOBA vs LHB (season to date) − away SP",
    # 12–14. Lineup wOBA diffs (projected top-9, shrunk toward league mean).
    # Kept for the retained pre-swap snapshots (20260923–20261001) that still
    # carry lineup_woba rows; current artifacts serve lineup_re24_* entries.
    "lineup_woba_mean_diff": "Home lineup avg wOBA − away lineup avg wOBA",
    "lineup_woba_top3_diff": "Home top-3 hitter wOBA − away top-3 hitter wOBA",
    "lineup_woba_std_diff": "Home lineup wOBA dispersion − away lineup dispersion",
    # 12–14 (2026-10-02 swap). lineup_woba_* became lineup_re24_* in the
    # production feature set — RE24 (runs above run expectancy over the 24
    # base-out states), same lineup structure/weighting/shrinkage.
    "lineup_re24_mean_diff": "Home lineup avg RE24 − away lineup avg RE24",
    "lineup_re24_top3_diff": "Home top-3 hitter RE24 − away top-3 hitter RE24",
    "lineup_re24_std_diff": "Home lineup RE24 dispersion − away lineup dispersion",
    # 15. Team rolling wOBA diff
    "woba_30g_diff": "Home team 30-game wOBA − away team 30-game wOBA",
    # 16–19. Bullpen diffs (workload + quality)
    # 2026-10-09 Scenario C: the bullpen WHIP family became K-BB% =
    # (K − BB)/batters-faced; labels spell the metric out.
    "bullpen_kbb_10g_diff": "Home bullpen 10-game K-BB% − away bullpen (higher = better)",
    "bullpen_kbb_3g_diff": "Home bullpen 3-game K-BB% − away bullpen (short-term form)",
    "bullpen_pitches_3d_diff": "Home bullpen 3-day pitch count − away (fatigue signal)",
    "bullpen_ip_diff": "Home bullpen 3-day IP − away bullpen IP",
    # 20–22. Team contact form diffs (trailing 15g, balls in play only)
    "team_barrel_15g_diff": "Home barrel% (15g) − away barrel% (quality of contact)",
    "team_hardhit_15g_diff": "Home hard-hit% (15g) − away hard-hit%",
    "team_exitvelo_15g_diff": "Home avg exit velo (15g) − away avg exit velo (mph)",
    # 23. Lineup handedness matchup advantage
    "lineup_handedness_matchup_advantage_home": "Home lineup OPS vs tonight's opposing starter hand",
    "lineup_handedness_matchup_advantage_away": "Away lineup OPS vs tonight's opposing starter hand",
    "lineup_handedness_matchup_advantage_diff": "Lineup OPS vs tonight's opposing starter hand, home − away",
    # 24. Travel fatigue & closer availability
    "travel_fatigue_diff": "Home timezone crossings (last 3 days) − away (schedule fatigue)",
    "closer_availability_diff": "Home closer available − away closer available (late-inning edge)",
    # 25. Dome neutral flag (prevents weather hallucination indoors)
    "dome_is_neutral": "1 if home park is a fixed dome/closed roof, 0 if open-air",
    # 26–28. Context interaction features
    "dome_is_neutral": "1 if home park is a fixed dome/closed roof, 0 if open-air",
    # 25–27. Context interaction features
    "park_factor_slug_diff": "Home park SLG factor × lineup top-3 wOBA diff (hitter-friendly parks amplify lineup edges)",
    "wind_advantage_flyball_factor": "Wind direction multiplier × SP xFIP diff (flyball risk in windy conditions)",
    "air_density_velocity_boost": "Stadium air density × SP velo diff (cold/thin air affects velocity)",
    # 29–32. Derived interaction features
    "bullpen_meltdown_risk_diff": "Bullpen pitches 3d diff × K-BB% 10g diff (overworked + low quality = meltdown)",
    "bullpen_meltdown_risk_home": "Home bullpen meltdown risk (3-day pitch count × 10-game K-BB%)",
    "bullpen_meltdown_risk_away": "Away bullpen meltdown risk (3-day pitch count × 10-game K-BB%)",
    "bullpen_budget_2d_home": "Home bullpen pitches over the prior 2 calendar days (acute fatigue budget)",
    "bullpen_budget_2d_away": "Away bullpen pitches over the prior 2 calendar days (acute fatigue budget)",
    "bp_ready_share_home": "Home pen readiness: next-day availability of arms used in last 2 days (0-1; 1 = all light outings)",
    "bp_ready_share_away": "Away pen readiness: next-day availability of arms used in last 2 days (0-1; 1 = all light outings)",
    "pitcher_regression_indicator": "SP velo diff × xFIP diff (physical drop vs surface results = regression)",
    "lineup_depth_multiplier": "Lineup mean wOBA diff × top-3 wOBA diff (star power × depth)",
    "ace_efficiency_factor": "SP K/9 diff × whiff rate diff (high strikeout volume from raw stuff)",
    # 33–40. Position-pool xwOBA (projected lineup seat pools). Per-side
    # halves resolve via the _home/_away suffix path; each _diff twin keeps
    # its own wording. 2026-10-09 label pass: these served names leaked the
    # raw column text on the metadata-less fallback path.
    "pl_c_xwoba": "Position-pool xwOBA — catcher seat (projected lineup)",
    "pl_fb_xwoba": "Position-pool xwOBA — first-base seat (projected lineup)",
    "pl_sb_xwoba": "Position-pool xwOBA — second-base seat (projected lineup)",
    "pl_ss_xwoba": "Position-pool xwOBA — shortstop seat (projected lineup)",
    "pl_tb_xwoba": "Position-pool xwOBA — third-base seat (projected lineup)",
    "pl_rf_xwoba": "Position-pool xwOBA — right-field seat (projected lineup)",
    "pl_cf_xwoba": "Position-pool xwOBA — center-field seat (projected lineup)",
    "pl_lf_xwoba": "Position-pool xwOBA — left-field seat (projected lineup)",
    "pl_c_xwoba_diff": "Home lineup's catcher-pool xwOBA − away lineup's",
    "pl_fb_xwoba_diff": "Home lineup's first-base-pool xwOBA − away lineup's",
    "pl_sb_xwoba_diff": "Home lineup's second-base-pool xwOBA − away lineup's",
    "pl_ss_xwoba_diff": "Home lineup's shortstop-pool xwOBA − away lineup's",
    "pl_tb_xwoba_diff": "Home lineup's third-base-pool xwOBA − away lineup's",
    "pl_rf_xwoba_diff": "Home lineup's right-field-pool xwOBA − away lineup's",
    "pl_cf_xwoba_diff": "Home lineup's center-field-pool xwOBA − away lineup's",
    "pl_lf_xwoba_diff": "Home lineup's left-field-pool xwOBA − away lineup's",
    # 41–49. Pitch-category matchup features (exp2 family, per-side levels;
    # wording mirrors the backend features_metadata summaries).
    "exp2_centered_k": "Centered strikeout matchup (SP K/9 vs opponent K-rate around league)",
    "exp2_cat_k_fastball": "Fastball-category strikeout matchup (SP K/9 vs opponent)",
    "exp2_cat_k_breaking": "Breaking-category strikeout matchup (SP K/9 vs opponent)",
    "exp2_cat_k_offspeed": "Offspeed-category strikeout matchup (SP K/9 vs opponent)",
    "exp2_cat_xwoba_fastball": "Fastball-category xwOBA matchup (SP vs opponent)",
    "exp2_cat_xwoba_breaking": "Breaking-category xwOBA matchup (SP vs opponent)",
    "exp2_cat_xwoba_offspeed": "Offspeed-category xwOBA matchup (SP vs opponent)",
    "exp2_cat_platoon_k_fastball": "Platoon fastball strikeout matchup (SP K/9 vs opposite-hand hitters)",
    # 50–52. Team contact form / schedule / bullpen workload levels.
    "team_hardhit_15g": "Team hard-hit rate (trailing 15 games, balls in play only)",
    "time_zones_crossed_last_3d": "Time zones crossed over the last 3 days (schedule fatigue)",
    "bullpen_pitches_3d": "Bullpen pitches thrown, last 3 days (workload)",
    # 53–60. Level columns (not side halves) + per-side halves whose base
    # predates the diff convention — same 2026-10-09 label pass.
    "home_elo": "Home team Elo rating (level)",
    "away_elo": "Away team Elo rating (level)",
    "home_win_pct": "Home team season win% (level)",
    "away_win_pct": "Away team season win% (level)",
    "team_barrel_15g": "Team barreled-ball rate (trailing 15 games, balls in play only)",
    "team_exitvelo_15g": "Team average exit velocity (trailing 15 games, mph)",
    "closer_available": "Closer rested and available tonight (raw flag)",
    "sp_fbvelo_3g": "SP fastball velocity (last 3 starts, mph)",
}


NFL_FEATURE_DESCRIPTIONS = {
    # Plain-language twins of the NFL served contract, kept on the frontend so
    # the shared Feature Drift table renders a description for every feature.
    # Every served name must appear here: describe_feature falls back to the
    # raw column name, and the 2026-09-27 drift report rendered 30 of 43
    # features as a bare ``epa_qb_home`` / ``temp_f`` for exactly that reason.
    # Per-side raw levels are described by the diff twin plus a "— home team"
    # suffix, which describe_feature appends itself, so only the base diff
    # names need an entry.
    "is_home": "Constant 1 — anchors the home-field edge",
    "elo_diff": "Home Elo − away Elo (point-in-time rating gap, updated each game)",
    "win_pct_diff": "Home trailing win% (last 12 games) − away",
    "rest_days_diff": "Home days since prior game − away (schedule fatigue)",
    "is_dome_home": "1 if the home venue has a roof, 0 if open-air",
    "ewm_net_pts_diff": "Home−away net points/game, exponentially weighted (recent form)",
    "ewm_ypp_diff": "Home−away yards/play, exponentially weighted (recent form)",
    "pace_plays_min_diff": "Home−away plays per minute (pace of play)",
    "pace_plays_min_home": "Home team's trailing plays per minute (pace level)",
    "pace_plays_min_away": "Away team's trailing plays per minute (pace level)",
    "rest_short_diff": "Short-rest edge: home on <7 days rest − away flag",
    "div_game": "1 for division matchups (familiarity/rivalry factor)",
    "travel_miles_diff": "Home−away stadium distance in miles (travel fatigue)",
    "altitude_home": "Home venue elevation in meters (thin-air effects)",
    "prime_time": "1 for evening kickoffs (ET hour ≥ 17)",
    # Playing surface + hourly Open-Meteo conditions at the venue.
    "is_turf_home": "1 if the home venue surface is artificial turf, 0 if natural grass",
    "temp_f": "Hourly venue temperature at the latest reading before kickoff (F)",
    "wind_mph": "Hourly venue wind speed at the latest reading before kickoff (mph)",
    "is_precip": "1 if precipitation was falling in the hour before kickoff",
    "is_snow": "1 if snow was falling in the hour before kickoff",
    # RFE-promoted passing depth.
    "pbp_air_yards_att_ewm_diff": "Home−away average depth of target (air yards per attempt, exponentially weighted)",
    "pbp_air_yards_att_ewm_home": "Home average depth of target (air yards per attempt, exponentially weighted)",
    "pbp_air_yards_att_ewm_away": "Away average depth of target (air yards per attempt, exponentially weighted)",
    # Projected-lineup EPA quality, one base per position. The raw home/away
    # levels reuse these via describe_feature's side-suffix path.
    # Projected-lineup EPA quality, one entry per SERVED name. The raw levels
    # get their own wording rather than inheriting the diff's "Home minus away",
    # which read as "Home minus away ... -- home team" for a single team's
    # value. describe_feature prefers an exact match, so these win over the
    # side-suffix fallback.
    #
    # UNIT = EPA PER GAME since the 2026-10-03 conversion (backend commit
    # 8fd012e): each member's shrunk EPA-per-opportunity rating x his own
    # projected opportunities per game, summed over the projected lineup —
    # so a level reads ~1.9 (QB), ~3.9 (WR), ~1.5 (TE), ~-1.1 (RB) per game,
    # NOT ~0.05/0.2 per opportunity. Artifacts dated 2026-10-01 and earlier
    # still carry the old per-opportunity scale; their hover tooltip (the
    # backend features_metadata ``definition``) states the unit that run
    # actually shipped. Keep this caption in step with that definition.
    "epa_qb_diff": "Home minus away projected-lineup quarterback quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_qb_home": "Home projected-lineup quarterback quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_qb_away": "Away projected-lineup quarterback quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_wr_diff": "Home minus away projected-lineup wide receiver quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_wr_home": "Home projected-lineup wide receiver quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_wr_away": "Away projected-lineup wide receiver quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_te_diff": "Home minus away projected-lineup tight end quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_te_home": "Home projected-lineup tight end quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_te_away": "Away projected-lineup tight end quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_rb_diff": "Home minus away projected-lineup running back quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_rb_home": "Home projected-lineup running back quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
    "epa_rb_away": "Away projected-lineup running back quality (projected EPA per game, opportunity-weighted, PIT-injury filtered)",
}


def describe_feature(name: str, sport: str = "mlb",
                     served_metadata: dict | None = None) -> str:
    """Human description for a feature column like 'sp_xfip_5g_diff'.

    Sport-dispatched: MLB and NFL share this page but describe their own
    served pools (MLB's dict is keyed on MLB feature names; NFL's on the
    12-feature market-free pool). Exact match wins first; legacy per-side
    names (('sp_xfip_5g_home')) strip the _home/_away slot suffix and note
    which side of the matchup the value describes. 'is_home' is a baseline
    feature whose name genuinely ends in '_home' — the exact match must win
    so it is not mangled into a name-repeating label. Default sport is MLB,
    so existing callers (and MLB-only pages) are byte-unchanged.

    ``served_metadata`` — the run's backend-generated
    ``features_metadata_*.json`` (as embedded in ``model_monitor_*.json``
    under ``features_metadata``) — takes PRECEDENCE over the static dict:
    each entry's one-line ``summary`` is authored against the exact served
    name, so ``sp_xfip_home`` reads "Starting-pitcher xFIP —
    home team" instead of the diff twin's "Home SP season-to-date xFIP −
    away SP — home team", and names with no ``*_diff`` sibling (the
    bullpen/team level columns, elo, the exp2 per-side halves) stop leaking
    as their bare column name — the exact mislabels the 2026-09-27 MLB
    drift report showed for 22 of 98 rows. ``None`` (older artifacts, the
    bare-call pages) falls back to the legacy dict+suffix heuristic.
    """
    s = str(name or "").strip()
    if served_metadata:
        entry = served_metadata.get(s) if isinstance(served_metadata, dict) else None
        if isinstance(entry, dict):
            summary = str(entry.get("summary") or "").strip()
            if summary and summary != s:
                return summary
    table = FEATURE_DESCRIPTIONS
    if sport == "nfl":
        table = NFL_FEATURE_DESCRIPTIONS
    elif sport == "nhl":
        table = NHL_FEATURE_DESCRIPTIONS
    elif sport == "nba":
        table = NBA_FEATURE_DESCRIPTIONS
    base = table.get(s)
    if base is not None:
        return base
    for suf in ("_home", "_away"):
        if s.endswith(suf):
            base_name = s[: -len(suf)]
            base = table.get(base_name)
            if base is None:
                # Per-side drift rows are the raw-level twins of the served
                # diff feature (goalie_gaa_home ↔ goalie_gaa_diff): the
                # side-stripped base itself ('goalie_gaa') is not a served
                # name, so fall through to the diff twin's description.
                base = table.get(base_name + "_diff")
            if base is not None:
                return f"{base} — home team" if suf == "_home" else f"{base} — away team"
            # No break: try the other side suffix before giving up (e.g.
            # 'goalie_gaa_away' has no '_home' suffix, so an early break
            # would skip the '_away' lookup and leak the raw name).
    for k, v in table.items():
        if s.startswith(k):
            return v
    return name


def feature_weight_pct(row: dict) -> str:
    """Formatted blend weight for a drift row ('—' when unavailable).

    NaN (a pandas-read CSV turns an absent weight cell into NaN) formats as
    '—', never the literal 'nan%' — the 2026-09-29 run-engine drift table
    regression.
    """
    v = row.get("weight_pct")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f != f:  # NaN check without importing math into the hot render path
        return "—"
    return f"{f:.2f}%"


def _novig_display_pair(home_odds, away_odds):
    """Return a fair no-vig decimal pair from a two-way price, or (None, None)."""
    h, a = _nl(home_odds), _nl(away_odds)
    if h is None or a is None or h <= 1.0 or a <= 1.0:
        return None, None
    ih, ia = 1.0 / h, 1.0 / a
    overround = ih + ia
    if overround < 1.0 or overround > 1.1:
        return None, None
    p_home = ih / overround
    return round(1.0 / p_home, 5), round(1.0 / (1.0 - p_home), 5)


def _card_market_fields(record):
    """Resolve the NoVig card caption pair, matching the NBA board contract."""
    mh, ma = _nl(record.get("market_home_odds")), _nl(record.get("market_away_odds"))
    book = str(record.get("market_book") or "").strip().lower() or None
    if book != "novig":
        fair_h, fair_a = _novig_display_pair(mh, ma)
        if fair_h is not None:
            return fair_h, fair_a, "novig"
    return mh, ma, book


# ==========================================================================
# NHL adapter — nhl_moneyline_v1_*.json → the shared card DataFrame contract
# ==========================================================================

NHL_CARD_COLUMNS = [
    "game_id", "home_team", "away_team", "home_win_prob_model",
    # The market the model priced against (card caption). ``market_book`` is
    # "novig" when that near-zero-margin book quoted the match, else "tab".
    "market_home_odds", "market_away_odds", "market_book",
    "market_price_utc",
    "away_win_prob_model", "home_record", "away_record", "edge_home",
    "edge_away", "start_time_utc", "venue", "model_pick", "home_score",
    "away_score", "game_status", "game_date", "home_team_name",
    "away_team_name",
]

# Official NHL franchise abbreviations accepted by the strict live-slate
# resolver.  Mirrors the backend's 32-team identity contract without making
# the frontend import backend configuration.
_NHL_TEAM_CODES = frozenset({
    "ANA", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL", "DAL",
    "DET", "EDM", "FLA", "LAK", "MIN", "MTL", "NJD", "NSH", "NYI",
    "NYR", "OTT", "PHI", "PIT", "SEA", "SJS", "STL", "TBL", "TOR",
    "UTA", "VAN", "VGK", "WPG", "WSH",
})


def nhl_moneyline_to_frame(data) -> pd.DataFrame:
    """Adapt an ``nhl_moneyline_v1_*.json`` record into the shared card frame.

    Structural mirror of ``nfl_moneyline_to_frame``: the canonical per-game
    list is read from ``games`` (or ``predictions``); each entry maps onto
    the MLB moneyline/card contract. MLB-only fields (pitchers, run-engine
    projection, venue, records) are present but null — never fabricated.
    The serving layer also writes flat per-side goalie fields (``g_home_*`` /
    ``g_away_*``); this adapter DOES copy them through as extra columns so
    the NHL Today's Games card can render the starting goalies (SV% · GAA).
    When the record carries no per-game list, the frame is returned empty
    WITH the full column schema so downstream card code never KeyErrors.
    """
    if not isinstance(data, dict):
        return pd.DataFrame(columns=NHL_CARD_COLUMNS)
    rows = data.get("games") or data.get("predictions") or []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        home = str(r.get("home_team", "") or "").strip()
        away = str(r.get("away_team", "") or "").strip()
        ph = _nl(r.get("home_win_prob", r.get("home_win_prob_model",
                                              r.get("p_home"))))
        if ph is None and _nl(r.get("away_win_prob")) is not None:
            ph = 1.0 - _nl(r.get("away_win_prob"))
        if ph is not None:
            ph = min(1.0, max(0.0, ph))
        pa = None if ph is None else 1.0 - ph
        game_id = r.get("game_id") or r.get("game_pk") or ""
        game_date = _norm_game_date(r.get("game_date") or r.get("gameday") or "")
        if not game_id and (home or away):
            game_id = f"{game_date.replace('-', '')}_{away}@{home}"

        hs, as_ = _nl(r.get("home_score")), _nl(r.get("away_score"))
        status = r.get("game_status") or r.get("game_state")
        if not status:
            status = "Final" if (hs is not None and as_ is not None) else "Scheduled"
        status = {"post": "Final", "in": "Live", "pre": "Scheduled"}.get(
            str(status).lower(), str(status).title())

        pick = r.get("model_pick") or (home if (ph is not None and ph >= 0.5) else away)
        market_home, market_away, market_book = _card_market_fields(r)
        row = {
            "game_id": game_id,
            "home_team": home,
            "away_team": away,
            "home_win_prob_model": ph,
            "away_win_prob_model": pa,
            "home_record": r.get("home_record"),
            "away_record": r.get("away_record"),
            "edge_home": _nl(r.get("edge_home")),
            "edge_away": _nl(r.get("edge_away")),
            "start_time_utc": _repair_start_iso(r.get("start_time_utc")) or None,
            "venue": r.get("venue") or r.get("stadium") or r.get("roof") or "",
            "model_pick": pick or "",
            "home_score": hs,
            "away_score": as_,
            "game_status": status,
            "game_date": game_date,
            # NHL display-name parity: the full name WINS over the record's
            # short nickname ("Bruins") or bare code (load_team_names lacks
            # ANA/CGY/VAN), so every path — current slate, published-slate
            # archive, frozen-store archive — renders the same string
            # (PHI → "Philadelphia Flyers", never an MLB-map fill).
            "home_team_name": NHL_TEAM_NAMES.get(home)
            or r.get("home_team_name") or "",
            "away_team_name": NHL_TEAM_NAMES.get(away)
            or r.get("away_team_name") or "",
            # Market caption fields: the price the card probabilities were
            # priced against, published by serving.write_moneyline_json.
            "market_home_odds": market_home,
            "market_away_odds": market_away,
            "market_book": market_book,
            "market_price_utc": r.get("market_price_utc") or None,
        }
        # Starting-goal enrichment (serving.write_goalie_matchup_json contract
        # — flat g_<side>_<field> columns; enrichment only, never fabricated).
        for field in ("name", "sv_pct", "gaa", "starts"):
            for side in ("home", "away"):
                row[f"g_{side}_{field}"] = r.get(f"g_{side}_{field}")
        out.append(row)
    cols = NHL_CARD_COLUMNS + [f"g_{side}_{field}"
                               for field in ("name", "sv_pct", "gaa", "starts")
                               for side in ("home", "away")]
    return pd.DataFrame(out, columns=cols)


def _nhl_current_slate_record(
        owner: str = "", repo: str = "", branch: str = "main") -> dict:
    """Resolve the newest strict, non-stale NHL current-slate record.

    NHL moneyline JSON is a live-card contract, not a generic dated model
    snapshot.  A filename alone is therefore not enough to make an artifact
    eligible: it must carry a parseable creation time, an explicit future/
    current ``slate_date``, a positive exact game count, unique real game
    identities, genuine pregame kickoffs, and finite complementary model
    probabilities.  Final/settled rows are rejected.

    Candidates are enumerated newest filename first from the configured
    remote contents listing plus the local artifact directory, then fetched
    through the normal raw/local cache semantics.  Selection prefers the
    newest persisted ``created_utc`` (an older-named file may be a newer
    publication), with filename/source as deterministic tie-breakers.  This
    intentionally applies only to NHL; NFL/NBA retain their existing loaders.
    """
    cfg = {"owner": owner, "repo": repo, "branch": branch}
    dates = _family_dated_dates(
        "nhl", [("nhl_moneyline_v1_", ".json")], cfg)
    resolver_buster = str(int(time.time() // 30))
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    candidates: list[tuple[datetime, str, int, str, dict]] = []

    for filename_date in dates:
        filename = f"nhl_moneyline_v1_{filename_date}.json"
        raw, source = _fetch_bytes(
            filename, **cfg, sport="nhl", cache_buster=resolver_buster)
        if raw is None:
            continue
        try:
            record = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict):
            continue

        try:
            created = datetime.fromisoformat(
                str(record.get("created_utc", "")).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=ZoneInfo("UTC"))
        else:
            created = created.astimezone(ZoneInfo("UTC"))

        slate_raw = str(record.get("slate_date", "") or "").strip()
        try:
            slate_date = date.fromisoformat(slate_raw)
        except (TypeError, ValueError):
            continue
        # Future previews are valid (a Sep 24 publication may serve Sep 29).
        # Once the slate date is past in ET, it is no longer a live board.
        if slate_date < today_et:
            continue
        # The canonical serving date is the first upcoming game date.  A
        # multi-day pending frame is not a live slate artifact.

        games = record.get("games")
        if not isinstance(games, list) or not games:
            continue
        game_dates: set[date] = set()
        n_games = record.get("n_games")
        if (isinstance(n_games, bool) or not isinstance(n_games, int)
                or n_games <= 0 or n_games != len(games)):
            continue

        game_ids: set[str] = set()
        valid = True
        for game in games:
            if not isinstance(game, dict):
                valid = False
                break
            game_id = str(game.get("game_id", "") or "").strip()
            home = str(game.get("home_team", "") or "").strip().upper()
            away = str(game.get("away_team", "") or "").strip().upper()
            if not game_id or game_id in game_ids or not home or not away or home == away:
                valid = False
                break
            game_ids.add(game_id)

            # Require canonical NHL team abbreviations, not arbitrary
            # non-empty text masquerading as a team.
            if (home not in _NHL_TEAM_CODES
                    or away not in _NHL_TEAM_CODES):
                valid = False
                break

            try:
                game_date = date.fromisoformat(_norm_game_date(
                    game.get("game_date")))
            except (TypeError, ValueError):
                valid = False
                break
            # A board artifact is for one exact slate date.  The official
            # UTC kickoff may fall on the following UTC calendar day, but the
            # NHL game_date itself must match the published slate.
            if game_date != slate_date:
                valid = False
                break
            game_dates.add(game_date)

            status = str(game.get("game_status", "") or "").strip().lower()
            if status not in ("pre", "scheduled"):
                valid = False
                break
            home_score = game.get("home_score")
            away_score = game.get("away_score")
            if home_score not in (None, "") or away_score not in (None, ""):
                valid = False
                break
            if game.get("decided") is True or game.get("is_final") is True:
                valid = False
                break

            kickoff = _parse_start_time_utc(game.get("start_time_utc"))
            if kickoff is None:
                valid = False
                break
            # ``game_date``/``slate_date`` are Eastern board dates.  A real
            # 8 PM ET kickoff is 00:00Z on the following UTC calendar day, so
            # validate the converted ET date rather than rejecting midnight UTC
            # by clock time.  The backend's old date-only fallback converts to
            # the prior ET day and therefore still fails this invariant.
            if _start_time_et_date(game.get("start_time_utc")) != game_date:
                valid = False
                break

            ph = _nl(game.get("home_win_prob_model"))
            pa = _nl(game.get("away_win_prob_model"))
            if (ph is None or pa is None or not np.isfinite(ph)
                    or not np.isfinite(pa) or not 0.0 <= ph <= 1.0
                    or not 0.0 <= pa <= 1.0
                    or not np.isclose(ph + pa, 1.0, atol=1e-6)):
                valid = False
                break
        if not valid or game_dates != {slate_date}:
            continue

        # created_utc is the primary freshness fact.  The remaining fields
        # make equal-timestamp resolution deterministic without using mtime.
        source_rank = 1 if source == "github" else 0
        candidates.append((created, filename_date, source_rank, source, record))

    if not candidates:
        return {}
    candidates.sort(key=lambda item: (
        item[0], item[1], item[2], item[3]), reverse=True)
    return candidates[0][4]


def _nhl_published_slate_rows(date_str: str) -> list[dict]:
    """THIS date's published slate rows — the rolling-window
    ``nhl_moneyline_v1_<date>.json`` family union (latest retained
    publication wins per game id).

    Each run publishes the games its serving horizon prices (games not yet
    started at run time), so a date's slate can span several family files —
    and a same-day RE-run overwrites its own record with a narrower late
    slate, dropping games earlier runs had published (the 2026-10-03 record
    lost 11 published games to its 04:18 rewrite, leaving those cards no
    source but the OOF history). Walking the family restores every
    published row while each game keeps the LATEST retained publication —
    rows the delivered artifacts carry stay byte-identical; only dropped
    games are added back. Never an OOF re-price.
    """
    requested = str(date_str or "").replace("-", "")
    if len(requested) != 8 or not requested.isdigit():
        return []
    cfg = get_source_config()
    rows: dict[str, dict] = {}
    for d in _family_dated_dates("nhl", [("nhl_moneyline_v1_", ".json")], cfg):
        raw, _src = _fetch_bytes(f"nhl_moneyline_v1_{d}.json", **cfg, sport="nhl")
        if raw is None:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        games = rec.get("games") if isinstance(rec, dict) else None
        for g in games or []:
            if not isinstance(g, dict):
                continue
            gd = _norm_game_date(g.get("game_date") or g.get("gameday") or "")
            if gd.replace("-", "") != requested:
                continue
            gid = str(g.get("game_id") or g.get("game_pk") or "")
            if gid and gid not in rows:
                rows[gid] = g
    return list(rows.values())


def load_nhl_board_games(date_str: str) -> pd.DataFrame:
    """NHL game board for a date — the MLB ``todays_games_<date>.csv`` /
    NFL ``load_nfl_board_games`` structural twin over the NHL families.

    Resolution order (SLATE-first — the rolling-window parity ask):
      1. DATED PUBLISHED SLATE: this date's own rows across the
         ``nhl_moneyline_v1_*`` family (see ``_nhl_published_slate_rows``)
         — the production SLATE predictions as published, never an OOF
         re-price. The records freeze at ``pre``, so the settled result
         (score/status) fills display-only from the frozen card store's
         own row and the grade derives from the PUBLISHED pick against
         that result (the as-first-published grade).
      2. CURRENT SLATE: the newest moneyline record when it covers the date.
      3-4. FROZEN STORE → OOF history: the shared ``load_history_games_v1``
         tail (store-first, self-healing; OOF is the legacy/pre-seeding
         fallback only).
    """
    requested = str(date_str or "").replace("-", "")
    rows = _nhl_published_slate_rows(requested)
    store = pd.DataFrame()
    try:
        store = _load_cards_store("nhl")
    except Exception:
        store = pd.DataFrame()
    if rows:
        day = nhl_moneyline_to_frame({"games": rows})
        if not day.empty and len(store) and "game_id" in store.columns:
            src = store.dropna(subset=["game_id"]).drop_duplicates("game_id")
            src = src.set_index(src["game_id"].astype(str))
            ids = day["game_id"].astype(str)
            for col in ("home_score", "away_score"):
                if col not in src.columns:
                    continue
                fill = ids.map(src[col])
                cur = (day[col] if col in day.columns
                       else pd.Series(None, index=day.index))
                blank = pd.to_numeric(cur, errors="coerce").isna()
                day[col] = cur.mask(blank, fill)
            hs = pd.to_numeric(day["home_score"], errors="coerce")
            as_ = pd.to_numeric(day["away_score"], errors="coerce")
            decided = hs.notna() & as_.notna()
            home_win = pd.Series(float("nan"), index=day.index, dtype="float64")
            home_win[decided & (hs > as_)] = 1.0
            home_win[decided & (hs < as_)] = 0.0
            home_win[decided & (hs == as_)] = 0.5
            day["home_win"] = home_win
            day["game_status"] = day["game_status"].mask(decided, "Final")
        return _attach_nhl_season_records(normalize_games(day, sport="nhl"),
                                          store=store)
    # 2. CURRENT SLATE: the newest record covers the requested date.
    try:
        current = load_nhl_moneyline("nhl")
    except Exception:
        current = pd.DataFrame()
    if current is not None and not current.empty:
        cand = current[current["game_date"].astype(str).str.replace("-", "") == requested]
        if not cand.empty:
            return _attach_nhl_season_records(cand, store=store)
    # 3-4. Frozen store → OOF (shared self-healing tail; season records
    # attached inside for the v1 sports).
    return load_history_games_v1(requested, "nhl")


def load_nhl_moneyline(sport: str | None = "nhl") -> pd.DataFrame:
    """Load the strict current NHL moneyline slate through the adapter."""
    if normalize_sport_key(sport or "nhl") != "nhl":
        return pd.DataFrame(columns=NHL_CARD_COLUMNS)
    cfg = get_source_config()
    return _attach_nhl_season_records(
        nhl_moneyline_to_frame(_load_nhl_moneyline_record_cached(**cfg)))


@st.cache_data(ttl=30, show_spinner=False)
def _load_nhl_moneyline_record_cached(
        owner: str, repo: str, branch: str) -> dict:
    """Short-lived cache boundary for the strict NHL current-slate resolver."""
    return _nhl_current_slate_record(owner, repo, branch)


def load_nhl_moneyline_record(sport: str | None = "nhl") -> dict:
    """Load the strict current NHL moneyline slate as its raw dict record."""
    if normalize_sport_key(sport or "nhl") != "nhl":
        return {}
    cfg = get_source_config()
    return _load_nhl_moneyline_record_cached(**cfg)


# The starting-goalie card contract (the NHL substitute for NFL's QB
# matchup): one row per board game, twin per-side goalie stat blocks. The
# card renders SV% · GAA — the pitcher ERA · K/9 analog. Stats the emitter
# cannot resolve (no confirmed starter / no prior starts) stay None — the
# card renders those as '—', never fabricated.
NHL_GOALIE_MATCHUP_COLUMNS = [
    "game_id", "gameday", "home_team", "away_team",
    "g_home_name", "g_home_sv_pct", "g_home_gaa", "g_home_starts",
    "g_away_name", "g_away_sv_pct", "g_away_gaa", "g_away_starts",
]


#: Season-line contract era (0ab57436, 2026-10-04): goalie records dated
#: before this carry the retired career-window lookback — a multi-season
#: EWM line over a career-workload starter — so serving them would put a
#: PRIOR SEASON's numbers on a game card (the 129-career-starts workhorse
#: this era's artifacts name). Never served: a card with only pre-era
#: records renders MLB's quiet '—' boxes instead (never fabricated, never
#: a prior-season stat). Mirrors the NFL QB box's current-season-to-date
#: lookback decision (owner call): season-partitioned, strictly prior.
_GOALIE_SEASON_LINE_ERA = "20261004"


def load_nhl_goalie_matchup(sport: str | None = "nhl",
                            date_str: str | None = None) -> pd.DataFrame:
    """NHL starting-goalie matchup record as a per-game frame.

    Newest era-valid family file by default (the current-slate view).
    ``date_str`` (MLB dated ``sp_*`` / NFL dated-QB parity): resolve THIS
    date's rows across the era-valid family — the file named for the date
    first, then the remaining family newest-first — so a partly-covered
    archive slate still resolves every starter it published. Records from
    before ``_GOALIE_SEASON_LINE_ERA`` are NEVER served (the retired
    career-window lookback must not reach a card). Missing/invalid →
    empty frame WITH the full schema (never fabricated), exactly like the
    moneyline adapter."""
    cols = NHL_GOALIE_MATCHUP_COLUMNS
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    family = [d for d in _family_dated_dates(s, [("nhl_goalie_matchup_", ".json")], cfg)
              if d >= _GOALIE_SEASON_LINE_ERA]
    d0 = str(date_str or "").replace("-", "")
    if date_str:
        dates = ([d0] if d0 in family else []) + [d for d in family if d != d0]
        want = (f"{d0[:4]}-{d0[4:6]}-{d0[6:8]}"
                if len(d0) == 8 and d0.isdigit() else None)
    else:
        dates, want = family, None
    picked: dict[str, dict] = {}
    for d in dates:
        raw, _src = _fetch_bytes(f"nhl_goalie_matchup_{d}.json", **cfg, sport=s)
        if raw is None:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        games = rec.get("games") if isinstance(rec, dict) else None
        if not isinstance(games, list):
            continue
        for g in games:
            if not isinstance(g, dict):
                continue
            if want and str(g.get("gameday", ""))[:10] != want:
                continue
            gid = str(g.get("game_id", "") or "")
            if gid and gid not in picked:
                picked[gid] = g
        if not date_str:
            break  # current view: the newest era-valid file only
    out = []
    for g in picked.values():
        # The emitter (serving.write_goalie_matchup_json) writes FLAT
        # g_<side>_<field> columns; accept the nested per-side block
        # form too so older/alternate emitters still resolve.
        def _g(side: str, field: str):
            block = g.get(side)
            if isinstance(block, dict):
                return block.get(field)
            return g.get(f"{side}_{field}")
        out.append({
            "game_id": str(g.get("game_id", "") or ""),
            "gameday": str(g.get("gameday", "") or ""),
            "home_team": str(g.get("home_team", "") or ""),
            "away_team": str(g.get("away_team", "") or ""),
            "g_home_name": _g("g_home", "name") or "",
            "g_home_sv_pct": _g("g_home", "sv_pct"),
            "g_home_gaa": _g("g_home", "gaa"),
            "g_home_starts": _g("g_home", "starts"),
            "g_away_name": _g("g_away", "name") or "",
            "g_away_sv_pct": _g("g_away", "sv_pct"),
            "g_away_gaa": _g("g_away", "gaa"),
            "g_away_starts": _g("g_away", "starts"),
        })
    return pd.DataFrame(out, columns=cols)


def load_nhl_run_engine_monitor(sport: str | None = "nhl") -> dict | None:
    """Newest NHL run-engine monitor JSON (``nhl_run_engine_monitor_*.json``).

    Walks the family dates (newest first) and parses the JSON through the
    shared fetch fallback. Returns None when missing/unparseable — the page
    then shows the honest artifact-missing state (never fabricated
    calibration)."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    for d in _run_engine_family_dates(s, "markets_monitor_json"):
        raw, _src = _fetch_bytes(f"nhl_run_engine_monitor_{d}.json",
                                 **cfg, sport=s)
        if raw is None:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        return data if isinstance(data, dict) else None
    return None


def load_nhl_run_engine_monitor_series(
        sport: str | None = "nhl",
        max_files: int = 30) -> list[dict]:
    """All dated NHL run-engine monitor dicts, NEWEST first (bounded).

    Walks the ``nhl_run_engine_monitor_*`` family dates (newest first) and
    parses each JSON through the shared fetch fallback — the accumulating
    slate-history fold needs EVERY dated monitor, not just the newest.
    Returns [] when none parse (the page then renders the first-build
    empty-state wording — never fabricated). ``max_files`` bounds the walk
    so a long history stays cheap."""
    s = normalize_sport_key(sport if sport is not None else get_sport())
    cfg = get_source_config()
    out: list[dict] = []
    for d in _run_engine_family_dates(s, "markets_monitor_json"):
        raw, _src = _fetch_bytes(f"nhl_run_engine_monitor_{d}.json",
                                 **cfg, sport=s)
        if raw is None:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        if isinstance(data, dict):
            out.append(data)
        if len(out) >= max_files:
            break
    return out


def _nhl_cards_store() -> pd.DataFrame:
    """The frozen first-publication NHL card store: every game's PRODUCTION
    prediction, priced once at publication and never mutated (the shared
    frozen-store contract — same semantics as the NFL store)."""
    return _load_cards_store("nhl")


# ---------------------------------------------------------------------------
# NHL feature descriptions (Model Monitor PSI table)
# ---------------------------------------------------------------------------

NHL_FEATURE_DESCRIPTIONS = {
    # The served 20-feature market-free pool (config.MONEYLINE_FEATURE_COLS)
    # — plain-language twins of the NHL manifest, kept on the frontend so the
    # shared Feature Drift table renders descriptions for all sports.
    "is_home": "Constant 1 — anchors the home-ice edge",
    "elo_diff": "Home Elo − away Elo (point-in-time rating gap, updated each game)",
    "win_pct_diff": "Home trailing win% (last 12 games) − away",
    "rest_days_diff": "Home days since prior game − away (schedule fatigue)",
    "ewm_net_goals_diff": "Home−away net goals/game, exponentially weighted (recent form)",
    "ewm_goal_share_diff": "Home−away goal share (GF share of total goals), exponentially weighted",
    "ga_per_game_diff": "Home−away goals allowed per game (lower = stingier defense)",
    "shots_for_per_game_diff": "Home−away shots on goal per game (offense volume)",
    "shots_against_per_game_diff": "Home−away shots allowed per game (defense)",
    "pp_success_diff": "Home−away power-play conversion rate (special teams)",
    "faceoff_win_diff": "Home−away faceoff win rate (possession starts)",
    "back_to_back_diff": "Home on 0 days rest − away flag (back-to-back fatigue)",
    "goalie_sv_pct_diff": "Home − away expected-starting-goalie save% (season to date)",
    "goalie_gaa_diff": "Home − away expected-starting-goalie GAA (lower = better)",
    "goalie_starts_diff": "Home − away goalie season starts (workload/experience)",
    "is_playoffs": "1 for playoff games (postseason intensity/regime shift)",
}


# ---------------------------------------------------------------------------
# NBA adapters — the same v1/card/monitor contracts, NBA-prefixed artifacts.
# ---------------------------------------------------------------------------

NBA_TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}
NBA_CARD_COLUMNS = NFL_CARD_COLUMNS + [
    # The market the model priced against (card caption). ``market_book`` is
    # "novig" when that near-zero-margin book quoted the match, else "tab".
    # NHL parity: the field existed on the slate and in the artifact but was
    # never published, so every NBA card fell back to restating the model
    # probability it already shows in the team rows.
    "market_home_odds", "market_away_odds", "market_book",
    "p_home_name", "p_home_ppg", "p_home_apg", "p_home_games",
    "p_away_name", "p_away_ppg", "p_away_apg", "p_away_games",
]


def nba_moneyline_to_frame(data) -> pd.DataFrame:
    """Adapt an NBA moneyline v1 record without discarding player fields."""
    if not isinstance(data, dict):
        return pd.DataFrame(columns=NBA_CARD_COLUMNS)
    rows = data.get("games") or data.get("predictions") or []
    out = []
    for record in rows:
        if not isinstance(record, dict):
            continue
        home = str(record.get("home_team", "") or "").strip().upper()
        away = str(record.get("away_team", "") or "").strip().upper()
        ph = _nl(record.get("home_win_prob_model", record.get("home_win_prob", record.get("p_home"))))
        if ph is None:
            pa0 = _nl(record.get("away_win_prob_model", record.get("away_win_prob")))
            ph = None if pa0 is None else 1.0 - pa0
        if ph is not None:
            ph = min(1.0, max(0.0, ph))
        game_id = str(record.get("game_id") or record.get("game_pk") or "")
        game_date = _norm_game_date(record.get("game_date") or record.get("gameday") or "")
        if not game_id and (home or away):
            game_id = f"{game_date.replace('-', '')}_{away}@{home}"
        hs, as_ = _nl(record.get("home_score")), _nl(record.get("away_score"))
        status = record.get("game_status") or record.get("game_state")
        if not status:
            status = "Final" if hs is not None and as_ is not None else "Scheduled"
        status = {"post": "Final", "in": "Live", "pre": "Scheduled"}.get(
            str(status).lower(), str(status).title())
        pick = record.get("model_pick") or (home if ph is not None and ph >= 0.5 else away)
        market_home, market_away, market_book = _card_market_fields(record)
        row = {
            "game_id": game_id, "home_team": home, "away_team": away,
            "home_win_prob_model": ph, "away_win_prob_model": None if ph is None else 1 - ph,
            "home_record": record.get("home_record"), "away_record": record.get("away_record"),
            "edge_home": _nl(record.get("edge_home")), "edge_away": _nl(record.get("edge_away")),
            # Never fabricate a tipoff.  ``game_date`` is an Eastern *board*
            # date, so a missing kickoff defaulted to midnight UTC rendered as
            # 7:00 PM ET the previous evening - a plausible-looking time on
            # every game that had none, which is how a board of unslotted
            # games came to show a confident, wrong start.  The NHL adapter
            # passes ``None`` for the same reason, and the MLB card already
            # renders "PREGAME" when the start is unknown; both consumers here
            # (``_is_evening_start``, the card) treat an absent time as absent.
            "start_time_utc": _repair_start_iso(record.get("start_time_utc")) or None,
            "venue": record.get("venue") or record.get("arena") or "",
            "model_pick": pick or "", "home_score": hs, "away_score": as_,
            "game_status": status, "game_date": game_date,
            "home_team_name": record.get("home_team_name") or NBA_TEAM_NAMES.get(home, home),
            "away_team_name": record.get("away_team_name") or NBA_TEAM_NAMES.get(away, away),
            # Market caption fields (serving.write_moneyline_json contract).
            "market_home_odds": market_home,
            "market_away_odds": market_away,
            "market_book": market_book,
        }
        for field in ("name", "ppg", "apg", "games"):
            for side in ("home", "away"):
                row[f"p_{side}_{field}"] = record.get(f"p_{side}_{field}")
        out.append(row)
    return pd.DataFrame(out, columns=NBA_CARD_COLUMNS)


def _load_nba_moneyline_record(sport: str | None = "nba") -> dict:
    """Load the newest NBA card record from local or GitHub raw storage."""
    s = normalize_sport_key(sport or "nba")
    path = resolve_sport_artifact(s, "moneyline_json")
    if path is not None:
        try:
            value = json.loads(path.read_text())
            if isinstance(value, dict):
                st.session_state["data_source"] = "local"
                return value
        except Exception:
            pass
    cfg = get_source_config()
    for date_str in _family_dated_dates(
            s, [("nba_moneyline_v1_", ".json")], cfg):
        raw, source = _fetch_bytes(
            f"nba_moneyline_v1_{date_str}.json", **cfg, sport=s)
        if raw is None:
            continue
        try:
            value = json.loads(raw)
        except Exception:
            continue
        if isinstance(value, dict):
            st.session_state["data_source"] = source
            return value
    return {}


def _nba_record_store() -> pd.DataFrame | None:
    """Decided-results authority for NBA entering W-L records.

    The frozen first-publication store (``nba_production_cards_history``)
    is priced once at publication and never mutated, so it carries no
    final scores and ``_attach_season_records`` from it alone renders
    every card 0-0 once the season starts. The retained prediction
    history DOES carry settled scores, so it is the record authority
    here (outcome columns only — its OOF probs never touch the card).
    Returns None when unusable so the caller falls back to the default
    production store instead of fabricating.
    """
    try:
        hist = load_nfl_prediction_history("nba")
    except Exception:
        return None
    if hist is None or hist.empty:
        return None
    need = {"game_id", "game_date", "home_team", "away_team",
            "home_score", "away_score"}
    if not need.issubset(set(hist.columns)):
        return None
    try:
        decided = hist[
            pd.to_numeric(hist["home_score"], errors="coerce").notna()
            & pd.to_numeric(hist["away_score"], errors="coerce").notna()
        ]
    except Exception:
        return None
    if decided.empty:
        return None
    return hist


def load_nba_moneyline(sport: str | None = "nba") -> pd.DataFrame:
    # Cards render each team's CURRENT-SEASON entering W-L (NFL/NHL
    # parity) — never the artifact's multi-season career tally.
    return _attach_nba_season_records(
        nba_moneyline_to_frame(_load_nba_moneyline_record(sport)),
        store=_nba_record_store())


def load_nba_moneyline_record(sport: str | None = "nba") -> dict:
    return _load_nba_moneyline_record(sport)


def _nba_published_slate_rows(date_str: str) -> list[dict]:
    """THIS date's published slate rows — the rolling-window
    ``nba_moneyline_v1_*`` family union (latest retained publication wins
    per game id).

    NHL structural twin (``_nhl_published_slate_rows``): each run publishes
    the games its serving horizon prices (games not yet started at run
    time), so a date's slate can span several family files — and a same-day
    re-run can overwrite its own record with a narrower late slate, dropping
    games earlier runs had published. Walking the family restores every
    published row while each game keeps the LATEST retained publication —
    rows the delivered artifacts carry stay byte-identical; only dropped
    games are added back. Never an OOF re-price.
    """
    requested = str(date_str or "").replace("-", "")
    if len(requested) != 8 or not requested.isdigit():
        return []
    cfg = get_source_config()
    rows: dict[str, dict] = {}
    for d in _family_dated_dates("nba", [("nba_moneyline_v1_", ".json")], cfg):
        raw, _src = _fetch_bytes(f"nba_moneyline_v1_{d}.json", **cfg, sport="nba")
        if raw is None:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        games = rec.get("games") if isinstance(rec, dict) else None
        for g in games or []:
            if not isinstance(g, dict):
                continue
            gd = _norm_game_date(g.get("game_date") or g.get("gameday") or "")
            if gd.replace("-", "") != requested:
                continue
            gid = str(g.get("game_id") or "")
            if gid and gid not in rows:
                rows[gid] = g
    return list(rows.values())


def _nba_frozen_missing_slate_rows(date_str: str, covered_ids) -> pd.DataFrame:
    """Frozen first-publication rows for games a date's slate never carried.

    The rolling-window family walk recovers games a same-day re-run dropped,
    but it cannot recover a game whose ONLY publication happened in a run
    that already priced past its tipoff: the 2026-10-30 CHA@WAS 7:00 PM ET
    opener is absent from every ``nba_moneyline_v1_*`` file because that
    date's run landed at 00:45Z the next day, after the game had started.
    The game WAS priced pre-game — the frozen first-publication store
    (``nba_production_cards_history``) holds it at ``game_state == 'pre'``
    with its as-published probabilities and pick, priced once and never
    mutated. The board serves that row: MLB parity, where
    ``todays_games_<date>.csv`` is the whole day's point-in-time slate and
    the settled result overlays afterwards.

    Only game ids the dated published slate does not already carry are
    returned, so published rows stay byte-identical. A row without a decided
    result comes back ``Scheduled`` — the store only prices pre-game cards,
    and the caller's retained-history overlay is what finalizes one.
    """
    requested = str(date_str or "").replace("-", "")
    if len(requested) != 8 or not requested.isdigit():
        return pd.DataFrame()
    covered = {str(g) for g in ([] if covered_ids is None else covered_ids)
               if str(g)}
    try:
        store = _load_cards_store("nba")
        day = _cards_store_to_board_frame(store, requested, sport="nba")
    except Exception:
        return pd.DataFrame()
    if day is None or day.empty or "game_id" not in day.columns:
        return pd.DataFrame()
    missing = day[~day["game_id"].astype(str).isin(covered)]
    if missing.empty:
        return pd.DataFrame()
    missing = missing.copy()
    if {"home_score", "away_score"}.issubset(missing.columns):
        decided = (
            pd.to_numeric(missing["home_score"], errors="coerce").notna()
            & pd.to_numeric(missing["away_score"], errors="coerce").notna()
        )
        missing.loc[~decided, "game_status"] = "Scheduled"
    else:
        missing["game_status"] = "Scheduled"
    return missing.reset_index(drop=True)


def load_nba_board_games(date_str: str) -> pd.DataFrame:
    """NBA game board for a date — the MLB ``todays_games_<date>.csv`` /
    NFL ``load_nfl_board_games`` structural twin over the NBA families.

    Resolution order (SLATE-first — the rolling-window NHL parity):
      1. DATED PUBLISHED SLATE: this date's own rows across the
         ``nba_moneyline_v1_*`` family (``_nba_published_slate_rows``)
         — the production SLATE predictions as published, never an OOF
         re-price. Games the date's family never carried (a run that priced
         past their tipoff never republished them) fill from the frozen
         first-publication store via ``_nba_frozen_missing_slate_rows``.
         The records freeze at ``pre`` (Scheduled), so the settled result
         (score/status) fills display-only from the retained
         prediction-history OUTCOME columns (scores only — its OOF probs
         never touch the card) and the grade derives from the PUBLISHED
         pick against that result (the as-first-published grade).
      2. CURRENT SLATE: the newest moneyline record when it covers the date.
      3-4. FROZEN STORE → OOF history: the shared ``load_nba_history_games``
         tail (store-first, self-healing; OOF is the legacy/pre-seeding
         fallback only).
    """
    requested = str(date_str or "").replace("-", "")
    if len(requested) != 8 or not requested.isdigit():
        return pd.DataFrame(columns=NBA_CARD_COLUMNS)
    rows = _nba_published_slate_rows(requested)
    if rows:
        day = nba_moneyline_to_frame({"games": rows})
        if not day.empty:
            # Frozen first-publication fill (MLB parity): a game the date's
            # publications never carried — because the only run that priced
            # it landed after its tipoff — still has its pre-game card in
            # the frozen store. Only missing ids are added; published rows
            # stay untouched, and the history overlay below settles it.
            try:
                extra = _nba_frozen_missing_slate_rows(
                    requested, day["game_id"].astype(str))
            except Exception:
                extra = pd.DataFrame()
            if extra is not None and not extra.empty:
                day = pd.concat([day, extra], ignore_index=True, sort=False)
            try:
                hist = load_nfl_prediction_history("nba")
            except Exception:
                hist = pd.DataFrame()
            if (hist is not None and not hist.empty
                    and {"game_id", "home_score", "away_score"}.issubset(hist.columns)):
                src = hist.dropna(subset=["game_id"]).drop_duplicates("game_id")
                src = src.set_index(src["game_id"].astype(str))
                ids = day["game_id"].astype(str)
                for col in ("home_score", "away_score"):
                    fill = ids.map(src[col])
                    cur = (day[col] if col in day.columns
                           else pd.Series(None, index=day.index))
                    blank = pd.to_numeric(cur, errors="coerce").isna()
                    day[col] = cur.mask(blank, fill)
                hs = pd.to_numeric(day["home_score"], errors="coerce")
                as_ = pd.to_numeric(day["away_score"], errors="coerce")
                # State-keyed finality (MLB parity, 2026-10-31): scores
                # alone never finalize a row. The pipeline labels underway
                # games Live and nulls running scores at the door, but a
                # stale artifact may still carry a frozen partial score -
                # finalizing on score presence would grade a mid-game
                # snapshot as a final result. Live rows keep their status
                # (and their frozen pre-tip probabilities) until a true
                # final lands in the history fill.
                live = day["game_status"].astype(str).str.lower().isin(
                    ["live", "in"])
                decided = hs.notna() & as_.notna() & ~live
                home_win = pd.Series(float("nan"), index=day.index, dtype="float64")
                home_win[decided & (hs > as_)] = 1.0
                home_win[decided & (hs < as_)] = 0.0
                home_win[decided & (hs == as_)] = 0.5
                day["home_win"] = home_win
                day["game_status"] = day["game_status"].mask(decided, "Final")
            record_store = None
            try:
                if (hist is not None and not hist.empty
                        and {"game_id", "game_date", "home_team",
                             "away_team", "home_score",
                             "away_score"}.issubset(set(hist.columns))):
                    _dec = hist[
                        pd.to_numeric(hist["home_score"],
                                      errors="coerce").notna()
                        & pd.to_numeric(hist["away_score"],
                                        errors="coerce").notna()
                    ]
                    record_store = hist if not _dec.empty else None
            except Exception:
                record_store = None
            return _attach_nba_season_records(
                normalize_games(day, sport="nba"), store=record_store)
    # 2. CURRENT SLATE: the newest record covers the requested date.
    try:
        current = load_nba_moneyline("nba")
    except Exception:
        current = pd.DataFrame()
    if current is not None and not current.empty:
        cand = current[current["game_date"].astype(str).str.replace("-", "") == requested]
        if not cand.empty:
            return cand
    # 3-4. Frozen store → OOF (shared self-healing tail).
    return load_nba_history_games(requested)


def load_nba_player_matchup(sport: str | None = "nba") -> pd.DataFrame:
    player_fields = [c for c in NBA_CARD_COLUMNS if c.startswith("p_")]
    cols = ["game_id", "gameday", "home_team", "away_team", *player_fields]
    s = normalize_sport_key(sport or "nba")
    for d in _family_dated_dates(s, [("nba_player_leader_matchup_", ".json")]):
        raw, _ = _fetch_bytes(f"nba_player_leader_matchup_{d}.json", **get_source_config(), sport=s)
        if raw is None:
            continue
        try:
            games = json.loads(raw).get("games", [])
        except Exception:
            continue
        rows = [{c: game.get(c) for c in cols}
                for game in games if isinstance(game, dict)]
        return pd.DataFrame(rows, columns=cols)
    return pd.DataFrame(columns=cols)


def _nba_required_market_columns() -> list[str]:
    """Return the complete persisted NBA market-grid contract."""
    spread_labels = [
        f"m{-line}" if line < 0 else (str(line) if line else "0")
        for line in range(-20, 21)
    ]
    spread_labels += ["m0_5", "0_5"]
    totals = list(range(180, 281))
    return (
        ["mu_h", "mu_a", "mu_margin", "mu_total", "fair_spread", "fair_total",
         "p_tie", "p_home_win_derived", "p_away_win_derived"]
        + [f"p_home_cover_{label}" for label in spread_labels]
        + [f"p_away_cover_{label}" for label in spread_labels]
        + [f"p_push_{label}" for label in spread_labels]
        + [f"p_over_{line}" for line in totals]
        + [f"p_under_{line}" for line in totals]
        + [f"p_push_total_{line}" for line in totals]
    )


def load_nba_run_engine_markets(sport: str | None = "nba") -> tuple[pd.DataFrame, str | None]:
    s = normalize_sport_key(sport or "nba")
    required = _nba_required_market_columns()
    for d in _run_engine_family_dates(s, "markets_csv"):
        raw, _ = _fetch_bytes(f"nba_run_engine_markets_{d}.csv", **get_source_config(), sport=s)
        if raw is None:
            continue
        try:
            frame = pd.read_csv(io.BytesIO(raw))
            if frame.empty or not set(required).issubset(frame.columns):
                continue
            kind = frame.get("kind", pd.Series(index=frame.index, dtype=str))
            slate = frame[kind.eq("slate")]
            check = slate if len(slate) else frame[kind.eq("oof")]
            if len(check) and not check[required].isna().any().any():
                return frame, d
        except Exception:
            continue
    return pd.DataFrame(), None


def load_nba_run_engine_monitor(sport: str | None = "nba") -> dict | None:
    s = normalize_sport_key(sport or "nba")
    for d in _run_engine_family_dates(s, "markets_monitor_json"):
        raw, _ = _fetch_bytes(f"nba_run_engine_monitor_{d}.json", **get_source_config(), sport=s)
        if raw is not None:
            try:
                value = json.loads(raw)
                if isinstance(value, dict):
                    return value
            except Exception:
                pass
    return None


def load_nba_run_engine_monitor_series(sport: str | None = "nba", max_files: int = 30) -> list[dict]:
    s = normalize_sport_key(sport or "nba")
    out = []
    for d in _run_engine_family_dates(s, "markets_monitor_json"):
        raw, _ = _fetch_bytes(f"nba_run_engine_monitor_{d}.json", **get_source_config(), sport=s)
        if raw is None:
            continue
        try:
            value = json.loads(raw)
        except Exception:
            continue
        if isinstance(value, dict):
            out.append(value)
        if len(out) >= max_files:
            break
    return out


def load_nba_prediction_history(sport: str | None = "nba") -> pd.DataFrame:
    return load_nfl_prediction_history(sport or "nba")


def load_nba_history_games(date_str: str) -> pd.DataFrame:
    """Load an NBA archive card without falling back to another sport."""
    return load_history_games_v1(date_str, "nba")


NBA_FEATURE_DESCRIPTIONS = {
    # Fallback labels for artifacts without served metadata. Keep every current
    # value byte-identical to the backend manifest summary so the two dashboard
    # paths cannot disagree. Older retired spellings (the six Elo/win% labels,
    # plus pl_rapm/pl_epm/pl_ts) retain their historical wording so old monitor
    # snapshots still render. Per-side raw levels get their OWN wording (an
    # exact match wins over describe_feature's diff-twin + side-suffix fallback,
    # which used to render elo_home as "Home Elo − away Elo ... — home team").
    "is_home": "Constant 1 — anchors the home-court edge",
    "is_playoffs": "Postseason game flag",
    "elo_diff": "Home vs away Elo rating",
    "elo_home": "Elo rating — home team",
    "elo_away": "Elo rating — away team",
    "win_pct_diff": "Home vs away win rate",
    "win_pct_home": "Win rate — home team",
    "win_pct_away": "Win rate — away team",
    "rest_days_diff": "Home vs away rest days",
    "rest_days_home": "Rest days — home team",
    "rest_days_away": "Rest days — away team",
    "back_to_back_diff": "Home vs away back-to-back",
    "back_to_back_home": "Back-to-back flag — home team",
    "back_to_back_away": "Back-to-back flag — away team",
    "ewm_net_points_diff": "Home vs away recent point margin",
    "ewm_net_points_home": "Recent point margin — home team",
    "ewm_net_points_away": "Recent point margin — away team",
    "ewm_off_rating_diff": "Home vs away recent offense",
    "ewm_off_rating_home": "Recent offense (pts/100) — home team",
    "ewm_off_rating_away": "Recent offense (pts/100) — away team",
    "ewm_def_rating_diff": "Home vs away recent defense",
    "ewm_def_rating_home": "Recent defense (pts allowed/100) — home team",
    "ewm_def_rating_away": "Recent defense (pts allowed/100) — away team",
    "ewm_pace_diff": "Home vs away recent pace",
    "ewm_pace_home": "Recent pace (poss/48) — home team",
    "ewm_pace_away": "Recent pace (poss/48) — away team",
    "ewm_efg_pct_diff": "Home vs away recent shooting",
    "ewm_efg_pct_home": "Recent shooting (eFG%) — home team",
    "ewm_efg_pct_away": "Recent shooting (eFG%) — away team",
    "ewm_turnover_margin_diff": "Home vs away turnover margin",
    "ewm_turnover_margin_home": "Turnover margin — home team",
    "ewm_turnover_margin_away": "Turnover margin — away team",
    "ewm_rebound_margin_diff": "Home vs away rebound margin",
    "ewm_rebound_margin_home": "Rebound margin — home team",
    "ewm_rebound_margin_away": "Rebound margin — away team",
    "ewm_ast_per_game_diff": "Home vs away assists",
    "ewm_ast_per_game_home": "Assists per game — home team",
    "ewm_ast_per_game_away": "Assists per game — away team",
    # Play-by-play contribution (the event_* family).
    "event_three_rate_diff": "Home vs away 3-point rate",
    "event_three_rate_home": "3-point attempt rate — home team",
    "event_three_rate_away": "3-point attempt rate — away team",
    "event_rim_rate_diff": "Home vs away rim-attack rate",
    "event_rim_rate_home": "Rim-attack rate — home team",
    "event_rim_rate_away": "Rim-attack rate — away team",
    "event_live_tov_rate_diff": "Home vs away live-ball turnovers",
    "event_live_tov_rate_home": "Live-ball turnover rate — home team",
    "event_live_tov_rate_away": "Live-ball turnover rate — away team",
    "event_and_in_rate_diff": "Home vs away and-one rate",
    "event_and_in_rate_home": "And-one rate — home team",
    "event_and_in_rate_away": "And-one rate — away team",
    "event_shot_distance_diff": "Home vs away shot distance",
    "event_shot_distance_home": "Average shot distance (ft) — home team",
    "event_shot_distance_away": "Average shot distance (ft) — away team",
    "event_possessions_diff": "Home vs away possessions",
    "event_possessions_home": "Possessions per game — home team",
    "event_possessions_away": "Possessions per game — away team",
    "event_shooting_fouls_diff": "Home vs away shooting fouls",
    "event_shooting_fouls_home": "Shooting fouls per game — home team",
    "event_shooting_fouls_away": "Shooting fouls per game — away team",
    "event_q4_points_diff": "Home vs away fourth-quarter points",
    "event_q4_points_home": "Fourth-quarter points — home team",
    "event_q4_points_away": "Fourth-quarter points — away team",
    # Position-segmented projected-lineup pools (pl_dpm_* today; pl_rapm_*
    # is the retired spelling older drift reports still carry, kept for the
    # same reason ts/epm are).
    "pl_rapm_c_diff": "Home−away projected-lineup center DARKO DPM",
    "pl_rapm_c_home": "Projected-lineup center DARKO DPM — home team",
    "pl_rapm_c_away": "Projected-lineup center DARKO DPM — away team",
    "pl_rapm_f_diff": "Home−away projected-lineup forward DARKO DPM",
    "pl_rapm_f_home": "Projected-lineup forward DARKO DPM — home team",
    "pl_rapm_f_away": "Projected-lineup forward DARKO DPM — away team",
    "pl_rapm_g_diff": "Home−away projected-lineup guard DARKO DPM",
    "pl_rapm_g_home": "Projected-lineup guard DARKO DPM — home team",
    "pl_rapm_g_away": "Projected-lineup guard DARKO DPM — away team",
    "pl_dpm_c_diff": "Home−away projected-lineup center DARKO DPM",
    "pl_dpm_c_home": "Projected-lineup center DARKO DPM — home team",
    "pl_dpm_c_away": "Projected-lineup center DARKO DPM — away team",
    "pl_dpm_f_diff": "Home−away projected-lineup forward DARKO DPM",
    "pl_dpm_f_home": "Projected-lineup forward DARKO DPM — home team",
    "pl_dpm_f_away": "Projected-lineup forward DARKO DPM — away team",
    "pl_dpm_g_diff": "Home−away projected-lineup guard DARKO DPM",
    "pl_dpm_g_home": "Projected-lineup guard DARKO DPM — home team",
    "pl_dpm_g_away": "Projected-lineup guard DARKO DPM — away team",
    "star_out_impact_diff": "Home vs away injured talent impact",
    "star_out_impact_home": "Injured talent impact — home team",
    "star_out_impact_away": "Injured talent impact — away team",
    "star_out_weight_share_diff": "Home vs away injured minutes share",
    "star_out_weight_share_home": "Injured minutes share — home team",
    "star_out_weight_share_away": "Injured minutes share — away team",
    "pl_epm_c_diff": "Home−away projected-lineup center EPM",
    "pl_epm_c_home": "Projected-lineup center EPM — home team",
    "pl_epm_c_away": "Projected-lineup center EPM — away team",
    "pl_epm_f_diff": "Home−away projected-lineup forward EPM",
    "pl_epm_f_home": "Projected-lineup forward EPM — home team",
    "pl_epm_f_away": "Projected-lineup forward EPM — away team",
    "pl_epm_g_diff": "Home−away projected-lineup guard EPM",
    "pl_epm_g_home": "Projected-lineup guard EPM — home team",
    "pl_epm_g_away": "Projected-lineup guard EPM — away team",
    "pl_ts_c_diff": "Home−away projected-lineup center true shooting",
    "pl_ts_c_home": "Projected-lineup center true shooting — home team",
    "pl_ts_c_away": "Projected-lineup center true shooting — away team",
    "pl_ts_f_diff": "Home−away projected-lineup forward true shooting",
    "pl_ts_f_home": "Projected-lineup forward true shooting — home team",
    "pl_ts_f_away": "Projected-lineup forward true shooting — away team",
    "pl_ts_g_diff": "Home−away projected-lineup guard true shooting",
    "pl_ts_g_home": "Projected-lineup guard true shooting — home team",
    "pl_ts_g_away": "Projected-lineup guard true shooting — away team",
    # Run-engine trailing-stat sides. These are served by the Totals & Run
    # Lines drift view under a DIFFERENT model from the moneyline contract, so
    # they are absent from the model-monitor metadata block. Without an exact
    # entry here they rendered as bare snake_case names.
    "turnovers_per_game_ewm_home": "Turnovers (recent) — home team",
    "turnovers_per_game_ewm_away": "Turnovers (recent) — away team",
    "points_for_pg_roll_home": "Points scored (last 5 games) — home team",
    "points_for_pg_roll_away": "Points scored (last 5 games) — away team",
    "points_for_pg_ewm_home": "Points scored (recent) — home team",
    "points_for_pg_ewm_away": "Points scored (recent) — away team",
    "points_against_pg_roll_home": "Points allowed (last 5 games) — home team",
    "points_against_pg_roll_away": "Points allowed (last 5 games) — away team",
    "points_against_pg_ewm_home": "Points allowed (recent) — home team",
    "points_against_pg_ewm_away": "Points allowed (recent) — away team",
    "assists_per_game_roll_home": "Assists (last 5 games) — home team",
    "assists_per_game_roll_away": "Assists (last 5 games) — away team",
    "assists_per_game_ewm_home": "Assists (recent) — home team",
    "assists_per_game_ewm_away": "Assists (recent) — away team",
    "rebounds_per_game_roll_home": "Rebounds (last 5 games) — home team",
    "rebounds_per_game_roll_away": "Rebounds (last 5 games) — away team",
    "turnovers_per_game_roll_home": "Turnovers (last 5 games) — home team",
    "turnovers_per_game_roll_away": "Turnovers (last 5 games) — away team",
    "three_point_pct_roll_home": "3-point shooting (last 5 games) — home team",
    "three_point_pct_roll_away": "3-point shooting (last 5 games) — away team",
    "free_throw_pct_roll_home": "Free-throw shooting (last 5 games) — home team",
    "free_throw_pct_roll_away": "Free-throw shooting (last 5 games) — away team",
    "free_throw_pct_ewm_home": "Free-throw shooting (recent) — home team",
    "free_throw_pct_ewm_away": "Free-throw shooting (recent) — away team",
    # Allowed-side levels behind the paired-form diffs.
    "ewm_efg_against_home": "Allowed shooting (eFG%) — home team",
    "ewm_efg_against_away": "Allowed shooting (eFG%) — away team",
    "ewm_efg_against_diff": "Home vs away allowed shooting (eFG%)",
    "ewm_three_against_home": "Allowed 3-point shooting — home team",
    "ewm_three_against_away": "Allowed 3-point shooting — away team",
    "ewm_three_against_diff": "Home vs away allowed 3-point shooting",
    "ewm_ft_against_home": "Allowed free-throw shooting — home team",
    "ewm_ft_against_away": "Allowed free-throw shooting — away team",
    "ewm_ft_against_diff": "Home vs away allowed free-throw shooting",
    "ewm_tov_forced_home": "Turnovers forced — home team",
    "ewm_tov_forced_away": "Turnovers forced — away team",
    "ewm_tov_forced_diff": "Home vs away turnovers forced",
    "ewm_reb_against_home": "Rebounds allowed — home team",
    "ewm_reb_against_away": "Rebounds allowed — away team",
    "ewm_reb_against_diff": "Home vs away rebounds allowed",
    # Current contract families whose served metadata normally supplies these
    # labels. Kept here too so older artifacts and bare describe_feature calls
    # never fall back to the raw column name.
    "pl_o_dpm_home": "Team offense (DARKO) — home team",
    "pl_o_dpm_away": "Team offense (DARKO) — away team",
    "pl_o_dpm_diff": "Home vs away team offense (DARKO)",
    "pl_d_dpm_home": "Team defense (DARKO) — home team",
    "pl_d_dpm_away": "Team defense (DARKO) — away team",
    "pl_d_dpm_diff": "Home vs away team defense (DARKO)",
    "pl_net_o_home": "Matchup offense — home team",
    "pl_net_o_away": "Matchup offense — away team",
    "pl_o_pts_home": "Expected points — home team",
    "pl_o_pts_away": "Expected points — away team",
    "pl_o_pts_diff": "Home vs away expected points",
    "star_out_pts_home": "Injured scoring — home team",
    "star_out_pts_away": "Injured scoring — away team",
    "star_out_pts_diff": "Home vs away injured scoring",
    "projected_game_pace_total": "Projected game pace",
    "projected_game_pace_home": "Projected team pace — home team",
    "projected_game_pace_away": "Projected team pace — away team",
    "three_point_pct_ewm_diff": "Home vs away recent 3-point shooting",
    "three_point_pct_ewm_home": "3-point shooting (recent) — home team",
    "three_point_pct_ewm_away": "3-point shooting (recent) — away team",
    "free_throw_pct_ewm_diff": "Home vs away recent free-throw shooting",
    "turnovers_per_game_ewm_diff": "Home vs away recent turnovers",
    "rebounds_per_game_ewm_diff": "Home vs away recent rebounds",
    "rebounds_per_game_ewm_home": "Rebounds (recent) — home team",
    "rebounds_per_game_ewm_away": "Rebounds (recent) — away team",
}
