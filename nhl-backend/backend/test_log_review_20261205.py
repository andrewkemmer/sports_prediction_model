"""2026-12-05 NHL run-log review: the 1,600-line copy warning and the log that lied.

Evidence — ``data_delivery/nhl_pipeline_run_log.txt`` at ``82d2d99c``,
10,157 lines / 750,730 bytes, one run from 2026-12-04 22:00:45 to 23:11:18:

* **16% of the delivered file was one pandas warning, 200 times over.**
  ``team_goal_ratings.py:445..456: SettingWithCopyWarning`` appears 200
  times per line (1,600 lines, each followed by the three-line "Try using
  .loc[row_indexer,col_indexer] = value" caveat).
  ``build_causal_panel`` took ``block = panel.loc[in_window]`` — a copy —
  and assigned eight columns into it, so every weekly refit window re-warned
  for every column. The write-back ``panel.loc[in_window] = block`` was
  correct, which is exactly why the warning survived: the values landed and
  the noise never stopped. Remediation: copy explicitly, so the block being
  filled is unambiguously the caller's and the panel write-back stays the
  single intended mutation.

* **The delivered log carries no delivery record.** It ends on
  ``DONE - 14 artifacts written in 4233s``: no ``NHL artifacts pushed``
  line, no ``run delivery`` block, no ``Final run-log delivery``
  announcement, and no ``PIPELINE CRASH`` marker — while the artifact commit
  it describes (``3639fabc``, "Update NHL production artifacts") landed five
  seconds after that banner. The process stopped between the push and the
  record; a death outside ``sys.excepthook`` (a signal, an OOM kill) leaves
  no trace, so the file just ends. The run three hours earlier (``027ea712``)
  carries the full tail, which is how the regression was spotted.
  Remediation: announce the
  delivery BEFORE the sync — straight to the file, because the sync's
  checkout can orphan the tee's handle — and record a skip reason instead of
  silently skipping. A log ending on the marker now reads as truncated, and
  every other end state is written down.

* **The dtype FutureWarning is already fixed.** ``odds_history.py:290``
  logged "DataFrame concatenation with empty or all-NA entries is
  deprecated" once in this run; ``82d2d99c`` settles a one-sided all-NA
  column's dtype on the side that holds values before the concat. Verified
  here against pandas 2.3.3 under ``-W error::FutureWarning``.

Reviewed, no defect — each line already states what a reader needs: thin
OOF folds (23 of 101 windows, retained as PROVISIONAL and excluded from
pooled metrics, blend weights and calibration), the zero-weight xgboost
member ("no simplex blend of the members beats dropping it"), the three
default-filled ``pl_xpm`` coverage lines (named counts per window), the
55.5-minute serving quote (age, 10-minute bar, and that the card carries the
last number it published), and every phase-13 gate PASS.
"""
from __future__ import annotations

import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import run_log_tee  # noqa: E402
import team_goal_ratings as tgr  # noqa: E402


# ---------------------------------------------------------------------------
# 1. The copy warning (16% of the delivered log)
# ---------------------------------------------------------------------------
def _frame(seasons=(2024, 2025), per_season: int = 40,
           teams: int = 8) -> pd.DataFrame:
    """A decided-games frame shaped like the production delivery frame."""
    names = [f"T{i}" for i in range(teams)]
    rng = np.random.default_rng(13)
    rows = []
    for season in seasons:
        start = pd.Timestamp(f"{season}-10-08")
        for day in range(per_season // 2):
            for pair in range(teams // 2):
                home = names[(pair * 2 + day) % teams]
                away = names[(pair * 2 + day + 1) % teams]
                if home == away:
                    continue
                rows.append({
                    "gameday": start + pd.Timedelta(days=day),
                    "season": season,
                    "home_team": home,
                    "away_team": away,
                    "home_score": float(3.0 + rng.normal(0, 0.3)),
                    "away_score": float(3.0 + rng.normal(0, 0.3)),
                    "rest_days_home": 2.0, "rest_days_away": 2.0,
                    "back_to_back_home": 0.0, "back_to_back_away": 0.0,
                    "is_playoffs": 0.0,
                })
    return pd.DataFrame(rows)


def test_every_refit_window_fills_the_panel_without_a_copy_warning():
    """The delivered-log defect: a warning per column per refit window.

    ``.loc[mask]`` returns a copy under pandas 2, so the eight assignments
    into ``block`` warned on each of the 200 windows. Under
    ``-W error`` the old code raises here; the explicit ``.copy()`` does
    not — and the panel is still populated, so this pins the fix rather
    than muting the warning.
    """
    frame = _frame()
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.SettingWithCopyWarning)
        panel = tgr.build_causal_panel(frame, refit_days=1, min_train_games=40)

    assert panel.attrs["fits"] > 1, "the fixture must exercise several refits"
    assert panel["net_rating_diff"].notna().any(), (
        "the write-back must still land the ratings")


def test_the_written_back_block_keeps_the_documented_identity():
    """The copy must not change the math: the exported columns are the
    identities the module documents, still read back off the panel."""
    panel = tgr.build_causal_panel(_frame(), refit_days=1, min_train_games=40)
    got = panel.dropna(subset=["net_rating_diff"])
    assert len(got), "no rated window — the fixture measured nothing"

    assert np.allclose(
        got["net_rating_diff"],
        got["off_rating_diff"] + got["def_rating_diff"])
    assert np.allclose(
        got["net_rating_sum"],
        got["off_rating_home"] + got["def_rating_home"]
        + got["off_rating_away"] + got["def_rating_away"])
    for column in ("off_rating_home", "off_rating_away",
                   "def_rating_home", "def_rating_away"):
        assert got[column].notna().all(), column


# ---------------------------------------------------------------------------
# 2. The delivery record (the log that stopped at DONE)
# ---------------------------------------------------------------------------
def test_delivery_marker_is_written_before_the_sync_and_the_record_after():
    """A log that ends on the DONE banner must be recognisable as truncated.

    The record needs the post-push facts, so it cannot precede the sync; the
    marker can, and does. Source order is the contract: marker, then the
    sync, then the record.
    """
    src = (BACKEND / "master_pipeline.py").read_text(encoding="utf-8")
    marker = src.index("📦 Delivery: staging artifacts")
    sync = src.index("sync_result = _sync_data_delivery(")
    record = src.index("  run log — this file, re-delivered after the sync")
    assert marker < sync < record, (
        "the delivery marker must be in the file the sync snapshots; the "
        "record can only be written after the push")
    assert "append_log_note" in src, (
        "these end-of-run lines must not depend on the tee's handle still "
        "pointing at the log path")
    assert '"\\n".join(_record)' in src, (
        "the delivery record must be written as one file note")


def test_every_final_log_delivery_end_state_is_written_down():
    """Skip, success and failure all name themselves — no silent branch.

    The 2026-12-04 log's last line was the DONE banner, which is what a
    healthy run prints whether or not delivery ever reported back.
    """
    src = (BACKEND / "master_pipeline.py").read_text(encoding="utf-8")
    block = src[src.index("if _log_path and os.environ.get"):
                src.index("def _sync_data_delivery")]
    assert "Final run-log delivery skipped" in block, (
        "a skipped delivery must say so instead of ending at DONE")
    assert "NHL_NO_PUSH=1" in block and "GITHUB_TOKEN absent" in block, (
        "the skip must name which gate closed")
    assert block.count("append_log_note(") >= 3, (
        "announcement, success and failure all go straight to the file")


# ---------------------------------------------------------------------------
# 3. append_log_note: the stream may stop being the file
# ---------------------------------------------------------------------------
def test_a_note_still_lands_when_the_sync_replaced_the_log_file(
        tmp_path, monkeypatch):
    """The recorded failure mode: an open tee handle writing to a dead inode.

    ``_sync_data_delivery`` stages, commits and pushes, and a checkout that
    re-creates the path leaves the tee's handle on an orphaned inode — every
    later print vanishes from the delivered file. The note opens the path.
    """
    log_path = tmp_path / run_log_tee.RUN_LOG_NAME
    log_path.write_text("run start\n", encoding="utf-8")
    handle = open(log_path, "a", buffering=1, encoding="utf-8")
    tee = run_log_tee._Tee(io.StringIO(), handle)
    monkeypatch.setattr(sys, "stdout", tee)
    try:
        tee.write("  DONE - 14 artifacts written\n")
        snapshot = tmp_path / "snapshot.txt"
        snapshot.write_text(log_path.read_text(encoding="utf-8"),
                            encoding="utf-8")
        os.replace(snapshot, log_path)      # new inode; the tee is orphaned
        tee.write("  printed after the sync\n")
        assert "printed after the sync" not in log_path.read_text(
            encoding="utf-8"), "the detach must be real for this to mean much"

        assert run_log_tee.append_log_note(
            log_path, "  run delivery\n  status ok") is True
    finally:
        tee.close()

    text = log_path.read_text(encoding="utf-8")
    assert "run delivery" in text and "status ok" in text
    assert "printed after the sync" not in text


def test_a_note_is_in_the_file_exactly_once_when_the_stream_is_healthy(
        tmp_path, monkeypatch):
    """The console echo must not come back through the tee into the file."""
    log_path = tmp_path / "log.txt"
    handle = open(log_path, "w", buffering=1, encoding="utf-8")
    tee = run_log_tee._Tee(io.StringIO(), handle)
    monkeypatch.setattr(sys, "stdout", tee)
    try:
        assert run_log_tee.append_log_note(log_path, "  record line") is True
    finally:
        tee.close()

    text = log_path.read_text(encoding="utf-8")
    assert text.count("record line") == 1, text
    assert run_log_tee.append_log_note(None, "no file") is False


# ---------------------------------------------------------------------------
# 4. The dtype FutureWarning (already remediated at 82d2d99c)
# ---------------------------------------------------------------------------
def test_the_price_history_merge_is_future_warning_clean():
    """An all-NA side must be settled before the concat, not warned about."""
    import odds_history as oh

    base = pd.DataFrame({
        "match_id": ["1", "2"],
        "date": ["2026-12-01", "2026-12-02"],
        "fetched_utc": ["2026-12-01T12:00:00Z", "2026-12-02T12:00:00Z"],
        "market_p_home": [0.55, 0.48],
        "extra_id": [17, 23],
    })
    new = pd.DataFrame({
        "match_id": ["3"],
        "date": ["2026-12-03"],
        "fetched_utc": ["2026-12-03T12:00:00Z"],
        "market_p_home": [0.51],
        "extra_id": [pd.NA],
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        merged, added, updated = oh.merge_keep_newest(base, new)

    assert (added, updated) == (1, 0)
    assert sorted(merged["match_id"]) == ["1", "2", "3"]
    # The id column that holds values on one side must not turn into a float.
    assert merged.loc[merged["match_id"] == "1", "extra_id"].iloc[0] == 17
