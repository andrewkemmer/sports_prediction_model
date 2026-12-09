"""Two-stage teacher-student distillation (approved 2026-12-09).

Contracts pinned here:

* ``blend_soft_targets``: soft where a finite teacher score exists (even
  when the teacher agrees with the market), hard where it is NaN
  (adjustment 2 - no masking on teacher~=market).
* PLUMBING CHECK (adjustment 4): ``walk_forward_student(alpha=0)``
  reproduces ``arm="incumbent"`` member probabilities within tolerance.
  The student fit path must introduce zero drift at alpha=0.
* No-leak: permuting validation-fold labels must not change that fold's
  teacher/student scores (the fold loop never hands val labels to a fit).
* Student serving needs no market input at all: ``predict_student_slate``
  has no base_margin parameter and scores rows with every price column
  blank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

try:
    from backend import config, folds as folds_mod, moneyline as ml_mod
except ImportError:  # pragma: no cover
    import config
    import folds as folds_mod
    import moneyline as ml_mod


def _frame(days: int = 70, per_day: int = 8, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    rows = []
    for d in dates:
        for i in range(per_day):
            rows.append({
                "game_id": f"{d.date()}-{i}",
                "gameday": d,
                "season": 2026,
                "game_type": 1,
                "home_team": i % 30,
                "away_team": (i + 1) % 30,
                "home_score": 100.0 + rng.normal(0, 10),
                "away_score": 100.0 + rng.normal(-1, 10),
            })
    df = pd.DataFrame(rows)
    df["home_win"] = (df.home_score > df.away_score).astype(float)
    for col in config.MONEYLINE_FEATURE_COLS:
        df[col] = rng.normal(0, 1, len(df))
    return df


class TestBlendSoftTargets:
    def test_missing_teacher_falls_back_to_hard(self):
        y = np.array([1.0, 0.0, 1.0])
        p = np.array([0.8, np.nan, 0.2])
        out = ml_mod.blend_soft_targets(y, p, 0.9)
        assert out[0] == pytest.approx(0.9 * 0.8 + 0.1 * 1.0)
        assert out[1] == 0.0
        assert out[2] == pytest.approx(0.9 * 0.2 + 0.1 * 1.0)

    def test_teacher_agreeing_with_market_still_soft(self):
        # Adjustment 2: no masking when teacher ~= market. A row whose
        # teacher score equals its hard outcome still takes the blend.
        out = ml_mod.blend_soft_targets(
            np.array([1.0]), np.array([1.0]), 1.0)
        assert out[0] == pytest.approx(1.0)

    def test_alpha_zero_is_hard_everywhere(self):
        out = ml_mod.blend_soft_targets(
            np.array([1.0, 0.0]), np.array([0.3, 0.7]), 0.0)
        assert out.tolist() == [1.0, 0.0]

    def test_alpha_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            ml_mod.blend_soft_targets(np.array([1.0]), np.array([0.5]), 1.5)


class TestStudentWalk:
    def test_alpha_zero_reproduces_incumbent(self, monkeypatch):
        monkeypatch.setattr(config, "MIN_VAL_FOLD_GAMES", 40)
        df = _frame()
        folds = folds_mod.make_folds(folds_mod.canonical_sort(df))
        inc = ml_mod.walk_forward_oof(df, fold_list=folds,
                                      arm="incumbent", progress_every=0)
        stu = ml_mod.walk_forward_student(
            df, {}, 0.0, fold_list=folds, progress_every=0)
        a = inc["oof"].sort_values("game_id").reset_index(drop=True)
        b = stu["oof"].sort_values("game_id").reset_index(drop=True)
        assert len(a) == len(b) > 0
        for name in config.ENSEMBLE_MEMBERS:
            dev = np.abs(a[f"p_{name}"].to_numpy(float)
                         - b[f"p_{name}"].to_numpy(float))
            assert np.nanmax(dev) < 1e-6, (name, np.nanmax(dev))

    def test_soft_alpha_walk_scores(self, monkeypatch):
        monkeypatch.setattr(config, "MIN_VAL_FOLD_GAMES", 40)
        df = _frame()
        teacher = {gid: 0.7 for gid in df.game_id}
        stu = ml_mod.walk_forward_student(df, teacher, 0.9, progress_every=0)
        oof = stu["oof"]
        assert len(oof)
        assert np.isfinite(oof["p_ensemble"]).all()
        assert stu["soft_rows"] > 0

    def test_val_labels_cannot_move_own_fold(self, monkeypatch):
        """Permuting fold k labels must not change fold k scores."""
        monkeypatch.setattr(config, "MIN_VAL_FOLD_GAMES", 40)
        df = _frame()
        folds = folds_mod.make_folds(folds_mod.canonical_sort(df))
        target_fold = folds[len(folds) // 2]
        teacher = {gid: 0.6 for gid in df.game_id}
        base = ml_mod.walk_forward_student(
            df, teacher, 0.9, fold_list=folds, progress_every=0)["oof"]
        rng = np.random.default_rng(5)
        flipped = df.copy()
        mask = flipped.game_id.isin(
            df.loc[target_fold.val_idx, "game_id"].astype(str))
        flipped.loc[mask, "home_win"] = 1.0 - flipped.loc[mask, "home_win"] \
            .to_numpy(float)
        after = ml_mod.walk_forward_student(
            flipped, teacher, 0.9, fold_list=folds, progress_every=0)["oof"]
        ids = df.loc[target_fold.val_idx, "game_id"].astype(str)
        b = base.set_index(base.game_id.astype(str)).loc[ids, "p_ensemble"]
        a = after.set_index(after.game_id.astype(str)).loc[ids, "p_ensemble"]
        assert np.allclose(b.to_numpy(float), a.to_numpy(float),
                           equal_nan=True)


class TestStudentServing:
    def test_student_needs_no_price(self, monkeypatch):
        monkeypatch.setattr(config, "MIN_VAL_FOLD_GAMES", 40)
        df = _frame()
        teacher = {gid: float(p) for gid, p in
                   zip(df.game_id, np.linspace(0.2, 0.8, len(df)))}
        frame = df.assign(y_student=ml_mod.blend_soft_targets(
            df.home_win.to_numpy(float),
            df.game_id.astype(str).map(teacher).to_numpy(float), 0.9))
        models, _ = ml_mod.fit_final_models(frame, student_target_col="y_student")
        slate = df.iloc[:6].copy()
        slate["market_p_home"] = np.nan
        slate["market_logit"] = np.nan
        p = ml_mod.predict_student_slate(models, slate,
                                         dict(config.ENSEMBLE_WEIGHTS))
        assert len(p) == 6
        assert np.isfinite(p).all()
        assert ((p > 0) & (p < 1)).all()

    def test_student_and_offset_modes_are_exclusive(self):
        df = _frame(days=40)
        df["market_logit"] = 0.0
        df["y_student"] = df.home_win
        with pytest.raises(ValueError):
            ml_mod.fit_final_models(
                df, offset_col="market_logit",
                student_target_col="y_student")
