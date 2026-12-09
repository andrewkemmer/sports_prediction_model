"""Two-stage distillation: soft-target student plumbing + serving switch.

Pins the contract the pipeline depends on:
  * alpha=0 student reproduces the incumbent walk (zero plumbing drift);
  * soft targets in [0, 1] fit through _fit_member(soft=True);
  * a fitted student scores a slate with NO market input at all.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
import moneyline as ml

config = ml.config
folds = ml.folds_mod


def _frame(n=72, seed=73):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"game_id": [str(i) for i in range(n)],
                       "gameday": pd.date_range("2024-10-01", periods=n),
                       "season": 2024, "home_win": np.arange(n) % 2,
                       "home_team": np.where(np.arange(n) % 2, "ANA", "BOS"),
                       "away_team": np.where(np.arange(n) % 3, "BUF", "TOR")})
    for col in config.active_moneyline_feature_cols():
        df[col] = rng.normal(size=n)
    return df


def _small_params(monkeypatch):
    monkeypatch.setattr(config, "XGBOOST_PARAMS",
                        {**config.XGBOOST_PARAMS, "max_depth": 2,
                         "gamma": 0.0, "min_child_weight": 1,
                         "colsample_bytree": 1.0, "subsample": 1.0,
                         "n_estimators": 12})
    monkeypatch.setattr(config, "LIGHTGBM_PARAMS",
                        {**config.LIGHTGBM_PARAMS, "n_estimators": 12,
                         "min_child_samples": 2, "min_gain_to_split": 0.0,
                         "n_jobs": 1})


def test_alpha0_student_reproduces_incumbent_walk(monkeypatch):
    _small_params(monkeypatch)
    df = _frame(72 * 3)
    df["gameday"] = pd.date_range("2024-10-01", periods=72).repeat(3)
    fold_list = folds.make_folds(df)
    assert len(fold_list) >= 2

    incumbent = ml.walk_forward_oof(df, fold_list=fold_list)["oof"]
    student = ml.walk_forward_student(
        df, fold_list=fold_list, teacher_oof_by_game=None, alpha=0.0)["oof"]
    assert len(student) == len(incumbent)
    for name in config.ENSEMBLE_MEMBERS:
        np.testing.assert_allclose(
            student[f"p_{name}"].to_numpy(float),
            incumbent[f"p_{name}"].to_numpy(float), atol=1e-6,
            err_msg=f"member {name} drifted at alpha=0")
    np.testing.assert_allclose(student["p_ensemble"].to_numpy(float),
                               incumbent["p_ensemble"].to_numpy(float),
                               atol=1e-6)


def test_soft_targets_accepted(monkeypatch):
    _small_params(monkeypatch)
    df = _frame(48)
    rng = np.random.default_rng(7)
    soft = rng.uniform(0.05, 0.95, size=len(df))
    for name in config.ENSEMBLE_MEMBERS:
        entry = ml._fit_member(name, ml.member_matrix(name, df), soft,
                               fold=True, xgb_rounds=6, soft=True)
        assert entry.get("soft") is True
        p = ml._member_predict_proba(entry["model"], name,
                                     ml.member_matrix(name, df),
                                     entry["pre"], soft=True)
        assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        ml._fit_member("xgboost", ml.member_matrix("xgboost", df),
                       np.full(len(df), 1.5), fold=True, soft=True)


def test_student_serving_without_market_input(monkeypatch):
    _small_params(monkeypatch)
    df = _frame(64)
    df["y_student"] = np.where(df["home_win"] == 1, 0.9, 0.1)
    models, _ = ml.fit_final_models(df, xgb_best_rounds=[5],
                                    student_target_col="y_student")
    slate = df.iloc[:4].copy()
    for col in ("market_p_home", "market_logit"):
        slate[col] = np.nan
    p = ml.predict_slate(models, slate, dict(config.ENSEMBLE_WEIGHTS))
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()

