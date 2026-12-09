"""Production NHL moneyline: XGBoost / LightGBM / elastic-net logistic
ensemble with expanding walk-forward OOF, MLB-parity rolling blend weights
(simplex-constrained SLSQP minimizing pooled OOF log-loss in LOGIT space,
re-earned after every fold from strictly-prior evidence; no floor, no cap —
a member may earn 0% or 100%), and favored-space Platt calibration fit ONLY
on valid OOF predictions.

The ensemble is deliberately IDENTICAL to MLB's (same members, same tuned
params, same blending, same calibration contract). Determinism: explicit
seeds on every member; preprocessing (median imputation + scaling for
linear members) is fit on training data only.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

try:
    from backend import config
    from backend import folds as folds_mod
    from backend import features as feat_mod
except ImportError:
    import config
    import folds as folds_mod
    import features as feat_mod

logger = logging.getLogger(__name__)

CLIP = 1e-7


# ---------------------------------------------------------------------------
# Preprocessing — fit on training data only
# ---------------------------------------------------------------------------
class TrainFoldPreprocessor:
    """Train-median imputation + standard scaling for the linear member.

    Fit strictly on the training fold; the same fitted transform is applied
    to validation and serving frames. Trees consume NaN natively and get the
    raw matrix (no imputation, no scaling).
    """

    def __init__(self) -> None:
        self.medians: pd.Series | None = None
        self.means: pd.Series | None = None
        self.stds: pd.Series | None = None

    def fit(self, X: pd.DataFrame) -> "TrainFoldPreprocessor":
        self.medians = X.median(numeric_only=True)
        self.means = X.mean(numeric_only=True)
        self.stds = X.std(numeric_only=True).replace(0.0, 1.0)
        # Documented missing-value policy: train-median imputation; a column
        # with NO training observations imputes to 0.0 deterministically —
        # never a fabricated signal, just neutral.
        self.medians = self.medians.fillna(0.0)
        self.means = self.means.fillna(0.0)
        self.stds = self.stds.fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X.astype(float)
        Xf = Xf.fillna(self.medians)
        Xf = (Xf - self.means) / self.stds
        return Xf.to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Members
# ---------------------------------------------------------------------------
# CAUSAL FOLD ROUNDS (ported from MLB's 2026-09-30 PIT remediation):
# each fold's early-stopped probe is a MEASUREMENT ONLY — its best_iteration
# enters this list and informs STRICTLY LATER folds. The SHIPPED fold model
# is refit without any eval_set at the median of PRIOR folds' measurements,
# so the window that gets scored never selects the model that scores it.
# 2a9554b measured the alternative on MLB's exact geometry: rounds selected
# on the scored window flattered the OOF by ~0.011 logloss / ~0.04 AUC.
_LAST_XGB_BEST_ROUNDS: list[int] = []


def causal_xgb_rounds(prior_bests: list[int]) -> int:
    """Shipped round count for a fold from PRIOR measurements only.

    Median of the given best-iteration list (even length: integer average
    of the two central values); falls back to the config priors when no
    measurements exist. Pure function so the tests pin the selection rule.
    """
    if not prior_bests:
        return config.XGBOOST_FOLD0_ROUNDS
    s = sorted(int(b) for b in prior_bests if b and int(b) > 0)
    if not s:
        return config.XGBOOST_REFIT_ROUNDS
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) // 2


def _make_member(name: str, fold: bool = False,
                 n_estimators: int | None = None,
                 causal: bool = False, soft: bool = False):
    """Construct one configured member, optionally with MLB fold settings.

    Fold XGBoost receives the same generous round ceiling and early-stopping
    window as MLB. The fit-only production refit deliberately uses the base
    parameter set and therefore has no validation dependency.

    ``n_estimators`` overrides the xgboost round budget (the causal fold
    refit ships the prior-folds' median of measured rounds instead of the
    2000-round early-stop ceiling); ``causal=True`` drops
    early_stopping_rounds entirely — the shipped fold model is a FIXED-budget
    fit with no eval_set dependency, so it cannot be steered by its own
    validation window.
    """
    if soft and name == "xgboost":
        # Distillation student: same tuned geometry as the classifier, on a
        # regressor with a binary-logistic objective so continuous targets
        # in [0, 1] are proper soft BCE. eval_metric is dropped (no eval set
        # is ever passed) and early stopping is removed (causal protocol:
        # the round budget is fixed from prior folds, as for arm A).
        from xgboost import XGBRegressor
        params = dict(config.XGBOOST_PARAMS)
        params.pop("eval_metric", None)
        params.pop("early_stopping_rounds", None)
        params["objective"] = "binary:logistic"
        if fold:
            params["n_estimators"] = (config.XGBOOST_FOLD_ROUNDS
                                      if n_estimators is None
                                      else int(n_estimators))
        elif n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        return XGBRegressor(**params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        params = dict(config.XGBOOST_PARAMS)
        if fold:
            params["n_estimators"] = (config.XGBOOST_FOLD_ROUNDS
                                      if n_estimators is None
                                      else int(n_estimators))
            if causal:
                params.pop("early_stopping_rounds", None)
            else:
                params["early_stopping_rounds"] = config.XGBOOST_EARLY_STOP
        elif n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        return XGBClassifier(**params)
    if soft and name == "lightgbm":
        from lightgbm import LGBMRegressor
        params = dict(config.LIGHTGBM_PARAMS)
        params["objective"] = "binary"
        return LGBMRegressor(**params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**config.LIGHTGBM_PARAMS)
    if name == "elasticnet":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**config.ELASTICNET_PARAMS)
    raise KeyError(f"unknown ensemble member {name!r}")


LINEAR_MEMBERS = {"elasticnet"}


def member_matrix(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """The feature matrix a member consumes (model-family representation)."""
    return feat_mod.linear_view(df) if name in LINEAR_MEMBERS else feat_mod.tree_view(df)


def member_matrix_ndarray(name: str, df: pd.DataFrame,
                          pre: "TrainFoldPreprocessor | None" = None) -> np.ndarray:
    """The member's matrix as a plain ndarray (explainers, diagnostics).

    Tree members: the named tree_view frame (which carries the categorical
    team-ID pair) passed through member_fit_input unchanged. Linear members:
    the fitted preprocessor's imputed+scaled ndarray — callers MUST pass the
    member's own ``pre``.
    """
    return np.asarray(member_fit_input(name, member_matrix(name, df), pre))


def member_fit_input(name: str, X_raw: pd.DataFrame,
                     pre: "TrainFoldPreprocessor | None"):
    """The ONE authoritative representation handed to member.fit().

    Representation contract (mirrors MLB's model-specific routing):
      * linear members -> the fitted preprocessor's ndarray (imputed+scaled)
      * tree members   -> the NAMED tree-view DataFrame, feature names
        preserved (sklearn/LightGBM feature-name warnings are avoided by
        pinning the named frame at BOTH fit and predict).
    fit and predict MUST go through this pair of helpers — never convert to
    a raw ndarray at one site only.
    """
    if name in LINEAR_MEMBERS:
        return pre.transform(X_raw)
    if name == "xgboost":
        # enable_categorical alone does not turn integer IDs into categories.
        # Pin the vocabulary from configuration, not the observed fold, so
        # validation/slate-only clubs and UNK have identical codes everywhere.
        X = X_raw.copy()
        vocabulary = sorted(set(config.NHL_TEAM_ID.values()) | {config.UNK_TEAM_ID})
        for col in config.TREE_CATEGORICAL_COLS:
            if col in X:
                values = pd.to_numeric(X[col], errors="coerce")
                values = values.where(values.isin(vocabulary), config.UNK_TEAM_ID)
                X[col] = pd.Categorical(values, categories=vocabulary)
        return X
    return X_raw


class _OffsetLinear:
    """Logistic member whose market logit enters with a FIXED coefficient.

    sklearn's LogisticRegression has no offset hook, so a linear member
    cannot start from the de-vigged price the way xgboost (``base_margin``)
    and lightgbm (``init_score``) can. Appending the logit as a column gives
    it a FREE coefficient — on the real folds that coefficient settled at
    0.43, silently discounting the price to under half its strength. This
    holds the offset at 1.0 and learns only the residual: the same contract
    the trees are fitted under.
    """

    def __init__(self, coef: np.ndarray, intercept: float):
        self.coef_ = np.asarray(coef, dtype=float)
        self.intercept_ = float(intercept)

    def decision(self, X, base_margin) -> np.ndarray:
        return (self.intercept_ + np.asarray(base_margin, dtype=float)
                + np.asarray(X, dtype=float) @ self.coef_)

    def predict_proba(self, X, base_margin) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.decision(X, base_margin)))
        return np.column_stack([1.0 - p, p])


def _fit_offset_linear(X, y, base_margin, *,
                       max_iter: int = 8000,
                       tol: float = 1e-9) -> _OffsetLinear:
    """FISTA on sklearn's elasticnet logistic objective with a fixed offset.

    Objective: mean log-loss at ``offset + b0 + X @ beta`` plus
    ``(l1_ratio/(C*n)) * |beta|_1 + 0.5*((1-l1_ratio)/(C*n)) * |beta|_2^2``,
    with an UNPENALISED intercept — the penalty sklearn applies for
    ``LogisticRegression(penalty='elasticnet', C=..., l1_ratio=...)``.
    Validated against sklearn at offset = 0: pooled log-loss agrees to
    ~2e-4 and the intercept to ~4e-4. Deterministic — no seed, no threads,
    so every fold reproduces bit-identically across machines.
    """
    params = config.ELASTICNET_PARAMS
    C = float(params.get("C", 1.0))
    rho = float(params.get("l1_ratio", 0.5))
    Z = np.asarray(X, dtype=float)
    off = np.asarray(base_margin, dtype=float)
    yv = np.asarray(y, dtype=float)
    n, p = Z.shape
    lam1 = rho / (C * n)
    lam2 = 0.5 * (1.0 - rho) / (C * n)
    beta = np.zeros(p)
    b0 = 0.0
    beta_z, b0_z = beta.copy(), b0
    momentum = 1.0
    lip = 0.25 * np.linalg.norm(Z, 2) ** 2 / n + lam2
    step = 1.0 / lip if lip > 0 else 1.0
    for _ in range(max_iter):
        pr = 1.0 / (1.0 + np.exp(-(off + b0_z + Z @ beta_z)))
        resid = pr - yv
        grad = Z.T @ resid / n + lam2 * beta_z
        grad0 = float(resid.mean())
        nxt = beta_z - step * grad
        nxt = np.sign(nxt) * np.maximum(np.abs(nxt) - step * lam1, 0.0)
        nxt0 = b0_z - step * grad0
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum))
        beta_new = nxt + ((momentum - 1.0) / t_next) * (nxt - beta_z)
        b0_new = nxt0 + ((momentum - 1.0) / t_next) * (nxt0 - b0_z)
        converged = max(float(np.max(np.abs(nxt - beta))),
                        abs(nxt0 - b0)) < tol
        beta, b0 = nxt, nxt0
        beta_z, b0_z = beta_new, b0_new
        momentum = t_next
        if converged:
            break
    return _OffsetLinear(beta, b0)


def _student_predict(model, name: str, X_raw: pd.DataFrame,
                     pre: "TrainFoldPreprocessor | None") -> np.ndarray:
    """Distillation-student member probabilities.

    Tree students are regressors trained on soft targets in [0, 1], so
    ``predict`` returns the probability directly; the elastic-net student
    is the fixed-offset FISTA solver at offset 0 (identical maths to the
    offset arm, with the market term zeroed). Values clip to the same band
    every other member uses.
    """
    X = member_fit_input(name, X_raw, pre)
    if isinstance(model, _OffsetLinear):
        p = model.predict_proba(X, np.zeros(len(X)))[:, 1]
    elif hasattr(model, "predict_proba"):
        # Hard-target student linear member (sklearn): same fit contract
        # as arm A, so predict_proba is the probability.
        p = model.predict_proba(X)[:, 1]
    else:
        p = np.asarray(model.predict(X), dtype=float)
    return np.clip(p, CLIP, 1.0 - CLIP)


def _fit_student_member(name: str, X_raw: pd.DataFrame, y: np.ndarray, *,
                        fold: bool,
                        xgb_rounds: int | None = None) -> dict:
    """Fit one distillation-student member on soft targets in [0, 1].

    Trees are binary-logistic regressors on the production member matrix
    and parameter blocks. The elastic-net student uses the fixed-offset
    FISTA solver at offset 0 (_fit_offset_linear already consumes float
    targets: its gradient is ``p - y``). The returned entry carries
    ``soft=True`` so predict paths route through ``_student_predict``
    instead of ``predict_proba``.
    """
    yv = np.asarray(y, dtype=float)
    if yv.ndim != 1 or len(yv) != len(X_raw) or not np.isfinite(yv).all() \
            or yv.min() < 0.0 or yv.max() > 1.0:
        raise ValueError("student targets must be finite values in [0, 1]")
    pre = TrainFoldPreprocessor().fit(X_raw) if name in LINEAR_MEMBERS else None
    X = member_fit_input(name, X_raw, pre)
    if name in LINEAR_MEMBERS:
        # Soft targets (any value strictly inside (0, 1)) must go through
        # the FISTA solver: sklearn LogisticRegression rejects them. Hard
        # 0/1 targets route to the production sklearn fit so alpha=0
        # reproduces arm A bit-for-bit (the plumbing assertion). The two
        # solvers agree to ~2e-4 logloss (see _fit_offset_linear), so the
        # switch introduces no drift beyond solver tolerance.
        if np.all((yv == 0.0) | (yv == 1.0)):
            model = _make_member(name, fold=fold, soft=True)
            model.fit(X, yv.astype(int))
            return {"model": model, "pre": pre, "soft": True}
        return {"model": _fit_offset_linear(X, yv, np.zeros(len(X))),
                "pre": pre, "soft": True}
    model = _make_member(name, fold=fold,
                         n_estimators=xgb_rounds if name == "xgboost" else None,
                         causal=name == "xgboost", soft=True)
    kwargs = ({"verbose": False} if name == "xgboost" else
              {"categorical_feature": list(config.TREE_CATEGORICAL_COLS)}
              if name == "lightgbm" else {})
    model.fit(X, yv, **kwargs)
    if name == "xgboost" and hasattr(model, "get_booster"):
        booster = model.get_booster()
        types = dict(zip(booster.feature_names, booster.feature_types))
        for col in config.TREE_CATEGORICAL_COLS:
            if types.get(col) != "c":
                raise ValueError(f"XGBoost must fit {col} as categorical")
    return {"model": model, "pre": pre, "soft": True}


def _fit_member(name: str, X_raw: pd.DataFrame, y: np.ndarray, *,
                fold: bool, xgb_rounds: int | None = None,
                base_margin: np.ndarray | None = None,
                soft: bool = False) -> dict:
    """Shared scored-fold/final fit; neither may depend on its scored window.

    ``base_margin`` (market offset, 2026-11-15) starts the model from the
    de-vigged price in logit space: prediction = sigmoid(margin + trees).
    The trees therefore learn the RESIDUAL to the market rather than
    re-deriving it. Trees consume it natively (xgboost base_margin,
    lightgbm init_score); the linear member has no sklearn offset hook, so
    it is fitted by ``_fit_offset_linear`` with the logit held at a fixed
    coefficient of 1.0 — the same residual contract, not a free feature.
    """
    pre = TrainFoldPreprocessor().fit(X_raw) if name in LINEAR_MEMBERS else None
    X = member_fit_input(name, X_raw, pre)
    if soft:
        return _fit_student_member(name, X_raw, y, fold=fold,
                                   xgb_rounds=xgb_rounds)
    if base_margin is not None and name in LINEAR_MEMBERS:
        # Arm 3 (2026-11-15): a TRUE offset. The market logit is held at a
        # coefficient of 1.0 and only the residual is learned, matching the
        # contract xgboost/lightgbm are fitted under. The previous
        # column_stack handed the logit a free coefficient, which earned
        # 0.43 on the real folds — a silent discount on the price.
        return {"model": _fit_offset_linear(X, y, base_margin), "pre": pre}
    model = _make_member(name, fold=fold,
                         n_estimators=xgb_rounds if name == "xgboost" else None,
                         causal=name == "xgboost")
    kwargs = ({"verbose": False} if name == "xgboost" else
              {"categorical_feature": list(config.TREE_CATEGORICAL_COLS)}
              if name == "lightgbm" else {})
    if base_margin is not None:
        if name == "xgboost":
            kwargs["base_margin"] = np.asarray(base_margin, dtype=float)
        elif name == "lightgbm":
            kwargs["init_score"] = np.asarray(base_margin, dtype=float)
    model.fit(X, y, **kwargs)
    # Check actual booster semantics, not just the constructor flag. Test
    # doubles without a booster still exercise the shared fit interface.
    if name == "xgboost" and hasattr(model, "get_booster"):
        booster = model.get_booster()
        types = dict(zip(booster.feature_names, booster.feature_types))
        for col in config.TREE_CATEGORICAL_COLS:
            if types.get(col) != "c":
                raise ValueError(f"XGBoost must fit {col} as categorical")
    return {"model": model, "pre": pre}


def _member_predict_proba(model, name: str, X_raw: pd.DataFrame,
                          pre: TrainFoldPreprocessor | None,
                          base_margin: np.ndarray | None = None,
                          soft: bool = False) -> np.ndarray:
    """Member probabilities; ``base_margin`` must match the fit convention.

    ``soft=True`` (distillation student) routes regressor members through
    ``_student_predict``: ``predict`` is the probability, there is no
    ``predict_proba`` and never an offset.
    """
    if soft:
        return _student_predict(model, name, X_raw, pre)
    X = member_fit_input(name, X_raw, pre)
    if isinstance(model, _OffsetLinear):
        if base_margin is None:
            raise ValueError(
                "offset linear member: base_margin is required at predict "
                "time — the fit was offset by the market logit")
        p = model.predict_proba(X, np.asarray(base_margin, dtype=float))[:, 1]
    elif base_margin is not None and name == "xgboost":
        p = model.predict_proba(X, base_margin=np.asarray(base_margin,
                                                          dtype=float))[:, 1]
    elif base_margin is not None and name == "lightgbm":
        # LGBMClassifier.predict_proba has no init_score hook; take the raw
        # score and add the offset in logit space ourselves.
        raw = np.asarray(model.predict(X, raw_score=True), dtype=float)
        p = 1.0 / (1.0 + np.exp(-(raw + np.asarray(base_margin, dtype=float))))
    else:
        p = model.predict_proba(X)[:, 1]
    return np.clip(p, CLIP, 1.0 - CLIP)


# ---------------------------------------------------------------------------
# Walk-forward OOF
# ---------------------------------------------------------------------------
def walk_forward_oof(game_df: pd.DataFrame,
                     date_col: str = "gameday",
                     progress_every: int = 25,
                     fold_list: list | None = None,
                     offset_col: str | None = None,
                     student_targets=None,
                     student_alpha: float | None = None) -> dict:
    """Expanding walk-forward OOF for every ensemble member + the ensemble.

    Rolling per-fold blend weighting (MLB structural parity): fold 0 blends
    on the static ENSEMBLE_WEIGHTS priors (1/3 each); after each fold the
    blend weights are re-earned by minimizing pooled OOF log-loss over the
    accumulated prior+current fold member predictions (LOGIT space,
    simplex-constrained SLSQP, no floor/cap), so the NEXT fold's blend is
    weighted by evidence strictly before it (causal — never sees what it
    scores). The final rolling update — the optimum over the whole
    walk-forward population — is the returned/shipped weight and feeds
    serving and the dashboard.

    Returns a dict with:
      oof: DataFrame (game_id, gameday, fold_id, per-member p_home, ensemble)
      member_weights: last rolling optimized blend weights
      fold_table: per-fold diagnostics
    """
    df = folds_mod.canonical_sort(game_df, date_col)
    fold_list = fold_list if fold_list is not None else folds_mod.make_folds(df, date_col=date_col)

    # Market offset (2026-11-15, arm E): when ``offset_col`` is supplied the
    # SAME folds are walked a second time with each member fitted from the
    # de-vigged price as its baseline, producing p_<member>_off and
    # p_ensemble_off alongside the ordinary arm. Arm A is untouched: the
    # offset block never feeds the blend weights, the grading mask, or any
    # p_<member> column, so A's numbers are bit-identical with or without it.
    _off_all = None
    if offset_col and offset_col in df.columns:
        _off_all = pd.to_numeric(df[offset_col], errors="coerce").to_numpy(dtype=float)
        logger.info("market offset: %d/%d rows priced (%.1f%%)",
                    int(np.isfinite(_off_all).sum()), len(_off_all),
                    100.0 * np.isfinite(_off_all).mean())

    oof_parts: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    prior_weights = dict(config.ENSEMBLE_WEIGHTS)
    oof_members: dict[str, list[float]] = {n: [] for n in config.ENSEMBLE_MEMBERS}
    oof_y: list[float] = []
    _last_weights: dict[str, float] = dict(prior_weights)
    # Arm 3 (2026-11-15): the offset members earn their OWN causal weights.
    # Arm E reused arm A's weights, which confounded "does the offset help?"
    # with "is the blend misallocated?" — the offset members rank
    # differently in the OOF member table, so A's allocation under-weights
    # whatever the offset arm is actually best at. Same optimizer, same
    # simplex, same logit space, same one-fold lag; only the inputs differ.
    oof_members_off: dict[str, list[float]] = {n: []
                                              for n in config.ENSEMBLE_MEMBERS}
    oof_y_off: list[float] = []
    _last_weights_off: dict[str, float] = dict(prior_weights)
    # Reset the causal fold-rounds ledger so repeated walks in one process
    # (tests, dashboards, retunes) never carry measurements across runs.
    _LAST_XGB_BEST_ROUNDS.clear()

    n_folds = len(fold_list)
    # Cadence and the final-fold guarantee live in folds.progress_checkpoints:
    # a fixed 25-fold cadence prints only "25/46" on a 46-fold run (50 never
    # arrives) and never says "done", which is what made the 2026-09-25 RFE
    # sweep print the same line 121 times over ~24 minutes.
    announce = set(folds_mod.progress_checkpoints(n_folds, progress_every))

    for fold in fold_list:
        train = df.loc[fold.train_idx]
        val = df.loc[fold.val_idx]
        y_train = train["home_win"].astype(int).to_numpy()

        member_p: dict[str, np.ndarray] = {}
        y_val = val["home_win"].astype(int).to_numpy()
        fold_xgb_rounds = causal_xgb_rounds(_LAST_XGB_BEST_ROUNDS)
        for name in config.ENSEMBLE_MEMBERS:
            X_tr_raw = member_matrix(name, train)
            X_va_raw = member_matrix(name, val)
            refit_rounds: int | None = None
            if name == "xgboost":
                refit_rounds = fold_xgb_rounds
            try:
                entry = _fit_member(name, X_tr_raw, y_train, fold=True,
                                    xgb_rounds=refit_rounds)
                model, pre = entry["model"], entry["pre"]
                X_tr = member_fit_input(name, X_tr_raw, pre)
                X_va = member_fit_input(name, X_va_raw, pre)
                if name == "xgboost":
                    # The early-stopped probe runs AFTER the shipped fit and
                    # is a MEASUREMENT ONLY: its best_iteration enters the
                    # causal list and informs strictly LATER folds (never
                    # this one). The probe is never scored.
                    probe = _make_member(name, fold=True)
                    probe.fit(X_tr, y_train, eval_set=[(X_va, y_val)],
                              verbose=False)
                    # Missing best_iteration (a stubbed probe) is NOT a
                    # measurement: 0+1 would fabricate a 1-round fold and
                    # poison every later fold's median.
                    _best = getattr(probe, "best_iteration", None)
                    if _best is not None and int(_best) >= 0:
                        _LAST_XGB_BEST_ROUNDS.append(int(_best) + 1)
                    del probe
                member_p[name] = _member_predict_proba(model, name, X_va_raw, pre)
            except Exception as exc:  # noqa: BLE001
                logger.warning("fold %s member %s failed: %s",
                               fold.fold_id, name, exc)
                member_p[name] = None

        # --- OFFSET ARM (market as base_margin) ---------------------------
        # Fitted on the priced subset only: a row with no usable TAB quote
        # cannot carry an offset, and imputing one (50% or the prior) would
        # inject a fabricated prior exactly where the market is unknown.
        member_p_off: dict[str, np.ndarray | None] = {}
        if _off_all is not None:
            bm_tr = _off_all[fold.train_idx]
            bm_va = _off_all[fold.val_idx]
            ok_tr = np.isfinite(bm_tr)
            ok_va = np.isfinite(bm_va)
            train_ok = train.iloc[np.where(ok_tr)[0]]
            val_ok = val.iloc[np.where(ok_va)[0]]
            for name in config.ENSEMBLE_MEMBERS:
                if not ok_tr.any() or not ok_va.any():
                    member_p_off[name] = None
                    continue
                try:
                    entry = _fit_member(
                        name, member_matrix(name, train_ok),
                        y_train[ok_tr], fold=True,
                        xgb_rounds=(fold_xgb_rounds if name == "xgboost" else None),
                        base_margin=bm_tr[ok_tr])
                    pv = np.full(len(val), np.nan)
                    pv[ok_va] = _member_predict_proba(
                        entry["model"], name, member_matrix(name, val_ok),
                        entry["pre"], base_margin=bm_va[ok_va])
                    member_p_off[name] = pv
                except Exception as exc:  # noqa: BLE001
                    logger.warning("fold %s member %s (offset) failed: %s",
                                   fold.fold_id, name, exc)
                    member_p_off[name] = None

        # --- WHICH ROWS MAY GRADE THE MODEL -------------------------------
        # Policy (2026-10-03): only regular-season rows from windows at or
        # above MIN_VAL_FOLD_GAMES feed the blend optimizer. Postseason and
        # provisional (under-gate) windows are still FIT and still SCORED --
        # they land in ``oof`` and therefore in ``*_predictions_history`` --
        # but they are never evidence FOR the model, only evidence ABOUT it.
        # NHL retained every window on 2026-09-30; this makes that retention
        # explicit. The objective is pooled per GAME, not equal per fold;
        # this is a population policy, not a correction for fold weighting.
        if "game_type" in val:
            is_post = folds_mod.postseason_flag(val["game_type"]).to_numpy()
        elif "is_playoffs" in val:
            is_post = (pd.to_numeric(val["is_playoffs"], errors="coerce")
                       .fillna(0).gt(0.5).to_numpy())
        else:
            is_post = np.zeros(len(val), dtype=bool)
        fold_provisional = bool(getattr(fold, "provisional", False))
        grades = (np.zeros(len(val), dtype=bool) if fold_provisional
                  else ~is_post)

        rows = pd.DataFrame({
            "game_id": val["game_id"].to_numpy(),
            "gameday": pd.to_datetime(val[date_col]).to_numpy(),
            "season": val["season"].to_numpy(),
            "fold_id": fold.fold_id,
            "home_win": val["home_win"].astype(float).to_numpy(),
        })
        rows["is_playoffs"] = is_post.astype(float)
        rows["season_type"] = getattr(fold, "season_type", "regular")
        rows["provisional"] = fold_provisional
        rows["grades_pooled"] = grades
        for name in config.ENSEMBLE_MEMBERS:
            p = member_p.get(name)
            # A failed member is recorded as an all-NaN float column, never
            # as None (an object-dtype None column poisons the numeric
            # consumers that read it).
            rows[f"p_{name}"] = (np.asarray(p, dtype=float) if p is not None
                                 else np.full(len(val), np.nan))
        # Blend this fold using only information earned before this fold
        # (fold 0 rides the static 1/3 priors).
        fold_weights = dict(_last_weights)
        rows["p_ensemble"] = _blend(rows, fold_weights)
        for name in config.ENSEMBLE_MEMBERS:
            rows[f"weight_{name}"] = fold_weights.get(name, 0.0)
        fold_weights_off = dict(_last_weights_off)
        if _off_all is not None:
            # Arm E keeps THIS fold's arm-A weights, so the only difference
            # between E and A is the training baseline — the original, clean
            # structural comparison. Arm 3 scores the same members under
            # weights earned causally on the offset members themselves.
            for name in config.ENSEMBLE_MEMBERS:
                p = member_p_off.get(name)
                rows[f"p_{name}_off"] = (np.asarray(p, dtype=float) if p is not None
                                         else np.full(len(val), np.nan))
            _off_mat = rows[[f"p_{n}_off"
                             for n in config.ENSEMBLE_MEMBERS]].to_numpy(dtype=float)
            rows["p_ensemble_off"] = _logit_blend_matrix(
                _off_mat, np.array([fold_weights.get(n, 0.0)
                                    for n in config.ENSEMBLE_MEMBERS]))
            rows["p_ensemble_off_earned"] = _logit_blend_matrix(
                _off_mat, np.array([fold_weights_off.get(n, 0.0)
                                    for n in config.ENSEMBLE_MEMBERS]))
        # Only after scoring the fold may its outcomes enter the weight
        # window: accumulate this fold's GRADING member predictions, then
        # re-earn the blend weights for the NEXT fold (causal walk-forward
        # weighting contract). Non-grading rows are excluded here and only
        # here -- they are still in ``rows``, so they are scored and shipped.
        for name in config.ENSEMBLE_MEMBERS:
            p_member = member_p.get(name)
            if p_member is not None and len(p_member):
                oof_members[name].extend(
                    np.asarray(p_member, dtype=float)[grades].tolist())
        oof_y.extend(rows["home_win"].astype(float).to_numpy()[grades].tolist())
        rolling = compute_adaptive_weights(oof_members, np.asarray(oof_y, dtype=float))
        if rolling:
            _last_weights = rolling
        if _off_all is not None:
            # An unpriced row has no offset prediction at all, so only
            # priced grading rows may evidence an offset weight — imputing
            # a baseline here would earn weights from fabricated inputs.
            _off_now = rows[[f"p_{n}_off"
                             for n in config.ENSEMBLE_MEMBERS]].to_numpy(dtype=float)
            _off_ok = grades & np.isfinite(_off_now).all(axis=1)
            for _i, _name in enumerate(config.ENSEMBLE_MEMBERS):
                oof_members_off[_name].extend(_off_now[_off_ok, _i].tolist())
            oof_y_off.extend(
                rows["home_win"].astype(float).to_numpy()[_off_ok].tolist())
            rolling_off = compute_adaptive_weights(
                oof_members_off, np.asarray(oof_y_off, dtype=float))
            if rolling_off:
                _last_weights_off = rolling_off

        fold_rows.append({
            "fold_id": fold.fold_id,
            "val_start": str(fold.val_start.date()),
            "val_end": str(fold.val_end.date()),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "season_type": getattr(fold, "season_type", "regular"),
            "provisional": fold_provisional,
            "n_grading": int(grades.sum()),
            "xgb_rounds": fold_xgb_rounds,
            **{f"weight_{name}": fold_weights.get(name, 0.0)
               for name in config.ENSEMBLE_MEMBERS},
            **{f"weight_off_{name}": fold_weights_off.get(name, 0.0)
               for name in config.ENSEMBLE_MEMBERS},
        })
        oof_parts.append(rows)
        if (fold.fold_id + 1) in announce:
            logger.info("moneyline OOF fold %d/%d", fold.fold_id + 1, n_folds)

    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()

    # Weight-earning evidence (2026-09-29 19:56 post-adoption review): the    # weights line alone cannot explain a zero. Log the pooled per-member
    # loglosses the SLSQP takeover rule compares, the rolling-blend pooled
    # logloss, and the causal fold-round budgets this walk measured — then
    # flag any zero-weight member loudly. Background: on a NEW machine,
    # xgboost re-buckets histograms in thread-order-dependent float
    # summation, so the tree member's OOF (and therefore its earned weight)
    # is machine-sensitive — lightgbm/elasticnet reproduce bit-identically,
    # xgboost does not (local 0.5942 AUC vs 0.5836 on the 19:56 run). The
    # 0% corner was the optimizer correctly reading THAT machine's honest
    # evidence; these lines make every future corner auditable from the
    # log alone instead of surprising anyone. (2026-09-29 refinement: the
    # nthread=1 pin removed the within-environment thread noise; lgbm and
    # elasticnet then reproduced bit-identically across machines AND library
    # versions, while xgb still tracks its build — Kaggle 3.2.0 ll=0.67625
    # vs local 3.4.0 ll=0.67382 on the identical frame. Weights are earned
    # where the model serves, so serving numbers stay honest either way.)
    # The logged pooled loglosses are the GRADING population's -- the rows
    # the optimizer actually saw. Reporting them over every scored row would
    # describe evidence the weights were never earned from.
    _grade = (oof[oof["grades_pooled"].astype(bool)]
              if len(oof) and "grades_pooled" in oof else oof)
    if len(oof) and "is_playoffs" in oof:
        season_split = {
            "regular_rows": int((~oof["is_playoffs"].astype(bool)).sum()),
            "postseason_rows": int(oof["is_playoffs"].astype(bool).sum()),
            "provisional_rows": int(oof["provisional"].astype(bool).sum()),
            "grading_rows": int(oof["grades_pooled"].astype(bool).sum()),
        }
    else:
        season_split = {"regular_rows": len(oof), "postseason_rows": 0,
                        "provisional_rows": 0, "grading_rows": len(oof)}
    _y_all = _grade["home_win"].to_numpy(dtype=float)
    _member_ll: dict[str, float] = {}
    for _m in config.ENSEMBLE_MEMBERS:
        _p = _grade[f"p_{_m}"].to_numpy(dtype=float)
        _ok = ~np.isnan(_p)
        if not _ok.any():
            _member_ll[_m] = float("nan")
            continue
        _pc = np.clip(_p[_ok], 1e-9, 1 - 1e-9)
        _yc = _y_all[_ok]
        _member_ll[_m] = float(-np.mean(
            _yc * np.log(_pc) + (1 - _yc) * np.log(1 - _pc)))
    _pe = _grade["p_ensemble"].to_numpy(dtype=float)
    _ok_e = ~np.isnan(_pe)
    _blend_ll = float("nan")
    if _ok_e.any():
        _pc = np.clip(_pe[_ok_e], 1e-9, 1 - 1e-9)
        _yc = _y_all[_ok_e]
        _blend_ll = float(-np.mean(
            _yc * np.log(_pc) + (1 - _yc) * np.log(1 - _pc)))
    _budgets = list(_LAST_XGB_BEST_ROUNDS)
    _budget_note = (
        f"median {sorted(_budgets)[len(_budgets) // 2]} over "
        f"{len(_budgets)} fold(s), range {min(_budgets)}-{max(_budgets)}"
        if _budgets else
        f"none recorded (fold-0 prior {config.XGBOOST_FOLD0_ROUNDS} only)")
    logger.info(
        "moneyline member OOF (weight-earning evidence): %s | "
        "rolling-blend pooled logloss %.5f | xgb causal fold budgets: %s",
        ", ".join(f"{m} ll={_member_ll[m]:.5f}"
                  for m in config.ENSEMBLE_MEMBERS),
        _blend_ll, _budget_note)
    for _m in config.ENSEMBLE_MEMBERS:
        if _last_weights.get(_m, 0.0) > 0.0:
            continue
        _others = [v for k, v in _member_ll.items()
                   if k != _m and np.isfinite(v)]
        _best_other = min(_others) if _others else float("nan")
        logger.warning(
            "moneyline blend: %s earned 0.000 weight (member pooled "
            "logloss %.5f vs best other %.5f) — no simplex blend of the "
            "members beats dropping it on this machine's OOF; the evidence "
            "lines above are the audit trail",
            _m, _member_ll.get(_m, float("nan")), _best_other)

    logger.info("moneyline OOF complete: %d fold(s), %d scored row(s), "
                "%d grading / %d postseason / %d provisional, "
                "final weights %s", n_folds, len(oof),
                season_split["grading_rows"], season_split["postseason_rows"],
                season_split["provisional_rows"],
                ", ".join(f"{k}={v:.3f}" for k, v in sorted(_last_weights.items())))

    # The last rolling update is the full-population optimum — the shipped
    # weight for serving and the dashboard.
    weights = dict(_last_weights)
    offset_weights = dict(_last_weights_off)
    # Headline/backtest/calibration inputs stay causal. The final all-prior
    # serving weights are valid for FUTURE games, not an OOF meta-learner on
    # their own fitting outcomes. Preserve their replay only as a diagnostic.
    if len(oof):
        oof["p_ensemble_causal"] = oof["p_ensemble"].to_numpy(float).copy()
        oof["p_ensemble_retrospective"] = _blend(oof, weights)
        logger.info(
            "Published blend: %d OOF rows retain strictly-prior fold weights "
            "— headline metrics grade the causal rolling blend; final serving "
            "weights %s replay only in p_ensemble_retrospective (not OOF)",
            len(oof), {k: f"{v:.1%}" for k, v in sorted(weights.items())})
    best_rounds = list(_LAST_XGB_BEST_ROUNDS)
    # Distillation (Stage 2): a SECOND causal walk trains the standalone
    # student on teacher-softened targets. Its OOF rides along under
    # ``student`` so the pipeline can grade it against hard outcomes on the
    # same folds. The main walk above is untouched, so arm A/E bit-identity
    # holds with or without it.
    student = None
    if student_alpha is not None:
        student = walk_forward_student(
            df, fold_list=fold_list,
            teacher_oof_by_game=student_targets,
            alpha=float(student_alpha), date_col=date_col,
            progress_every=progress_every)
    if _off_all is not None and len(oof):
        logger.info(
            "Arm 3 offset blend: weights re-earned causally on p_*_off over "
            "%d priced grading row(s); final %s (arm E shipped arm A's "
            "weights: %s)", len(oof_y_off),
            {k: f"{v:.1%}" for k, v in sorted(offset_weights.items())},
            {k: f"{v:.1%}" for k, v in sorted(weights.items())})
    return {"oof": oof, "member_weights": weights,
            "student": student,
            "offset_member_weights": offset_weights,
            "season_split": season_split,
            "xgb_best_rounds": best_rounds,
            "final_xgb_rounds": causal_xgb_rounds(best_rounds),
            "fold_table": pd.DataFrame(fold_rows)}


def compute_adaptive_weights(
    oof_members: dict[str, list[float]], y_oof: np.ndarray
) -> dict[str, float]:
    """Blend weights earned by out-of-sample performance (MLB structural
    parity with mlb-backend/backend/training.py).

    Simplex-constrained SLSQP minimizing POOLED OOF log-loss, applied in
    LOGIT space (clip -> logit -> weighted mean -> sigmoid). There is NO
    floor, cap, or temperature: a member may earn 0% or 100% of the weight.
    A member takes the ENTIRE weight only when its own pooled OOF log-loss
    beats the optimized blend's; otherwise the optimized weights stand. The
    caller re-earns these weights after every walk-forward fold (rolling
    per-fold weighting — each fold's blend is weighted by the PRIOR folds'
    OOF evidence only), so this function sees the accumulated prior+current
    OOF window; the last rolling update is the full-population optimum and
    is what serving and the dashboard ship. The result sums to exactly 1.0.

    A member whose prediction list is absent or shorter than ``y_oof``
    (it failed to predict on at least one fold in the window) is skipped
    entirely, exactly as MLB's optimizer skips members that failed.
    """
    if str(getattr(config, "ADAPTIVE_WEIGHT_METRIC", "logloss")).lower() != "logloss":
        raise ValueError("NHL production ensemble optimization must use logloss")
    y = np.asarray(y_oof, dtype=float)
    if len(y) == 0:
        return {}
    from sklearn.metrics import log_loss
    scores: dict[str, float] = {}
    for name, preds in oof_members.items():
        if preds is None:
            continue
        p = np.asarray(preds, dtype=float)
        if p.ndim != 1 or len(p) != len(y):
            continue
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() < 2 or len(np.unique(y[ok])) < 2:
            continue
        ll = float(log_loss(y[ok], p[ok], labels=[0, 1]))
        if not np.isfinite(ll):
            continue
        scores[name] = ll
    if not scores:
        return {}

    # Optimized blend, no gates. Weights minimize pooled OOF log-loss over
    # the simplex (w >= 0, sum(w) = 1) — the same rehearsal window the
    # weights are graded on — and the blend is pooled in LOGIT space,
    # matching _blend / predict_slate at serve.
    names = sorted(scores)
    arrays = {n: np.asarray(oof_members[n], dtype=float) for n in names}

    def _logloss_of(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    Z = np.column_stack([
        np.log(np.clip(arrays[n], 1e-7, 1 - 1e-7)
               / (1 - np.clip(arrays[n], 1e-7, 1 - 1e-7)))
        for n in names])
    blend_loss = lambda w: _logloss_of(1.0 / (1.0 + np.exp(-(Z @ w))))  # noqa: E731

    if len(names) == 1:
        return {names[0]: 1.0}
    from scipy.optimize import minimize
    w0 = np.full(len(names), 1.0 / len(names))
    res = minimize(blend_loss, w0, method="SLSQP",
                   bounds=[(0.0, 1.0)] * len(names),
                   constraints=({"type": "eq",
                                 "fun": lambda w: float(w.sum() - 1.0)}),
                   options={"maxiter": 300, "ftol": 1e-9})
    if not res.success or not np.all(np.isfinite(res.x)):
        # Fall back to the best single member rather than serve a
        # malformed weight vector.
        best = min(names, key=lambda n: scores[n])
        return {n: (1.0 if n == best else 0.0) for n in names}
    w = np.clip(np.asarray(res.x, dtype=float), 0.0, None)
    w = w / w.sum() if w.sum() > 0 else w0

    best_name = min(names, key=lambda n: scores[n])
    if scores[best_name] < blend_loss(w) - 1e-12:
        return {n: (1.0 if n == best_name else 0.0) for n in names}

    # Round without breaking the exact 1.0 total: give the rounding
    # remainder to the largest weight.
    rounded = {n: round(float(v), 4) for n, v in zip(names, w)}
    drift = round(1.0 - sum(rounded.values()), 4)
    if drift:
        top = max(rounded, key=lambda n: rounded[n])
        rounded[top] = round(rounded[top] + drift, 4)
    return rounded


def _logit_blend_matrix(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """LOGIT-space blend of a member-probability matrix: clip -> logit ->
    weighted mean -> sigmoid. Zero-weight members drop out; per-row NaN
    members are skipped (their weight renormalizes across active members),
    mirroring MLB's ensemble_predict pooling."""
    W = np.asarray(w, dtype=float)
    mask = np.isfinite(P)
    active = (W > 0)[None, :] & mask
    Pc = np.clip(np.where(mask, P, 0.5), 1e-7, 1 - 1e-7)
    Z = np.log(Pc / (1 - Pc))
    wv = np.where(active, W[None, :], 0.0)
    wsum = wv.sum(axis=1)
    z = np.divide((Z * wv).sum(axis=1), wsum,
                  out=np.full(len(P), np.nan), where=wsum > 0)
    out = 1.0 / (1.0 + np.exp(-z))
    return np.clip(np.where(wsum > 0, out, np.nan), CLIP, 1.0 - CLIP)


def _blend(oof: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    """Weighted ensemble probability in LOGIT space (the space the blend
    weights are optimized in — identical ensemble logic at serve); NaN
    members skipped per row."""
    cols = [f"p_{n}" for n in config.ENSEMBLE_MEMBERS
            if f"p_{n}" in oof.columns]
    P = oof[cols].to_numpy(dtype=float)
    w = np.array([weights.get(c[2:], 0.0) for c in cols])
    return _logit_blend_matrix(P, w)


def walk_forward_student(game_df: pd.DataFrame,
                         fold_list: list | None = None,
                         teacher_oof_by_game=None,
                         alpha: float = 0.9,
                         date_col: str = "gameday",
                         progress_every: int = 25) -> dict:
    """Causal student walk for two-stage distillation (standalone arm).

    Trains the production ensemble on soft targets
    ``alpha * p_teacher_oof + (1 - alpha) * y`` where the teacher score is
    finite, and on the hard outcome alone (effective alpha = 0) where it
    is not (unpriced game, or a warm-up row before the first teacher fold
    was scored). The teacher score for a training row was itself produced
    out-of-fold by a strictly-prior teacher, so no row's target reads its
    own outcome through the teacher either.

    The walk mirrors ``walk_forward_oof``'s arm-A mechanics exactly — same
    folds, same member matrices, causal prior-fold blend weights, the same
    causal XGB round ledger (probe = measurement only), grading mask —
    with no market offset anywhere. At ``alpha = 0`` every target is the
    hard outcome and the walk reproduces arm A; the test suite pins that.

    Returns the walk_forward_oof shape minus calibration: ``oof`` carries
    per-member ``p_<member>`` and the causal ``p_ensemble``. The caller
    applies the prequential Platt layer, exactly as the main walk does.
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"student alpha must be in [0, 1], got {alpha}")
    df = folds_mod.canonical_sort(game_df, date_col)
    folds_to_walk = (fold_list if fold_list is not None
                     else folds_mod.make_folds(df, date_col=date_col))
    teacher_map: dict = {}
    if teacher_oof_by_game is not None:
        if hasattr(teacher_oof_by_game, "items"):
            teacher_map = {k: float(v) for k, v in teacher_oof_by_game.items()}
        else:  # Series indexed by game_id
            teacher_map = {k: float(v) for k, v in teacher_oof_by_game.items()}

    def _soft_targets(frame: pd.DataFrame) -> np.ndarray:
        y = pd.to_numeric(frame["home_win"], errors="coerce").to_numpy(float)
        if alpha == 0.0 or not teacher_map:
            return y
        p_t = np.array([teacher_map.get(g, np.nan)
                        for g in frame["game_id"].astype(str)], dtype=float)
        ok = np.isfinite(p_t) & np.isfinite(y)
        out = y.copy()
        out[ok] = alpha * np.clip(p_t[ok], 0.0, 1.0) + (1.0 - alpha) * y[ok]
        return np.clip(out, 0.0, 1.0)

    oof_parts: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    prior_weights = dict(config.ENSEMBLE_WEIGHTS)
    oof_members: dict[str, list[float]] = {n: [] for n in config.ENSEMBLE_MEMBERS}
    oof_y: list[float] = []
    best_rounds: list[int] = []
    n_folds = len(folds_to_walk)
    announce = set(folds_mod.progress_checkpoints(n_folds, progress_every))

    for fold in folds_to_walk:
        train = df.loc[fold.train_idx]
        val = df.loc[fold.val_idx]
        y_train_soft = _soft_targets(train)
        y_val = val["home_win"].astype(int).to_numpy()
        fold_xgb_rounds = causal_xgb_rounds(best_rounds)
        member_p: dict[str, np.ndarray | None] = {}
        for name in config.ENSEMBLE_MEMBERS:
            X_tr_raw = member_matrix(name, train)
            X_va_raw = member_matrix(name, val)
            try:
                entry = _fit_member(
                    name, X_tr_raw, y_train_soft, fold=True,
                    xgb_rounds=(fold_xgb_rounds if name == "xgboost" else None),
                    soft=True)
                model, pre = entry["model"], entry["pre"]
                if name == "xgboost":
                    # Measurement-only probe, identical geometry to arm A:
                    # fitted on the train fold, evaluated on the val window,
                    # best_iteration enters the causal ledger for strictly
                    # LATER folds. Never scored.
                    X_tr = member_fit_input(name, X_tr_raw, pre)
                    X_va = member_fit_input(name, X_va_raw, pre)
                    probe = _make_member(name, fold=True, soft=True)
                    try:
                        probe.set_params(
                            early_stopping_rounds=config.XGBOOST_EARLY_STOP)
                    except Exception:  # noqa: BLE001 - stub doubles
                        pass
                    probe.fit(X_tr, y_train_soft, eval_set=[(X_va, y_val)],
                              verbose=False)
                    _best = getattr(probe, "best_iteration", None)
                    if _best is not None and int(_best) >= 0:
                        best_rounds.append(int(_best) + 1)
                    del probe
                member_p[name] = _student_predict(model, name, X_va_raw, pre)
            except Exception as exc:  # noqa: BLE001
                logger.warning("student fold %s member %s failed: %s",
                               fold.fold_id, name, exc)
                member_p[name] = None

        if "game_type" in val:
            is_post = folds_mod.postseason_flag(val["game_type"]).to_numpy()
        elif "is_playoffs" in val:
            is_post = (pd.to_numeric(val["is_playoffs"], errors="coerce")
                       .fillna(0).gt(0.5).to_numpy())
        else:
            is_post = np.zeros(len(val), dtype=bool)
        fold_provisional = bool(getattr(fold, "provisional", False))
        grades = (np.zeros(len(val), dtype=bool) if fold_provisional
                  else ~is_post)

        rows = pd.DataFrame({
            "game_id": val["game_id"].to_numpy(),
            "gameday": pd.to_datetime(val[date_col]).to_numpy(),
            "season": val["season"].to_numpy(),
            "fold_id": fold.fold_id,
            "home_win": val["home_win"].astype(float).to_numpy(),
        })
        rows["is_playoffs"] = is_post.astype(float)
        rows["season_type"] = getattr(fold, "season_type", "regular")
        rows["provisional"] = fold_provisional
        rows["grades_pooled"] = grades
        for name in config.ENSEMBLE_MEMBERS:
            p = member_p.get(name)
            rows[f"p_{name}"] = (np.asarray(p, dtype=float) if p is not None
                                 else np.full(len(val), np.nan))
        fold_weights = dict(prior_weights)
        rows["p_ensemble"] = _blend(rows, fold_weights)
        for name in config.ENSEMBLE_MEMBERS:
            rows[f"weight_{name}"] = fold_weights.get(name, 0.0)
        for name in config.ENSEMBLE_MEMBERS:
            p_member = member_p.get(name)
            if p_member is not None and len(p_member):
                oof_members[name].extend(
                    np.asarray(p_member, dtype=float)[grades].tolist())
        oof_y.extend(rows["home_win"].astype(float).to_numpy()[grades].tolist())
        rolling = compute_adaptive_weights(oof_members, np.asarray(oof_y, dtype=float))
        if rolling:
            prior_weights = rolling
        fold_rows.append({
            "fold_id": fold.fold_id,
            "val_start": str(fold.val_start.date()),
            "val_end": str(fold.val_end.date()),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "season_type": getattr(fold, "season_type", "regular"),
            "provisional": fold_provisional,
            "n_grading": int(grades.sum()),
            "xgb_rounds": fold_xgb_rounds,
            **{f"weight_{name}": fold_weights.get(name, 0.0)
               for name in config.ENSEMBLE_MEMBERS},
        })
        oof_parts.append(rows)
        if (fold.fold_id + 1) in announce:
            logger.info("moneyline student OOF fold %d/%d", fold.fold_id + 1, n_folds)

    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    if len(oof) and "is_playoffs" in oof:
        season_split = {
            "regular_rows": int((~oof["is_playoffs"].astype(bool)).sum()),
            "postseason_rows": int(oof["is_playoffs"].astype(bool).sum()),
            "provisional_rows": int(oof["provisional"].astype(bool).sum()),
            "grading_rows": int(oof["grades_pooled"].astype(bool).sum()),
        }
    else:
        season_split = {"regular_rows": len(oof), "postseason_rows": 0,
                        "provisional_rows": 0, "grading_rows": len(oof)}
    weights = dict(prior_weights)
    if len(oof):
        oof["p_ensemble_causal"] = oof["p_ensemble"].to_numpy(float).copy()
        oof["p_ensemble_retrospective"] = _blend(oof, weights)
    logger.info("distillation student walk complete (alpha=%.3f): %d fold(s), "
                "%d scored row(s), final weights %s", alpha, n_folds, len(oof),
                ", ".join(f"{k}={v:.3f}" for k, v in sorted(weights.items())))
    return {"oof": oof, "member_weights": weights,
            "season_split": season_split,
            "xgb_best_rounds": best_rounds,
            "final_xgb_rounds": causal_xgb_rounds(best_rounds),
            "fold_table": pd.DataFrame(fold_rows),
            "arm": "student", "alpha": alpha}


# ---------------------------------------------------------------------------
# Final full-history refit (production serving models)
# ---------------------------------------------------------------------------
def fit_final_models(game_df: pd.DataFrame,
                     xgb_best_rounds: list[int] | None = None,
                     offset_col: str | None = None,
                     student_target_col: str | None = None
                     ) -> tuple[dict, TrainFoldPreprocessor]:
    """Refit the next-origin policy on all settled history.

    Pass THIS walk's probe ledger explicitly; never read mutable state left
    by another walk. Without a ledger, use the same no-evidence fold prior.
    All measured OOF windows are prior evidence relative to future serving.
    """
    df = folds_mod.canonical_sort(game_df, "gameday")
    # Labeled settled rows only (NBA _binary_labels parity): an unsettled or
    # non-binary row must never enter the serving refit — its features would
    # move the preprocessor statistics and its label would fail (or worse,
    # silently fit). Current callers pass decided-only frames, so this is a
    # no-op there and a guard everywhere else.
    labels = pd.to_numeric(df["home_win"], errors="coerce")
    labels = labels.where(labels.isin([0, 1]))
    df = df.loc[labels.notna()].copy()
    if len(df) < 2:
        raise ValueError("final moneyline fit requires at least two settled games")
    rounds = causal_xgb_rounds(xgb_best_rounds or [])
    models: dict = {}
    y = labels.loc[labels.notna()].astype(int).to_numpy()
    # Distillation student final fit: soft targets from a prepared column
    # (alpha already applied by the caller). No offset, ever: the student
    # serves from features alone. Hard labels still gate which rows enter.
    if student_target_col is not None:
        if student_target_col not in df.columns:
            raise ValueError(
                f"fit_final_models: student target column "
                f"{student_target_col!r} missing")
        y_soft = pd.to_numeric(df[student_target_col],
                               errors="coerce").to_numpy(float)
        if not np.isfinite(y_soft).all():
            raise ValueError(
                "fit_final_models: student target missing on a settled row")
        for name in config.ENSEMBLE_MEMBERS:
            models[name] = _fit_member(name, member_matrix(name, df), y_soft,
                                       fold=False, xgb_rounds=rounds,
                                       soft=True)
        logger.info("final fit (distillation student): %d member(s) on soft "
                    "targets, no market offset", len(models))
        pre = models.get("elasticnet", {}).get("pre") or TrainFoldPreprocessor()
        return models, pre
    # Arm E serving (2026-11-15): the shipped models may also be fitted from
    # the de-vigged price as their baseline. Rows without a usable price are
    # excluded from THIS fit only (the offset cannot be imputed); arm A's fit
    # is untouched because offset_col is None unless the flag is set.
    base_margin = None
    if offset_col and offset_col in df.columns:
        _bm = pd.to_numeric(df[offset_col], errors="coerce").to_numpy(dtype=float)
        _ok = np.isfinite(_bm)
        if _ok.sum() < 0.5 * len(df):
            raise ValueError(
                f"market offset: only {int(_ok.sum())} of {len(df)} settled "
                "games carry a price — refusing to fit a mostly-empty offset")
        if not _ok.all():
            df = df.loc[_ok].copy()
            y = y[_ok]
            _bm = _bm[_ok]
        base_margin = _bm
        logger.info("final fit offset: %d priced games", len(_bm))
    for name in config.ENSEMBLE_MEMBERS:
        models[name] = _fit_member(name, member_matrix(name, df), y,
                                   fold=False, xgb_rounds=rounds,
                                   base_margin=base_margin)
    logger.info("final moneyline policy: xgb %d fixed rounds from %d prior "
                "probe(s); shared fit representation/categoricals", rounds,
                len(xgb_best_rounds or []))
    pre = models.get("elasticnet", {}).get("pre") or TrainFoldPreprocessor()
    return models, pre


def predict_slate(models: dict, slate_df: pd.DataFrame,
                  weights: dict[str, float],
                  base_margin: np.ndarray | None = None) -> np.ndarray:
    """Production serving: per-member predictions on the slate, blended with
    the SAME weights the OOF derived (identical ensemble logic at serve)."""
    member_p: dict[str, np.ndarray | None] = {}
    for name in config.ENSEMBLE_MEMBERS:
        entry = models.get(name)
        if entry is None:
            member_p[name] = None
            continue
        X_raw = member_matrix(name, slate_df)
        if entry.get("soft"):
            # Student member: regressor predict, no offset, no price needed.
            # This is the production-independence path: a slate with every
            # price column blank still scores.
            member_p[name] = _student_predict(entry["model"], name,
                                              X_raw, entry["pre"])
            continue
        if base_margin is None:
            member_p[name] = _member_predict_proba(entry["model"], name,
                                                   X_raw, entry["pre"])
            continue
        bm = np.asarray(base_margin, dtype=float)
        if np.isfinite(bm).all():
            member_p[name] = _member_predict_proba(entry["model"], name, X_raw,
                                                   entry["pre"], base_margin=bm)
        else:
            # An unpriced slate game has no offset: score only the priced
            # rows and leave the rest NaN rather than inventing a baseline.
            p = np.full(len(slate_df), np.nan)
            ok = np.isfinite(bm)
            if ok.any():
                p[ok] = _member_predict_proba(
                    entry["model"], name, X_raw.iloc[np.where(ok)[0]],
                    entry["pre"], base_margin=bm[ok])
            member_p[name] = p
    cols = [n for n in config.ENSEMBLE_MEMBERS if member_p.get(n) is not None]
    if not cols:
        return np.full(len(slate_df), np.nan)
    P = np.column_stack([member_p[n] for n in cols])
    w = np.array([weights.get(n, 0.0) for n in cols])
    return _logit_blend_matrix(P, w)


# ---------------------------------------------------------------------------
# Platt calibration — fit ONLY on valid OOF predictions, FAVORED space only
# ---------------------------------------------------------------------------
# MLB structural parity:
#   * all fits/applications happen in FAVORED-team space (p_fav = max(p, 1-p),
#     the side with probability > 50%) — never home-team space;
#   * guardrails fall back to the identity map rather than a risky fit:
#     below MIN_OOF_FOR_FIT pooled games, single-class favored labels, or a
#     degenerate/non-positive slope;
#   * a CALIBRATION_MODE switch (platt/identity) gates the moneyline path;
#   * apply-time method-tag enforcement rejects legacy home-space maps.
FAVORED_CALIBRATOR_METHOD = "favored_platt_floor"
FAVORED_PROBABILITY_FLOOR = 0.5

VALID_CALIBRATION_MODES = ("platt", "identity")


def get_calibration_mode() -> str:
    """Active moneyline calibration mode ("platt" or "identity")."""
    import os
    mode = str(os.environ.get("CALIBRATION_MODE") or config.CALIBRATION_MODE).strip().lower()
    if mode not in VALID_CALIBRATION_MODES:
        logger.warning("Calibration: unknown CALIBRATION_MODE %r — falling back to platt", mode)
        return "platt"
    return mode


def fit_platt(p_fav: np.ndarray, y_fav: np.ndarray) -> dict | None:
    """Fit the 2-parameter logistic map p -> sigmoid(a*logit(p) + b) on
    FAVORED-space (p, y) pairs. Deterministic (LBFGS, no randomness).

    Returns {"method": "platt", "a", "b", "n"} or None when the data cannot
    support a fit (below MIN_OOF_FOR_FIT, single class, non-finite inputs,
    degenerate slope <= 0). None means the identity map everywhere.
    """
    y = np.asarray(y_fav, dtype=float)
    p = np.asarray(p_fav, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p) & (p > 0) & (p < 1)
    y, p = y[ok], p[ok]
    n = len(y)
    if n < config.MIN_OOF_FOR_FIT:
        logger.debug("Calibration: %d OOF games < %d minimum — using identity map",
                     n, config.MIN_OOF_FOR_FIT)
        return None
    if len(np.unique(y)) < 2:
        logger.warning("Calibration: single-class OOF labels — identity map")
        return None
    # Uncapped attempt counter — denominator for the degenerate summary
    # (incremented here so degenerate and failed fits count as attempts).
    fit_platt._fit_total = getattr(fit_platt, "_fit_total", 0) + 1
    try:
        from sklearn.linear_model import LogisticRegression
        z = np.log(p / (1.0 - p))
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(z.reshape(-1, 1), y.astype(int))
        a = float(lr.coef_[0][0])
        b = float(lr.intercept_[0])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Calibration: Platt fit failed (%s) — identity map", exc)
        return None
    # A pathological fit (slope <= 0 would invert the favorite's ranking)
    # falls back to identity: ranking preservation matters more than ECE
    # cosmetics (MLB parity).
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        # WARNING (degenerate = real signal), rate-limited so the
        # prequential loop cannot flood the log on early small folds.
        # Two counters: _degen_logged drives the 3-line cap; the UNCAPPED
        # _degen_total / _fit_total feed the per-block summary so a
        # reviewer can see HOW MANY fits degenerated (2026-10-06 log
        # review, MLB parity: the warning lacked n=, so the sample size
        # behind a degenerate fit was unknowable).
        _degen_n = getattr(fit_platt, "_degen_logged", 0)
        fit_platt._degen_total = getattr(fit_platt, "_degen_total", 0) + 1
        if _degen_n < 3:
            logger.warning(
                "Calibration: degenerate Platt params (a=%s, n=%d) — identity map",
                a, n)
        fit_platt._degen_logged = _degen_n + 1
        return None
    # MLB presentation parity: persist the map at 6-decimal precision.
    cal = {"method": "platt", "a": round(a, 6), "b": round(b, 6), "n": int(n)}
    logger.debug("Calibration: Platt fitted on %d OOF games (a=%.4f, b=%.4f)", n, a, b)
    return cal


def apply_platt(p: np.ndarray, cal: dict | None) -> np.ndarray:
    """Apply the fitted map; identity when cal is None/invalid."""
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1.0 - CLIP)
    if not cal:
        return p.copy() if isinstance(p, np.ndarray) else p
    try:
        a = float(cal["a"])
        b = float(cal["b"])
    except (KeyError, TypeError, ValueError):
        return p.copy() if isinstance(p, np.ndarray) else p
    z = np.log(p / (1.0 - p))
    return np.clip(1.0 / (1.0 + np.exp(-(a * z + b))), CLIP, 1.0 - CLIP)


def _favored_view(p_home: np.ndarray, home_win: np.ndarray):
    """Convert home-space predictions/outcomes into favored-team space."""
    p = np.asarray(p_home, dtype=float)
    y = np.asarray(home_win, dtype=float)
    favored_home = p >= 0.5
    p_fav = np.where(favored_home, p, 1.0 - p)
    y_fav = np.where(favored_home, y, 1.0 - y)
    return p_fav, y_fav, favored_home


def moneyline_fit(p_home: np.ndarray, home_win: np.ndarray) -> dict | None:
    """Favored-space moneyline calibrator fit, gated by CALIBRATION_MODE."""
    if get_calibration_mode() == "identity":
        logger.info("Calibration: CALIBRATION_MODE=identity — moneyline publishes the raw blend (no Platt map)")
        return None
    p_fav, y_fav, _ = _favored_view(p_home, home_win)
    cal = fit_platt(p_fav, y_fav)
    if cal is None:
        return None
    cal["method"] = FAVORED_CALIBRATOR_METHOD
    cal["floor"] = FAVORED_PROBABILITY_FLOOR
    return cal


def moneyline_apply(p_home: np.ndarray, calibrator: dict | None) -> np.ndarray:
    """Apply the favored-space calibrator, gated by CALIBRATION_MODE.

    Identity mode returns p unchanged (calibrated == raw). A calibrator not
    tagged ``favored_platt_floor`` (e.g. a legacy home-space map) is rejected
    rather than silently applied (MLB parity).
    """
    p = np.clip(np.asarray(p_home, dtype=float), 0.0, 1.0)
    if get_calibration_mode() == "identity":
        return p
    if not calibrator:
        return p
    if calibrator.get("method") != FAVORED_CALIBRATOR_METHOD:
        raise ValueError(
            "legacy home-space moneyline calibration is unsupported; "
            "retrain to create a favored-space calibrator")
    return apply_favored_platt(p, calibrator)


def fit_favored_platt(p_home: np.ndarray, home_win: np.ndarray) -> dict | None:
    """Fit Platt in the same favored-team space shown to users."""
    return moneyline_fit(p_home, home_win)


def apply_favored_platt(p_home: np.ndarray, cal: dict | None) -> np.ndarray:
    """Calibrate favored probability, floor it at 50%, convert home space back.

    The favorite's calibrated probability never drops below 0.5 and the
    underdog mirrors 1 - p_fav_cal. Identity (None) returns the input.
    """
    p = np.asarray(p_home, dtype=float)
    if not cal:
        return np.clip(p, 0.0, 1.0)
    favored_home = p >= 0.5
    p_fav = np.where(favored_home, p, 1.0 - p)
    p_fav_cal = np.maximum(FAVORED_PROBABILITY_FLOOR, apply_platt(p_fav, cal))
    return np.where(favored_home, p_fav_cal, 1.0 - p_fav_cal)


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean binary log loss on finite rows (same clipping as apply)."""
    p = np.clip(np.asarray(p, dtype=float), CLIP, 1.0 - CLIP)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def gated_calibrator(p_home: np.ndarray, home_win: np.ndarray,
                     grades: np.ndarray | None = None) -> tuple[dict | None, dict]:
    """The same nested prior-evidence gate at every fold and final origin.

    Input is chronological CAUSAL blend evidence. Final serving never fits
    an ungated map or uses retrospective replay to flatter its gate.
    """
    p = np.asarray(p_home, dtype=float)
    y = np.asarray(home_win, dtype=float)
    if p.ndim != 1 or p.shape != y.shape:
        raise ValueError("calibration probabilities/targets must be aligned vectors")
    eligible = np.ones(len(p), dtype=bool) if grades is None else np.asarray(grades, dtype=bool)
    if eligible.shape != p.shape:
        raise ValueError("calibration grading mask must align with predictions")
    ok = eligible & np.isfinite(p) & np.isfinite(y) & (p > 0) & (p < 1)
    p, y = p[ok], y[ok]
    n_prior = len(p)
    rec = {"n_prior": n_prior, "decision": "identity", "reason": "no_prior_evidence",
           "nested_holdout_logloss": None, "raw_logloss": None, "params": None}
    if n_prior < 2:
        return None, rec
    hold = max(config.CAL_GATE_MIN_HOLDOUT,
               int(round(config.CAL_GATE_HOLDOUT_FRAC * n_prior)))
    n_fit = n_prior - hold
    if n_fit < config.MIN_OOF_FOR_FIT or hold < 2:
        rec["reason"] = "insufficient_prior_evidence"
        return None, rec
    cand = moneyline_fit(p[:n_fit], y[:n_fit])
    if cand is None:
        rec["reason"] = "candidate_declined"
        return None, rec
    ll_cal = _logloss(moneyline_apply(p[n_fit:], cand), y[n_fit:])
    ll_raw = _logloss(p[n_fit:], y[n_fit:])
    rec.update(nested_holdout_logloss=round(ll_cal, 6), raw_logloss=round(ll_raw, 6))
    if ll_cal >= ll_raw - config.CAL_GATE_EPS:
        rec["reason"] = "gated_no_gain"
        return None, rec
    final = moneyline_fit(p, y)
    if final is None:
        rec["reason"] = "final_fit_declined"
        return None, rec
    rec.update(decision="fitted", reason="accepted",
               params={"a": final["a"], "b": final["b"]})
    return final, rec


def prequential_fold_calibrators(
        p_home: np.ndarray, home_win: np.ndarray,
        fold_ids: np.ndarray, grades: np.ndarray | None = None
        ) -> tuple[dict[int, dict | None], dict]:
    """Per-fold favored-space calibrators, GATED by a nested prequential
    holdout (2026-10-01 remediation).

    Fold k's map is still fitted strictly on folds < k (the prequential
    contract is unchanged). What changes is the decision to USE that map:
    the candidate is fitted on the EARLIER part of the prior evidence and
    scored against the raw blend on the MOST RECENT slice of it. The OOF
    frame is walk-forward ordered, so the tail slice of the prior indices
    is the freshest evidence that exists before fold k — the only
    out-of-sample test available that cannot read the window it scores.
    When the candidate cannot beat the raw blend there (by more than
    CAL_GATE_EPS nats), the fold is served uncalibrated: a 2-parameter
    Platt on rolling near-calibrated evidence adds variance, not signal
    (the 2026-10-01 run's per-fold layer moved logloss 0.67583->0.67731
    and ECE 0.01036->0.01466 while the pooled calibrator sat at
    a=1.0124 b=-0.0069).

    Returns (calibrators {fold_id: map or None}, audit). The audit
    carries one record per fold (n_prior, decision, reason, both
    nested-holdout log losses when a candidate was fitted) plus counts.
    """
    p = np.asarray(p_home, dtype=float)
    y = np.asarray(home_win, dtype=float)
    folds = np.asarray(fold_ids)
    eligible = np.ones(len(p), dtype=bool) if grades is None else np.asarray(grades, dtype=bool)
    if p.ndim != 1 or p.shape != y.shape or folds.shape != p.shape or eligible.shape != p.shape:
        raise ValueError("prequential calibration vectors and grading mask must align")
    ok = eligible & np.isfinite(p) & np.isfinite(y) & (p > 0.0) & (p < 1.0)
    # Uncapped degenerate/attempt counters around THIS block — the
    # per-block summary at the end reports the true denominator behind
    # the (capped) degenerate WARNINGs (MLB 2026-10-06 parity).
    _fit0 = getattr(fit_platt, "_fit_total", 0)
    _degen0 = getattr(fit_platt, "_degen_total", 0)

    calibrators: dict[int, dict | None] = {}
    fold_records: list[dict] = []
    for fold in np.unique(folds):
        fid = int(fold)
        prior_idx = np.flatnonzero(ok & (folds < fold))
        cal, rec = gated_calibrator(p[prior_idx], y[prior_idx])
        rec["fold_id"] = fid
        fold_records.append(rec)
        calibrators[fid] = cal

    audit: dict[str, Any] = {
        "method": "prequential_platt_gated",
        "input_view": "causal_rolling_blend",
        "training_population": "grades_pooled",
        "n_eligible": int(eligible.sum()),
        "n_folds": len(fold_records),
        "n_fitted": sum(1 for r in fold_records if r["decision"] == "fitted"),
        "n_identity": sum(1 for r in fold_records if r["decision"] == "identity"),
        "n_gated": sum(1 for r in fold_records
                        if r["reason"] == "gated_no_gain"),
        "n_insufficient": sum(1 for r in fold_records
                               if r["reason"] == "insufficient_prior_evidence"),
        "n_declined": sum(1 for r in fold_records
                           if r["reason"] in ("candidate_declined",
                                               "final_fit_declined")),
        "holdout_frac": config.CAL_GATE_HOLDOUT_FRAC,
        "min_holdout": config.CAL_GATE_MIN_HOLDOUT,
        "eps": config.CAL_GATE_EPS,
        "folds": fold_records,
    }
    # The uncapped truth behind the capped WARNING lines (2026-10-06 log
    # review, MLB parity): the reviewer sees how many of this block's fits
    # degenerated to identity, not just the first 3.
    _fits = getattr(fit_platt, "_fit_total", 0) - _fit0
    _degen = getattr(fit_platt, "_degen_total", 0) - _degen0
    if _degen:
        logger.info(
            "Calibration: %d of %d prequential Platt fits degenerated to "
            "identity (the WARNING line prints only the first 3)",
            _degen, _fits)
    return calibrators, audit
