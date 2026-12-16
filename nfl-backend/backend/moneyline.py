"""Production NFL moneyline: XGBoost / LightGBM / elastic-net logistic
ensemble with expanding walk-forward OOF, MLB-parity rolling blend weights
(simplex-constrained SLSQP minimizing pooled OOF log-loss in LOGIT space,
re-earned after every fold from strictly-prior evidence; no floor, no cap —
a member may earn 0% or 100%), and Platt calibration fit ONLY on valid OOF
predictions.

Determinism: explicit seeds on every member; preprocessing (median
imputation + scaling for linear/MLP) is fit on training data only.
"""
from __future__ import annotations

import logging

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
    """Train-median imputation + standard scaling for linear/MLP members.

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
        # with NO training observations (e.g. an unknown venue) imputes to
        # 0.0 deterministically — never a fabricated signal, just neutral.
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
def _make_member(name: str):
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**config.XGBOOST_PARAMS)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**config.LIGHTGBM_PARAMS)
    if name == "elasticnet":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**config.ELASTICNET_PARAMS)
    if name == "randomforest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**config.RF_PARAMS)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(**config.MLP_PARAMS)
    raise KeyError(f"unknown ensemble member {name!r}")


LINEAR_MEMBERS = {"elasticnet", "mlp"}


def member_matrix(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """The feature matrix a member consumes (model-family representation).

    Scenario E (adopted 2026-12-16): LightGBM consumes ``features.tree_view``
    (diff + raw per-side + team IDs) when config.MONEYLINE_LGB_FULL_TREE is
    True. XGBoost keeps ``features.moneyline_tree_view``: under scenario B
    (config.MONEYLINE_TREE_SIDES_ONLY) that is the tree view minus every diff
    whose home/away halves are both served, i.e. the raw per-side
    representation. Linear/MLP members keep ``linear_view``. The run-line
    models build their own matrix from ``features.tree_view`` and are
    unaffected.
    """
    if name in LINEAR_MEMBERS:
        return feat_mod.linear_view(df)
    if (name == "lightgbm"
            and getattr(config, "MONEYLINE_LGB_FULL_TREE", False)):
        return feat_mod.tree_view(df)
    return feat_mod.moneyline_tree_view(df)


def member_matrix_ndarray(name: str, df: pd.DataFrame,
                          pre: "TrainFoldPreprocessor | None" = None) -> np.ndarray:
    """The member's matrix as a plain ndarray (explainers, diagnostics).

    Tree members: the named moneyline_tree_view frame (which carries the
    categorical team-ID pair) passed through member_fit_input unchanged.
    Linear members: the fitted preprocessor's imputed+scaled ndarray —
    callers MUST pass the member's own ``pre``.
    """
    return np.asarray(member_fit_input(name, member_matrix(name, df), pre))


def member_fit_input(name: str, X_raw: pd.DataFrame,
                     pre: "TrainFoldPreprocessor | None"):
    """The ONE authoritative representation handed to member.fit().

    Representation contract (mirrors MLB's model-specific routing):
      * linear members -> the fitted preprocessor's ndarray (imputed+scaled)
      * tree members   -> the NAMED tree-view DataFrame, feature names
        preserved. scikit-learn >= 1.6 + LightGBM < 4.6 warns
        "X does not have valid feature names ... fitted with feature names"
        on every ndarray predict (LightGBM auto-assigns Column_i names), so
        the tree family is pinned to the named frame at BOTH fit and
        predict. member_matrix()'s reindex guarantees identical column
        names/order at every call site.

    fit and predict MUST go through this pair of helpers — never convert to
    a raw ndarray at one site only.
    """
    if name in LINEAR_MEMBERS:
        return pre.transform(X_raw)
    if name == "xgboost":
        # enable_categorical alone does not turn integer IDs into categories
        # (MLB training.py / NHL 42027979 parity). Pin the vocabulary from
        # CONFIGURATION, not the observed frame, so validation/slate-only
        # clubs and the UNK slot get identical codes at fit, predict and
        # explanation time. The config IDs (0-31, UNK=99) are already the
        # declared codes; the pandas category just makes XGBoost read them
        # as categorical instead of ordinal numbers.
        X = X_raw.copy()
        vocabulary = sorted(set(config.NFL_TEAM_ID.values())
                            | {config.UNK_TEAM_ID})
        for col in config.TREE_CATEGORICAL_COLS:
            if col in X:
                values = pd.to_numeric(X[col], errors="coerce")
                values = values.where(values.isin(vocabulary),
                                      config.UNK_TEAM_ID)
                X[col] = pd.Categorical(values, categories=vocabulary)
        return X
    return X_raw


def _fit_member(name: str, X_raw: pd.DataFrame, y: np.ndarray) -> dict:
    """The ONE shared member fit (fold and final; MLB/NHL 2026-10-07
    parity): neither origin may depend on its scored window.

    * elastic-net: train-fold preprocessor, same transform at predict.
    * lightgbm: named int team-ID columns declared categorical BY NAME at
      fit; no scored-window evaluation set in either path.
    * xgboost: true pandas categorical team columns with the pinned config
      vocabulary; the fitted booster's actual feature types are CHECKED, so
      a representation regression fails loudly instead of silently fitting
      the IDs as ordinal numbers.
    """
    pre = TrainFoldPreprocessor().fit(X_raw) if name in LINEAR_MEMBERS else None
    model = _make_member(name)
    X = member_fit_input(name, X_raw, pre)
    kwargs = ({"verbose": False} if name == "xgboost" else
              {"categorical_feature": list(config.TREE_CATEGORICAL_COLS)}
              if name == "lightgbm" else {})
    model.fit(X, y, **kwargs)
    if name == "xgboost" and hasattr(model, "get_booster"):
        booster = model.get_booster()
        types = dict(zip(booster.feature_names, booster.feature_types))
        for col in config.TREE_CATEGORICAL_COLS:
            if types.get(col) != "c":
                raise ValueError(f"XGBoost must fit {col} as categorical")
    return {"model": model, "pre": pre}


def _member_predict_proba(model, name: str, X_raw: pd.DataFrame,
                          pre: TrainFoldPreprocessor | None) -> np.ndarray:
    X = member_fit_input(name, X_raw, pre)
    p = model.predict_proba(X)[:, 1]
    return np.clip(p, CLIP, 1.0 - CLIP)


# ---------------------------------------------------------------------------
# Walk-forward OOF
# ---------------------------------------------------------------------------
def walk_forward_oof(game_df: pd.DataFrame,
                     date_col: str = "gameday",
                     progress_every: int = 25,
                     fold_list: list | None = None,
                     progress=None) -> dict:
    """Expanding walk-forward OOF for every ensemble member + the ensemble.

    Rolling per-fold blend weighting (MLB structural parity, 2026-09-23):
    fold 0 blends on the static ENSEMBLE_WEIGHTS priors (1/3 each); after
    each fold the blend weights are re-earned by minimizing pooled OOF
    log-loss over the accumulated prior+current fold member predictions
    (LOGIT space, simplex-constrained SLSQP, no floor/cap), so the NEXT
    fold's blend is weighted by evidence strictly before it (causal —
    never sees what it scores). The final rolling update — the optimum
    over the whole walk-forward population — is the shipped weight for
    FUTURE serving; it never rewrites the OOF frame's headline column
    (p_ensemble stays causal; the replay lives in p_ensemble_retrospective).

    Returns a dict with:
      oof: DataFrame (game_id, gameday, fold_id, per-member p_home,
           causal ensemble + retrospective replay)
      member_weights: last rolling optimized blend weights (future serving)
      blend_full: the final-weight replay array (== p_ensemble_retrospective)
      fold_table: per-fold diagnostics
    """
    df = folds_mod.canonical_sort(game_df, date_col)
    fold_list = fold_list if fold_list is not None else folds_mod.make_folds(df, date_col=date_col)

    oof_parts: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    prior_weights = dict(config.ENSEMBLE_WEIGHTS)
    # Rolling re-earning state: the accumulated OOF member-probability
    # window (prior+current folds) the optimizer scores each fold.
    oof_members: dict[str, list[float]] = {n: [] for n in config.ENSEMBLE_MEMBERS}
    oof_y: list[float] = []
    _last_weights: dict[str, float] = dict(prior_weights)

    for fold in fold_list:
        train = df.loc[fold.train_idx]
        val = df.loc[fold.val_idx]
        y_train = train["home_win"].astype(int).to_numpy()

        member_p: dict[str, np.ndarray] = {}
        for name in config.ENSEMBLE_MEMBERS:
            X_tr_raw = member_matrix(name, train)
            X_va_raw = member_matrix(name, val)
            try:
                # Shared fold/final fit (_fit_member): the fold's model has
                # no scored-window evaluation set, no early stopping, and
                # the same categorical representation the final refit and
                # the slate will use.
                entry = _fit_member(name, X_tr_raw, y_train)
                model, pre = entry["model"], entry["pre"]
                member_p[name] = _member_predict_proba(model, name, X_va_raw, pre)
            except Exception as exc:  # noqa: BLE001
                logger.warning("fold %s member %s failed: %s",
                               fold.fold_id, name, exc)
                member_p[name] = None

        # --- WHICH ROWS MAY GRADE THE MODEL -------------------------------
        # Policy (2026-10-03): only regular-season rows from windows at or
        # above MIN_VAL_FOLD_GAMES feed the blend optimizer. Postseason and
        # provisional (under-gate) windows are still FIT and still SCORED --
        # they land in ``oof`` and therefore in ``*_predictions_history`` --
        # but they are never evidence FOR the model, only evidence ABOUT it.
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
            # A failed member is recorded as an all-NaN float column, never as
            # None: an object-dtype None column survives into the OOF frame
            # and poisons the numeric consumers that read it (a trial's
            # paired-loss arithmetic could no longer tell "no member scored"
            # from "this member failed").
            rows[f"p_{name}"] = (np.asarray(p, dtype=float) if p is not None
                                 else np.full(len(val), np.nan))
        # Blend this fold using only information earned before this fold
        # (fold 0 rides the static 1/3 priors).
        fold_weights = dict(_last_weights)
        rows["p_ensemble"] = _blend(rows, fold_weights)
        # Only after scoring the fold may its outcomes enter the weight
        # window: accumulate this fold's GRADING member predictions, then
        # re-earn the blend weights for the NEXT fold (causal walk-forward
        # weighting contract; the optimizer scores the pooled window).
        # Non-grading rows are excluded here and only here -- they stay in
        # ``rows``, so they are scored and shipped.
        for name in config.ENSEMBLE_MEMBERS:
            p_member = member_p.get(name)
            if p_member is not None and len(p_member):
                oof_members[name].extend(
                    np.asarray(p_member, dtype=float)[grades].tolist())
        oof_y.extend(rows["home_win"].astype(float).to_numpy()[grades].tolist())
        rolling = compute_adaptive_weights(oof_members, np.asarray(oof_y, dtype=float))
        if rolling:
            _last_weights = rolling

        fold_rows.append({
            "fold_id": fold.fold_id,
            "val_start": str(fold.val_start.date()),
            "val_end": str(fold.val_end.date()),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "season_type": getattr(fold, "season_type", "regular"),
            "provisional": fold_provisional,
            "n_grading": int(grades.sum()),
        })
        oof_parts.append(rows)
        if progress_every and (fold.fold_id + 1) % progress_every == 0:
            logger.info("moneyline OOF fold %d/%d", fold.fold_id + 1,
                        len(fold_list))
        # Optional display-only progress hook (master_pipeline passes a
        # StageProgress.advance). Default None means the call is skipped
        # entirely, so an unhooked call is byte-identical to before.
        if progress is not None:
            progress()

    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()

    # The last rolling update is the full-population optimum — the shipped
    # weight for FUTURE serving and the dashboard's weight display.
    weights = dict(_last_weights)
    # Headline/backtest/calibration inputs stay CAUSAL (2026-10-08, NHL
    # 42027979 / MLB f414970b parity — deliberately reversing the 2026-10-05
    # "artifact = binary's blend" re-pool): the final all-prior serving
    # weights are valid for future games, not an OOF meta-learner on their
    # own fitting outcomes. p_ensemble IS the rolling causal blend (each
    # fold weighted by PRIOR folds' evidence only); p_ensemble_causal stays
    # as the identical alias; the final-weight replay is preserved ONLY as
    # p_ensemble_retrospective — diagnostic, never headline, gate input, or
    # calibration evidence.
    blend_full = (_blend(oof, weights) if len(oof)
                  else np.full(0, dtype=float))
    if len(oof):
        oof["p_ensemble_causal"] = pd.to_numeric(
            oof["p_ensemble"], errors="coerce").to_numpy(float).copy()
        oof["p_ensemble_retrospective"] = np.asarray(
            blend_full, dtype=float).copy()
        logger.info(
            "Published blend: %d OOF rows retain strictly-prior fold weights — "
            "headline metrics grade the causal rolling blend; final serving "
            "weights %s replay only in p_ensemble_retrospective (not OOF)",
            len(oof),
            {k: f"{v:.1%}" for k, v in sorted(weights.items())},
        )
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
    logger.info("moneyline OOF: %d scored row(s), %d grading / %d postseason "
                "/ %d provisional", len(oof), season_split["grading_rows"],
                season_split["postseason_rows"],
                season_split["provisional_rows"])
    return {"oof": oof, "member_weights": weights, "blend_full": blend_full,
            "season_split": season_split,
            "fold_table": pd.DataFrame(fold_rows)}


def compute_adaptive_weights(
    oof_members: dict[str, list[float]], y_oof: np.ndarray
) -> dict[str, float]:
    """Blend weights earned by out-of-sample performance (MLB structural
    parity with mlb-backend/backend/training.py).

    Simplex-constrained SLSQP minimizing POOLED OOF log-loss, applied in
    LOGIT space (clip -> logit -> weighted mean -> sigmoid). There is NO
    floor, cap, or temperature: a member may earn 0% or 100% of the
    weight. A member takes the ENTIRE weight only when its own pooled OOF
    log-loss beats the optimized blend's; otherwise the optimized weights
    stand. The caller re-earns these weights after every walk-forward fold
    (rolling per-fold weighting — each fold's blend is weighted by the
    PRIOR folds' OOF evidence only), so this function sees the accumulated
    prior+current OOF window; the last rolling update is the full-
    population optimum and is what serving and the dashboard ship. The
    result sums to exactly 1.0.

    A member whose prediction list is absent or shorter than ``y_oof``
    (it failed to predict on at least one fold in the window) is skipped
    entirely, exactly as MLB's optimizer skips members that failed — a
    mid-history member failure therefore drops it from the blend until
    the next full re-earn.
    """
    # Production policy pin (2026-10-14 audit, NBA/NHL parity): the binary
    # moneyline optimizes POOLED log loss and nothing else. NBA and NHL
    # already refuse any other configured metric; NFL had no guard, so a
    # flipped config value would have silently re-aimed the blend optimizer.
    if str(getattr(config, "ADAPTIVE_WEIGHT_METRIC", "logloss")).lower() != "logloss":
        raise ValueError("NFL production ensemble optimization must use logloss")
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
    # matching _blend / predict_slate at serve. A member earns the ENTIRE
    # weight only when it outperforms the optimized blend on the same
    # pooled OOF window; otherwise the optimized weights stand.
    names = sorted(scores)
    arrays = {n: np.asarray(oof_members[n], dtype=float) for n in names}

    def _logloss_of(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    # Log-loss is optimized in LOGIT space, matching the serving blend.
    Z = np.column_stack([
        np.log(np.clip(arrays[n], 1e-7, 1 - 1e-7)
               / (1 - np.clip(arrays[n], 1e-7, 1 - 1e-7)))
        for n in names])
    blend_loss = lambda w: _logloss_of(1.0 / (1.0 + np.exp(-(Z @ w))))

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


# ---------------------------------------------------------------------------
# Final full-history refit (production serving models)
# ---------------------------------------------------------------------------
def fit_final_models(game_df: pd.DataFrame) -> tuple[dict, TrainFoldPreprocessor]:
    """Refit the next-origin policy on all settled history (serving models).

    Uses the SAME shared ``_fit_member`` as the scored folds — same
    categorical representation, same fixed round budget (NFL's XGBoost has
    no early-stop surface, so fold and final are symmetric by
    construction), no dependence on any scored window — and canonicalizes
    the row order so the refit is order-reproducible (NHL 42027979 parity).
    Returns ({name: {model, pre}}, fitted elastic-net preprocessor).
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
    y = labels.loc[labels.notna()].astype(int).to_numpy()
    models = {name: _fit_member(name, member_matrix(name, df), y)
              for name in config.ENSEMBLE_MEMBERS}
    pre = models.get("elasticnet", {}).get("pre") or TrainFoldPreprocessor()
    return models, pre


def predict_slate(models: dict, slate_df: pd.DataFrame,
                  weights: dict[str, float]) -> np.ndarray:
    """Production serving: per-member predictions on the slate, blended with
    the SAME weights the OOF derived (identical ensemble logic at serve)."""
    member_p: dict[str, np.ndarray | None] = {}
    for name in config.ENSEMBLE_MEMBERS:
        entry = models.get(name)
        if entry is None:
            member_p[name] = None
            continue
        X_raw = member_matrix(name, slate_df)
        member_p[name] = _member_predict_proba(entry["model"], name, X_raw,
                                               entry["pre"])
    cols = [n for n in config.ENSEMBLE_MEMBERS if member_p.get(n) is not None]
    if not cols:
        return np.full(len(slate_df), np.nan)
    P = np.column_stack([member_p[n] for n in cols])
    w = np.array([weights.get(n, 0.0) for n in cols])
    return _logit_blend_matrix(P, w)


# ---------------------------------------------------------------------------
# Platt calibration — fit ONLY on valid OOF predictions, FAVORED space only
# ---------------------------------------------------------------------------
# MLB structural parity (mlb-backend/backend/calibration.py):
#   * all fits/applications happen in FAVORED-team space (p_fav = max(p, 1-p),
#     the side with probability > 50%) — never home-team space;
#   * guardrails fall back to the identity map rather than a risky fit:
#     below MIN_OOF_FOR_FIT pooled games, single-class favored labels, or a
#     degenerate/non-positive slope (which would invert the favorite's
#     ranking);
#   * a CALIBRATION_MODE switch (platt/identity) gates the moneyline path;
#   * apply-time method-tag enforcement rejects legacy home-space maps.
#   * DYNAMIC DEPLOYED-CALIBRATOR GATE (2026-10-01, MLB parity 8bc0825):
#     map selection is no longer structural-only. The deployed pooled map's
#     honest rehearsal is the PREQUENTIAL calibrated column (each fold
#     corrected only by a map fitted on strictly prior folds); when that
#     column is worse than the raw blend on BOTH log-loss and ECE,
#     should_gate_calibrator fires and the serving layer ships the raw
#     blend (identity) for that run. Mixed evidence keeps the fitted map,
#     and the gate self-reverses when the evidence flips back.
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


def set_calibration_mode(mode: str) -> None:
    """Switch the moneyline calibration mode in-process (harness/test use).

    Affects ONLY the moneyline path via moneyline_fit/moneyline_apply.
    """
    m = str(mode).strip().lower()
    if m not in VALID_CALIBRATION_MODES:
        raise ValueError(
            f"unknown calibration mode {mode!r} (expected 'platt' or 'identity')")
    config.CALIBRATION_MODE = m


def is_identity(cal: dict | None) -> bool:
    """True when ``cal`` applies no correction (None or a≈1, b≈0)."""
    if not cal:
        return True
    if str(cal.get("method")) != FAVORED_CALIBRATOR_METHOD:
        return True
    try:
        a = float(cal.get("a", 1.0))
        b = float(cal.get("b", 0.0))
    except (TypeError, ValueError):
        return True
    return abs(a - 1.0) < 1e-9 and abs(b) < 1e-9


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
        # Per-fold diagnostics: DEBUG so a production log shows the summary
        # (master_pipeline's "prequential per-fold calibration: N fitted, M
        # identity"), not one line per fold.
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
        # review, MLB/NHL parity: the warning lacked n=, so the sample size
        # behind a degenerate fit was unknowable).
        _degen_n = getattr(fit_platt, "_degen_logged", 0)
        fit_platt._degen_total = getattr(fit_platt, "_degen_total", 0) + 1
        if _degen_n < 3:
            logger.warning(
                "Calibration: degenerate Platt params (a=%s, n=%d) — identity map",
                a, n)
        fit_platt._degen_logged = _degen_n + 1
        return None
    # MLB presentation parity (calibration.fit_platt): persist the map at
    # 6-decimal precision so the artifact's Platt params render identically
    # on both sports' dashboards (a=0.931371, not a=0.9313710155066628).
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
    """Favored-space moneyline calibrator fit, gated by CALIBRATION_MODE.

    Identity mode skips the map entirely (returns None -> raw published
    probabilities); platt mode is the default behavior. The fit is ALWAYS in
    favored space — never home-team space.
    """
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
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def gated_calibrator(p_home: np.ndarray, home_win: np.ndarray,
                     grades: np.ndarray | None = None
                     ) -> tuple[dict | None, dict]:
    """The same nested prior-evidence gate at every fold and final origin.

    Input is chronological CAUSAL blend evidence (NHL 42027979 / MLB
    f414970b parity): the strictly-prior rows are split into an early fit
    slice and a recent chronological holdout; a candidate map is accepted
    only when its holdout log-loss beats raw by more than CAL_GATE_EPS,
    then refit on all prior evidence. Otherwise identity. Final serving
    never fits an ungated map and never uses retrospective replay to
    flatter its gate. ``grades`` restricts which rows may be EVIDENCE;
    misaligned vectors/masks raise instead of broadcasting.
    """
    p = np.asarray(p_home, dtype=float)
    y = np.asarray(home_win, dtype=float)
    if p.ndim != 1 or p.shape != y.shape:
        raise ValueError(
            "calibration probabilities/targets must be aligned vectors")
    eligible = (np.ones(len(p), dtype=bool) if grades is None
                else np.asarray(grades, dtype=bool))
    if eligible.shape != p.shape:
        raise ValueError("calibration grading mask must align with predictions")
    ok = (eligible & np.isfinite(p) & np.isfinite(y)
          & (p > 0) & (p < 1))
    p, y = p[ok], y[ok]
    n_prior = len(p)
    rec: dict = {"n_prior": n_prior, "decision": "identity",
                 "reason": "no_prior_evidence",
                 "nested_holdout_logloss": None, "raw_logloss": None,
                 "params": None}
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
    rec.update(nested_holdout_logloss=round(ll_cal, 6),
               raw_logloss=round(ll_raw, 6))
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


def should_gate_calibrator(
    raw_metrics: dict, cal_metrics: dict
) -> tuple[bool, str]:
    """Should the DEPLOYED moneyline calibrator be withheld this run?

    RETAINED FOR HISTORY/TESTS ONLY — no production call site since the
    2026-10-08 causal-evaluation remediation (MLB f414970b removed its call
    too): the final serving origin is now decided by the nested
    prior-evidence gate (``gated_calibrator``) AT FIT TIME, and this
    post-hoc headline comparison (which graded the RETROSPECTIVE replay)
    can no longer move a map. The docstring below records the mechanism it
    replaced.

    The shipped pooled Platt map was fitted on ALL OOF pairs, so the only
    honest rehearsal of how it behaves on unseen games was the PREQUENTIAL
    calibrated column (fold k corrected only by folds < k — exactly how the
    deployed map acts on tomorrow's slate). When that column was worse than
    the raw blend on BOTH log-loss and ECE, the map was hurting every
    headline metric and the identity map was the safer ship; on mixed
    evidence the fitted map stood (the 2026-08-27 flip-test status quo,
    generalized into a per-run, self-reversing rule; MLB parity 8bc0825).
    Missing, empty, or non-finite metrics never fire the gate — it only
    responds to unambiguous harm, not to measurement gaps.

    Returns ``(gate_out, reason)``: ``gate_out=True`` means withhold the
    fitted map (ship identity); ``reason`` is a human-readable one-liner
    quoting both metric pairs for the run log.
    """
    if not raw_metrics or not cal_metrics:
        return False, ""
    try:
        raw_ll = float(raw_metrics["logloss"])
        raw_ece = float(raw_metrics["ece"])
        cal_ll = float(cal_metrics["logloss"])
        cal_ece = float(cal_metrics["ece"])
    except (KeyError, TypeError, ValueError):
        return False, ""
    if not all(np.isfinite(v) for v in (raw_ll, raw_ece, cal_ll, cal_ece)):
        return False, ""
    ll_worse = cal_ll > raw_ll
    ece_worse = cal_ece > raw_ece
    if not (ll_worse and ece_worse):
        return False, ""
    return True, (
        f"ECE {raw_ece:.4f} -> {cal_ece:.4f}, log-loss {raw_ll:.4f} -> "
        f"{cal_ll:.4f}")
