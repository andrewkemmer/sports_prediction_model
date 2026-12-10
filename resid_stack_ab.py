"""Residual-stack A/B: incumbent (offset 0) vs Elastic-Net logit + tree residual.

Scenario A: shipped moneyline ensemble, no market input, no offset.
Scenario B: Elastic-Net fitted first (no offset); XGBoost and LightGBM
  start from the Elastic-Net logit via base_margin / init_score and learn
  only the residual with binary log-loss. No market input, no F0,
  no Stats Insider data. Trees may use raw home/away sides plus diffs.

Causal: one fold at a time, train only on strictly prior rows. The
Elastic-Net logit for a validation row is always prior-only. Blend weights
and the Platt gate are earned on strictly prior OOF only, per arm.

Sport APIs differ (NBA fits from frames with a margin column name; NHL
fits from matrices with a margin ndarray), so all member fit/predict work
goes through the per-sport adapters below. The EN logit is margin-only:
tree matrices must not contain the _en_logit column (both sports' tree
views select contract columns, so an unknown column is dropped; the
adapter asserts this loudly instead of double-counting it).

Usage:
    python resid_stack_ab.py --sport nba --out resid_stack/nba
    python resid_stack_ab.py --sport nhl --out resid_stack/nhl --max-folds 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EPS = 1e-7
CLIP = 1e-7


def load_mods(sport: str):
    sys.path.insert(0, str(ROOT / f"{sport}-backend" / "backend"))
    import config  # noqa: E402
    import folds as folds_mod  # noqa: E402
    import moneyline as ml  # noqa: E402
    return config, folds_mod, ml


def build_frame(sport: str):
    import ab_delay as ad
    mods = ad.load_modules(sport)
    frame = ad.build_frame(mods, sport)
    # Market is for METRIC SLICES ONLY (edge vs de-vigged TAB). It is never
    # passed to any fit or predict. If it cannot be attached, slices are skipped.
    market = None
    try:
        if sport == "nba":
            import odds_history  # noqa: E402
            with_market, _cov = odds_history.attach_prices(frame.copy())
            market = pd.to_numeric(with_market.get("market_p_home"), errors="coerce")
        else:
            mframe = ad.build_moneyline_frame(mods, sport)
            key = mframe["game_id"].astype(str)
            market = pd.Series(
                pd.to_numeric(mframe["market_p_home"], errors="coerce").to_numpy(float),
                index=key,
            )
            market = market.reindex(frame["game_id"].astype(str)).to_numpy(float)
    except Exception as exc:  # noqa: BLE001 - metric-only enrichment
        print(f"market slice disabled: {exc}", flush=True)
        market = None
    if market is not None:
        frame = frame.copy()
        frame["_metric_market"] = np.asarray(market, dtype=float)
    return frame


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _labels(df: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(df.get("home_win"), errors="coerce").to_numpy(float)


# ---------------------------------------------------------------- adapters
def _assert_margin_only(X) -> None:
    cols = list(getattr(X, "columns", []) or [])
    if "_en_logit" in cols:
        raise RuntimeError("_en_logit leaked into the tree matrix: double count")


def fit_en(sport, ml, train):
    """Fit Elastic-Net (no offset). Returns (kind, handle) for predict."""
    if sport == "nba":
        model, pre = ml._fit_member("elasticnet", train)
        return ("nba", (model, pre))
    y = _labels(train)
    ok = np.isin(y, [0.0, 1.0])
    if ok.sum() < 2 or len(np.unique(y[ok])) < 2:
        raise ValueError("elasticnet requires two labeled training classes")
    X_raw = ml.member_matrix("elasticnet", train.loc[ok])
    entry = ml._fit_member("elasticnet", X_raw, y[ok].astype(int), fold=False)
    return ("nhl", entry)


def predict_en(sport, ml, handle, df):
    if sport == "nba":
        model, pre = handle
        return np.asarray(
            ml._predict(model, "elasticnet", ml.member_matrix("elasticnet", df), pre),
            dtype=float)
    entry = handle
    X_raw = ml.member_matrix("elasticnet", df)
    return np.asarray(
        ml._member_predict_proba(entry["model"], "elasticnet", X_raw, entry["pre"]),
        dtype=float)


def fit_tree(sport, ml, name, train, margin_train_or_none):
    """Fit one tree member, optionally from the EN logit margin."""
    if sport == "nba":
        if margin_train_or_none is None:
            model, pre = ml._fit_member(name, train)
            return ("nba", (model, pre))
        train_r = train.copy()
        train_r["_en_logit"] = np.asarray(margin_train_or_none, dtype=float)
        _assert_margin_only(ml.member_matrix(name, train_r))
        model, pre = ml._fit_member(name, train_r, base_margin="_en_logit")
        return ("nba", (model, pre))
    y = _labels(train)
    ok = np.isin(y, [0.0, 1.0])
    X_raw = ml.member_matrix(name, train.loc[ok])
    _assert_margin_only(X_raw)
    bm = None if margin_train_or_none is None else np.asarray(margin_train_or_none, dtype=float)[ok]
    entry = ml._fit_member(name, X_raw, y[ok].astype(int), fold=False,
                           xgb_rounds=None, base_margin=bm)
    return ("nhl", entry)


def predict_tree(sport, ml, handle, name, df, margin_val_or_none):
    if sport == "nba":
        model, pre = handle
        bm = None if margin_val_or_none is None else np.asarray(margin_val_or_none, dtype=float)
        _assert_margin_only(ml.member_matrix(name, df))
        return np.asarray(
            ml._predict(model, name, ml.member_matrix(name, df), pre, base_margin=bm),
            dtype=float)
    entry = handle
    X_raw = ml.member_matrix(name, df)
    _assert_margin_only(X_raw)
    bm = None if margin_val_or_none is None else np.asarray(margin_val_or_none, dtype=float)
    return np.asarray(
        ml._member_predict_proba(entry["model"], name, X_raw, entry["pre"], base_margin=bm),
        dtype=float)


def _binary_metrics(p, y):
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y) & np.isin(y, [0.0, 1.0])
    p, y = p[ok], y[ok]
    n = int(len(y))
    if n < 2 or len(np.unique(y)) < 2:
        return {"n": n, "auc": float("nan"), "logloss": float("nan"),
                "brier": float("nan"), "ece": float("nan")}
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    ll = float(log_loss(y, pc, labels=[0, 1]))
    br = float(brier_score_loss(y, p))
    try:
        auc = float(roc_auc_score(y, p))
    except Exception:  # noqa: BLE001
        auc = float("nan")
    bins = np.clip((np.asarray(p, float) * 10).astype(int), 0, 9)
    err = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            err += m.sum() / len(p) * abs(float(p[m].mean() - y[m].mean()))
    return {"n": n, "auc": auc, "logloss": ll, "brier": br, "ece": float(err)}


def run_sport(sport: str, out_dir: Path, max_folds: int = 0, seed: int = 42) -> dict:
    warnings.filterwarnings("ignore", category=UserWarning)
    np.random.seed(int(seed))  # harness-level RNG only; members use fixed config seeds
    config, folds_mod, ml = load_mods(sport)
    frame = build_frame(sport)
    frame["gameday"] = pd.to_datetime(frame["gameday"], errors="coerce")
    frame = folds_mod.canonical_sort(frame, "gameday").reset_index(drop=True)
    folds = folds_mod.make_folds(frame, "gameday")
    if max_folds:
        folds = folds[:max_folds]
    print(f"{sport}: {len(frame)} games, {len(folds)} folds", flush=True)
    has_market = "_metric_market" in frame.columns

    prior_w_a = dict(config.ENSEMBLE_WEIGHTS)
    prior_w_b = dict(config.ENSEMBLE_WEIGHTS)
    pooled_a: dict[str, list[float]] = {n: [] for n in config.ENSEMBLE_MEMBERS}
    pooled_b: dict[str, list[float]] = {n: [] for n in config.ENSEMBLE_MEMBERS}
    pooled_ya: list[float] = []
    pooled_yb: list[float] = []
    pub_pa: list[float] = []
    pub_ya: list[float] = []
    pub_pb: list[float] = []
    pub_yb: list[float] = []
    parts_a, parts_b = [], []
    skips: list[dict] = []

    for fold in folds:
        train = frame.loc[fold.train_idx].copy()
        val = frame.loc[fold.val_idx].copy()
        labels_tr = pd.to_numeric(train.get("home_win"), errors="coerce")
        ok_tr = labels_tr.isin([0, 1])
        train = train.loc[ok_tr]
        if len(train) < 2 or labels_tr.loc[ok_tr].nunique() < 2:
            skips.append({"fold_id": int(fold.fold_id), "reason": "insufficient_labels"})
            continue
        try:
            en_handle = fit_en(sport, ml, train)
            p_en_train = predict_en(sport, ml, en_handle, train)
            p_en_val = predict_en(sport, ml, en_handle, val)
        except Exception as exc:  # noqa: BLE001
            print(f"fold {fold.fold_id}: EN failed, skip ({exc})", flush=True)
            skips.append({"fold_id": int(fold.fold_id), "reason": f"en_failed: {exc}"[:200]})
            continue
        m_train = _logit(p_en_train)
        m_val = _logit(p_en_val)

        pa: dict[str, np.ndarray | None] = {}
        pb: dict[str, np.ndarray | None] = {}
        for name in ("xgboost", "lightgbm"):
            try:
                h = fit_tree(sport, ml, name, train, None)
                pa[name] = predict_tree(sport, ml, h, name, val, None)
            except Exception as exc:  # noqa: BLE001
                print(f"fold {fold.fold_id}: A-{name} failed ({exc})", flush=True)
                pa[name] = None
            try:
                h = fit_tree(sport, ml, name, train, m_train)
                pb[name] = predict_tree(sport, ml, h, name, val, m_val)
            except Exception as exc:  # noqa: BLE001
                print(f"fold {fold.fold_id}: B-{name} failed ({exc})", flush=True)
                pb[name] = None
        pa["elasticnet"] = np.asarray(p_en_val, dtype=float)
        pb["elasticnet"] = np.asarray(p_en_val, dtype=float)

        y_val = pd.to_numeric(val.get("home_win"), errors="coerce").to_numpy(float)
        for parts, pooled, pooled_y, prior_w, pm in (
            (parts_a, pooled_a, pooled_ya, prior_w_a, pa),
            (parts_b, pooled_b, pooled_yb, prior_w_b, pb),
        ):
            row = pd.DataFrame({
                "game_id": val["game_id"].astype(str).to_numpy(),
                "gameday": pd.to_datetime(val["gameday"]).to_numpy(),
                "home_win": y_val,
                "fold_id": int(fold.fold_id),
            })
            for name in config.ENSEMBLE_MEMBERS:
                p = pm.get(name)
                row[f"p_{name}"] = np.asarray(p, dtype=float) if p is not None else np.nan
            if has_market:
                row["_metric_market"] = pd.to_numeric(
                    val["_metric_market"], errors="coerce").to_numpy(float)
            if "game_type" in val.columns:
                is_post = folds_mod.postseason_flag(val["game_type"]).to_numpy()
            elif "is_playoffs" in val.columns:
                is_post = pd.to_numeric(val["is_playoffs"], errors="coerce").fillna(0).gt(0.5).to_numpy()
            else:
                is_post = np.zeros(len(val), dtype=bool)
            prov = bool(getattr(fold, "provisional", False))
            grades = np.zeros(len(val), dtype=bool) if prov else ~is_post
            row["is_playoffs"] = is_post.astype(float)
            row["provisional"] = prov
            row["grades_pooled"] = grades
            row["p_blend_raw"] = ml._blend(row, dict(prior_w))
            parts.append(row)

        for row, pooled, pooled_y, key in (
            (parts_a[-1], pooled_a, pooled_ya, "a"),
            (parts_b[-1], pooled_b, pooled_yb, "b"),
        ):
            g = row["grades_pooled"].astype(bool).to_numpy()
            for name in config.ENSEMBLE_MEMBERS:
                pooled[name].extend(row[f"p_{name}"].to_numpy(float)[g].tolist())
            pooled_y.extend(row["home_win"].to_numpy(float)[g].tolist())
            earned = ml.compute_adaptive_weights(pooled, np.asarray(pooled_y, dtype=float))
            if earned:
                if key == "a":
                    prior_w_a = earned
                else:
                    prior_w_b = earned

    oof_a = pd.concat(parts_a, ignore_index=True) if parts_a else pd.DataFrame()
    oof_b = pd.concat(parts_b, ignore_index=True) if parts_b else pd.DataFrame()
    for oof, pub_p, pub_y in ((oof_a, pub_pa, pub_ya), (oof_b, pub_pb, pub_yb)):
        if not len(oof):
            continue
        oof["p"] = oof["p_blend_raw"].to_numpy(float)
        cals = []
        for fid in sorted(oof["fold_id"].unique()):
            m = oof["fold_id"].eq(fid)
            cal, _gate = ml.gated_calibrator(np.asarray(pub_p, float), np.asarray(pub_y, float))
            cals.append(ml.moneyline_apply(oof.loc[m, "p"].to_numpy(float), cal))
            g = oof.loc[m, "grades_pooled"].astype(bool).to_numpy()
            pub_p.extend(oof.loc[m, "p"].to_numpy(float)[g].tolist())
            pub_y.extend(oof.loc[m, "home_win"].to_numpy(float)[g].tolist())
        oof["p_calibrated"] = np.concatenate([np.asarray(c, float) for c in cals])

    out_dir.mkdir(parents=True, exist_ok=True)
    if len(oof_a):
        oof_a.to_csv(out_dir / "oof_A.csv", index=False)
    if len(oof_b):
        oof_b.to_csv(out_dir / "oof_B.csv", index=False)
    pd.DataFrame(skips).to_csv(out_dir / "fold_skips.csv", index=False)
    merged = None
    if len(oof_a) and len(oof_b):
        merged = oof_a[["game_id", "gameday", "home_win", "grades_pooled", "p",
                        "p_calibrated"] + (["_metric_market"] if has_market else [])].copy()
        merged = merged.rename(columns={"p": "p_A", "p_calibrated": "p_A_cal",
                                        "grades_pooled": "grades_A"})
        tmp = oof_b[["game_id", "p", "p_calibrated", "grades_pooled"]].copy()
        tmp = tmp.rename(columns={"p": "p_B", "p_calibrated": "p_B_cal",
                                  "grades_pooled": "grades_B"})
        merged = merged.merge(tmp, on="game_id", how="inner")
        merged.to_csv(out_dir / "oof_merged.csv", index=False)

    rows = []
    if merged is not None and len(merged):
        ga = merged["grades_A"].astype(bool).to_numpy()
        gb = merged["grades_B"].astype(bool).to_numpy()
        gboth = ga & gb
        for arm, col in (("A", "p_A"), ("B", "p_B")):
            m = gboth
            rows.append({"subset": "pooled", "arm": arm,
                         **_binary_metrics(merged.loc[m, col].to_numpy(float),
                                           merged.loc[m, "home_win"].to_numpy(float))})
            rows.append({"subset": "pooled_cal", "arm": arm,
                         **_binary_metrics(merged.loc[m, col + "_cal"].to_numpy(float),
                                           merged.loc[m, "home_win"].to_numpy(float))})
        if has_market:
            mk = pd.to_numeric(merged["_metric_market"], errors="coerce").to_numpy(float)
            for arm, col in (("A", "p_A"), ("B", "p_B")):
                p = pd.to_numeric(merged[col], errors="coerce").to_numpy(float)
                y = pd.to_numeric(merged["home_win"], errors="coerce").to_numpy(float)
                edge = np.abs(p - mk) > (0.01 + 1e-9)
                m = gboth & np.isfinite(mk) & edge
                r = _binary_metrics(p[m], y[m])
                r["subset"] = "own_edge_gt1pp"
                r["arm"] = arm
                rows.append(r)
    metrics = pd.DataFrame(rows)
    if len(metrics):
        metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary = {
        "sport": sport,
        "scenario_A": "incumbent ensemble, offset 0, no market input",
        "scenario_B": "EN logit init_score + tree residual, log-loss, raw sides allowed, no market/F0/SI",
        "seed_note": f"harness numpy seed {int(seed)}; members use fixed config.RANDOM_SEED",
        "n_folds": int(len(folds)),
        "n_skipped_folds": int(len(skips)),
        "n_oof_A": int(len(oof_a)),
        "n_oof_B": int(len(oof_b)),
        "n_merged": int(len(merged)) if merged is not None else 0,
        "has_market_slice": bool(has_market),
        "weights_A": prior_w_a,
        "weights_B": prior_w_b,
        "metrics": metrics.to_dict(orient="records") if len(metrics) else [],
        "source_commit": "recorded by the Kaggle run cell (git log -1)",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float)[:20000], flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True, choices=("nba", "nhl"))
    ap.add_argument("--out", default="")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out = Path(args.out or f"resid_stack/{args.sport}")
    t0 = time.time()
    run_sport(args.sport, out, max_folds=args.max_folds, seed=args.seed)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
