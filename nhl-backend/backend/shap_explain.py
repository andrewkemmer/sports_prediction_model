"""Per-game SHAP attributions for the NHL moneyline ensemble (display only).

Structural mirror of the NFL explainability contract
(``shap_game_<game_id>.csv`` → feature / shap_value / signed_effect /
perspective_team) with the NHL ensemble's semantics: attributions are
averaged across the TREE members (xgboost / lightgbm) in log-odds space and
blended with the deployed adaptive weights — the same members that own the
tree-family view of the production blend. The linear member (elastic-net) is
excluded exactly like MLB (its scaled input space has no leaf-path
attribution).

FAVORED-team perspective: the model outputs P(home win). When the AWAY team
is favored (p_home < 0.5) the attributions are negated so positive always
means "pushes the favorite toward winning" — the same convention MLB uses.

Output: data_delivery/nhl_shap_game_<game_id>.csv (one file per slate game).
"""
from __future__ import annotations

import logging
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from backend import config
    from backend import features as feat_mod
    from backend import moneyline as ml_mod
except ImportError:  # pragma: no cover - direct script execution
    import config
    import features as feat_mod
    import moneyline as ml_mod

logger = logging.getLogger(__name__)

TREE_MEMBERS = ("xgboost", "lightgbm")
SHAP_GAME_PREFIX = config.SHAP_GAME_PREFIX


def _shap_budget_s() -> float:
    """Wall-clock budget for the whole SHAP pass (2026-10-22 remediation).

    The 2026-10-21 remote run spent ~13 silent minutes between the injury
    history write and the SHAP completion line for a 2-game slate — the
    identical block took ~10s on 2026-10-05 with the same code path, so
    the cost is host-level (CPU steal on the shared Kaggle host), not the
    models. SHAP is display-only and every caller already tolerates its
    absence (the frontend renders a 'no file' state), so a stalled pass
    must degrade to missing files, never to a blown pipeline budget.
    ``NHL_SHAP_BUDGET_S`` overrides the default for a run that needs more
    (or 0/negative to skip the pass entirely with a loud log line).
    """
    try:
        return float(os.environ.get("NHL_SHAP_BUDGET_S", "") or 300.0)
    except (TypeError, ValueError):
        return 300.0


def compute_nhl_shap_per_game(bundle: dict, games: pd.DataFrame,
                              out_dir: Path) -> int:
    """Write one SHAP CSV per slate game from the deployed ensemble bundle.

    ``bundle`` is the persisted ``nhl_ensemble_latest.joblib`` dict (the
    SAME object the serving path loads — never a refit). Returns the number
    of files written. Zero-attribution CSVs are never written: a game whose
    members cannot be explained renders the frontend's 'no file' state
    (nothing fabricated).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import shap
    except ImportError:
        logger.warning("shap not available — no NHL SHAP files written")
        return 0

    models = bundle.get("moneyline_models") or {}
    weights = bundle.get("ensemble_weights") or {}
    if not models or not len(games):
        return 0

    if _shap_budget_s() <= 0:
        logger.warning("SHAP pass skipped: NHL_SHAP_BUDGET_S=%s (non-positive) "
                        "— display-only attributions off for this run", 
                        os.environ.get("NHL_SHAP_BUDGET_S", ""))
        return 0
    _deadline = time.monotonic() + _shap_budget_s()
    written = 0
    # Explainers built ONCE per tree member (the MLB pattern). Feature
    # columns come from the full games frame via the shared member_matrix
    # builder — the exact matrix the members consume at predict time.
    explainers: dict[str, object] = {}
    for name in TREE_MEMBERS:
        if time.monotonic() > _deadline:
            logger.warning("SHAP pass ran out of budget (%.0fs) during "
                            "explainer init — %d game(s) unattributed",
                            _shap_budget_s(), len(games))
            return written
        model = models.get(name)
        if model is None:
            continue
        try:
            # shap >=0.47 moved the LightGBM binary output to a list of
            # arrays and announces it inside ``TreeExplainer.__init__`` —
            # harmless here (``shap_values`` results are normalized to the
            # log-odds view below), but the announcement repeated per game
            # and buried the run log's real warnings.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                ex = shap.TreeExplainer(model)
            explainers[name] = ex
        except Exception as exc:  # noqa: BLE001
            logger.warning("TreeExplainer init failed for %s: %s", name, exc)
    if not explainers:
        return 0
    # Scenario E (2026-12-16): XGBoost and LightGBM use different views, so
    # each member keeps its own ordered column list for attribution.
    member_cols = {name: list(ml_mod.member_matrix(name, games).columns)
                   for name in explainers}

    for idx, row in games.iterrows():
        if time.monotonic() > _deadline:
            logger.warning("SHAP pass ran out of budget (%.0fs) — "
                            "attributed %d of %d slate game(s), the rest "
                            "keep the frontend 'no file' state",
                            _shap_budget_s(), written, len(games))
            break
        one = games.loc[[idx]]
        per_member = []
        for name, ex in explainers.items():
            pre = (bundle.get("moneyline_preprocessors") or {}).get(name)
            try:
                # XGB's true pandas categories must retain their static
                # vocabulary at explanation time, just as at predict time.
                X = (ml_mod.member_fit_input(name, ml_mod.member_matrix(name, one), pre)
                     if name == "xgboost" else ml_mod.member_matrix_ndarray(name, one, pre))
                # The list-output notice also fires from ``shap_values`` per
                # call, not only at explainer init — suppress both seams or
                # the log drowns again (the 2026-09-28 01:30 run showed the
                # init-only wrap was not enough).
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    raw = ex.shap_values(X)
                # Binary output shapes vary by explainer version/member:
                # normalize to the log-odds view (class-1 minus class-0).
                if isinstance(raw, list):
                    arrs = [np.asarray(a, dtype=float) for a in raw]
                    sv = (arrs[1] - arrs[0]) if len(arrs) == 2 else arrs[0]
                else:
                    arr = np.asarray(raw, dtype=float)
                    if arr.ndim == 3 and arr.shape[-1] == 2:
                        sv = arr[..., 1] - arr[..., 0]
                    else:
                        sv = arr
                sv = np.ravel(sv)
                cols = member_cols[name]
                if sv.size == 0 or sv.size != len(cols):
                    logger.warning(
                        "SHAP size mismatch for %s/%s: %d values, expected %d "
                        "— excluding member from attributions.",
                        row.get("game_id"), name, sv.size, len(cols))
                    continue
                per_member.append((name, {c: float(v)
                                          for c, v in zip(cols, sv)}))
            except Exception as exc:  # noqa: BLE001
                logger.warning("SHAP failed for %s/%s: %s",
                               row.get("game_id"), name, exc)

        if not per_member:
            continue

        # Weighted blend in log-odds space: the tree members' attributions
        # are summed per member (log-odds additive), then combined with the
        # SAME adaptive weights the ensemble blend uses (renormalized over
        # the members that produced values). Members have different feature
        # sets (XGBoost raw-side vs LightGBM full tree), so the blend runs
        # over the column union with absent columns contributing zero
        # (NBA parity).
        w = np.array([float(weights.get(n, 0.0)) for n, _ in per_member])
        if w.sum() <= 0:
            continue
        w = w / w.sum()
        cols: list[str] = []
        for _, contrib in per_member:
            for col in contrib:
                if col not in cols:
                    cols.append(col)
        avg = {col: sum(w_i * contrib.get(col, 0.0)
                        for w_i, (_, contrib) in zip(w, per_member))
               for col in cols}

        # Favored-team perspective (P(home win) model output).
        p_home = row.get("home_win_prob_model")
        perspective = str(row.get("home_team", "") or "HOME")
        try:
            if pd.notna(p_home) and float(p_home) < 0.5:
                avg = {col: -val for col, val in avg.items()}
                perspective = str(row.get("away_team", "") or "AWAY")
        except (TypeError, ValueError):
            pass

        shap_values = {c: round(float(avg[c]), 6) for c in cols}
        rows = [{"feature": feat,
                 "shap_value": val,
                 "signed_effect": "positive" if val > 0 else "negative",
                 "perspective_team": perspective}
                for feat, val in sorted(shap_values.items(),
                                        key=lambda kv: abs(kv[1]),
                                        reverse=True)]
        gid = str(row["game_id"])
        pd.DataFrame(rows).to_csv(
            out_dir / f"{SHAP_GAME_PREFIX}_{gid}.csv", index=False)
        written += 1

    logger.info("NHL SHAP attributions written for %d games", written)
    return written
