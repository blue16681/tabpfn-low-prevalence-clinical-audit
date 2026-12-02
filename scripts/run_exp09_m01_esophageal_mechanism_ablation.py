from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.utils import resample
from xgboost import XGBClassifier

from run_exp04_m01_smoke import SEED
from run_exp08_m01_esophageal_low_prevalence import (
    DATA,
    compute_ece,
    load_esophageal_split,
    top_k_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
EXP08_JSON = ROOT / "results" / "metrics" / "08_m01_esophageal_low_prevalence.json"
OUT = ROOT / "results" / "metrics" / "09_m01_esophageal_mechanism_ablation.json"
N_BOOTSTRAPS = 5
N_HPO_ITER = 25

# Aligned with Shaktah et al. (2026) Table 2 LightGBM search space
LGBM_PARAM_DIST = {
    "n_estimators": [50, 100, 150, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 3, 5, 7, 10],
    "min_child_samples": [5, 10, 20, 50],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
}

XGB_PARAM_DIST = {
    "n_estimators": [50, 100, 150, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "max_depth": [2, 3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1.0, 3.0, 5.0, 10.0],
}


def score_probs(y_test: np.ndarray, p: np.ndarray, elapsed: float) -> dict:
    p2, r2 = top_k_metrics(y_test, p, 0.02)
    p5, r5 = top_k_metrics(y_test, p, 0.05)
    return {
        "auroc": float(roc_auc_score(y_test, p)),
        "auprc": float(average_precision_score(y_test, p)),
        "brier": float(brier_score_loss(y_test, p)),
        "ece_10bin": compute_ece(y_test, p, 10),
        "mean_pred_prob": float(np.mean(p)),
        "precision_at_top_2pct": p2,
        "recall_at_top_2pct": r2,
        "precision_at_top_5pct": p5,
        "recall_at_top_5pct": r5,
        "fit_predict_seconds": float(elapsed),
    }


def fit_eval_model(model, X_train, y_train, X_test, y_test) -> dict:
    start = time.perf_counter()
    model.fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    elapsed = time.perf_counter() - start
    return score_probs(y_test, p, elapsed)


def tune_search(estimator, param_dist, scoring: str, X_train, y_train, seed: int):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=N_HPO_ITER,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        random_state=seed,
        refit=True,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    return search.best_estimator_, search.best_params_, float(elapsed)


if __name__ == "__main__":
    X_train, y_train = load_esophageal_split(DATA / "train.csv")
    X_test, y_test = load_esophageal_split(DATA / "test.csv")

    exp08 = json.loads(EXP08_JSON.read_text(encoding="utf-8"))
    tabpfn_ref = {
        r["bootstrap"]: r
        for r in exp08["per_bootstrap"]
        if r["model"] == "TabPFN_v2.5_default"
    }

    rows = []
    best_params_log = []
    for b in range(N_BOOTSTRAPS):
        boot_seed = SEED + b
        X_boot, y_boot = resample(
            X_train, y_train, replace=True, random_state=boot_seed, stratify=y_train
        )
        pos_ratio = float(np.sum(y_boot == 0) / max(1, np.sum(y_boot == 1)))

        # 1. Default LightGBM reference
        lgb_def = LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1)
        m_def = fit_eval_model(lgb_def, X_boot, y_boot, X_test, y_test)
        rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_default_ref", **m_def})

        # 2. LightGBM HPO (AUROC)
        lgb_auroc, p_auroc, t_auroc = tune_search(
            LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
            LGBM_PARAM_DIST,
            "roc_auc",
            X_boot,
            y_boot,
            boot_seed,
        )
        probs = lgb_auroc.predict_proba(X_test)[:, list(lgb_auroc.classes_).index(1)]
        rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_HPO_AUROC", **score_probs(y_test, probs, t_auroc)})

        # 3. LightGBM HPO (AUPRC)
        lgb_auprc, p_auprc, t_auprc = tune_search(
            LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
            LGBM_PARAM_DIST,
            "average_precision",
            X_boot,
            y_boot,
            boot_seed,
        )
        probs = lgb_auprc.predict_proba(X_test)[:, list(lgb_auprc.classes_).index(1)]
        rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_HPO_AUPRC", **score_probs(y_test, probs, t_auprc)})

        # 4. LightGBM HPO (AUPRC) + Platt / Isotonic calibration inside X_boot
        for cal_method, cal_label in (("sigmoid", "Platt"), ("isotonic", "Isotonic")):
            cal_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=boot_seed)
            cal_clf = CalibratedClassifierCV(
                LGBMClassifier(random_state=SEED, verbose=-1, **p_auprc),
                method=cal_method,
                cv=cal_cv,
            )
            m_cal = fit_eval_model(cal_clf, X_boot, y_boot, X_test, y_test)
            m_cal["fit_predict_seconds"] += t_auprc
            rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": f"LightGBM_HPO_AUPRC_{cal_label}", **m_cal})

        # 5. LightGBM weighted HPO (AUPRC)
        lgb_w_dist = {**LGBM_PARAM_DIST, "scale_pos_weight": [1.0, 5.0, 10.0, pos_ratio]}
        lgb_w, p_w, t_w = tune_search(
            LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
            lgb_w_dist,
            "average_precision",
            X_boot,
            y_boot,
            boot_seed,
        )
        probs = lgb_w.predict_proba(X_test)[:, list(lgb_w.classes_).index(1)]
        rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_weighted_HPO_AUPRC", **score_probs(y_test, probs, t_w)})

        # 6. XGBoost HPO (AUPRC) + Platt
        xgb_auprc, p_xgb, t_xgb = tune_search(
            XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1),
            XGB_PARAM_DIST,
            "average_precision",
            X_boot,
            y_boot,
            boot_seed,
        )
        probs = xgb_auprc.predict_proba(X_test)[:, list(xgb_auprc.classes_).index(1)]
        rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "XGBoost_HPO_AUPRC", **score_probs(y_test, probs, t_xgb)})

        cal_xgb = CalibratedClassifierCV(
            XGBClassifier(random_state=SEED, eval_metric="logloss", **p_xgb),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=boot_seed),
        )
        m_xcal = fit_eval_model(cal_xgb, X_boot, y_boot, X_test, y_test)
        m_xcal["fit_predict_seconds"] += t_xgb
        rows.append({"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "XGBoost_HPO_AUPRC_Platt", **m_xcal})

        best_params_log.append({
            "bootstrap": b + 1,
            "lgbm_auroc": p_auroc,
            "lgbm_auprc": p_auprc,
            "lgbm_weighted_auprc": p_w,
            "xgb_auprc": p_xgb,
        })
        print(f"Completed bootstrap {b+1}/{N_BOOTSTRAPS}")

    metric_keys = [
        "auroc",
        "auprc",
        "brier",
        "ece_10bin",
        "mean_pred_prob",
        "precision_at_top_2pct",
        "recall_at_top_2pct",
        "precision_at_top_5pct",
        "recall_at_top_5pct",
        "fit_predict_seconds",
    ]
    summary = {}
    for model_name in sorted({r["model"] for r in rows}):
        m_rows = [r for r in rows if r["model"] == model_name]
        paired_delta_auprc = [
            r["auprc"] - tabpfn_ref[r["bootstrap"]]["auprc"] for r in m_rows
        ]
        summary[model_name] = {
            k: {
                "mean": float(np.mean([r[k] for r in m_rows])),
                "sample_sd": float(np.std([r[k] for r in m_rows], ddof=1)),
            }
            for k in metric_keys
        }
        summary[model_name]["paired_delta_auprc_vs_tabpfn"] = {
            "mean": float(np.mean(paired_delta_auprc)),
            "sample_sd": float(np.std(paired_delta_auprc, ddof=1)),
            "wins_over_tabpfn": int(sum(d > 0 for d in paired_delta_auprc)),
        }

    output = {
        "experiment": "09_m01_esophageal_mechanism_ablation",
        "status": "mechanism_ablation_pilot",
        "protocol": {
            "n_bootstraps": N_BOOTSTRAPS,
            "bootstrap_seeds": [SEED + i for i in range(N_BOOTSTRAPS)],
            "n_hpo_iter": N_HPO_ITER,
            "inner_cv_folds": 3,
            "calibration_cv_folds": 5,
            "leakage_guard": "All HPO, weighting, and calibration are fit strictly inside X_boot, y_boot.",
            "tabpfn_reference": "Loaded per-bootstrap TabPFN_v2.5_default from 08_m01_esophageal_low_prevalence.json (identical seeds 91311-91315).",
        },
        "best_params_per_bootstrap": best_params_log,
        "per_bootstrap": rows,
        "summary_mean_and_sample_sd": summary,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
