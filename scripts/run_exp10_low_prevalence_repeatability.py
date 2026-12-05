from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import resample
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp08_m01_esophageal_low_prevalence import compute_ece, top_k_metrics


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "metrics" / "10_low_prevalence_repeatability.json"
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


def load_openml_binary(data_id: int, positive_label: str):
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X = ds.data.copy()
    y = (ds.target.astype(str).str.strip() == positive_label).astype(int).to_numpy()
    return X, y


def preprocess_fit_transform(X_train: pd.DataFrame, X_test: pd.DataFrame):
    cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    X_tr = X_train.copy()
    X_te = X_test.copy()
    if num_cols:
        for c in num_cols:
            X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce")
            X_te[c] = pd.to_numeric(X_te[c], errors="coerce")
    if cat_cols:
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(object).where(X_tr[c].notna(), "Missing").astype(str)
            X_te[c] = X_te[c].astype(object).where(X_te[c].notna(), "Missing").astype(str)

    blocks = []
    if num_cols:
        blocks.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        blocks.append(
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="Missing"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)
    X_tr_arr = np.asarray(ct.fit_transform(X_tr), dtype=np.float32)
    X_te_arr = np.asarray(ct.transform(X_te), dtype=np.float32)
    return X_tr_arr, X_te_arr


def eval_tabpfn(X_boot, y_boot, X_test, y_test):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    model = TabPFNClassifier(
        model_path=str(CHECKPOINT),
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=SEED,
    )
    start = time.perf_counter()
    model.fit(X_boot, y_boot)
    p = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    m = score_probs(y_test, p, elapsed)
    m["peak_cuda_allocated_bytes"] = peak
    return m


def run_dataset(name: str, data_id: int, positive_label: str):
    X_df, y = load_openml_binary(data_id, positive_label)
    X_tr_df, X_te_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_train, X_test = preprocess_fit_transform(X_tr_df, X_te_df)
    print(
        f"=== Dataset {name} (OpenML {data_id}): train={X_train.shape}, test={X_test.shape}, "
        f"train_prev={np.mean(y_train):.4f}, test_prev={np.mean(y_test):.4f} ==="
    )

    rows = []
    oom_events = []
    for b in range(N_BOOTSTRAPS):
        boot_seed = SEED + b
        X_boot, y_boot = resample(
            X_train, y_train, replace=True, random_state=boot_seed, stratify=y_train
        )

        # 1. TabPFN 2.5 default
        try:
            m_tp = eval_tabpfn(X_boot, y_boot, X_test, y_test)
            rows.append({"dataset": name, "bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "TabPFN_v2.5_default", **m_tp})
        except torch.cuda.OutOfMemoryError as exc:
            oom_events.append({"dataset": name, "bootstrap": b + 1, "error": str(exc)})
            torch.cuda.empty_cache()

        # 2. LightGBM default
        m_def = fit_eval_model(
            LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1),
            X_boot, y_boot, X_test, y_test,
        )
        rows.append({"dataset": name, "bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_default", **m_def})

        # 3. LightGBM HPO (AUPRC)
        lgb_auprc, p_lgb, t_lgb = tune_search(
            LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1),
            LGBM_PARAM_DIST,
            "average_precision",
            X_boot, y_boot, boot_seed,
        )
        probs = lgb_auprc.predict_proba(X_test)[:, list(lgb_auprc.classes_).index(1)]
        rows.append({"dataset": name, "bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_HPO_AUPRC", **score_probs(y_test, probs, t_lgb)})

        # 4. LightGBM HPO (AUPRC) + Platt
        cal_lgb = CalibratedClassifierCV(
            LGBMClassifier(random_state=SEED, verbose=-1, **p_lgb),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=boot_seed),
        )
        m_lcal = fit_eval_model(cal_lgb, X_boot, y_boot, X_test, y_test)
        m_lcal["fit_predict_seconds"] += t_lgb
        rows.append({"dataset": name, "bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "LightGBM_HPO_AUPRC_Platt", **m_lcal})

        # 5. XGBoost HPO (AUPRC) + Platt
        xgb_auprc, p_xgb, t_xgb = tune_search(
            XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1),
            XGB_PARAM_DIST,
            "average_precision",
            X_boot, y_boot, boot_seed,
        )
        cal_xgb = CalibratedClassifierCV(
            XGBClassifier(random_state=SEED, eval_metric="logloss", **p_xgb),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=boot_seed),
        )
        m_xcal = fit_eval_model(cal_xgb, X_boot, y_boot, X_test, y_test)
        m_xcal["fit_predict_seconds"] += t_xgb
        rows.append({"dataset": name, "bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": "XGBoost_HPO_AUPRC_Platt", **m_xcal})
        print(f"  [{name}] bootstrap {b+1}/{N_BOOTSTRAPS} done")

    tabpfn_by_b = {r["bootstrap"]: r for r in rows if r["model"] == "TabPFN_v2.5_default"}
    metric_keys = [
        "auroc", "auprc", "brier", "ece_10bin", "mean_pred_prob",
        "precision_at_top_2pct", "recall_at_top_2pct",
        "precision_at_top_5pct", "recall_at_top_5pct", "fit_predict_seconds",
    ]
    summary = {}
    for model_name in sorted({r["model"] for r in rows}):
        m_rows = [r for r in rows if r["model"] == model_name]
        summary[model_name] = {
            k: {
                "mean": float(np.mean([r[k] for r in m_rows])),
                "sample_sd": float(np.std([r[k] for r in m_rows], ddof=1)) if len(m_rows) > 1 else 0.0,
            }
            for k in metric_keys
        }
        if model_name != "TabPFN_v2.5_default" and len(tabpfn_by_b) == len(m_rows):
            deltas = [r["auprc"] - tabpfn_by_b[r["bootstrap"]]["auprc"] for r in m_rows]
            summary[model_name]["paired_delta_auprc_vs_tabpfn"] = {
                "mean": float(np.mean(deltas)),
                "sample_sd": float(np.std(deltas, ddof=1)),
                "wins_over_tabpfn": int(sum(d > 0 for d in deltas)),
            }

    return {
        "openml_id": data_id,
        "positive_label": positive_label,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features_after_encoding": int(X_train.shape[1]),
        "train_prevalence": float(np.mean(y_train)),
        "test_prevalence": float(np.mean(y_test)),
        "oom_events": oom_events,
        "summary_mean_and_sample_sd": summary,
        "per_bootstrap": rows,
    }


if __name__ == "__main__":
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    datasets_spec = [
        ("mammography_openml310", 310, "1"),
        ("sick_thyroid_openml38", 38, "sick"),
        ("ann_thyroid_rare_openml40497", 40497, "1"),
    ]
    results = {}
    for name, did, pos_lbl in datasets_spec:
        results[name] = run_dataset(name, did, pos_lbl)

    output = {
        "experiment": "10_low_prevalence_repeatability",
        "status": "cross_dataset_repeatability_pilot",
        "protocol": {
            "n_bootstraps": N_BOOTSTRAPS,
            "bootstrap_seeds": [SEED + i for i in range(N_BOOTSTRAPS)],
            "split": "70/30 stratified train/test per dataset (seed=91311)",
            "preprocessing": "Median imputation (numeric) + OneHotEncoder (categorical) fit strictly on X_train",
            "hpo": "25-trial RandomizedSearchCV (3-fold CV, scoring=average_precision) + 5-fold Platt calibration inside X_boot",
        },
        "environment": {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "datasets": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
