from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.utils import resample
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "M01_public_sources" / "esophageal"
OUT = ROOT / "results" / "metrics" / "08_m01_esophageal_low_prevalence.json"
N_BOOTSTRAPS = 5

FEATURE_COLUMNS = [f"f{i}" for i in range(1, 106)] + [
    "Sex",
    "Age",
    "Urban_rural",
    "Smoker",
    "SmokingIndex",
    "SmokingExtent",
    "Drinking",
    "DrinkingExtent",
    "Flush",
    "Pickled",
    "HotFood",
    "TooothLoss",
    "ToothLossNumber",
    "GICancer",
    "FamilyHistory",
]
TARGET = "GroundTruth_bi"


def load_esophageal_split(path: Path):
    df = pd.read_csv(path, sep=",", header=0, encoding="gbk", low_memory=False)
    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    y = pd.to_numeric(df[TARGET], errors="raise").to_numpy(dtype=int)
    return X, y


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def top_k_metrics(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> tuple[float, float]:
    k = max(1, int(round(len(y_true) * frac)))
    order = np.argsort(-y_prob, kind="mergesort")[:k]
    hits = float(np.sum(y_true[order]))
    precision = hits / k
    recall = hits / float(np.sum(y_true))
    return float(precision), float(recall)


def make_models():
    return {
        "LogisticRegression_author_repo": LogisticRegression(max_iter=500, random_state=SEED),
        "RandomForest_author_repo": RandomForestClassifier(n_estimators=50, max_depth=3, random_state=SEED),
        "ExtraTrees_author_repo": ExtraTreesClassifier(n_estimators=100, random_state=SEED),
        "GradientBoosting_author_repo": GradientBoostingClassifier(n_estimators=100, random_state=SEED),
        "LightGBM_author_repo": LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1),
        "XGBoost_default": XGBClassifier(n_estimators=100, random_state=SEED, eval_metric="logloss"),
        "TabPFN_v2.5_default": TabPFNClassifier(
            model_path=str(CHECKPOINT),
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=SEED,
        ),
    }


def fit_and_score(model, X_train, y_train, X_test, y_test):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    pos_idx = list(model.classes_).index(1)
    p = prob[:, pos_idx]
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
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
        "peak_cuda_allocated_bytes": peak,
    }


if __name__ == "__main__":
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    X_train, y_train = load_esophageal_split(DATA / "train.csv")
    X_test, y_test = load_esophageal_split(DATA / "test.csv")

    rows = []
    oom_events = []
    for b in range(N_BOOTSTRAPS):
        boot_seed = SEED + b
        X_boot, y_boot = resample(
            X_train, y_train, replace=True, random_state=boot_seed, stratify=y_train
        )
        for model_name, model in make_models().items():
            try:
                metrics = fit_and_score(model, X_boot, y_boot, X_test, y_test)
                row = {"bootstrap": b + 1, "bootstrap_seed": boot_seed, "model": model_name, **metrics}
                rows.append(row)
                print(
                    f"[b={b+1}] {model_name}: AUROC={metrics['auroc']:.4f}, "
                    f"AUPRC={metrics['auprc']:.4f}, Brier={metrics['brier']:.5f}, "
                    f"time={metrics['fit_predict_seconds']:.2f}s"
                )
            except torch.cuda.OutOfMemoryError as exc:
                oom_events.append({"bootstrap": b + 1, "model": model_name, "error": str(exc)})
                print(f"[b={b+1}] {model_name}: CUDA OOM ({exc})")
                torch.cuda.empty_cache()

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
        summary[model_name] = {
            k: {
                "mean": float(np.mean([r[k] for r in m_rows])),
                "sample_sd": float(np.std([r[k] for r in m_rows], ddof=1)) if len(m_rows) > 1 else 0.0,
            }
            for k in metric_keys
        }
        summary[model_name]["max_peak_cuda_allocated_bytes"] = int(
            max(r["peak_cuda_allocated_bytes"] for r in m_rows)
        )

    output = {
        "experiment": "08_m01_esophageal_low_prevalence",
        "status": "targeted_pilot_not_full_replication",
        "data": {
            "train_n": int(len(y_train)),
            "train_positive": int(np.sum(y_train)),
            "train_prevalence": float(np.mean(y_train)),
            "test_n": int(len(y_test)),
            "test_positive": int(np.sum(y_test)),
            "test_prevalence": float(np.mean(y_test)),
            "n_features": int(X_train.shape[1]),
            "missing_values_in_120_features": 0,
            "split": "predefined train.csv / test.csv (KeepSplit=True)",
        },
        "protocol": {
            "n_bootstraps": N_BOOTSTRAPS,
            "bootstrap_seeds": [SEED + i for i in range(N_BOOTSTRAPS)],
            "note": "Checked-in author CPU configs for LR/RF/ET/GB/LGBM; default XGBoost; TabPFN v2.5 default checkpoint without HPO.",
        },
        "environment": {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "oom_events": oom_events,
        "per_bootstrap": rows,
        "summary_mean_and_sample_sd": summary,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
