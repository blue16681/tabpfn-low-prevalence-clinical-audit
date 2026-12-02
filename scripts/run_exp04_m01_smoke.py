from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from tabpfn import TabPFNClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "M01_public_sources" / "hearing_loss"
OUT = ROOT / "results" / "metrics" / "04_m01_hearing_smoke.json"
CHECKPOINT = ROOT / "models" / "M01_tabpfn25" / "tabpfn-v2.5-classifier-v2.5_default.ckpt"
TARGET = "Diagnoses"
SEED = 91311


def prepare_xy(train_path: Path, test_path: Path):
    train = pd.read_excel(train_path, header=1)
    test = pd.read_excel(test_path, header=1)
    if TARGET not in train.columns or TARGET not in test.columns:
        raise KeyError(f"Expected target {TARGET!r}; got train columns {list(train.columns[:5])}")

    y_train = pd.to_numeric(train.pop(TARGET), errors="raise").astype(int)
    y_test = pd.to_numeric(test.pop(TARGET), errors="raise").astype(int)
    train = train.replace(r"^\s*$", np.nan, regex=True)
    test = test.replace(r"^\s*$", np.nan, regex=True)

    # Follow the paper's stated preprocessing: remove mostly-missing, constant,
    # and high-cardinality categorical columns using training data only.
    keep = []
    for col in train.columns:
        tr = train[col]
        nonnull = tr.dropna()
        if tr.isna().mean() > 0.95 or nonnull.nunique() <= 1:
            continue
        converted = pd.to_numeric(tr, errors="coerce")
        if converted.notna().sum() >= nonnull.shape[0] * 0.98:
            train[col] = converted
            test[col] = pd.to_numeric(test[col], errors="coerce")
        elif nonnull.nunique() > 100:
            continue
        keep.append(col)

    train = train[keep]
    test = test[keep]
    numeric = train.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in train.columns if c not in numeric]
    if numeric:
        train[numeric] = train[numeric].apply(pd.to_numeric, errors="coerce").astype(float)
        test[numeric] = test[numeric].apply(pd.to_numeric, errors="coerce").astype(float)
    if categorical:
        train[categorical] = train[categorical].fillna("Missing").astype(str)
        test[categorical] = test[categorical].fillna("Missing").astype(str)
    transformers = []
    if numeric:
        transformers.append(("num", SimpleImputer(strategy="constant", fill_value=-9), numeric))
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    prep = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    X_train = prep.fit_transform(train)
    X_test = prep.transform(test)
    return X_train, y_train.to_numpy(), X_test, y_test.to_numpy(), train.shape[1]


def score(y_true, probability):
    return {
        "auroc": float(roc_auc_score(y_true, probability)),
        "auprc": float(average_precision_score(y_true, probability)),
    }


def timed_fit_predict(model, X_train, y_train, X_test):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    pos = list(model.classes_).index(1)
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    return score(y_test, probabilities[:, pos]), elapsed, peak


if __name__ == "__main__":
    train_file = DATA / "Discovery Set.xlsx"
    test_file = DATA / "Validation Set.xlsx"
    X_train, y_train, X_test, y_test, n_features = prepare_xy(train_file, test_file)
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Expected binary labels 0/1 in both fixed splits")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Download the official TabPFN 2.5 checkpoint to {CHECKPOINT}")
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "TabPFN-v2.5-default": TabPFNClassifier(
            model_path=str(CHECKPOINT),
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=SEED,
        ),
    }

    results = {
        "experiment": "04_m01_hearing_smoke",
        "status": "smoke_only_not_efficacy_evidence",
        "paper": "Established machine learning matches tabular foundation models in clinical predictions",
        "data": {
            "train_file": train_file.name,
            "test_file": test_file.name,
            "train_n": int(len(y_train)),
            "test_n": int(len(y_test)),
            "train_positive": int(y_train.sum()),
            "test_positive": int(y_test.sum()),
            "features_after_preprocessing": int(n_features),
            "split": "original Mendeley Discovery/Validation split",
        },
        "environment": {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "models": {},
    }
    for name, model in models.items():
        metrics, runtime, peak_memory = timed_fit_predict(model, X_train, y_train, X_test)
        results["models"][name] = {
            **metrics,
            "fit_predict_seconds": runtime,
            "peak_cuda_allocated_bytes": peak_memory,
        }
        print(name, results["models"][name])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
