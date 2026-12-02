from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp15_leakage_free_audit import LGBM_REG_DIST, XGB_REG_DIST, oof_bag_and_temp_scale, tune_clean
from run_exp16b_external_clinical_benchmark import CAT_REG_DIST


ROOT = Path(__file__).resolve().parents[1]
RAW_B = ROOT / "data" / "raw" / "physionet2019" / "training_setB"
OUT_CSV = ROOT / "data" / "external_uci_validation" / "physionet2019_b_early6h.csv.gz"

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]


def build_physionet_b_table() -> pd.DataFrame:
    if OUT_CSV.exists():
        print(f"Loading cached {OUT_CSV}", flush=True)
        return pd.read_csv(OUT_CSV)

    files = sorted(RAW_B.glob("*.psv"))
    print(f"Extracting early-6h features from {len(files)} PhysioNet B patients...", flush=True)
    t0 = time.perf_counter()
    records = []
    for p in files:
        df = pd.read_csv(p, sep="|")
        if len(df) < 6:
            continue
        if int(df["SepsisLabel"].iloc[:6].max()) > 0:
            continue
        y = int(df["SepsisLabel"].max() > 0)
        sub = df.iloc[:6]
        row: dict[str, float] = {"y": float(y)}
        for col in VITALS:
            vals = sub[col].to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            row[f"{col}_cnt"] = float(len(valid))
            if len(valid) > 0:
                row[f"{col}_mean"] = float(np.mean(valid))
                row[f"{col}_min"] = float(np.min(valid))
                row[f"{col}_max"] = float(np.max(valid))
                row[f"{col}_last"] = float(valid[-1])
            else:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_min"] = np.nan
                row[f"{col}_max"] = np.nan
                row[f"{col}_last"] = np.nan
        for col in LABS:
            vals = sub[col].to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            row[f"{col}_cnt"] = float(len(valid))
            row[f"{col}_mean"] = float(np.mean(valid)) if len(valid) > 0 else np.nan
        for col in STATIC:
            row[col] = float(sub[col].iloc[0])
        row["ICULOS_start"] = float(sub["ICULOS"].iloc[0])
        records.append(row)

    out_df = pd.DataFrame.from_records(records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False, compression="gzip")
    print(
        f"Built {out_df.shape} in {time.perf_counter()-t0:.1f}s | "
        f"positives={int(out_df['y'].sum())} ({out_df['y'].mean()*100:.2f}%)",
        flush=True,
    )
    return out_df


if __name__ == "__main__":
    df = build_physionet_b_table()
    y = df["y"].to_numpy(dtype=int)
    X_df = df.drop(columns=["y"])

    # Drop any column that is 100% NaN across the fold inside fold prep
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, te_idx = next(skf.split(X_df, y))
    X_tr_raw = X_df.iloc[tr_idx].copy()
    X_te_raw = X_df.iloc[te_idx].copy()
    keep_cols = [c for c in X_tr_raw.columns if X_tr_raw[c].notna().any()]
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(X_tr_raw[keep_cols]).astype(np.float32)
    X_te = imp.transform(X_te_raw[keep_cols]).astype(np.float32)
    y_tr, y_te = y[tr_idx], y[te_idx]
    print(f"Fold 1 probe matrix: X_tr={X_tr.shape}, X_te={X_te.shape}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    tp = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED + 1)
    t0 = time.perf_counter()
    tp.fit(X_tr, y_tr)
    p_tp = tp.predict_proba(X_te)[:, list(tp.classes_).index(1)]
    t_tp = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(
        f"TabPFN Fold 1: AUROC={roc_auc_score(y_te, p_tp):.4f} AUPRC={average_precision_score(y_te, p_tp):.4f} "
        f"time={t_tp:.2f}s peakVRAM={vram_gb:.2f} GiB",
        flush=True,
    )

    t0 = time.perf_counter()
    sc = StandardScaler()
    lrcv = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=5, max_iter=2000, random_state=SEED + 1)
    lrcv.fit(sc.fit_transform(X_tr), y_tr)
    p_lr = lrcv.predict_proba(sc.transform(X_te))[:, list(lrcv.classes_).index(1)]
    print(f"LogRegCV Fold 1: AUROC={roc_auc_score(y_te, p_lr):.4f} AUPRC={average_precision_score(y_te, p_lr):.4f} time={time.perf_counter()-t0:.2f}s", flush=True)

    _, best_lgb, t_lgb_hpo = tune_clean(LGBMClassifier(random_state=SEED + 1, verbose=-1, n_jobs=1), LGBM_REG_DIST, X_tr, y_tr, SEED + 1)
    (p_lgb, t_b), _, _ = oof_bag_and_temp_scale(lambda: LGBMClassifier(random_state=SEED + 1, verbose=-1, **best_lgb), X_tr, y_tr, X_te, SEED + 1)
    print(f"LGBM Fold 1: AUROC={roc_auc_score(y_te, p_lgb):.4f} AUPRC={average_precision_score(y_te, p_lgb):.4f} time={t_lgb_hpo+t_b:.2f}s", flush=True)

    _, best_xgb, t_xgb_hpo = tune_clean(XGBClassifier(random_state=SEED + 1, eval_metric="logloss", n_jobs=1), XGB_REG_DIST, X_tr, y_tr, SEED + 1)
    (p_xgb, t_b), _, _ = oof_bag_and_temp_scale(lambda: XGBClassifier(random_state=SEED + 1, eval_metric="logloss", n_jobs=-1, **best_xgb), X_tr, y_tr, X_te, SEED + 1)
    print(f"XGB Fold 1: AUROC={roc_auc_score(y_te, p_xgb):.4f} AUPRC={average_precision_score(y_te, p_xgb):.4f} time={t_xgb_hpo+t_b:.2f}s", flush=True)

    _, best_cat, t_cat_hpo = tune_clean(CatBoostClassifier(random_seed=SEED + 1, verbose=0, thread_count=1), CAT_REG_DIST, X_tr, y_tr, SEED + 1)
    (p_cat, t_b), _, _ = oof_bag_and_temp_scale(lambda: CatBoostClassifier(random_seed=SEED + 1, verbose=0, thread_count=-1, **best_cat), X_tr, y_tr, X_te, SEED + 1)
    print(f"CatBoost Fold 1: AUROC={roc_auc_score(y_te, p_cat):.4f} AUPRC={average_precision_score(y_te, p_cat):.4f} time={t_cat_hpo+t_b:.2f}s", flush=True)
