from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp15_leakage_free_audit import LGBM_REG_DIST, XGB_REG_DIST, oof_bag_and_temp_scale, tune_clean
from run_exp16b_external_clinical_benchmark import CAT_REG_DIST, preprocess_fold
from run_exp17_final_remediation import PHYSIONET_CSV


ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "metrics" / "checkpoints_17"
OUT_NPZ = CKPT_DIR / "physionet_5fold_oof_preds.npz"


if __name__ == "__main__":
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    if not PHYSIONET_CSV.exists():
        raise FileNotFoundError(PHYSIONET_CSV)

    p_df = pd.read_csv(PHYSIONET_CSV)
    y_all = p_df["y"].to_numpy(dtype=int)
    X_all = p_df.drop(columns=["y"])
    n_total = len(y_all)

    # Warmup GPU once
    tp_warm = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED)
    tp_warm.fit(np.random.randn(64, 10).astype(np.float32), np.array([0, 1] * 32))
    _ = tp_warm.predict_proba(np.random.randn(16, 10).astype(np.float32))

    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_all, y_all))
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    oof_preds = {
        "TabPFN_v2.5": np.zeros(n_total, dtype=np.float64),
        "CatBoost_Bag": np.zeros(n_total, dtype=np.float64),
        "LightGBM_Bag": np.zeros(n_total, dtype=np.float64),
        "XGBoost_Bag": np.zeros(n_total, dtype=np.float64),
        "LogReg_CV": np.zeros(n_total, dtype=np.float64),
    }

    for f_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
        fold_npz = CKPT_DIR / f"physionet_oof_fold{f_idx}.npz"
        if fold_npz.exists():
            saved = np.load(fold_npz)
            for k in oof_preds:
                oof_preds[k][te_idx] = saved[k]
            print(f"[PhysioNet OOF] Loaded cached fold {f_idx}/5", flush=True)
            continue

        t_f0 = time.perf_counter()
        f_seed = SEED + f_idx
        X_tr, X_te = preprocess_fold(X_all.iloc[tr_idx], X_all.iloc[te_idx])
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]

        # 1. TabPFN v2.5
        tp = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=f_seed)
        tp.fit(X_tr, y_tr)
        p_tp = tp.predict_proba(X_te)[:, list(tp.classes_).index(1)].astype(np.float64)

        # 2. LogReg-CV (neg_log_loss)
        sc = StandardScaler()
        lrcv = LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 12),
            cv=5,
            scoring="neg_log_loss",
            max_iter=2000,
            random_state=f_seed,
        )
        lrcv.fit(sc.fit_transform(X_tr), y_tr)
        p_lr = lrcv.predict_proba(sc.transform(X_te))[:, list(lrcv.classes_).index(1)].astype(np.float64)

        # 3. LightGBM-Bag
        _, best_lgb, _ = tune_clean(LGBMClassifier(random_state=f_seed, verbose=-1, n_jobs=1), LGBM_REG_DIST, X_tr, y_tr, f_seed)
        (p_lgb, _), _, _ = oof_bag_and_temp_scale(lambda: LGBMClassifier(random_state=f_seed, verbose=-1, **best_lgb), X_tr, y_tr, X_te, f_seed)

        # 4. XGBoost-Bag
        _, best_xgb, _ = tune_clean(XGBClassifier(random_state=f_seed, eval_metric="logloss", n_jobs=1), XGB_REG_DIST, X_tr, y_tr, f_seed)
        (p_xgb, _), _, _ = oof_bag_and_temp_scale(lambda: XGBClassifier(random_state=f_seed, eval_metric="logloss", **best_xgb), X_tr, y_tr, X_te, f_seed)

        # 5. CatBoost-Bag
        _, best_cat, _ = tune_clean(CatBoostClassifier(random_seed=f_seed, verbose=0, thread_count=1), CAT_REG_DIST, X_tr, y_tr, f_seed)
        (p_cat, _), _, _ = oof_bag_and_temp_scale(lambda: CatBoostClassifier(random_seed=f_seed, verbose=0, thread_count=-1, **best_cat), X_tr, y_tr, X_te, f_seed)

        fold_dict = {
            "te_idx": te_idx,
            "TabPFN_v2.5": p_tp,
            "CatBoost_Bag": p_cat.astype(np.float64),
            "LightGBM_Bag": p_lgb.astype(np.float64),
            "XGBoost_Bag": p_xgb.astype(np.float64),
            "LogReg_CV": p_lr,
        }
        np.savez_compressed(fold_npz, **fold_dict)
        for k in oof_preds:
            oof_preds[k][te_idx] = fold_dict[k]
        print(
            f"[PhysioNet OOF] Fold {f_idx}/5 done in {time.perf_counter()-t_f0:.1f}s | "
            f"TabPFN AUPRC={average_precision_score(y_te, p_tp):.4f}, Cat={average_precision_score(y_te, p_cat):.4f}",
            flush=True,
        )

    np.savez_compressed(OUT_NPZ, y_true=y_all, **oof_preds)
    print(f"Saved full 5-fold OOF predictions to {OUT_NPZ}", flush=True)
    for k, p in oof_preds.items():
        print(f"  OOF {k:14s}: AUROC={roc_auc_score(y_all, p):.4f}, AUPRC={average_precision_score(y_all, p):.4f}", flush=True)
