from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.io import arff
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp08_m01_esophageal_low_prevalence import top_k_metrics
from run_exp15_leakage_free_audit import (
    EPS,
    LGBM_REG_DIST,
    XGB_REG_DIST,
    adaptive_ece,
    calibration_slope_intercept,
    net_benefit,
    oof_bag_and_temp_scale,
    tune_clean,
)


ROOT = Path(__file__).resolve().parents[1]
UCI_DIR = ROOT / "data" / "external_uci_validation"
CKPT_DIR = ROOT / "results" / "metrics" / "checkpoints_16b"
OUT = ROOT / "results" / "metrics" / "16b_external_clinical_benchmark.json"

CTG_FEATURES = [
    "LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "MLTV",
    "DL", "DS", "DP", "DR", "Width", "Min", "Max", "Nmax",
    "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency",
]

CAT_REG_DIST = {
    "depth": [4, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "l2_leaf_reg": [1.0, 3.0, 7.0, 15.0],
    "iterations": [150, 300],
}


def load_external_datasets() -> list[tuple[str, pd.DataFrame, np.ndarray]]:
    datasets = []

    # 1. MI Ventricular Fibrillation (UCI 579, strictly admission cols 1..91)
    mi = pd.read_csv(UCI_DIR / "myocardial_infarction" / "MI.data", header=None, na_values="?")
    X_mi = mi.iloc[:, 1:92].copy()
    X_mi.columns = [f"mi_c{i}" for i in range(1, 92)]
    y_mi = mi.iloc[:, 115].astype(int).to_numpy()
    datasets.append(("mi_vfib_4.2pct", X_mi, y_mi))

    # 2. Cervical Cancer Biopsy (UCI 383, drop concurrent screening tests)
    cc = pd.read_csv(UCI_DIR / "cervical_cancer" / "risk_factors_cervical_cancer.csv", na_values="?")
    y_cc = cc["Biopsy"].astype(int).to_numpy()
    X_cc = cc.drop(columns=["Hinselmann", "Schiller", "Citology", "Biopsy"])
    datasets.append(("cervical_biopsy_6.4pct", X_cc, y_cc))

    # 3. Cardiotocography Pathologic (UCI 193, 22 morphological features)
    ctg = pd.read_excel(UCI_DIR / "cardiotocography" / "CTG.xls", sheet_name="Raw Data").dropna(subset=["NSP"])
    X_ctg = ctg[CTG_FEATURES].copy()
    y_ctg = (ctg["NSP"] == 3).astype(int).to_numpy()
    datasets.append(("ctg_pathologic_8.3pct", X_ctg, y_ctg))

    # 4. HCV Fibrosis + Cirrhosis (UCI 571)
    hcv = pd.read_csv(UCI_DIR / "hcv_data" / "hcvdat0.csv")
    y_hcv = hcv["Category"].isin(["2=Fibrosis", "3=Cirrhosis"]).astype(int).to_numpy()
    X_hcv = hcv.drop(columns=["Unnamed: 0", "Category"])
    datasets.append(("hcv_advanced_8.3pct", X_hcv, y_hcv))

    # 5. Heart Disease Severe CAD (UCI 45, 4-hospital cohort, num >= 3)
    dfs_h = []
    for hname, fn in (
        ("cleveland", "processed.cleveland.data"),
        ("hungarian", "processed.hungarian.data"),
        ("switzerland", "processed.switzerland.data"),
        ("va", "processed.va.data"),
    ):
        d = pd.read_csv(UCI_DIR / "heart_disease" / fn, header=None, na_values="?")
        d["site"] = hname
        dfs_h.append(d)
    df_h = pd.concat(dfs_h, ignore_index=True)
    y_h = (df_h[13] >= 3).astype(int).to_numpy()
    X_h = df_h.drop(columns=[13]).copy()
    X_h.columns = [f"hd_c{c}" if isinstance(c, int) else str(c) for c in X_h.columns]
    datasets.append(("heart_severe_14.7pct", X_h, y_h))

    # 6. Thoracic Surgery 1-year Mortality (UCI 277)
    ts_data, _ = arff.loadarff(UCI_DIR / "thoracic_surgery" / "ThoraricSurgery.arff")
    df_ts = pd.DataFrame(ts_data)
    for c in df_ts.select_dtypes(include=["object"]).columns:
        df_ts[c] = df_ts[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    y_ts = (df_ts["Risk1Yr"] == "T").astype(int).to_numpy()
    X_ts = df_ts.drop(columns=["Risk1Yr"])
    datasets.append(("thoracic_1yr_14.9pct", X_ts, y_ts))

    return datasets


def preprocess_fold(X_tr_df: pd.DataFrame, X_te_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cat_cols = X_tr_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X_tr_df.columns if c not in cat_cols]

    X_tr = X_tr_df.copy()
    X_te = X_te_df.copy()
    for c in num_cols:
        X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce")
        X_te[c] = pd.to_numeric(X_te[c], errors="coerce")
    # Drop all-NaN numeric columns inside training fold only
    num_cols = [c for c in num_cols if X_tr[c].notna().any()]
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
    return (
        np.asarray(ct.fit_transform(X_tr), dtype=np.float32),
        np.asarray(ct.transform(X_te), dtype=np.float32),
    )


def eval_full(y_true: np.ndarray, p_raw: np.ndarray, prev_ref: float, elapsed: float) -> dict:
    p_clip = np.clip(p_raw, EPS, 1.0 - EPS)
    p1pi, r1pi = top_k_metrics(y_true, p_raw, prev_ref)
    slope, intercept = calibration_slope_intercept(y_true, p_clip)
    return {
        "auroc": float(roc_auc_score(y_true, p_raw)),
        "auprc": float(average_precision_score(y_true, p_raw)),
        "log_loss": float(log_loss(y_true, p_clip)),
        "brier": float(brier_score_loss(y_true, p_raw)),
        "adaptive_ece_10": adaptive_ece(y_true, p_raw, 10),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "P@1pi": p1pi,
        "R@1pi": r1pi,
        "nb_05pi": net_benefit(y_true, p_raw, max(1e-4, 0.5 * prev_ref)),
        "nb_1pi": net_benefit(y_true, p_raw, prev_ref),
        "nb_2pi": net_benefit(y_true, p_raw, min(0.5, 2.0 * prev_ref)),
        "seconds": float(elapsed),
    }


def load_ds_ckpt(name: str) -> tuple[list[dict], set[int]]:
    path = CKPT_DIR / f"{name}.jsonl"
    done_path = path.with_suffix(".done")
    if not path.exists() or not done_path.exists():
        return [], set()
    done = {int(x) for x in done_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if int(r["fold"]) in done]
    return rows, done


def append_ds_ckpt(name: str, fold_id: int, fold_rows: list[dict]) -> None:
    path = CKPT_DIR / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in fold_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
    with path.with_suffix(".done").open("a", encoding="utf-8") as dfh:
        dfh.write(f"{fold_id}\n")
        dfh.flush()


if __name__ == "__main__":
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    # GPU warmup once
    tp_warm = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED)
    tp_warm.fit(np.random.randn(64, 10).astype(np.float32), np.array([0, 1] * 32))
    _ = tp_warm.predict_proba(np.random.randn(16, 10).astype(np.float32))

    all_datasets = {}
    for ds_name, X_df, y in load_external_datasets():
        rows, done = load_ds_ckpt(ds_name)
        if done:
            print(f"[{ds_name}] Resuming; completed folds: {sorted(done)}", flush=True)

        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
        for f_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_df, y), start=1):
            if f_idx in done:
                continue
            X_tr, X_te = preprocess_fold(X_df.iloc[tr_idx], X_df.iloc[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]
            prev_ref = float(np.mean(y_tr))
            f_seed = SEED + f_idx

            fold_rows = []

            # 1. TabPFN 2.5 default
            tp = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=f_seed)
            t0 = time.perf_counter()
            tp.fit(X_tr, y_tr)
            p_tp = tp.predict_proba(X_te)[:, list(tp.classes_).index(1)]
            t_tp = time.perf_counter() - t0
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "TabPFN_v2.5_default", **eval_full(y_te, p_tp, prev_ref, t_tp)})

            # 2. LogisticRegression (scaled)
            t0 = time.perf_counter()
            sc = StandardScaler()
            lr = LogisticRegression(max_iter=1000, random_state=f_seed)
            lr.fit(sc.fit_transform(X_tr), y_tr)
            p_lr = lr.predict_proba(sc.transform(X_te))[:, list(lr.classes_).index(1)]
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "LogisticRegression_Scaled", **eval_full(y_te, p_lr, prev_ref, time.perf_counter() - t0)})

            # 3. LightGBM symmetric (HPO_Reg + 5FoldBag + TempScale + Platt)
            _, best_lgb, t_lgb_hpo = tune_clean(
                LGBMClassifier(random_state=f_seed, verbose=-1, n_jobs=1),
                LGBM_REG_DIST, X_tr, y_tr, f_seed,
            )
            (p_lgb_bag, t_b), (p_lgb_temp, t_t), (p_lgb_platt, t_p) = oof_bag_and_temp_scale(
                lambda: LGBMClassifier(random_state=f_seed, verbose=-1, **best_lgb),
                X_tr, y_tr, X_te, f_seed,
            )
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "LightGBM_HPO_Reg_5FoldBag", **eval_full(y_te, p_lgb_bag, prev_ref, t_lgb_hpo + t_b)})
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "LightGBM_HPO_Reg_TempScale", **eval_full(y_te, p_lgb_temp, prev_ref, t_lgb_hpo + t_t)})
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "LightGBM_HPO_Reg_Platt", **eval_full(y_te, p_lgb_platt, prev_ref, t_lgb_hpo + t_p)})

            # 4. XGBoost symmetric
            _, best_xgb, t_xgb_hpo = tune_clean(
                XGBClassifier(random_state=f_seed, eval_metric="logloss", n_jobs=1),
                XGB_REG_DIST, X_tr, y_tr, f_seed,
            )
            (p_xgb_bag, t_xb), (p_xgb_temp, t_xt), (p_xgb_platt, t_xp) = oof_bag_and_temp_scale(
                lambda: XGBClassifier(random_state=f_seed, eval_metric="logloss", **best_xgb),
                X_tr, y_tr, X_te, f_seed,
            )
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "XGBoost_HPO_Reg_5FoldBag", **eval_full(y_te, p_xgb_bag, prev_ref, t_xgb_hpo + t_xb)})
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "XGBoost_HPO_Reg_TempScale", **eval_full(y_te, p_xgb_temp, prev_ref, t_xgb_hpo + t_xt)})
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "XGBoost_HPO_Reg_Platt", **eval_full(y_te, p_xgb_platt, prev_ref, t_xgb_hpo + t_xp)})

            # 5. CatBoost symmetric
            _, best_cat, t_cat_hpo = tune_clean(
                CatBoostClassifier(random_seed=f_seed, verbose=0, thread_count=1),
                CAT_REG_DIST, X_tr, y_tr, f_seed,
            )
            (p_cat_bag, t_cb), (p_cat_temp, t_ct), (p_cat_platt, t_cp) = oof_bag_and_temp_scale(
                lambda: CatBoostClassifier(random_seed=f_seed, verbose=0, thread_count=-1, **best_cat),
                X_tr, y_tr, X_te, f_seed,
            )
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "CatBoost_HPO_Reg_5FoldBag", **eval_full(y_te, p_cat_bag, prev_ref, t_cat_hpo + t_cb)})
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "CatBoost_HPO_Reg_TempScale", **eval_full(y_te, p_cat_temp, prev_ref, t_cat_hpo + t_ct)})
            fold_rows.append({"dataset": ds_name, "fold": f_idx, "model": "CatBoost_HPO_Reg_Platt", **eval_full(y_te, p_cat_platt, prev_ref, t_cat_hpo + t_cp)})

            append_ds_ckpt(ds_name, f_idx, fold_rows)
            rows.extend(fold_rows)
            print(f"  [{ds_name}] fold {f_idx}/10 done (saved checkpoint)", flush=True)

        all_datasets[ds_name] = {
            "n_rows": int(len(y)),
            "n_positives": int(np.sum(y)),
            "prevalence": float(np.mean(y)),
            "n_folds": 10,
            "per_fold": rows,
        }
        print(f"=== Completed dataset {ds_name} ===", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"experiment": "16b_external_clinical_benchmark", "datasets": all_datasets}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
