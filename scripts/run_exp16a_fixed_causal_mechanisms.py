from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp08_m01_esophageal_low_prevalence import DATA as ESOPH_DATA
from run_exp08_m01_esophageal_low_prevalence import load_esophageal_split, top_k_metrics
from run_exp10_low_prevalence_repeatability import load_openml_binary, preprocess_fit_transform
from run_exp15_leakage_free_audit import (
    EPS,
    LGBM_REG_DIST,
    adaptive_ece,
    calibration_slope_intercept,
    oof_bag_and_temp_scale,
    tune_clean,
)


ROOT = Path(__file__).resolve().parents[1]
UCI_DIR = ROOT / "data" / "external_uci_validation"
CKPT_DIR = ROOT / "results" / "metrics" / "checkpoints_16a"
OUT = ROOT / "results" / "metrics" / "16a_fixed_causal_mechanisms.json"

CTG_FEATURES = [
    "LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "MLTV",
    "DL", "DS", "DP", "DR", "Width", "Min", "Max", "Nmax",
    "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency",
]


def load_ckpt_rows(path: Path) -> tuple[list[dict], set[int]]:
    if not path.exists():
        return [], set()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    # A fold is considered complete only if its sentinel marker or expected row count exists;
    # we write a separate .done marker per fold for atomic resume safety.
    done_path = path.with_suffix(".done")
    done_folds = set()
    if done_path.exists():
        done_folds = {int(x) for x in done_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    rows = [r for r in rows if int(r["fold"]) in done_folds]
    return rows, done_folds


def append_fold_ckpt(path: Path, fold_id: int, fold_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in fold_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
    done_path = path.with_suffix(".done")
    with done_path.open("a", encoding="utf-8") as dfh:
        dfh.write(f"{fold_id}\n")
        dfh.flush()


def eval_unclipped(y_true: np.ndarray, p_raw: np.ndarray, prev_ref: float, elapsed: float) -> dict:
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
        "seconds": float(elapsed),
    }


def run_fixed_causal_a() -> dict:
    """Symmetric Causal A: TabPFN vs LightGBM vs XGBoost vs CatBoost across
    Full_Train, Bootstrap_WithReplacement, Bootstrap_Deduplicated, Subsample_Clean_MatchedN.
    Full rigor (10 folds mammography + 5 reps esophageal) with per-fold atomic checkpoints.
    """
    print("=== #16A Part 1: Symmetric Causal Experiment A (10 folds mammography + 5 reps esophageal) ===", flush=True)

    # Warmup GPU once
    tp_warm = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED)
    tp_warm.fit(np.random.randn(64, 6).astype(np.float32), np.array([0, 1] * 32))
    _ = tp_warm.predict_proba(np.random.randn(16, 6).astype(np.float32))

    # A1: Mammography 5x2 RepeatedStratifiedKFold (10 outer folds)
    mam_ckpt = CKPT_DIR / "causal_a_mammography.jsonl"
    m_rows, m_done = load_ckpt_rows(mam_ckpt)
    if m_done:
        print(f"  [Causal A mammography] Resuming; completed folds: {sorted(m_done)}", flush=True)

    X_df, y = load_openml_binary(310, "1")
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    for f_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_df, y), start=1):
        if f_idx in m_done:
            continue
        X_tr, X_te = preprocess_fit_transform(X_df.iloc[tr_idx], X_df.iloc[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]
        idx_all = np.arange(len(y_tr))
        boot_idx = resample(idx_all, replace=True, random_state=SEED + f_idx, stratify=y_tr)
        uniq_idx = np.unique(boot_idx)
        sss = StratifiedShuffleSplit(n_splits=1, train_size=len(uniq_idx), random_state=SEED + f_idx)
        clean_sub_idx, _ = next(sss.split(X_tr, y_tr))

        fold_rows = []
        for cname, c_idx in (
            ("Full_Train_Clean", idx_all),
            ("Bootstrap_WithReplacement", boot_idx),
            ("Bootstrap_Deduplicated", uniq_idx),
            ("Subsample_Clean_MatchedN", clean_sub_idx),
        ):
            Xc, yc = X_tr[c_idx], y_tr[c_idx]
            prev_ref = float(np.mean(yc))
            models = {
                "TabPFN_v2.5_default": TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED),
                "LightGBM_default": LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1),
                "XGBoost_default": XGBClassifier(n_estimators=100, random_state=SEED, eval_metric="logloss"),
                "CatBoost_default": CatBoostClassifier(iterations=200, random_seed=SEED, verbose=0),
            }
            for m_name, clf in models.items():
                t0 = time.perf_counter()
                clf.fit(Xc, yc)
                p = clf.predict_proba(X_te)[:, list(clf.classes_).index(1)]
                fold_rows.append({
                    "fold": f_idx, "condition": cname, "model": m_name,
                    "n_rows": int(len(yc)), "n_unique": int(len(np.unique(c_idx))),
                    **eval_unclipped(y_te, p, prev_ref, time.perf_counter() - t0),
                })
        append_fold_ckpt(mam_ckpt, f_idx, fold_rows)
        m_rows.extend(fold_rows)
        print(f"  [Causal A mammography] fold {f_idx}/10 done (saved checkpoint)", flush=True)

    # A2: Esophageal 5 reps (fixed test.csv)
    es_ckpt = CKPT_DIR / "causal_a_esophageal.jsonl"
    e_rows, e_done = load_ckpt_rows(es_ckpt)
    if e_done:
        print(f"  [Causal A esophageal] Resuming; completed reps: {sorted(e_done)}", flush=True)

    X_tr_e, y_tr_e = load_esophageal_split(ESOPH_DATA / "train.csv")
    X_te_e, y_te_e = load_esophageal_split(ESOPH_DATA / "test.csv")
    for rep in range(5):
        f_idx = rep + 1
        if f_idx in e_done:
            continue
        b_seed = SEED + rep
        idx_all = np.arange(len(y_tr_e))
        boot_idx = resample(idx_all, replace=True, random_state=b_seed, stratify=y_tr_e)
        uniq_idx = np.unique(boot_idx)
        sss = StratifiedShuffleSplit(n_splits=1, train_size=len(uniq_idx), random_state=b_seed)
        clean_sub_idx, _ = next(sss.split(X_tr_e, y_tr_e))

        conds = [
            ("Bootstrap_WithReplacement", boot_idx),
            ("Bootstrap_Deduplicated", uniq_idx),
            ("Subsample_Clean_MatchedN", clean_sub_idx),
        ]
        if rep == 0:
            conds.append(("Full_Train_Clean", idx_all))
        fold_rows = []
        for cname, c_idx in conds:
            Xc, yc = X_tr_e[c_idx], y_tr_e[c_idx]
            prev_ref = float(np.mean(yc))
            models = {
                "TabPFN_v2.5_default": TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED),
                "LightGBM_default": LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1),
                "XGBoost_default": XGBClassifier(n_estimators=100, random_state=SEED, eval_metric="logloss"),
                "CatBoost_default": CatBoostClassifier(iterations=200, random_seed=SEED, verbose=0),
            }
            for m_name, clf in models.items():
                t0 = time.perf_counter()
                clf.fit(Xc, yc)
                p = clf.predict_proba(X_te_e)[:, list(clf.classes_).index(1)]
                fold_rows.append({
                    "fold": f_idx, "condition": cname, "model": m_name,
                    "n_rows": int(len(yc)), "n_unique": int(len(np.unique(c_idx))),
                    **eval_unclipped(y_te_e, p, prev_ref, time.perf_counter() - t0),
                })
        append_fold_ckpt(es_ckpt, f_idx, fold_rows)
        e_rows.extend(fold_rows)
        print(f"  [Causal A esophageal] rep {f_idx}/5 done (saved checkpoint)", flush=True)

    return {"mammography_2.3pct": m_rows, "esophageal_1.9pct": e_rows}


def run_fixed_causal_b() -> list[dict]:
    """Fixed Causal B: Purely continuous 22-feature CTG dataset (2,126 rows, ZERO One-Hot dummies!).
    Full 5x2 = 10 outer folds with per-fold atomic checkpoints.
    """
    print("=== #16A Part 2: Fixed Causal Experiment B on Purely Continuous CTG (5x2 = 10 folds) ===", flush=True)
    ctg_ckpt = CKPT_DIR / "causal_b_ctg.jsonl"
    rows, done_folds = load_ckpt_rows(ctg_ckpt)
    if done_folds:
        print(f"  [Causal B CTG] Resuming; completed folds: {sorted(done_folds)}", flush=True)

    ctg = pd.read_excel(UCI_DIR / "cardiotocography" / "CTG.xls", sheet_name="Raw Data").dropna(subset=["NSP"])
    X_raw = ctg[CTG_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y_all = (ctg["NSP"].to_numpy() == 3).astype(int)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    for f_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_raw, y_all), start=1):
        if f_idx in done_folds:
            continue
        med = np.nanmedian(X_raw[tr_idx], axis=0)
        X_tr_b = np.where(np.isnan(X_raw[tr_idx]), med, X_raw[tr_idx])
        X_te_b = np.where(np.isnan(X_raw[te_idx]), med, X_raw[te_idx])
        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(X_tr_b)
        X_te_sc = sc.transform(X_te_b)
        y_tr_b, y_te_b = y_all[tr_idx], y_all[te_idx]

        fold_rows = []
        for target_pi in (0.02, 0.04, 0.08):
            rng = np.random.RandomState(SEED + f_idx + int(target_pi * 1000))
            def sub_pi(Xa, ya):
                neg = np.where(ya == 0)[0]
                pos = np.where(ya == 1)[0]
                k_pos = max(6, min(len(pos), int(round(len(neg) * target_pi / (1.0 - target_pi)))))
                keep = np.sort(np.concatenate([neg, rng.choice(pos, size=k_pos, replace=False)]))
                return Xa[keep], ya[keep]

            X_tr_pi, y_tr_pi = sub_pi(X_tr_sc, y_tr_b)
            X_te_pi, y_te_pi = sub_pi(X_te_sc, y_te_b)

            for sigma in (0.0, 0.5, 1.0):
                nrng = np.random.RandomState(SEED + f_idx + int(sigma * 100))
                X_tr_n = (X_tr_pi + nrng.normal(0.0, sigma, size=X_tr_pi.shape)).astype(np.float32)
                X_te_n = (X_te_pi + nrng.normal(0.0, sigma, size=X_te_pi.shape)).astype(np.float32)

                tp = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED + f_idx)
                t0 = time.perf_counter()
                tp.fit(X_tr_n, y_tr_pi)
                p_tp = tp.predict_proba(X_te_n)[:, list(tp.classes_).index(1)]
                fold_rows.append({
                    "fold": f_idx, "pi": target_pi, "sigma": sigma, "model": "TabPFN_v2.5_default",
                    "auroc": float(roc_auc_score(y_te_pi, p_tp)),
                    "auprc": float(average_precision_score(y_te_pi, p_tp)),
                    "seconds": float(time.perf_counter() - t0),
                })

                _, best_lgb, t_hpo = tune_clean(
                    LGBMClassifier(random_state=SEED + f_idx, verbose=-1, n_jobs=1),
                    LGBM_REG_DIST, X_tr_n, y_tr_pi, SEED + f_idx,
                )
                (p_bag, t_bag), _, _ = oof_bag_and_temp_scale(
                    lambda: LGBMClassifier(random_state=SEED + f_idx, verbose=-1, **best_lgb),
                    X_tr_n, y_tr_pi, X_te_n, SEED + f_idx,
                )
                fold_rows.append({
                    "fold": f_idx, "pi": target_pi, "sigma": sigma, "model": "LGBM_HPO_Reg_5FoldBag",
                    "auroc": float(roc_auc_score(y_te_pi, p_bag)),
                    "auprc": float(average_precision_score(y_te_pi, p_bag)),
                    "seconds": float(t_hpo + t_bag),
                })

                (p_cat, t_cat), _, _ = oof_bag_and_temp_scale(
                    lambda: CatBoostClassifier(iterations=250, depth=6, l2_leaf_reg=5.0, random_seed=SEED + f_idx, verbose=0),
                    X_tr_n, y_tr_pi, X_te_n, SEED + f_idx,
                )
                fold_rows.append({
                    "fold": f_idx, "pi": target_pi, "sigma": sigma, "model": "CatBoost_5FoldBag",
                    "auroc": float(roc_auc_score(y_te_pi, p_cat)),
                    "auprc": float(average_precision_score(y_te_pi, p_cat)),
                    "seconds": float(t_cat),
                })
        append_fold_ckpt(ctg_ckpt, f_idx, fold_rows)
        rows.extend(fold_rows)
        print(f"  [Causal B CTG pure-continuous] fold {f_idx}/10 done (saved checkpoint)", flush=True)
    return rows


if __name__ == "__main__":
    causal_a = run_fixed_causal_a()
    causal_b = run_fixed_causal_b()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"experiment": "16a_fixed_causal_mechanisms", "causal_a": causal_a, "causal_b": causal_b}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {OUT}")
