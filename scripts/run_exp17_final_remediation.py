from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp08_m01_esophageal_low_prevalence import DATA as ESOPH_DATA
from run_exp08_m01_esophageal_low_prevalence import load_esophageal_split
from run_exp10_low_prevalence_repeatability import load_openml_binary
from run_exp15_leakage_free_audit import (
    LGBM_REG_DIST,
    XGB_REG_DIST,
    oof_bag_and_temp_scale,
    tune_clean,
)
from run_exp16b_external_clinical_benchmark import (
    CAT_REG_DIST,
    UCI_DIR,
    eval_full,
    load_external_datasets,
    preprocess_fold,
)


ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "metrics" / "checkpoints_17"
OUT = ROOT / "results" / "metrics" / "17_remediation_benchmark.json"
PHYSIONET_CSV = ROOT / "data" / "external_uci_validation" / "physionet2019_b_early6h.csv.gz"


def load_ckpt(name: str) -> tuple[list[dict], set[int]]:
    """Load fold-checkpointed rows only for folds with an explicit .done marker."""
    path = CKPT_DIR / f"{name}.jsonl"
    done_path = path.with_suffix(".done")
    if not path.exists() or not done_path.exists():
        return [], set()
    done = {int(x) for x in done_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if int(r["fold"]) in done]
    return rows, done


def append_ckpt(name: str, fold_id: int, fold_rows: list[dict]) -> None:
    """Append fold results and atomically mark fold completion."""
    path = CKPT_DIR / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in fold_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
    with path.with_suffix(".done").open("a", encoding="utf-8") as dfh:
        dfh.write(f"{fold_id}\n")
        dfh.flush()


def load_heart_no_site() -> tuple[pd.DataFrame, np.ndarray]:
    """Load 4-hospital UCI Heart Disease cohort WITHOUT the leaky 'site' indicator."""
    dfs_h = [
        pd.read_csv(UCI_DIR / "heart_disease" / fn, header=None, na_values="?")
        for fn in (
            "processed.cleveland.data",
            "processed.hungarian.data",
            "processed.switzerland.data",
            "processed.va.data",
        )
    ]
    df_h = pd.concat(dfs_h, ignore_index=True)
    y_h = (df_h[13] >= 3).astype(int).to_numpy()
    X_h = df_h.drop(columns=[13]).copy()
    X_h.columns = [f"hd_c{c}" for c in X_h.columns]
    return X_h, y_h


def eval_symmetric_fold(
    ds_name: str,
    f_idx: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    f_seed: int,
) -> list[dict]:
    """Run all symmetric model families (TabPFN, LogReg/CV, LightGBM, XGBoost, CatBoost) on one fold."""
    prev_ref = float(np.mean(y_tr))
    rows: list[dict] = []

    # 1. TabPFN 2.5 default
    tp = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=f_seed)
    t0 = time.perf_counter()
    tp.fit(X_tr, y_tr)
    p_tp = tp.predict_proba(X_te)[:, list(tp.classes_).index(1)]
    rows.append({"dataset": ds_name, "fold": f_idx, "model": "TabPFN_v2.5_default", **eval_full(y_te, p_tp, prev_ref, time.perf_counter() - t0)})

    # 2. LogisticRegression fixed C=1.0 & tuned LogisticRegressionCV (5-fold)
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr)
    X_te_sc = sc.transform(X_te)

    t0 = time.perf_counter()
    lr = LogisticRegression(max_iter=1000, random_state=f_seed)
    lr.fit(X_tr_sc, y_tr)
    p_lr = lr.predict_proba(X_te_sc)[:, list(lr.classes_).index(1)]
    rows.append({"dataset": ds_name, "fold": f_idx, "model": "LogisticRegression_Scaled", **eval_full(y_te, p_lr, prev_ref, time.perf_counter() - t0)})

    t0 = time.perf_counter()
    lrcv = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=5, scoring="neg_log_loss", max_iter=2000, random_state=f_seed)
    lrcv.fit(X_tr_sc, y_tr)
    p_lrcv = lrcv.predict_proba(X_te_sc)[:, list(lrcv.classes_).index(1)]
    rows.append({"dataset": ds_name, "fold": f_idx, "model": "LogisticRegressionCV_NLL_Scaled", **eval_full(y_te, p_lrcv, prev_ref, time.perf_counter() - t0)})

    # 3. LightGBM, XGBoost, CatBoost symmetric HPO_Reg + 5FoldBag/TempScale/Platt
    gbdt_specs = [
        (
            "LightGBM",
            lambda: LGBMClassifier(random_state=f_seed, verbose=-1, n_jobs=1),
            LGBM_REG_DIST,
            lambda bp: (lambda: LGBMClassifier(random_state=f_seed, verbose=-1, **bp)),
            False,
        ),
        (
            "XGBoost",
            lambda: XGBClassifier(random_state=f_seed, eval_metric="logloss", n_jobs=1),
            XGB_REG_DIST,
            lambda bp: (lambda: XGBClassifier(random_state=f_seed, eval_metric="logloss", **bp)),
            False,
        ),
        (
            "CatBoost",
            lambda: CatBoostClassifier(random_seed=f_seed, verbose=0, thread_count=1),
            CAT_REG_DIST,
            lambda bp: (lambda: CatBoostClassifier(random_seed=f_seed, verbose=0, thread_count=-1, **bp)),
            True,
        ),
    ]
    for fam, est_fn, param_dist, bag_maker, _ in gbdt_specs:
        _, best_p, t_hpo = tune_clean(est_fn(), param_dist, X_tr, y_tr, f_seed)
        (p_bag, t_b), (p_temp, t_t), (p_platt, t_p) = oof_bag_and_temp_scale(
            bag_maker(best_p), X_tr, y_tr, X_te, f_seed
        )
        rows.append({"dataset": ds_name, "fold": f_idx, "model": f"{fam}_HPO_Reg_5FoldBag", **eval_full(y_te, p_bag, prev_ref, t_hpo + t_b)})
        rows.append({"dataset": ds_name, "fold": f_idx, "model": f"{fam}_HPO_Reg_TempScale", **eval_full(y_te, p_temp, prev_ref, t_hpo + t_t)})
        rows.append({"dataset": ds_name, "fold": f_idx, "model": f"{fam}_HPO_Reg_Platt", **eval_full(y_te, p_platt, prev_ref, t_hpo + t_p)})

    return rows


def run_dataset_cv(
    ds_name: str,
    X_data: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    is_df: bool,
) -> dict:
    """Run or resume a dataset across provided train/test splits with per-fold checkpoints."""
    rows, done = load_ckpt(ds_name)
    if done:
        print(f"[{ds_name}] Resuming; completed folds: {sorted(done)}", flush=True)

    total = len(splits)
    for f_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
        if f_idx in done:
            continue
        if is_df:
            X_tr, X_te = preprocess_fold(X_data.iloc[tr_idx], X_data.iloc[te_idx])
        else:
            X_tr, X_te = X_data[tr_idx], X_data[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        fold_rows = eval_symmetric_fold(ds_name, f_idx, X_tr, y_tr, X_te, y_te, SEED + f_idx)
        append_ckpt(ds_name, f_idx, fold_rows)
        rows.extend(fold_rows)
        print(f"  [{ds_name}] fold {f_idx}/{total} done (saved checkpoint)", flush=True)

    return {
        "n_rows": int(len(y)),
        "n_positives": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "n_folds": total,
        "per_fold": rows,
    }


def run_logregcv_for_16b() -> dict:
    """Run symmetric LogisticRegressionCV_Scaled across the remaining 5 #16B UCI cohorts."""
    out = {}
    for ds_name, X_df, y in load_external_datasets():
        if ds_name == "heart_severe_14.7pct":
            continue
        ckpt_name = f"lrcv_{ds_name}"
        rows, done = load_ckpt(ckpt_name)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
        for f_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_df, y), start=1):
            if f_idx in done:
                continue
            X_tr, X_te = preprocess_fold(X_df.iloc[tr_idx], X_df.iloc[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]
            prev_ref = float(np.mean(y_tr))
            sc = StandardScaler()
            t0 = time.perf_counter()
            lrcv = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=5, scoring="neg_log_loss", max_iter=2000, random_state=SEED + f_idx)
            lrcv.fit(sc.fit_transform(X_tr), y_tr)
            p = lrcv.predict_proba(sc.transform(X_te))[:, list(lrcv.classes_).index(1)]
            row = {"dataset": ds_name, "fold": f_idx, "model": "LogisticRegressionCV_NLL_Scaled", **eval_full(y_te, p, prev_ref, time.perf_counter() - t0)}
            append_ckpt(ckpt_name, f_idx, [row])
            rows.append(row)
        out[ds_name] = rows
        print(f"  [LogRegCV 16B] {ds_name} 10/10 done", flush=True)
    return out


def run_esophageal_causal_a_preds() -> dict:
    """Re-run esophageal Causal A WithRep vs Dedup saving test.csv predictions for paired bootstrap."""
    npz_path = CKPT_DIR / "esophageal_causal_a_preds.npz"
    X_tr_e, y_tr_e = load_esophageal_split(ESOPH_DATA / "train.csv")
    X_te_e, y_te_e = load_esophageal_split(ESOPH_DATA / "test.csv")

    if npz_path.exists():
        print(f"[Causal A preds] Loaded cached {npz_path}", flush=True)
        saved = np.load(npz_path, allow_pickle=False)
        preds = {k: saved[k] for k in saved.files}
    else:
        models = ("TabPFN_v2.5_default", "LightGBM_default", "XGBoost_default", "CatBoost_default")
        conds = ("Bootstrap_WithReplacement", "Bootstrap_Deduplicated")
        preds: dict[str, np.ndarray] = {"y_test": y_te_e}
        store = {f"{m}__{c}": [] for m in models for c in conds}

        for rep in range(5):
            b_seed = SEED + rep
            idx_all = np.arange(len(y_tr_e))
            boot_idx = resample(idx_all, replace=True, random_state=b_seed, stratify=y_tr_e)
            uniq_idx = np.unique(boot_idx)
            for cname, c_idx in (("Bootstrap_WithReplacement", boot_idx), ("Bootstrap_Deduplicated", uniq_idx)):
                Xc, yc = X_tr_e[c_idx], y_tr_e[c_idx]
                clfs = {
                    "TabPFN_v2.5_default": TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED),
                    "LightGBM_default": LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1),
                    "XGBoost_default": XGBClassifier(n_estimators=100, random_state=SEED, eval_metric="logloss"),
                    "CatBoost_default": CatBoostClassifier(iterations=200, random_seed=SEED, verbose=0),
                }
                for m_name, clf in clfs.items():
                    clf.fit(Xc, yc)
                    p = clf.predict_proba(X_te_e)[:, list(clf.classes_).index(1)]
                    store[f"{m_name}__{cname}"].append(p.astype(np.float64))
            print(f"  [Causal A test preds] rep {rep+1}/5 done", flush=True)

        for k, arrs in store.items():
            preds[k] = np.stack(arrs, axis=0)
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_path, **preds)
        print(f"  [Causal A test preds] Saved {npz_path}", flush=True)

    # Compute exact 2,000-resample stratified test-set paired bootstrap on the 5-rep averaged probability ensemble
    # and per-rep descriptive spread (replacing invalid Nadeau-Bengio on fixed test.csv)
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_te = preds["y_test"].astype(int)
    pos_idx = np.where(y_te == 1)[0]
    neg_idx = np.where(y_te == 0)[0]
    rng = np.random.RandomState(SEED)
    n_boot = 2000
    summary = {}
    for m_name in ("TabPFN_v2.5_default", "LightGBM_default", "XGBoost_default", "CatBoost_default"):
        p_wrep_reps = preds[f"{m_name}__Bootstrap_WithReplacement"]
        p_dedup_reps = preds[f"{m_name}__Bootstrap_Deduplicated"]
        p_w = np.mean(p_wrep_reps, axis=0)
        p_d = np.mean(p_dedup_reps, axis=0)

        rep_da = [float(average_precision_score(y_te, p_dedup_reps[i]) - average_precision_score(y_te, p_wrep_reps[i])) for i in range(5)]
        rep_dr = [float(roc_auc_score(y_te, p_dedup_reps[i]) - roc_auc_score(y_te, p_wrep_reps[i])) for i in range(5)]

        obs_da = float(average_precision_score(y_te, p_d) - average_precision_score(y_te, p_w))
        obs_dr = float(roc_auc_score(y_te, p_d) - roc_auc_score(y_te, p_w))

        boot_da = np.empty(n_boot, dtype=np.float64)
        boot_dr = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            bi = np.concatenate([rng.choice(pos_idx, size=len(pos_idx), replace=True), rng.choice(neg_idx, size=len(neg_idx), replace=True)])
            boot_da[b] = average_precision_score(y_te[bi], p_d[bi]) - average_precision_score(y_te[bi], p_w[bi])
            boot_dr[b] = roc_auc_score(y_te[bi], p_d[bi]) - roc_auc_score(y_te[bi], p_w[bi])

        p_da = float(min(1.0, 2.0 * min(np.mean(boot_da <= 0.0), np.mean(boot_da >= 0.0))))
        p_dr = float(min(1.0, 2.0 * min(np.mean(boot_dr <= 0.0), np.mean(boot_dr >= 0.0))))
        summary[m_name] = {
            "rep_dAUPRC_mean": float(np.mean(rep_da)),
            "rep_dAUPRC_min": float(np.min(rep_da)),
            "rep_dAUPRC_max": float(np.max(rep_da)),
            "rep_dAUROC_mean": float(np.mean(rep_dr)),
            "rep_dAUROC_min": float(np.min(rep_dr)),
            "rep_dAUROC_max": float(np.max(rep_dr)),
            "ens5_dAUPRC": obs_da,
            "ens5_dAUPRC_ci95": [float(np.percentile(boot_da, 2.5)), float(np.percentile(boot_da, 97.5))],
            "ens5_dAUPRC_boot_p": p_da,
            "ens5_dAUROC": obs_dr,
            "ens5_dAUROC_ci95": [float(np.percentile(boot_dr, 2.5)), float(np.percentile(boot_dr, 97.5))],
            "ens5_dAUROC_boot_p": p_dr,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["core", "physionet", "all"], default="all")
    args = parser.parse_args()

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    tp_warm = TabPFNClassifier(model_path=str(CHECKPOINT), device="cuda", random_state=SEED)
    tp_warm.fit(np.random.randn(64, 10).astype(np.float32), np.array([0, 1] * 32))
    _ = tp_warm.predict_proba(np.random.randn(16, 10).astype(np.float32))

    # Load any existing partial 17_remediation_benchmark.json to allow clean stagewise merging
    if OUT.exists():
        existing = json.loads(OUT.read_text(encoding="utf-8"))
        datasets_out: dict[str, dict] = existing.get("datasets", {})
        lrcv_16b = existing.get("logregcv_16b", {})
        causal_a_esoph_boot = existing.get("causal_a_esophageal_bootstrap", {})
    else:
        datasets_out = {}
        lrcv_16b = {}
        causal_a_esoph_boot = {}

    if args.stage in ("core", "all"):
        # 1. Fixed Heart Disease Severe CAD WITHOUT 'site' shortcut (5x2 = 10 folds)
        X_h, y_h = load_heart_no_site()
        splits_h = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X_h, y_h))
        datasets_out["heart_severe_no_site_14.7pct"] = run_dataset_cv("heart_severe_no_site_14.7pct", X_h, y_h, splits_h, is_df=True)

        # 2. LogisticRegressionCV on remaining 5 #16B cohorts (5x2 = 10 folds each)
        lrcv_16b = run_logregcv_for_16b()

        # 3. Mammography (OpenML 310, 5x2 = 10 folds, full symmetric suite including CatBoost + LogRegCV)
        X_m, y_m = load_openml_binary(310, "1")
        splits_m = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X_m, y_m))
        datasets_out["mammography_2.3pct"] = run_dataset_cv("mammography_2.3pct", X_m, y_m, splits_m, is_df=True)

        # 4. Esophageal (Predefined train->test, 5 without-replacement 80% stratified subsamples, full symmetric suite)
        X_tr_e, y_tr_e = load_esophageal_split(ESOPH_DATA / "train.csv")
        X_te_e, y_te_e = load_esophageal_split(ESOPH_DATA / "test.csv")
        X_e_cat = np.vstack([X_tr_e, X_te_e])
        y_e_cat = np.concatenate([y_tr_e, y_te_e])
        n_tr_e = len(y_tr_e)
        te_idx_e = np.arange(n_tr_e, n_tr_e + len(y_te_e))
        sss_e = StratifiedShuffleSplit(n_splits=5, train_size=0.80, random_state=SEED)
        splits_e = [(sub_idx, te_idx_e) for sub_idx, _ in sss_e.split(X_tr_e, y_tr_e)]
        datasets_out["esophageal_1.9pct"] = {
            **run_dataset_cv("esophageal_1.9pct", X_e_cat, y_e_cat, splits_e, is_df=False),
            "n_rows": int(len(y_e_cat)),
            "n_positives": int(np.sum(y_e_cat)),
            "prevalence": float(np.mean(y_te_e)),
            "n_train_pool": int(len(y_tr_e)),
            "n_test_fixed": int(len(y_te_e)),
            "split_protocol": "Predefined train.csv (n=7,899) -> test.csv (n=6,698); 5x 80% without-replacement subsamples",
        }

        # 5. Esophageal Causal A paired test-set predictions & bootstrap
        causal_a_esoph_boot = run_esophageal_causal_a_preds()

    if args.stage in ("physionet", "all"):
        # 6. PhysioNet 2019 B Early-6h Sepsis Cohort (5-fold StratifiedKFold)
        if not PHYSIONET_CSV.exists():
            raise FileNotFoundError(PHYSIONET_CSV)
        p_df = pd.read_csv(PHYSIONET_CSV)
        y_p = p_df["y"].to_numpy(dtype=int)
        X_p = p_df.drop(columns=["y"])
        splits_p = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_p, y_p))
        datasets_out["physionet2019_b_early6h_4.1pct"] = run_dataset_cv(
            "physionet2019_b_early6h_4.1pct", X_p, y_p, splits_p, is_df=True
        )

    payload = {
        "experiment": "17_remediation_benchmark",
        "datasets": datasets_out,
        "logregcv_16b": lrcv_16b,
        "causal_a_esophageal_bootstrap": causal_a_esoph_boot,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT} (stage={args.stage})", flush=True)
