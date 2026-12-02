from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from run_exp04_m01_smoke import CHECKPOINT, SEED
from run_exp08_m01_esophageal_low_prevalence import DATA as ESOPH_DATA
from run_exp08_m01_esophageal_low_prevalence import load_esophageal_split, top_k_metrics
from run_exp10_low_prevalence_repeatability import load_openml_binary, preprocess_fit_transform


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "metrics" / "15_leakage_free_audit.json"
EPS = 1e-7
N_HPO_ITER = 25

# Expanded search space with explicit L1/L2 regularization
LGBM_REG_DIST = {
    "n_estimators": [50, 100, 150, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [7, 15, 31, 63],
    "max_depth": [-1, 3, 5, 7],
    "min_child_samples": [5, 10, 20, 50],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0, 5.0],
    "reg_lambda": [0.0, 1.0, 5.0, 10.0],
}

XGB_REG_DIST = {
    "n_estimators": [50, 100, 150, 200, 300],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5, 6],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0.0, 0.1, 1.0, 5.0],
    "reg_lambda": [1.0, 5.0, 10.0],
}


def adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    order = np.argsort(y_prob)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    bins_y = np.array_split(y_sorted, n_bins)
    bins_p = np.array_split(p_sorted, n_bins)
    n = len(y_true)
    ece = 0.0
    for by, bp in zip(bins_y, bins_p):
        if len(by) > 0:
            ece += (len(by) / n) * abs(float(np.mean(by)) - float(np.mean(bp)))
    return float(ece)


def calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    z = logit(np.clip(y_prob, EPS, 1.0 - EPS)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(z, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def net_benefit(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> float:
    pred = y_prob >= threshold
    n = len(y_true)
    tp = float(np.sum((pred == 1) & (y_true == 1)))
    fp = float(np.sum((pred == 1) & (y_true == 0)))
    odds = threshold / max(1e-9, 1.0 - threshold)
    return float((tp / n) - (fp / n) * odds)


def full_metrics(y_test: np.ndarray, p: np.ndarray, prev_ref: float, elapsed: float) -> dict:
    pc = np.clip(p, EPS, 1.0 - EPS)
    p1pi, r1pi = top_k_metrics(y_test, pc, prev_ref)
    p2pi, r2pi = top_k_metrics(y_test, pc, min(0.5, 2.0 * prev_ref))
    slope, intercept = calibration_slope_intercept(y_test, pc)
    return {
        "auroc": float(roc_auc_score(y_test, pc)),
        "auprc": float(average_precision_score(y_test, pc)),
        "log_loss": float(log_loss(y_test, pc)),
        "brier": float(brier_score_loss(y_test, pc)),
        "adaptive_ece_10": adaptive_ece(y_test, pc, 10),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "P@1pi": p1pi,
        "R@1pi": r1pi,
        "P@2pi": p2pi,
        "R@2pi": r2pi,
        "net_benefit_at_pi": net_benefit(y_test, pc, prev_ref),
        "fit_predict_seconds": float(elapsed),
    }


def tune_clean(estimator, param_dist, X_tr, y_tr, seed: int):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=N_HPO_ITER,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        random_state=seed,
        refit=True,
    )
    t0 = time.perf_counter()
    search.fit(X_tr, y_tr)
    return search.best_estimator_, search.best_params_, float(time.perf_counter() - t0)


def oof_bag_and_temp_scale(model_fn, X_tr, y_tr, X_te, seed: int):
    """Fit 5-fold CV ensemble on non-duplicated X_tr; return:
    - raw 5-fold bag test probs (no calibration)
    - 1-parameter temperature-scaled test probs (fit on OOF logits)
    - 5-fold Platt-calibrated test probs
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_tr), dtype=np.float64)
    test_probs_folds = []
    t0 = time.perf_counter()
    for tr_idx, va_idx in cv.split(X_tr, y_tr):
        clf = model_fn()
        clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        pos_i = list(clf.classes_).index(1)
        oof_probs[va_idx] = clf.predict_proba(X_tr[va_idx])[:, pos_i]
        test_probs_folds.append(clf.predict_proba(X_te)[:, pos_i])
    t_bag = time.perf_counter() - t0

    p_bag_te = np.mean(test_probs_folds, axis=0)

    # Temperature scaling (fit single scalar T > 0 on OOF logits minimizing NLL)
    t1 = time.perf_counter()
    oof_z = logit(np.clip(oof_probs, EPS, 1.0 - EPS))
    te_z = logit(np.clip(p_bag_te, EPS, 1.0 - EPS))

    def nll_obj(log_t: float) -> float:
        t = np.exp(log_t)
        p_cal = np.clip(expit(oof_z / t), EPS, 1.0 - EPS)
        return float(-np.mean(y_tr * np.log(p_cal) + (1 - y_tr) * np.log(1.0 - p_cal)))

    res = minimize_scalar(nll_obj, bounds=(-2.0, 2.0), method="bounded")
    temp = float(np.exp(res.x))
    p_temp_te = expit(te_z / temp)
    t_temp = t_bag + (time.perf_counter() - t1)

    # Platt scaling (5-fold CalibratedClassifierCV)
    t2 = time.perf_counter()
    platt = CalibratedClassifierCV(model_fn(), method="sigmoid", cv=cv)
    platt.fit(X_tr, y_tr)
    p_platt_te = platt.predict_proba(X_te)[:, list(platt.classes_).index(1)]
    t_platt = time.perf_counter() - t2

    return (p_bag_te, t_bag), (p_temp_te, t_temp), (p_platt_te, t_platt)


def eval_fold(name: str, fold_id: int, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, fold_seed: int):
    prev_ref = float(np.mean(y_tr))
    rows = []

    # 1. TabPFN 2.5 default
    tp = TabPFNClassifier(
        model_path=str(CHECKPOINT),
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=fold_seed,
    )
    t0 = time.perf_counter()
    tp.fit(X_tr, y_tr)
    p_tp = tp.predict_proba(X_te)[:, list(tp.classes_).index(1)]
    t_tp = time.perf_counter() - t0
    rows.append({"dataset": name, "fold": fold_id, "model": "TabPFN_v2.5_default", **full_metrics(y_te, p_tp, prev_ref, t_tp)})

    # 2. LightGBM default
    lgb_def = LGBMClassifier(n_estimators=100, random_state=fold_seed, verbose=-1)
    t0 = time.perf_counter()
    lgb_def.fit(X_tr, y_tr)
    p_lgb_def = lgb_def.predict_proba(X_te)[:, list(lgb_def.classes_).index(1)]
    rows.append({"dataset": name, "fold": fold_id, "model": "LightGBM_default", **full_metrics(y_te, p_lgb_def, prev_ref, time.perf_counter() - t0)})

    # 3. LightGBM HPO (with L1/L2 reg, uncalibrated single model)
    lgb_best, best_lgb_p, t_lgb_hpo = tune_clean(
        LGBMClassifier(random_state=fold_seed, verbose=-1, n_jobs=1),
        LGBM_REG_DIST,
        X_tr, y_tr, fold_seed,
    )
    p_lgb_hpo = lgb_best.predict_proba(X_te)[:, list(lgb_best.classes_).index(1)]
    rows.append({"dataset": name, "fold": fold_id, "model": "LightGBM_HPO_Reg", **full_metrics(y_te, p_lgb_hpo, prev_ref, t_lgb_hpo)})

    # 4. Decompose 5-fold Bag vs TempScale vs Platt on LightGBM_HPO_Reg
    (p_lgb_bag, t_bag), (p_lgb_temp, t_temp), (p_lgb_platt, t_platt) = oof_bag_and_temp_scale(
        lambda: LGBMClassifier(random_state=fold_seed, verbose=-1, **best_lgb_p),
        X_tr, y_tr, X_te, fold_seed,
    )
    rows.append({"dataset": name, "fold": fold_id, "model": "LightGBM_HPO_Reg_5FoldBag", **full_metrics(y_te, p_lgb_bag, prev_ref, t_lgb_hpo + t_bag)})
    rows.append({"dataset": name, "fold": fold_id, "model": "LightGBM_HPO_Reg_TempScale", **full_metrics(y_te, p_lgb_temp, prev_ref, t_lgb_hpo + t_temp)})
    rows.append({"dataset": name, "fold": fold_id, "model": "LightGBM_HPO_Reg_Platt", **full_metrics(y_te, p_lgb_platt, prev_ref, t_lgb_hpo + t_platt)})

    # 5. XGBoost HPO (with L1/L2 reg) + 5-fold Bag
    xgb_best, best_xgb_p, t_xgb_hpo = tune_clean(
        XGBClassifier(random_state=fold_seed, eval_metric="logloss", n_jobs=1),
        XGB_REG_DIST,
        X_tr, y_tr, fold_seed,
    )
    p_xgb_hpo = xgb_best.predict_proba(X_te)[:, list(xgb_best.classes_).index(1)]
    rows.append({"dataset": name, "fold": fold_id, "model": "XGBoost_HPO_Reg", **full_metrics(y_te, p_xgb_hpo, prev_ref, t_xgb_hpo)})

    # 6. Fusion space comparisons WITHOUT Platt truncation (TabPFN + LGBM_5FoldBag) vs WITH Platt
    for tag, p_tree, t_tree in (
        ("Bag", p_lgb_bag, t_lgb_hpo + t_bag),
        ("Temp", p_lgb_temp, t_lgb_hpo + t_temp),
        ("Platt", p_lgb_platt, t_lgb_hpo + t_platt),
    ):
        p_lin = 0.5 * p_tp + 0.5 * p_tree
        p_log = expit(0.5 * logit(np.clip(p_tp, EPS, 1.0 - EPS)) + 0.5 * logit(np.clip(p_tree, EPS, 1.0 - EPS)))
        rows.append({"dataset": name, "fold": fold_id, "model": f"Linear_Blend_{tag}_50_50", **full_metrics(y_te, p_lin, prev_ref, t_tp + t_tree)})
        rows.append({"dataset": name, "fold": fold_id, "model": f"Logit_Blend_{tag}_50_50", **full_metrics(y_te, p_log, prev_ref, t_tp + t_tree)})

    return rows


def summarize_dataset(rows: list[dict]) -> dict:
    metric_keys = [k for k in rows[0] if k not in ("dataset", "fold", "model")]
    tp_by_f = {r["fold"]: r for r in rows if r["model"] == "TabPFN_v2.5_default"}
    bag_by_f = {r["fold"]: r for r in rows if r["model"] == "LightGBM_HPO_Reg_5FoldBag"}
    summary = {}
    for m_name in sorted({r["model"] for r in rows}):
        m_rows = [r for r in rows if r["model"] == m_name]
        s = {
            k: {
                "mean": float(np.mean([r[k] for r in m_rows])),
                "sd": float(np.std([r[k] for r in m_rows], ddof=1)) if len(m_rows) > 1 else 0.0,
            }
            for k in metric_keys
        }
        for ref_tag, ref_dict in (("vs_TabPFN", tp_by_f), ("vs_LGBM_5FoldBag", bag_by_f)):
            diffs = [r["auprc"] - ref_dict[r["fold"]]["auprc"] for r in m_rows]
            try:
                p_val = float(wilcoxon(diffs, zero_method="wilcox").pvalue) if any(d != 0 for d in diffs) and len(diffs) >= 5 else 1.0
            except Exception:
                p_val = 1.0
            s[ref_tag] = {
                "delta_auprc_mean": float(np.mean(diffs)),
                "delta_auprc_sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                "wins": int(sum(d > 0 for d in diffs)),
                "n_folds": int(len(diffs)),
                "wilcoxon_p": p_val,
            }
        summary[m_name] = s
    return summary


if __name__ == "__main__":
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    datasets_out = {}

    # 1. Esophageal predefined train -> test, evaluated via 5 without-replacement 80% stratified subsamples (0 duplicate rows!)
    X_tr_e, y_tr_e = load_esophageal_split(ESOPH_DATA / "train.csv")
    X_te_e, y_te_e = load_esophageal_split(ESOPH_DATA / "test.csv")
    sss = StratifiedShuffleSplit(n_splits=5, train_size=0.80, random_state=SEED)
    e_rows = []
    for f_idx, (sub_idx, _) in enumerate(sss.split(X_tr_e, y_tr_e), start=1):
        e_rows.extend(eval_fold("esophageal_1.9pct", f_idx, X_tr_e[sub_idx], y_tr_e[sub_idx], X_te_e, y_te_e, SEED + f_idx))
        print(f"  [esophageal_1.9pct] without-replacement subsample {f_idx}/5 done")
    datasets_out["esophageal_1.9pct"] = {
        "split_protocol": "Predefined train.csv -> test.csv; 5x 80% without-replacement stratified training subsamples (zero duplicates)",
        "n_folds": 5,
        "summary": summarize_dataset(e_rows),
        "per_fold": e_rows,
    }

    # 2. Three OpenML exploration datasets via outer 5x3 RepeatedStratifiedKFold (15 leakage-free folds)
    for name, did, pos_lbl in (
        ("mammography_2.3pct", 310, "1"),
        ("ann_thyroid_2.5pct", 40497, "1"),
        ("sick_6.1pct", 38, "sick"),
    ):
        X_df, y = load_openml_binary(did, pos_lbl)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
        d_rows = []
        for f_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_df, y), start=1):
            X_tr_arr, X_te_arr = preprocess_fit_transform(X_df.iloc[tr_idx], X_df.iloc[te_idx])
            d_rows.extend(eval_fold(name, f_idx, X_tr_arr, y[tr_idx], X_te_arr, y[te_idx], SEED + f_idx))
            if f_idx % 5 == 0:
                print(f"  [{name}] outer fold {f_idx}/15 done")
        datasets_out[name] = {
            "split_protocol": "Outer RepeatedStratifiedKFold(5x3 = 15 folds); train-only preprocessing; zero duplicate rows",
            "n_folds": 15,
            "summary": summarize_dataset(d_rows),
            "per_fold": d_rows,
        }

    output = {
        "experiment": "15_leakage_free_audit",
        "status": "remediation_audit_on_exploration_suite",
        "remediation_notes": [
            "Eliminated bootstrap-with-replacement inside K-fold CV; zero duplicate rows in any training fold.",
            "Outer 5x3 RepeatedStratifiedKFold (15 folds) on OpenML datasets; 5x 80% without-replacement subsamples on esophageal.",
            "Decomposed LightGBM_HPO_Reg (with L1/L2) vs 5FoldBag (no Platt) vs TempScale vs Platt.",
            "Evaluated Adaptive Quantile ECE, Log-Loss, Cal Slope/Intercept, Net Benefit at prevalence, and Wilcoxon p-values.",
        ],
        "datasets": datasets_out,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT}")
