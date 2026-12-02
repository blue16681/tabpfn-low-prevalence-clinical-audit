from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

import numpy as np
import pandas as pd
import tabpfn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier

from run_exp04_m01_smoke import SEED
from run_exp08_m01_esophageal_low_prevalence import DATA as ESOPH_DATA
from run_exp08_m01_esophageal_low_prevalence import load_esophageal_split
from run_exp10_low_prevalence_repeatability import load_openml_binary
from run_exp16b_external_clinical_benchmark import eval_full, load_external_datasets, preprocess_fold
from run_exp17_final_remediation import PHYSIONET_CSV, load_heart_no_site


ROOT = Path(__file__).resolve().parents[1]
OUT_17 = ROOT / "results" / "metrics" / "17_remediation_benchmark.json"


def eval_lrcv_nll_splits(ds_name: str, X_data, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], is_df: bool) -> list[dict]:
    rows = []
    for f_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
        if is_df:
            X_tr, X_te = preprocess_fold(X_data.iloc[tr_idx], X_data.iloc[te_idx])
        else:
            X_tr, X_te = X_data[tr_idx], X_data[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        prev_ref = float(np.mean(y_tr))
        sc = StandardScaler()
        t0 = time.perf_counter()
        lrcv = LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 12),
            cv=5,
            scoring="neg_log_loss",
            max_iter=2000,
            random_state=SEED + f_idx,
        )
        lrcv.fit(sc.fit_transform(X_tr), y_tr)
        p = lrcv.predict_proba(sc.transform(X_te))[:, list(lrcv.classes_).index(1)]
        rows.append({
            "dataset": ds_name,
            "fold": f_idx,
            "model": "LogisticRegressionCV_NLL_Scaled",
            **eval_full(y_te, p, prev_ref, time.perf_counter() - t0),
        })
    return rows


if __name__ == "__main__":
    # Inspect TabPFN 2.5 inference / row-limit configuration
    print(f"tabpfn.__version__ = {getattr(tabpfn, '__version__', 'unknown')}")
    sig = inspect.signature(TabPFNClassifier.__init__)
    print("TabPFNClassifier.__init__ defaults:")
    for k, v in sig.parameters.items():
        if k in ("self",):
            continue
        print(f"  {k} = {v.default!r}")
    fit_src = inspect.getsource(TabPFNClassifier.fit)
    for ln in fit_src.splitlines():
        if any(tok in ln for tok in ("10000", "10_000", "ignore_pretraining_limits", "subsample", "warn", "max_samples")):
            print(f"  [fit src] {ln.strip()}")

    d17 = json.loads(OUT_17.read_text(encoding="utf-8"))
    lrcv_nll_16b: dict[str, list[dict]] = {}

    # 1. Remaining 5 #16B cohorts
    for ds_name, X_df, y in load_external_datasets():
        if ds_name == "heart_severe_14.7pct":
            continue
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X_df, y))
        lrcv_nll_16b[ds_name] = eval_lrcv_nll_splits(ds_name, X_df, y, splits, is_df=True)
        print(f"  [NLL] {ds_name}: mean AUPRC={np.mean([r['auprc'] for r in lrcv_nll_16b[ds_name]]):.4f}, slope={np.mean([r['cal_slope'] for r in lrcv_nll_16b[ds_name]]):.3f}, NLL={np.mean([r['log_loss'] for r in lrcv_nll_16b[ds_name]]):.4f}")

    # 2. Datasets stored inside d17["datasets"]
    X_h, y_h = load_heart_no_site()
    splits_h = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X_h, y_h))

    X_m, y_m = load_openml_binary(310, "1")
    splits_m = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED).split(X_m, y_m))

    X_tr_e, y_tr_e = load_esophageal_split(ESOPH_DATA / "train.csv")
    X_te_e, y_te_e = load_esophageal_split(ESOPH_DATA / "test.csv")
    X_e_cat = np.vstack([X_tr_e, X_te_e])
    y_e_cat = np.concatenate([y_tr_e, y_te_e])
    te_idx_e = np.arange(len(y_tr_e), len(y_tr_e) + len(y_te_e))
    splits_e = [(sub_idx, te_idx_e) for sub_idx, _ in StratifiedShuffleSplit(n_splits=5, train_size=0.80, random_state=SEED).split(X_tr_e, y_tr_e)]

    p_df = pd.read_csv(PHYSIONET_CSV)
    y_p = p_df["y"].to_numpy(dtype=int)
    X_p = p_df.drop(columns=["y"])
    splits_p = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_p, y_p))

    specs = [
        ("heart_severe_no_site_14.7pct", X_h, y_h, splits_h, True),
        ("mammography_2.3pct", X_m, y_m, splits_m, True),
        ("esophageal_1.9pct", X_e_cat, y_e_cat, splits_e, False),
        ("physionet2019_b_early6h_4.1pct", X_p, y_p, splits_p, True),
    ]
    for ds_name, X_d, y_d, sp, is_df in specs:
        new_rows = eval_lrcv_nll_splits(ds_name, X_d, y_d, sp, is_df=is_df)
        kept = [r for r in d17["datasets"][ds_name]["per_fold"] if r["model"] != "LogisticRegressionCV_NLL_Scaled"]
        d17["datasets"][ds_name]["per_fold"] = kept + new_rows
        print(f"  [NLL] {ds_name}: mean AUPRC={np.mean([r['auprc'] for r in new_rows]):.4f}, slope={np.mean([r['cal_slope'] for r in new_rows]):.3f}, NLL={np.mean([r['log_loss'] for r in new_rows]):.4f}")

    d17["logregcv_nll_16b"] = lrcv_nll_16b
    OUT_17.write_text(json.dumps(d17, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {OUT_17}")
