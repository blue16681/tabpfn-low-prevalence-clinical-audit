from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "metrics" / "checkpoints_17"
OOF_ALL_NPZ = CKPT_DIR / "physionet_5fold_oof_preds.npz"
OUT_JSON = ROOT / "results" / "metrics" / "17d_physionet_tabpfn_recal.json"
OUT_MD = ROOT / "results" / "reproduction_reports" / "19_physionet_tabpfn_recalibration.md"

EPS = 1e-7
SEED = 42
N_BOOT = 2000


def adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    order = np.argsort(y_prob)
    bins_y = np.array_split(y_true[order], n_bins)
    bins_p = np.array_split(y_prob[order], n_bins)
    n = len(y_true)
    return float(
        sum(
            (len(by) / n) * abs(float(np.mean(by)) - float(np.mean(bp)))
            for by, bp in zip(bins_y, bins_p)
            if len(by) > 0
        )
    )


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


def eval_metrics(y_true: np.ndarray, p_raw: np.ndarray, prev_ref: float) -> dict[str, float]:
    p_clip = np.clip(p_raw, EPS, 1.0 - EPS)
    slope, intercept = calibration_slope_intercept(y_true, p_clip)
    return {
        "auroc": float(roc_auc_score(y_true, p_raw)),
        "auprc": float(average_precision_score(y_true, p_raw)),
        "log_loss": float(log_loss(y_true, p_clip)),
        "brier": float(brier_score_loss(y_true, p_raw)),
        "adaptive_ece_10": adaptive_ece(y_true, p_raw, 10),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "nb_05pi": net_benefit(y_true, p_raw, max(1e-4, 0.5 * prev_ref)),
        "nb_1pi": net_benefit(y_true, p_raw, prev_ref),
        "nb_2pi": net_benefit(y_true, p_raw, min(0.5, 2.0 * prev_ref)),
    }


def fit_apply_temp_scale(y_cal: np.ndarray, p_cal: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    z_cal = logit(np.clip(p_cal, EPS, 1.0 - EPS))
    z_te = logit(np.clip(p_te, EPS, 1.0 - EPS))

    def nll_obj(log_t: float) -> float:
        t = np.exp(log_t)
        pc = np.clip(expit(z_cal / t), EPS, 1.0 - EPS)
        return float(-np.mean(y_cal * np.log(pc) + (1 - y_cal) * np.log(1.0 - pc)))

    res = minimize_scalar(nll_obj, bounds=(-2.0, 2.0), method="bounded")
    temp = float(np.exp(res.x))
    return expit(z_te / temp), {"T": temp}


def fit_apply_intercept_shift(
    y_cal: np.ndarray, p_cal: np.ndarray, p_te: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    z_cal = logit(np.clip(p_cal, EPS, 1.0 - EPS))
    z_te = logit(np.clip(p_te, EPS, 1.0 - EPS))

    def nll_obj(delta: float) -> float:
        pc = np.clip(expit(z_cal + delta), EPS, 1.0 - EPS)
        return float(-np.mean(y_cal * np.log(pc) + (1 - y_cal) * np.log(1.0 - pc)))

    res = minimize_scalar(nll_obj, bounds=(-5.0, 5.0), method="bounded")
    delta = float(res.x)
    return expit(z_te + delta), {"delta": delta}


def fit_apply_platt(y_cal: np.ndarray, p_cal: np.ndarray, p_te: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    z_cal = logit(np.clip(p_cal, EPS, 1.0 - EPS)).reshape(-1, 1)
    z_te = logit(np.clip(p_te, EPS, 1.0 - EPS)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(z_cal, y_cal)
    p_out = lr.predict_proba(z_te)[:, list(lr.classes_).index(1)]
    return p_out, {"slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def paired_bootstrap_diff(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    threshold: float,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, dict[str, float | list[float]]]:
    """Stratified paired bootstrap for (A - B) on NB@1pi, Log-Loss, and AECE."""
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    def calc_all(yt: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> tuple[float, float, float]:
        d_nb = net_benefit(yt, pa, threshold) - net_benefit(yt, pb, threshold)
        d_ll = float(log_loss(yt, np.clip(pa, EPS, 1.0 - EPS)) - log_loss(yt, np.clip(pb, EPS, 1.0 - EPS)))
        d_ece = adaptive_ece(yt, pa, 10) - adaptive_ece(yt, pb, 10)
        return d_nb, d_ll, d_ece

    obs = calc_all(y_true, p_a, p_b)
    boots = np.empty((n_boot, 3), dtype=np.float64)
    for b in range(n_boot):
        bi = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        boots[b] = calc_all(y_true[bi], p_a[bi], p_b[bi])

    out = {}
    for i, key in enumerate(("delta_nb_1pi", "delta_log_loss", "delta_aece")):
        arr = boots[:, i]
        p_val = float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0))))
        out[key] = {
            "obs": float(obs[i]),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "boot_p": p_val,
        }
    return out


def build_markdown_report(
    n_total: int,
    prev_global: float,
    all_model_names: list[str],
    summary_5fold: dict,
    pooled_oof: dict,
    comparisons: dict,
    cal_params_by_fold: list[dict],
) -> str:
    lines = [
        "# Experiment 17d: Post-Hoc Local Recalibration of TabPFN v2.5 on PhysioNet-Sepsis (5-Fold OOF)",
        "",
        f"- **Cohort**: PhysioNet-Sepsis (`N = {n_total}`, prevalence `1π = {prev_global:.4%}`)",
        "- **Protocol**: Leave-one-fold-out (LOFO) post-hoc recalibration using saved 5-fold OOF checkpoints (`physionet_oof_fold1..5.npz` + `physionet_5fold_oof_preds.npz`). For each held-out fold, calibrator parameters are fit strictly on the other 4 folds and evaluated on the held-out fold at that fold's training prevalence threshold.",
        f"- **Paired Bootstrap**: {N_BOOT} stratified resamples on pooled 5-fold OOF predictions (positive `ΔNB@1π` favors the first model; negative `ΔLogLoss` and `ΔAECE` favor the first model).",
        "",
        "## 1. 5-Fold Mean ± SD Summary",
        "",
        "| Model | AUPRC | AUROC | Log-Loss | AECE (10-bin) | Cal Slope | Cal Intercept | NB@1π |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in all_model_names:
        s = summary_5fold[m]
        lines.append(
            f"| `{m}` | {s['auprc']['mean']:.4f} ± {s['auprc']['sd']:.4f} "
            f"| {s['auroc']['mean']:.4f} ± {s['auroc']['sd']:.4f} "
            f"| {s['log_loss']['mean']:.4f} ± {s['log_loss']['sd']:.4f} "
            f"| {s['adaptive_ece_10']['mean']:.4f} ± {s['adaptive_ece_10']['sd']:.4f} "
            f"| {s['cal_slope']['mean']:.3f} ± {s['cal_slope']['sd']:.3f} "
            f"| {s['cal_intercept']['mean']:+.3f} ± {s['cal_intercept']['sd']:.3f} "
            f"| {s['nb_1pi']['mean']:.5f} ± {s['nb_1pi']['sd']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Pooled 5-Fold OOF Metrics",
            "",
            "| Model | AUPRC | AUROC | Log-Loss | AECE (10-bin) | Cal Slope | Cal Intercept | NB@0.5π | NB@1π | NB@2π |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in all_model_names:
        p = pooled_oof[m]
        lines.append(
            f"| `{m}` | {p['auprc']:.4f} | {p['auroc']:.4f} | {p['log_loss']:.4f} "
            f"| {p['adaptive_ece_10']:.4f} | {p['cal_slope']:.3f} | {p['cal_intercept']:+.3f} "
            f"| {p['nb_05pi']:.5f} | {p['nb_1pi']:.5f} | {p['nb_2pi']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Stratified Paired Bootstrap (Pooled OOF, 2,000 draws)",
            "",
            "| Comparison (A − B) | ΔNB@1π [95% CI] (*p*) | ΔLog-Loss [95% CI] (*p*) | ΔAECE [95% CI] (*p*) |",
            "|---|---|---|---|",
        ]
    )
    for k, res in comparisons.items():
        nb = res["delta_nb_1pi"]
        ll = res["delta_log_loss"]
        ec = res["delta_aece"]
        lines.append(
            f"| `{k}` "
            f"| {nb['obs']:+.5f} [{nb['ci95'][0]:+.5f}, {nb['ci95'][1]:+.5f}] ({nb['boot_p']:.4f}) "
            f"| {ll['obs']:+.5f} [{ll['ci95'][0]:+.5f}, {ll['ci95'][1]:+.5f}] ({ll['boot_p']:.4f}) "
            f"| {ec['obs']:+.4f} [{ec['ci95'][0]:+.4f}, {ec['ci95'][1]:+.4f}] ({ec['boot_p']:.4f}) |"
        )

    lines.extend(
        [
            "",
            "## 4. Fitted Calibrator Parameters by Fold",
            "",
            "| Fold | TempScale `T` | InterceptShift `delta` | Platt `slope` | Platt `intercept` |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in cal_params_by_fold:
        lines.append(
            f"| {row['fold']} | {row['TempScale']['T']:.4f} | {row['InterceptShift']['delta']:+.4f} "
            f"| {row['Platt']['slope']:.4f} | {row['Platt']['intercept']:+.4f} |"
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if not OOF_ALL_NPZ.exists():
        raise FileNotFoundError(f"Missing OOF file: {OOF_ALL_NPZ}")

    all_oof = np.load(OOF_ALL_NPZ)
    y_all = all_oof["y_true"].astype(int)
    n_total = len(y_all)
    prev_global = float(np.mean(y_all))

    fold_indices: list[np.ndarray] = []
    for f_idx in range(1, 6):
        fold_npz = CKPT_DIR / f"physionet_oof_fold{f_idx}.npz"
        if not fold_npz.exists():
            raise FileNotFoundError(f"Missing fold checkpoint: {fold_npz}")
        fold_indices.append(np.load(fold_npz)["te_idx"].astype(int))

    p_tp_raw = all_oof["TabPFN_v2.5"].astype(np.float64)

    recal_oof = {
        "TabPFN_v2.5_raw": p_tp_raw.copy(),
        "TabPFN_v2.5_TempScale": np.zeros(n_total, dtype=np.float64),
        "TabPFN_v2.5_InterceptShift": np.zeros(n_total, dtype=np.float64),
        "TabPFN_v2.5_Platt": np.zeros(n_total, dtype=np.float64),
    }
    baselines = {
        k: all_oof[k].astype(np.float64)
        for k in ("LightGBM_Bag", "XGBoost_Bag", "CatBoost_Bag", "LogReg_CV")
    }

    per_fold_rows: list[dict] = []
    cal_params_by_fold: list[dict] = []

    for f_idx, te_idx in enumerate(fold_indices, start=1):
        mask_cal = np.ones(n_total, dtype=bool)
        mask_cal[te_idx] = False
        y_cal, y_te = y_all[mask_cal], y_all[te_idx]
        p_cal, p_te = p_tp_raw[mask_cal], p_tp_raw[te_idx]
        prev_ref = float(np.mean(y_cal))

        p_temp, par_temp = fit_apply_temp_scale(y_cal, p_cal, p_te)
        p_int, par_int = fit_apply_intercept_shift(y_cal, p_cal, p_te)
        p_platt, par_platt = fit_apply_platt(y_cal, p_cal, p_te)

        recal_oof["TabPFN_v2.5_TempScale"][te_idx] = p_temp
        recal_oof["TabPFN_v2.5_InterceptShift"][te_idx] = p_int
        recal_oof["TabPFN_v2.5_Platt"][te_idx] = p_platt

        cal_params_by_fold.append(
            {
                "fold": f_idx,
                "TempScale": par_temp,
                "InterceptShift": par_int,
                "Platt": par_platt,
            }
        )

        fold_models = {
            "TabPFN_v2.5_raw": p_te,
            "TabPFN_v2.5_TempScale": p_temp,
            "TabPFN_v2.5_InterceptShift": p_int,
            "TabPFN_v2.5_Platt": p_platt,
            **{k: v[te_idx] for k, v in baselines.items()},
        }
        for m_name, p_m in fold_models.items():
            per_fold_rows.append({"fold": f_idx, "model": m_name, **eval_metrics(y_te, p_m, prev_ref)})

    all_models = {**recal_oof, **baselines}
    all_model_names = list(all_models.keys())
    metric_keys = [k for k in per_fold_rows[0] if k not in ("fold", "model")]
    summary_5fold = {}
    pooled_oof = {}
    for m_name, p_m in all_models.items():
        m_rows = [r for r in per_fold_rows if r["model"] == m_name]
        summary_5fold[m_name] = {
            k: {
                "mean": float(np.mean([r[k] for r in m_rows])),
                "sd": float(np.std([r[k] for r in m_rows], ddof=1)),
            }
            for k in metric_keys
        }
        pooled_oof[m_name] = eval_metrics(y_all, p_m, prev_global)

    comparisons = {}
    for m_cal in ("TabPFN_v2.5_TempScale", "TabPFN_v2.5_InterceptShift", "TabPFN_v2.5_Platt"):
        comparisons[f"{m_cal}_vs_TabPFN_raw"] = paired_bootstrap_diff(y_all, recal_oof[m_cal], p_tp_raw, prev_global)
        comparisons[f"{m_cal}_vs_LightGBM_Bag"] = paired_bootstrap_diff(
            y_all, recal_oof[m_cal], baselines["LightGBM_Bag"], prev_global
        )
        comparisons[f"{m_cal}_vs_XGBoost_Bag"] = paired_bootstrap_diff(
            y_all, recal_oof[m_cal], baselines["XGBoost_Bag"], prev_global
        )
        comparisons[f"{m_cal}_vs_CatBoost_Bag"] = paired_bootstrap_diff(
            y_all, recal_oof[m_cal], baselines["CatBoost_Bag"], prev_global
        )

    payload = {
        "experiment": "17d_physionet_tabpfn_posthoc_recalibration",
        "protocol": "Leave-one-fold-out (4-fold fit -> 1-fold eval) post-hoc recalibration on saved 5-fold PhysioNet-Sepsis OOF predictions",
        "n_total": n_total,
        "prevalence": prev_global,
        "cal_params_by_fold": cal_params_by_fold,
        "summary_5fold": summary_5fold,
        "pooled_oof": pooled_oof,
        "paired_bootstrap_pooled": comparisons,
        "per_fold": per_fold_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_text = build_markdown_report(
        n_total, prev_global, all_model_names, summary_5fold, pooled_oof, comparisons, cal_params_by_fold
    )
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md_text, encoding="utf-8")

    print(f"\n=== PhysioNet-Sepsis (N={n_total}, prev={prev_global:.4%}) 5-Fold Mean Summary ===")
    print(f"{'Model':28s} | {'AUPRC':>7s} | {'LogLoss':>7s} | {'AECE':>7s} | {'Slope':>6s} | {'Interc':>7s} | {'NB@1pi':>8s}")
    print("-" * 88)
    for m_name in all_model_names:
        s = summary_5fold[m_name]
        print(
            f"{m_name:28s} | {s['auprc']['mean']:7.4f} | {s['log_loss']['mean']:7.4f} | "
            f"{s['adaptive_ece_10']['mean']:7.4f} | {s['cal_slope']['mean']:6.3f} | "
            f"{s['cal_intercept']['mean']:+7.3f} | {s['nb_1pi']['mean']:8.5f}"
        )

    print("\n=== Paired Bootstrap (Pooled OOF, 2000 draws; positive ΔNB favors first model) ===")
    for k, res in comparisons.items():
        nb = res["delta_nb_1pi"]
        ece = res["delta_aece"]
        print(
            f"{k:44s} | ΔNB@1π={nb['obs']:+.5f} [{nb['ci95'][0]:+.5f}, {nb['ci95'][1]:+.5f}] (p={nb['boot_p']:.4f}) "
            f"| ΔAECE={ece['obs']:+.4f} (p={ece['boot_p']:.4f})"
        )
    print(f"\nSaved JSON:   {OUT_JSON}")
    print(f"Saved Report: {OUT_MD}")
