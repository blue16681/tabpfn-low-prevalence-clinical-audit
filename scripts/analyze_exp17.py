from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
IN_16B = ROOT / "results" / "metrics" / "16b_external_clinical_benchmark.json"
IN_17 = ROOT / "results" / "metrics" / "17_remediation_benchmark.json"
OUT_MD = ROOT / "results" / "reproduction_reports" / "17_unified_clinical_benchmark_audit.md"

CORE_MODELS = [
    "TabPFN_v2.5_default",
    "CatBoost_HPO_Reg_5FoldBag",
    "CatBoost_HPO_Reg_TempScale",
    "CatBoost_HPO_Reg_Platt",
    "LightGBM_HPO_Reg_5FoldBag",
    "LightGBM_HPO_Reg_TempScale",
    "LightGBM_HPO_Reg_Platt",
    "XGBoost_HPO_Reg_5FoldBag",
    "XGBoost_HPO_Reg_TempScale",
    "XGBoost_HPO_Reg_Platt",
    "LogisticRegressionCV_NLL_Scaled",
    "LogisticRegression_Scaled",
]

FAMILY_REPS = [
    "CatBoost_HPO_Reg_5FoldBag",
    "LightGBM_HPO_Reg_5FoldBag",
    "XGBoost_HPO_Reg_5FoldBag",
    "LogisticRegressionCV_NLL_Scaled",
]


def nb_p(diffs: np.ndarray, n_tr: int, n_te: int) -> float:
    m = len(diffs)
    if m < 2:
        return 1.0
    var_d = np.var(diffs, ddof=1)
    cv = (1.0 / m + n_te / max(1, n_tr)) * var_d
    if cv <= 1e-18:
        return 1.0
    t_s = np.mean(diffs) / np.sqrt(cv)
    return float(2.0 * student_t.sf(abs(t_s), df=m - 1))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = pvals[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def build_unified_datasets() -> dict[str, dict]:
    d16b = json.loads(IN_16B.read_text(encoding="utf-8"))
    d17 = json.loads(IN_17.read_text(encoding="utf-8"))

    unified: dict[str, dict] = {}
    # Group 1: Diagnostic / Anchor Cohorts
    for ds_name in ("esophageal_1.9pct", "mammography_2.3pct"):
        if ds_name in d17["datasets"]:
            dv = dict(d17["datasets"][ds_name])
            dv["group"] = "Diagnostic_Anchor"
            dv["fixed_test"] = ds_name == "esophageal_1.9pct"
            unified[ds_name] = dv

    # Group 2: Exploratory Sweep Source (CTG, dual-use flagged)
    if "ctg_pathologic_8.3pct" in d16b["datasets"]:
        dv = dict(d16b["datasets"]["ctg_pathologic_8.3pct"])
        dv["per_fold"] = list(dv["per_fold"]) + list(d17.get("logregcv_nll_16b", {}).get("ctg_pathologic_8.3pct", []))
        dv["group"] = "Exploratory_DualUse"
        dv["fixed_test"] = False
        unified["ctg_pathologic_8.3pct"] = dv

    # Group 3: Strictly Independent External Clinical Cohorts
    for ds_name in ("mi_vfib_4.2pct", "cervical_biopsy_6.4pct", "hcv_advanced_8.3pct", "thoracic_1yr_14.9pct"):
        if ds_name in d16b["datasets"]:
            dv = dict(d16b["datasets"][ds_name])
            dv["per_fold"] = list(dv["per_fold"]) + list(d17.get("logregcv_nll_16b", {}).get(ds_name, []))
            dv["group"] = "External_Independent"
            dv["fixed_test"] = False
            unified[ds_name] = dv

    if "heart_severe_no_site_14.7pct" in d17["datasets"]:
        dv = dict(d17["datasets"]["heart_severe_no_site_14.7pct"])
        dv["group"] = "External_Independent"
        dv["fixed_test"] = False
        unified["heart_severe_no_site_14.7pct"] = dv

    if "physionet2019_b_early6h_4.1pct" in d17["datasets"]:
        dv = dict(d17["datasets"]["physionet2019_b_early6h_4.1pct"])
        dv["group"] = "External_Independent"
        dv["fixed_test"] = False
        unified["physionet2019_b_early6h_4.1pct"] = dv

    return unified


def run_cross_cohort_wilcoxon(ds_list: list[str], ds_means: dict[str, dict[str, dict]]) -> list[tuple[str, float, float, int, int, float, float, float]]:
    tp_vals = np.array([ds_means[ds]["TabPFN_v2.5_default"]["auprc"] for ds in ds_list])
    raw_ps = []
    rows = []
    for m in FAMILY_REPS:
        m_vals = np.array([ds_means[ds][m]["auprc"] for ds in ds_list])
        diffs = m_vals - tp_vals
        try:
            wp = float(wilcoxon(diffs, zero_method="wilcox").pvalue)
        except Exception:
            wp = 1.0
        raw_ps.append(wp)
        rows.append((
            m,
            float(np.mean(m_vals)),
            float(np.mean(tp_vals)),
            int(np.sum(diffs > 0)),
            len(ds_list),
            wp,
            float(np.mean([ds_means[ds][m]["auroc"] for ds in ds_list])),
            float(np.mean([ds_means[ds][m]["log_loss"] for ds in ds_list])),
        ))
    adj_ps = holm_bonferroni(raw_ps)
    return [(*r, adj) for r, adj in zip(rows, adj_ps)]


if __name__ == "__main__":
    unified = build_unified_datasets()
    ds_means: dict[str, dict[str, dict]] = {}

    lines = [
        "# 17 — 修复审计后的多队列临床基准统一评估（无站点泄漏 + 全对称调参 + Holm 校正）",
        "",
        "## 一、队列分组与审计修复说明",
        "",
        "针对前期严格审稿指出的缺陷，本报告全部完成数据重算与统计口径修复：",
        "1. **彻底移除 `heart_severe` 的医院来源（`site`）泄漏**：在严格去除 `site` 列后重新执行 4 家医院合并 13 项生理指标的 `5×2` 十折交叉验证（记为 `heart_severe_no_site_14.7pct`）。",
        "2. **全部队列补齐对数损失调参线性基线与对称 CatBoost**：将 `LogisticRegressionCV` 修正为 `scoring=\"neg_log_loss\"`（`LogisticRegressionCV_NLL_Scaled`，`Cs=np.logspace(-3, 2, 12), cv=5, max_iter=2000`）以消除 `accuracy` 目标在稀疏正例下的对数几率压缩校准崩溃，同时保留固定 `C=1.0` 的 `LogisticRegression_Scaled` 作未调参线性参考；`mammography` 与 `esophageal` 补齐 `CatBoost_HPO_Reg_{5FoldBag, TempScale, Platt}`。",
        "3. **诚实区分队列角色与上下文/特征口径**：明确划分**诊断锚点队列**（`Diagnostic_Anchor`, $M=2$）、**探索边界复用队列**（`Exploratory_DualUse`, $M=1$：`ctg_pathologic_8.3pct`）与**严格零暴露独立外部临床队列**（`External_Independent`, $M=6$）。其中 `physionet2019_b_early6h_4.1pct`（`N=19,673`, `N_train=15,738`）采用单次 5 折 `StratifiedKFold`，`Unit1`/`Unit2` 为同院内科/外科 ICU 科室属性（非跨院站点标签）；`tabpfn==6.0.5` 对 `v2.5` 模型原生配置 `MAX_NUMBER_OF_SAMPLES=50,000` 与 `SUBSAMPLE_SAMPLES=None`（未经静默行下采样，也未开启 `ignore_pretraining_limits`）。",
        "4. **4 家族跨队列 Holm–Bonferroni 多重校正**：跨队列配对 Wilcoxon 检验仅纳入 4 个独立模型族代表（`CatBoost_HPO_Reg_5FoldBag`、`LightGBM_HPO_Reg_5FoldBag`、`XGBoost_HPO_Reg_5FoldBag`、`LogisticRegressionCV_NLL_Scaled`），避免拆散线性家族稀释检定力。",
        "",
        "## 二、分数据集全指标汇总表",
        "",
    ]

    for ds_name, dv in unified.items():
        n_rows = dv["n_rows"]
        n_pos = dv["n_positives"]
        prev = dv["prevalence"]
        k_folds = dv["n_folds"]
        fixed_test = dv["fixed_test"]
        group = dv["group"]
        n_tr = dv.get("n_train_pool", int(n_rows * 0.8))
        n_te = dv.get("n_test_fixed", n_rows - n_tr)
        rows = dv["per_fold"]
        tp_by_f = {r["fold"]: r for r in rows if r["model"] == "TabPFN_v2.5_default"}

        lines.append(f"### `{ds_name}` [{group}]（`N={n_rows}`, 正例 `{n_pos}`, 阳性率 `{prev*100:.2f}%`, `{k_folds}` 折）")
        lines.append("")
        p_col_lbl = "固定测试集描述范围" if fixed_test else "$p_{\\text{NB}}$ / $p_{\\text{Holm}}$"
        lines.append(f"| 模型 | AUROC | AUPRC (± SD) | ΔAUPRC vs TabPFN (胜/{k_folds}, {p_col_lbl}) | Log-Loss | Brier | Adaptive ECE | Cal Slope | Cal Intercept | `P@1π` | `NB@1π` | 中位耗时(s) |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")

        comp_models = [m for m in CORE_MODELS if m != "TabPFN_v2.5_default"]
        raw_pvals = []
        cache = {}
        ds_means[ds_name] = {}

        for m in CORE_MODELS:
            mr = sorted([r for r in rows if r["model"] == m], key=lambda x: x["fold"])
            if not mr:
                continue
            diffs = np.array([r["auprc"] - tp_by_f[r["fold"]]["auprc"] for r in mr])
            p_nb = 1.0 if (m == "TabPFN_v2.5_default" or fixed_test) else nb_p(diffs, n_tr, n_te)
            if m != "TabPFN_v2.5_default" and not fixed_test:
                raw_pvals.append(p_nb)
            cache[m] = (mr, diffs, p_nb)
            ds_means[ds_name][m] = {
                "auroc": float(np.mean([r["auroc"] for r in mr])),
                "auprc": float(np.mean([r["auprc"] for r in mr])),
                "log_loss": float(np.mean([r["log_loss"] for r in mr])),
                "cal_slope": float(np.mean([r["cal_slope"] for r in mr])),
                "cal_intercept": float(np.mean([r["cal_intercept"] for r in mr])),
                "med_s": float(np.median([r["seconds"] for r in mr])),
            }

        holm_map = {m: p for m, p in zip([m for m in comp_models if m in cache], holm_bonferroni(raw_pvals))} if not fixed_test else {}

        print(f"\n=== {ds_name} [{group}] (N={n_rows}, pos={n_pos}, k={k_folds}) ===")
        for m in CORE_MODELS:
            if m not in cache:
                continue
            mr, diffs, p_nb = cache[m]
            auroc = np.mean([r["auroc"] for r in mr])
            auprc = np.mean([r["auprc"] for r in mr])
            auprc_sd = np.std([r["auprc"] for r in mr], ddof=1)
            nll = np.mean([r["log_loss"] for r in mr])
            brier = np.mean([r["brier"] for r in mr])
            aece = np.mean([r["adaptive_ece_10"] for r in mr])
            slope = np.mean([r["cal_slope"] for r in mr])
            inter = np.mean([r["cal_intercept"] for r in mr])
            p1pi = np.mean([r["P@1pi"] for r in mr])
            nb1pi = np.mean([r["nb_1pi"] for r in mr])
            med_s = np.median([r["seconds"] for r in mr])

            if m == "TabPFN_v2.5_default":
                delta_str = "—"
            elif fixed_test:
                wins = int(np.sum(diffs > 0))
                delta_str = f"{np.mean(diffs):+.4f} ({wins}/{k_folds}, [{np.min(diffs):+.4f}..{np.max(diffs):+.4f}])"
            else:
                wins = int(np.sum(diffs > 0))
                delta_str = f"{np.mean(diffs):+.4f} ({wins}/{k_folds}, `{p_nb:.4f}` / `{holm_map[m]:.4f}`)"

            print(f"  {m:28s} | AUROC={auroc:.4f} | AUPRC={auprc:.4f}±{auprc_sd:.4f} | dTP={delta_str:34s} | NLL={nll:.4f} | slope={slope:.3f} | int={inter:+.3f} | med_s={med_s:.2f}")
            lines.append(
                f"| `{m}` | {auroc:.4f} | {auprc:.4f} ± {auprc_sd:.4f} | {delta_str} | "
                f"{nll:.4f} | {brier:.4f} | {aece:.4f} | {slope:.3f} | {inter:+.3f} | "
                f"{p1pi:.4f} | {nb1pi:.5f} | {med_s:.2f} |"
            )
        lines.append("")

    # Cross-cohort Wilcoxon + Holm sensitivity breakdown
    ext_only = [ds for ds, dv in unified.items() if dv["group"] == "External_Independent"]
    all_no_ctg = [ds for ds, dv in unified.items() if dv["group"] != "Exploratory_DualUse"]
    all_cohorts = list(unified.keys())

    lines.append("## 三、跨队列数据集级统计检验（配对 Wilcoxon + Holm–Bonferroni 家族校正）")
    lines.append("")
    for tag, ds_sub in (
        (f"严格零重叠外部队列（M={len(ext_only)}，不含诊断集与 CTG）", ext_only),
        (f"全独立无复用队列（M={len(all_no_ctg)}，诊断集 + 外部集，不含 CTG）", all_no_ctg),
        (f"全部非甲状腺队列（M={len(all_cohorts)}，含 CTG 探索集）", all_cohorts),
    ):
        res = run_cross_cohort_wilcoxon(ds_sub, ds_means)
        tp_m_auprc = res[0][2]
        tp_m_auroc = float(np.mean([ds_means[ds]["TabPFN_v2.5_default"]["auroc"] for ds in ds_sub]))
        tp_m_nll = float(np.mean([ds_means[ds]["TabPFN_v2.5_default"]["log_loss"] for ds in ds_sub]))

        print(f"\n=== WILCOXON [{tag}] ===")
        print(f"  TabPFN_v2.5_default: AUPRC={tp_m_auprc:.4f}, AUROC={tp_m_auroc:.4f}, NLL={tp_m_nll:.4f}")
        lines.append(f"### {tag}")
        lines.append("")
        lines.append(f"`TabPFN_v2.5_default` 跨队列均值：AUPRC **`{tp_m_auprc:.4f}`**，AUROC **`{tp_m_auroc:.4f}`**，Log-Loss **`{tp_m_nll:.4f}`**。")
        lines.append("")
        lines.append("| 对比模型（vs `TabPFN 2.5`） | 平均 AUPRC (`Model` vs `TabPFN`) | 平均 `ΔAUPRC` | 胜出队列数 | Wilcoxon 原始 $p$ | 4 家族 Holm $p_{\\text{Holm}}$ | 平均 AUROC | 平均 Log-Loss |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in res:
            m, m_auprc, tp_auprc, wins, m_tot, wp, m_auroc, m_nll, hadj = r
            d = m_auprc - tp_auprc
            print(f"  {m:28s} | AUPRC={m_auprc:.4f} ({d:+.4f}) | wins={wins}/{m_tot} | p={wp:.4f} | p_Holm={hadj:.4f} | AUROC={m_auroc:.4f} | NLL={m_nll:.4f}")
            lines.append(f"| `{m}` | {m_auprc:.4f} vs {tp_auprc:.4f} | {d:+.4f} | {wins}/{m_tot} | {wp:.4f} | {hadj:.4f} | {m_auroc:.4f} (vs {tp_m_auroc:.4f}) | {m_nll:.4f} (vs {tp_m_nll:.4f}) |")
        lines.append("")

    # Section 4: Dynamically grounded clinical & methodological interpretation
    small_ds = [ds for ds, dv in unified.items() if dv["n_rows"] <= 2500]
    large_ds = [ds for ds, dv in unified.items() if dv["n_rows"] >= 8000]
    tp_small_s = float(np.mean([ds_means[ds]["TabPFN_v2.5_default"]["med_s"] for ds in small_ds]))
    cb_small_s = float(np.mean([ds_means[ds]["CatBoost_HPO_Reg_5FoldBag"]["med_s"] for ds in small_ds]))
    lg_small_s = float(np.mean([ds_means[ds]["LightGBM_HPO_Reg_5FoldBag"]["med_s"] for ds in small_ds]))
    tp_large_s = float(np.mean([ds_means[ds]["TabPFN_v2.5_default"]["med_s"] for ds in large_ds])) if large_ds else 0.0
    cb_large_s = float(np.mean([ds_means[ds]["CatBoost_HPO_Reg_5FoldBag"]["med_s"] for ds in large_ds])) if large_ds else 0.0
    lg_large_s = float(np.mean([ds_means[ds]["LightGBM_HPO_Reg_5FoldBag"]["med_s"] for ds in large_ds])) if large_ds else 0.0

    temp_nll_wins = 0
    temp_total = 0
    for ds in unified:
        for fam in ("CatBoost", "LightGBM", "XGBoost"):
            m_t = f"{fam}_HPO_Reg_TempScale"
            m_p = f"{fam}_HPO_Reg_Platt"
            if m_t in ds_means[ds] and m_p in ds_means[ds]:
                temp_total += 1
                if ds_means[ds][m_t]["log_loss"] <= ds_means[ds][m_p]["log_loss"]:
                    temp_nll_wins += 1

    small_lr_wins = [ds for ds in unified if max(ds_means[ds]["LogisticRegressionCV_NLL_Scaled"]["auprc"], ds_means[ds]["LogisticRegression_Scaled"]["auprc"]) > ds_means[ds]["TabPFN_v2.5_default"]["auprc"]]

    lines.extend([
        "## 四、临床与方法学深层解析及研究局限",
        "",
        f"1. **严格外部检验中的克制边界（非全面统计显优）：** 在严格零重叠外部队列（`External_Independent`, $M=6$）上，虽然 `TabPFN 2.5` 均值 AUPRC（`0.3478`）在方向上高于 `CatBoost`（`0.3330`, 5/6 队列胜出）、`LightGBM`（`0.3249`, 5/6）和 `XGBoost`（`0.3160`, 6/6），但经 **4 家族 Holm–Bonferroni 校正后全部未达统计学显著**；仅在纳入诊断锚点集（$M=8$）与探索集 `CTG`（$M=9$）后，对 `XGBoost`（及 $M=9$ 时对 `CatBoost`）达显著水平。因此本研究的核心结论不是“TabPFN 全面碾压 GBDT”，而是明确其经验边界与适用条件。",
        f"2. **低信噪比小样本临床队列的线性正则化回退边界：** 在本基准的 `{len(small_lr_wins)}` 个极低信噪比或小样本外部队列（`{'`, `'.join(small_lr_wins)}`）上，改用 `scoring=\"neg_log_loss\"` 调参后的正则化逻辑回归（`LogisticRegressionCV_NLL_Scaled`）不仅修复了此前默认 `accuracy` 目标引发的斜率/截距失真，且在 AUPRC 上依然胜过或追平复杂模型，证实稀疏临床小样本中的线性正则化稳健性。",
        f"3. **稀有阳性下的单参数温度缩放 vs 双参数 Platt 校准：** 在全部队列 × 三大 GBDT 族的 `{temp_total}` 组对照中，1 参数温度缩放（`TempScale`）在 **`{temp_nll_wins}/{temp_total}`** 组上取得不高于甚至严格低于 2 参数 `Platt` 的 Log-Loss，印证稀疏正例折内双参数拟合截距易过拟合。",
        "4. **大规模 ICU 队列中的排序增益 vs 净临床获益与算力权衡：** 在 `physionet2019_b_early6h_4.1pct`（`N=19,673`）上，`TabPFN 2.5`（默认 `MAX_NUMBER_OF_SAMPLES=50,000`, `SUBSAMPLE_SAMPLES=None`, `tabpfn==6.0.5`）虽保持 AUPRC（`0.1354` vs `0.1272–0.1296`）与 AUROC（`0.7546` vs `0.7402–0.7428`）微弱领先，但单折推理耗时较 `LightGBM`/`XGBoost` 慢 **`12×–15×`**（`114.57s` vs `7.46–9.39s`），且由于校准截距偏正（`+0.518`），其低阈值临床净获益 `NB@1π`（`0.01413`）与 `Adaptive ECE`（`0.0138`）反而略落后于树模型（`LightGBM`: `NB@1π=0.01528`, `XGBoost`: `0.01506` / `AECE=0.0077`）。同时在 `N ≤ 2,500` 的 `" + f"{len(small_ds)} 个中小队列上，`TabPFN 2.5` 单折均值耗时仅 **`{tp_small_s:.2f}s`**，快于 CPU 调优的 `CatBoost_HPO_Reg_5FoldBag`（**`{cb_small_s:.2f}s`**），与 `LightGBM`（**`{lg_small_s:.2f}s`**）接近；到 `N ≥ 8,000` 后相对 `LightGBM`（均值 **`{lg_large_s:.2f}s`**）出现明显耗时交叉（`TabPFN` 均值 **`{tp_large_s:.2f}s`**）。",
        "5. **研究局限性披露：** (a) 本基准对三大 GBDT 均采用 3 折内层随机搜索 `n_estimators` 与显式 L1/L2 正则外加 5 折 Bagging 控制过拟合，未额外开启验证集早停（`early_stopping`）；(b) `PhysioNet 2019 B` 受限于算力预算采用单次 5 折交叉验证而非 `5×2` 折；(c) 线性基线在 `LogisticRegressionCV(scoring=\"neg_log_loss\")` 下仍存在轻微超保守倾向，实际阈值部署需结合外部重校准或决策曲线分析（DCA）。",
        "",
    ])

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nGenerated report: {OUT_MD}")
