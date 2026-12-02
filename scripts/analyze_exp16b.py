from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
IN_16B = ROOT / "results" / "metrics" / "16b_external_clinical_benchmark.json"
IN_15 = ROOT / "results" / "metrics" / "15_leakage_free_audit.json"
IN_15B = ROOT / "results" / "metrics" / "15b_bootstrap_and_phase_audit.json"
OUT_MD = ROOT / "results" / "reproduction_reports" / "16b_external_clinical_benchmark.md"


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
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = pvals[idx] * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


d16b = json.loads(IN_16B.read_text(encoding="utf-8"))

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
    "LogisticRegression_Scaled",
]

lines = [
    "# 16B — 6 个全新独立外部临床队列的对称全基线盲测（自动制表全指标版）",
    "",
    "**设计口径：** 本实验所有 6 个队列均来自非甲状腺母源的独立 UCI 临床数据，采用外层 `5×2 RepeatedStratifiedKFold`（每数据集 10 折，零重复样本，预处理严格仅在训练折拟合），对 `TabPFN 2.5`、`CatBoost`、`LightGBM`、`XGBoost`（三者均采用对称 `HPO_Reg + 5FoldBag + TempScale + Platt`）与 `LogisticRegression_Scaled` 执行完全对称评测；所有指标由脚本直接从 JSON 渲染，无任何手工删减或截断。",
    "",
    "## 一、分数据集全指标表现（10 折均值；耗时为中位数秒）",
    "",
]

summary_for_wilcoxon = {m: [] for m in CORE_MODELS}

for ds_name, dv in d16b["datasets"].items():
    n_rows = dv["n_rows"]
    n_pos = dv["n_positives"]
    prev = dv["prevalence"]
    n_tr, n_te = int(n_rows * 0.8), n_rows - int(n_rows * 0.8)
    rows = dv["per_fold"]
    tp_by_f = {r["fold"]: r for r in rows if r["model"] == "TabPFN_v2.5_default"}

    print(f"\n=== {ds_name} (N={n_rows}, pos={n_pos}, prev={prev:.4f}) ===")
    lines.append(f"### {ds_name}（`N={n_rows}`, 正例 `{n_pos}`, 阳性率 `{prev*100:.2f}%`, `5×2` 折）")
    lines.append("")
    lines.append("| 模型 | AUROC | AUPRC (± SD) | ΔAUPRC vs TabPFN (胜/10, $p_{\\text{NB}}$ / $p_{\\text{Holm}}$) | Log-Loss | Brier | Adaptive ECE | Cal Slope | Cal Intercept | `P@1π` | `NB@1π` | 中位耗时(s) |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    comp_models = [m for m in CORE_MODELS if m != "TabPFN_v2.5_default"]
    raw_pvals = []
    stats_cache = {}
    for m in CORE_MODELS:
        mr = sorted([r for r in rows if r["model"] == m], key=lambda x: x["fold"])
        diffs = np.array([r["auprc"] - tp_by_f[r["fold"]]["auprc"] for r in mr])
        p_nb = nb_p(diffs, n_tr, n_te) if m != "TabPFN_v2.5_default" else 1.0
        if m != "TabPFN_v2.5_default":
            raw_pvals.append(p_nb)
        stats_cache[m] = (mr, diffs, p_nb)
        summary_for_wilcoxon[m].append((ds_name, float(np.mean([r["auprc"] for r in mr])), float(np.mean([r["auroc"] for r in mr])), float(np.mean([r["log_loss"] for r in mr]))))

    adj_pvals = holm_bonferroni(raw_pvals)
    holm_map = {m: p for m, p in zip(comp_models, adj_pvals)}

    for m in CORE_MODELS:
        mr, diffs, p_nb = stats_cache[m]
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
        else:
            wins = int(np.sum(diffs > 0))
            delta_str = f"{np.mean(diffs):+.4f} ({wins}/10, `{p_nb:.4f}` / `{holm_map[m]:.4f}`)"
        print(
            f"  {m:28s} | AUROC={auroc:.4f} | AUPRC={auprc:.4f}±{auprc_sd:.4f} | "
            f"dTP={delta_str:32s} | NLL={nll:.4f} | AECE={aece:.4f} | slope={slope:.3f} | med_s={med_s:.2f}"
        )
        lines.append(
            f"| `{m}` | {auroc:.4f} | {auprc:.4f} ± {auprc_sd:.4f} | {delta_str} | "
            f"{nll:.4f} | {brier:.4f} | {aece:.4f} | {slope:.3f} | {inter:+.3f} | "
            f"{p1pi:.4f} | {nb1pi:.5f} | {med_s:.2f} |"
        )
    lines.append("")

lines.append("## 二、数据集级跨队列统计检验（6 个独立外部数据集均值配对 Wilcoxon）")
lines.append("")
lines.append("| 对比模型（vs `TabPFN 2.5`） | 6 队列平均 AUPRC (`Model` vs `TabPFN`) | 平均 `ΔAUPRC` | 胜出队列数 | 数据集级 Wilcoxon $p$ | 6 队列平均 AUROC | 6 队列平均 Log-Loss |")
lines.append("|---|---:|---:|---:|---:|---:|---:|")

tp_vals = np.array([x[1] for x in summary_for_wilcoxon["TabPFN_v2.5_default"]])
tp_auroc = float(np.mean([x[2] for x in summary_for_wilcoxon["TabPFN_v2.5_default"]]))
tp_nll = float(np.mean([x[3] for x in summary_for_wilcoxon["TabPFN_v2.5_default"]]))
print("\n=== CROSS-DATASET SUMMARY (6 NEW INDEPENDENT CLINICAL COHORTS) ===")
print(f"TabPFN_v2.5_default mean AUPRC={np.mean(tp_vals):.4f}, AUROC={tp_auroc:.4f}, NLL={tp_nll:.4f}")

for m in CORE_MODELS:
    if m == "TabPFN_v2.5_default":
        continue
    m_vals = np.array([x[1] for x in summary_for_wilcoxon[m]])
    m_auroc = float(np.mean([x[2] for x in summary_for_wilcoxon[m]]))
    m_nll = float(np.mean([x[3] for x in summary_for_wilcoxon[m]]))
    diffs = m_vals - tp_vals
    try:
        wp = float(wilcoxon(diffs, zero_method="wilcox").pvalue)
    except Exception:
        wp = 1.0
    wins = int(np.sum(diffs > 0))
    print(f"  {m:28s} | meanAUPRC={np.mean(m_vals):.4f} | d={np.mean(diffs):+.4f} | wins={wins}/6 | wilcoxon_p={wp:.4f} | AUROC={m_auroc:.4f} | NLL={m_nll:.4f}")
    lines.append(
        f"| `{m}` | {np.mean(m_vals):.4f} vs {np.mean(tp_vals):.4f} | {np.mean(diffs):+.4f} | {wins}/6 | {wp:.4f} | {m_auroc:.4f} (vs {tp_auroc:.4f}) | {m_nll:.4f} (vs {tp_nll:.4f}) |"
    )

OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nAuto-generated report: {OUT_MD}")
