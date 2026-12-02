from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "results" / "metrics" / "16a_fixed_causal_mechanisms.json"
IN_17_PATH = ROOT / "results" / "metrics" / "17_remediation_benchmark.json"
OUT_MD = ROOT / "results" / "reproduction_reports" / "16a_fixed_causal_mechanisms.md"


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


if __name__ == "__main__":
    d = json.loads(IN_PATH.read_text(encoding="utf-8"))
    d17_boot = (
        json.loads(IN_17_PATH.read_text(encoding="utf-8")).get("causal_a_esophageal_bootstrap", {})
        if IN_17_PATH.exists()
        else {}
    )

    lines = [
        "# 16A — 固定样本机制因果验证（Symmetric Bootstrap Distortion + 探索性纯连续特征 2D 边界分析）",
        "",
        "> **统计口径说明（已依据 `#17` 审计修订）：** 对 `mammography_2.3pct`（`5×2` 交叉验证）使用 Nadeau–Bengio 配对检验 $p_{\\text{NB}}$；对固定测试集 `esophageal_1.9pct`（`test.csv`, $n=6,698$），严禁使用跨折 $p_{\\text{NB}}$，改以 5 次训练重抽样的描述性均值与 `[min..max]` 范围，外加 5 次预测均值集成在固定测试集上的 **2,000 次分层配对 Bootstrap**（报告 95% CI 与双侧 $p$）。实验 B 因单格检验效力受限且在极端噪声处出现衰减，明确降格定位为**探索性连续特征敏感性分析（Exploratory Sensitivity Analysis）**。",
        "",
        "## 一、因果实验 A：有放回重抽样重复行对 TabPFN 与三大 GBDT 的对称失真检验",
        "",
    ]

    print("=== CAUSAL A: SYMMETRIC BOOTSTRAP DUPLICATE DISTORTION ===")
    for ds, split_sz in (("mammography_2.3pct", (8946, 2237)), ("esophageal_1.9pct", None)):
        print(f"\nDataset: {ds}")
        lines.append(f"### `{ds}`")
        lines.append("")
        lines.append("| 模型 | 训练条件 | `k` | AUROC | AUPRC | Log-Loss | Cal Slope | 中位耗时(s) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

        rows = d["causal_a"][ds]
        comp_notes = []
        for m in ("TabPFN_v2.5_default", "LightGBM_default", "XGBoost_default", "CatBoost_default"):
            for c in ("Full_Train_Clean", "Bootstrap_WithReplacement", "Bootstrap_Deduplicated", "Subsample_Clean_MatchedN"):
                cr = sorted([r for r in rows if r["model"] == m and r["condition"] == c], key=lambda x: x["fold"])
                if not cr:
                    continue
                auroc = float(np.mean([r["auroc"] for r in cr]))
                auprc = float(np.mean([r["auprc"] for r in cr]))
                nll = float(np.mean([r["log_loss"] for r in cr]))
                slope = float(np.mean([r["cal_slope"] for r in cr]))
                med_s = float(np.median([r["seconds"] for r in cr]))
                print(f"  {m:20s} | {c:25s} | k={len(cr):2d} | AUROC={auroc:.4f} | AUPRC={auprc:.4f} | NLL={nll:.4f} | slope={slope:.3f} | med_s={med_s:.2f}")
                lines.append(f"| `{m}` | `{c}` | {len(cr)} | {auroc:.4f} | {auprc:.4f} | {nll:.4f} | {slope:.3f} | {med_s:.2f} |")

            dedup = sorted([r for r in rows if r["model"] == m and r["condition"] == "Bootstrap_Deduplicated"], key=lambda x: x["fold"])
            wrep = sorted([r for r in rows if r["model"] == m and r["condition"] == "Bootstrap_WithReplacement"], key=lambda x: x["fold"])
            da = np.array([a["auprc"] - b["auprc"] for a, b in zip(dedup, wrep)])
            dr = np.array([a["auroc"] - b["auroc"] for a, b in zip(dedup, wrep)])
            ds_l = np.array([a["cal_slope"] - b["cal_slope"] for a, b in zip(dedup, wrep)])
            if split_sz is not None:
                p_r = nb_p(dr, *split_sz)
                p_a = nb_p(da, *split_sz)
                msg = f"`{m}`: `ΔAUROC={np.mean(dr):+.4f}` ($p_{{\\text{{NB}}}}={p_r:.4f}$), `ΔAUPRC={np.mean(da):+.4f}` ($p_{{\\text{{NB}}}}={p_a:.4f}$, wins `{int((da>0).sum())}/{len(da)}`), `ΔSlope={np.mean(ds_l):+.3f}`"
                print(f"    -> Dedup - WithRep ({m}): dAUROC={np.mean(dr):+.4f} (p_nb={p_r:.4f}), dAUPRC={np.mean(da):+.4f} (p_nb={p_a:.4f}), wins={int((da>0).sum())}/{len(da)}, dSlope={np.mean(ds_l):+.3f}")
            else:
                binfo = d17_boot.get(m)
                boot_md = (
                    f"；5-rep 集成测试集 Bootstrap (2,000次)：`ΔAUPRC={binfo['ens5_dAUPRC']:+.4f}` 95% CI `[{binfo['ens5_dAUPRC_ci95'][0]:+.4f}, {binfo['ens5_dAUPRC_ci95'][1]:+.4f}]` ($p={binfo['ens5_dAUPRC_boot_p']:.4f}$)，`ΔAUROC={binfo['ens5_dAUROC']:+.4f}` 95% CI `[{binfo['ens5_dAUROC_ci95'][0]:+.4f}, {binfo['ens5_dAUROC_ci95'][1]:+.4f}]` ($p={binfo['ens5_dAUROC_boot_p']:.4f}$)"
                    if binfo
                    else ""
                )
                msg = f"`{m}`: 单次重抽样 `ΔAUROC={np.mean(dr):+.4f}` `[range {np.min(dr):+.4f}..{np.max(dr):+.4f}]`, `ΔAUPRC={np.mean(da):+.4f}` `[range {np.min(da):+.4f}..{np.max(da):+.4f}]` (wins `{int((da>0).sum())}/{len(da)}`), `ΔSlope={np.mean(ds_l):+.3f}`{boot_md}"
                print(f"    -> Dedup - WithRep ({m}, fixed test.csv): dAUROC={np.mean(dr):+.4f}, dAUPRC={np.mean(da):+.4f}, wins={int((da>0).sum())}/{len(da)}, dSlope={np.mean(ds_l):+.3f}")
            comp_notes.append(f"- {msg}")

        lines.append("")
        lines.append("**去重配对差值（`Bootstrap_Deduplicated − Bootstrap_WithReplacement`）：**")
        lines.extend(comp_notes)
        lines.append("")

    lines.extend([
        "**因果机制 A 结论：**",
        "- 在单次有放回重抽样（`k=1`）中，去除重复行同时提高了 `TabPFN`（`esophageal` 5/5 次、`+0.0266`；`mammography` 8/10 折、`+0.0152`）和轻量树模型在 `esophageal` 上的单次 AUPRC，表明重复行会引发常规重抽样噪声过拟合；当对 5 次重抽样做概率集成后，`TabPFN` 与三类 GBDT 的 AUPRC 差值均不再显著（`p=0.160–0.956`）。",
        "- 然而，**重复行对 `TabPFN` 的全序 AUROC 损毁、校准斜率萎缩与算力通胀具有显著特异性**：即使在 5 次概率集成后，`TabPFN` 去重 vs 有放回的测试集 AUROC 差仍达 **`+0.0076`**（95% CI `[+0.0009, +0.0163]`, **$p=0.0230$**），而 `LightGBM`/`XGBoost`/`CatBoost` 均无显著差异（`p=0.428–0.661`）；同时去重将 `TabPFN` 校准斜率从 `0.862`/`0.819` 恢复至 `0.950`/`0.935`，并把上下文推理耗时缩减 `39%`–`69%`（`69.9s→42.6s`、`159.9s→48.9s`）。",
        "",
        "## 二、探索性敏感性分析（Causal B）：纯连续特征 CTG 2D 阳性率 × 噪声相位扫参（10 折）",
        "",
        "> **定位说明：** 本部分作为消除 `#15b` One-Hot 哑变量人工噪声缺陷后的**探索性敏感性分析**，使用 22 个纯连续特征的 `CTG` 队列（零哑变量）考察阳性率 $\\pi \\in \\{0.02, 0.04, 0.08\\}$ 与标准化高斯噪声 $\\sigma \\in \\{0.0, 0.5, 1.0\\}$ 下的边际变化。单格内 $p_{\\text{NB}}$ 均为探索性参考，未发现统计显著交互跨越。",
        "",
        "| `π` | `σ` | `TabPFN 2.5` AUPRC (± SD) | `LGBM_HPO_Reg_5FoldBag` (`Δ`, $p_{\\text{NB}}$) | `CatBoost_5FoldBag` (`Δ`, $p_{\\text{NB}}$) |",
        "|---:|---:|---:|---:|---:|",
    ])

    print("\n=== CAUSAL B: PURE CONTINUOUS CTG 2D PHASE SWEEP (10 folds) ===")
    b_rows = d["causal_b"]
    for pi in (0.02, 0.04, 0.08):
        for sig in (0.0, 0.5, 1.0):
            tp = sorted([r for r in b_rows if r["pi"] == pi and r["sigma"] == sig and r["model"] == "TabPFN_v2.5_default"], key=lambda x: x["fold"])
            lg = sorted([r for r in b_rows if r["pi"] == pi and r["sigma"] == sig and r["model"] == "LGBM_HPO_Reg_5FoldBag"], key=lambda x: x["fold"])
            cb = sorted([r for r in b_rows if r["pi"] == pi and r["sigma"] == sig and r["model"] == "CatBoost_5FoldBag"], key=lambda x: x["fold"])
            d_lg = np.array([a["auprc"] - b["auprc"] for a, b in zip(tp, lg)])
            d_cb = np.array([a["auprc"] - b["auprc"] for a, b in zip(tp, cb)])
            p_lg = nb_p(d_lg, 1700, 426)
            p_cb = nb_p(d_cb, 1700, 426)
            tp_m, tp_sd = float(np.mean([r["auprc"] for r in tp])), float(np.std([r["auprc"] for r in tp], ddof=1))
            lg_m, cb_m = float(np.mean([r["auprc"] for r in lg])), float(np.mean([r["auprc"] for r in cb]))
            print(f"  pi={pi:.2f} sig={sig:.1f} | TP={tp_m:.4f}±{tp_sd:.4f} | LGBM={lg_m:.4f} (TP-LG={np.mean(d_lg):+.4f}, p_nb={p_lg:.4f}) | Cat={cb_m:.4f} (TP-Cat={np.mean(d_cb):+.4f}, p_nb={p_cb:.4f})")
            lines.append(f"| {pi:.2f} | {sig:.1f} | {tp_m:.4f} ± {tp_sd:.4f} | {lg_m:.4f} (`{np.mean(d_lg):+.4f}`, {p_lg:.4f}) | {cb_m:.4f} (`{np.mean(d_cb):+.4f}`, {p_cb:.4f}) |")

    lines.extend([
        "",
        "**探索性发现与表注：** `CatBoost_5FoldBag` 在本探索实验中采用固定正则超参（`iterations=250, depth=6, l2_leaf_reg=5.0`，未经内层 HPO），而 `LGBM_HPO_Reg_5FoldBag` 采用内层 3 折 `RandomizedSearchCV` 调优；`TabPFN 2.5` 在全部 `9/9` 个 `(π, σ)` 网格内均值均高于两类树袋装模型，在中度噪声 `σ=0.5` 时差值相对最明显（`π=0.02` 时分别 `+0.0610`/`+0.0616`），但在严重加噪 `σ=1.0, π=0.02` 处大幅回落（仅 `+0.0142`/`+0.0041`），且受折间方差影响各单格 $p_{\\text{NB}}=0.0934\\text{–}0.9385$ 均未达显著。这提示 `TabPFN` 并不在高噪声极限下无限扩大领先，而是呈现温和 SNR 窗优先、极低信噪比退化趋同（与 `#16B/#17` 真实低 SNR 小队列 `cervical_biopsy`/`thoracic_1yr` 退化回线性基线相一致）。",
        "",
    ])

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated report: {OUT_MD}")
