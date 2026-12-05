from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
from scipy.special import expit, logit

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_manuscript_figures import (
    FIG_DIR,
    LINESTYLES,
    MARKERS,
    MM_TO_IN,
    MODEL_KEY_MAP,
    OOF_NPZ,
    PALETTE,
    _kernel_calibration_curve,
    load_unified_data,
    save_figure,
    setup_style,
    style_axis_airy,
)

ROOT = SCRIPT_DIR.parent
CKPT_DIR = ROOT / "results" / "metrics" / "checkpoints_17"
IN_17D = ROOT / "results" / "metrics" / "17d_physionet_tabpfn_recal.json"
EPS = 1e-7

RECAL_LABEL = "TabPFN-Cal"
RECAL_COLOR = "#0072B2"
RECAL_LS = (0, (4.0, 1.8))


def reconstruct_lofo_intercept_shift_oof(oof: np.lib.npyio.NpzFile, d17d: dict) -> np.ndarray:
    """Reconstruct exact LOFO 1-param InterceptShift OOF probs from locked Exp 17d fold parameters."""
    p_raw = oof["TabPFN_v2.5"].astype(np.float64)
    p_recal = np.zeros_like(p_raw)
    params_by_fold = {int(row["fold"]): float(row["InterceptShift"]["delta"]) for row in d17d["cal_params_by_fold"]}

    for f_idx in range(1, 6):
        fold_npz = CKPT_DIR / f"physionet_oof_fold{f_idx}.npz"
        if not fold_npz.exists():
            raise FileNotFoundError(f"Missing fold checkpoint: {fold_npz}")
        te_idx = np.load(fold_npz)["te_idx"].astype(int)
        delta = params_by_fold[f_idx]
        z_te = logit(np.clip(p_raw[te_idx], EPS, 1.0 - EPS))
        p_recal[te_idx] = expit(z_te + delta)

    return p_recal


def plot_fig4_aiim() -> Path:
    if not OOF_NPZ.exists():
        raise FileNotFoundError(f"Missing 5-fold OOF predictions: {OOF_NPZ}")
    if not IN_17D.exists():
        raise FileNotFoundError(f"Missing Exp 17d locked JSON: {IN_17D}")

    setup_style()
    _, d16b, d17, cohorts = load_unified_data()
    d17d = json.loads(IN_17D.read_text(encoding="utf-8"))

    oof = np.load(OOF_NPZ)
    y_true = oof["y_true"].astype(int)
    p_tp_recal = reconstruct_lofo_intercept_shift_oof(oof, d17d)

    # Unified Compact Asymmetric Card Edition (190 x 112 mm)
    fig = plt.figure(figsize=(190 * MM_TO_IN, 112 * MM_TO_IN), facecolor="#F8FAFC")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    cards = [
        (0.018, 0.490, 0.422, 0.415),
        (0.456, 0.490, 0.526, 0.415),
        (0.018, 0.025, 0.526, 0.445),
        (0.560, 0.025, 0.422, 0.445),
    ]
    for cx, cy, cw, ch in cards:
        bg.add_patch(
            FancyBboxPatch(
                (cx, cy),
                cw,
                ch,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor="#FFFFFF",
                edgecolor="#CBD5E1",
                linewidth=0.85,
                zorder=1,
            )
        )

    ax_a = fig.add_axes([0.098, 0.562, 0.322, 0.293], zorder=2)
    ax_b = fig.add_axes([0.525, 0.638, 0.435, 0.218], zorder=2)
    ax_b_hist = fig.add_axes([0.525, 0.570, 0.435, 0.054], zorder=2)
    ax_c = fig.add_axes([0.088, 0.105, 0.432, 0.305], zorder=2)
    ax_d = fig.add_axes([0.630, 0.105, 0.330, 0.305], zorder=2)

    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_axis_airy(ax, grid_axis="both")

    legend_handles = [
        Line2D([0], [0], color=PALETTE["TabPFN v2.5"], marker=MARKERS["TabPFN v2.5"], ls="-", lw=1.6, markersize=4.3, label="TabPFN v2.5"),
        Line2D([0], [0], color=RECAL_COLOR, marker="o", markerfacecolor="white", markeredgecolor=RECAL_COLOR, markeredgewidth=1.0, ls=RECAL_LS, lw=1.6, markersize=4.3, label=RECAL_LABEL),
        Line2D([0], [0], color=PALETTE["CatBoost-Bag"], marker=MARKERS["CatBoost-Bag"], ls=LINESTYLES["CatBoost-Bag"], lw=1.5, markersize=4.3, label="CatBoost-Bag"),
        Line2D([0], [0], color=PALETTE["LightGBM-Bag"], marker=MARKERS["LightGBM-Bag"], ls=LINESTYLES["LightGBM-Bag"], lw=1.5, markersize=4.3, label="LightGBM-Bag"),
        Line2D([0], [0], color=PALETTE["XGBoost-Bag"], marker=MARKERS["XGBoost-Bag"], ls=LINESTYLES["XGBoost-Bag"], lw=1.5, markersize=4.3, label="XGBoost-Bag"),
        Line2D([0], [0], color=PALETTE["LogReg-CV"], marker=MARKERS["LogReg-CV"], ls=LINESTYLES["LogReg-CV"], lw=1.5, markersize=4.3, label="LogReg-CV"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.976),
        ncol=6,
        frameon=True,
        edgecolor="#CBD5E1",
        facecolor="white",
        fontsize=6.0,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.95,
    )

    for (cx, cy, cw, ch), lbl in zip(cards, ("a", "b", "c", "d")):
        bg.text(cx + 0.012, cy + ch - 0.016, lbl, fontsize=10.5, fontweight="bold", color="#0F172A", va="top", zorder=3)

    # ---- Panel a: 27-Pair GBDT Calibration Scatter (unchanged) ----
    lim_lo, lim_hi = 0.02, 0.47
    ax_a.fill_between([lim_lo, lim_hi], [lim_lo, lim_lo], [lim_lo, lim_hi], color="#ECFDF5", alpha=0.50, zorder=0)
    ax_a.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#64748B", ls="--", lw=0.85, zorder=1)

    wins, total = 0, 0
    for disp, _, _, dv in cohorts:
        rows = dv["per_fold"]
        for fam, m_lbl in (("CatBoost", "CatBoost-Bag"), ("LightGBM", "LightGBM-Bag"), ("XGBoost", "XGBoost-Bag")):
            t_vals = [r["log_loss"] for r in rows if r["model"] == f"{fam}_HPO_Reg_TempScale"]
            p_vals = [r["log_loss"] for r in rows if r["model"] == f"{fam}_HPO_Reg_Platt"]
            if t_vals and p_vals:
                tm, pm = float(np.mean(t_vals)), float(np.mean(p_vals))
                total += 1
                if tm <= pm:
                    wins += 1
                ax_a.scatter([pm], [tm], color=PALETTE[m_lbl], marker=MARKERS[m_lbl], s=30, edgecolor="white", lw=0.4, zorder=3)
                if disp == "HCV" and fam == "CatBoost":
                    ax_a.annotate(
                        "HCV (CatBoost)",
                        xy=(pm, tm),
                        xytext=(pm + 0.055, tm + 0.032),
                        fontsize=5.5,
                        color=PALETTE[m_lbl],
                        fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=PALETTE[m_lbl], lw=0.65),
                    )
                if disp == "Esophageal" and fam == "CatBoost":
                    ax_a.annotate(
                        "Esophageal (CatBoost)",
                        xy=(pm, tm),
                        xytext=(pm + 0.085, tm - 0.004),
                        fontsize=5.5,
                        color=PALETTE[m_lbl],
                        arrowprops=dict(arrowstyle="->", color=PALETTE[m_lbl], lw=0.65),
                    )

    ax_a.text(
        0.96,
        0.07,
        f"TempScale ≤ Platt\n({wins}/{total} pairs)",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.1,
        fontweight="bold",
        color="#065F46",
    )
    ax_a.set_xlim(lim_lo, lim_hi)
    ax_a.set_ylim(lim_lo, lim_hi)
    ax_a.set_xlabel("Platt Log-Loss (2-param)", labelpad=3)
    ax_a.set_ylabel("TempScale Log-Loss (1-param)", labelpad=3)
    ax_a.set_title("27-Pair GBDT Calibration", pad=7)

    # ---- Panel b: Smooth Calibration Curve + TabPFN-Cal overlay ----
    oof_specs = [
        ("TabPFN v2.5", oof["TabPFN_v2.5"]),
        (RECAL_LABEL, p_tp_recal),
        ("CatBoost-Bag", oof["CatBoost_Bag"]),
        ("LightGBM-Bag", oof["LightGBM_Bag"]),
        ("XGBoost-Bag", oof["XGBoost_Bag"]),
        ("LogReg-CV", oof["LogReg_CV"]),
    ]
    diag_x = np.linspace(0.0, 0.16, 50)
    ax_b.fill_between(diag_x, np.maximum(0, diag_x - 0.012), diag_x + 0.012, color="#E2E8F0", alpha=0.45, zorder=0)
    ax_b.plot([0, 0.16], [0, 0.16], color="#475569", ls="--", lw=0.9, zorder=1)
    ax_b.text(0.155, 0.143, "Ideal", fontsize=5.3, color="#64748B", ha="right", va="top", rotation=26)

    for m_lbl, probs in oof_specs:
        p_hi = min(0.145, float(np.percentile(probs, 98.8)))
        x_grid = np.linspace(0.004, p_hi, 80)
        y_smooth = _kernel_calibration_curve(probs, y_true, x_grid, bw=0.014)
        is_recal = m_lbl == RECAL_LABEL
        is_tp = m_lbl == "TabPFN v2.5"
        col = RECAL_COLOR if is_recal else PALETTE[m_lbl]
        ls = RECAL_LS if is_recal else LINESTYLES[m_lbl]
        lw = 1.95 if (is_tp or is_recal) else 1.25
        z_line = 6 if is_recal else (5 if is_tp else 3)
        ax_b.plot(x_grid, y_smooth, color=col, ls=ls, lw=lw, alpha=1.0 if (is_tp or is_recal) else 0.85, zorder=z_line)

        mx, my = [], []
        for q_lo, q_hi in zip([0.0, 0.45, 0.72, 0.88, 0.95], [0.45, 0.72, 0.88, 0.95, 1.0]):
            lo_v, hi_v = np.quantile(probs, [q_lo, q_hi])
            sel = (probs >= lo_v) & (probs <= hi_v)
            if np.sum(sel) > 0:
                mx.append(float(np.mean(probs[sel])))
                my.append(float(np.mean(y_true[sel])))
        if is_recal:
            ax_b.scatter(mx, my, facecolor="white", edgecolor=RECAL_COLOR, marker="o", s=20, lw=0.95, zorder=7)
        else:
            ax_b.scatter(mx, my, color=col, marker=MARKERS[m_lbl], s=20 if is_tp else 13, edgecolor="white", lw=0.45, zorder=6 if is_tp else 4)

    s17d = d17d["summary_5fold"]
    tp_int = s17d["TabPFN_v2.5_raw"]["cal_intercept"]["mean"]
    tp_aece = s17d["TabPFN_v2.5_raw"]["adaptive_ece_10"]["mean"]
    rc_int = s17d["TabPFN_v2.5_InterceptShift"]["cal_intercept"]["mean"]
    rc_aece = s17d["TabPFN_v2.5_InterceptShift"]["adaptive_ece_10"]["mean"]
    lg_aece = s17d["LightGBM_Bag"]["adaptive_ece_10"]["mean"]
    xg_aece = s17d["XGBoost_Bag"]["adaptive_ece_10"]["mean"]

    prev_pn = float(np.mean(y_true))
    ax_b.axvline(prev_pn, color="#475569", ls=":", lw=0.95, zorder=1)
    ax_b.text(prev_pn - 0.0025, 0.156, f"1π={prev_pn*100:.2f}%", fontsize=5.1, fontweight="bold", color="#334155", ha="right", va="top")

    ax_b.text(
        0.97,
        0.06,
        f"TabPFN v2.5: Int {tp_int:+.3f}, AECE {tp_aece:.4f}\n"
        f"TabPFN-Cal: Int {rc_int:+.3f}, AECE {rc_aece:.4f}\n"
        f"LGBM-Bag {lg_aece:.4f} · XGB-Bag {xg_aece:.4f}",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.85,
        color="#1E293B",
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.95),
    )
    ax_b.annotate(
        "Raw shift",
        xy=(0.080, 0.112),
        xytext=(0.048, 0.138),
        fontsize=5.2,
        fontweight="bold",
        color=PALETTE["TabPFN v2.5"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["TabPFN v2.5"], lw=0.8, connectionstyle="arc3,rad=-0.12"),
    )
    ax_b.set_xlim(0.0, 0.16)
    ax_b.set_ylim(0.0, 0.165)
    ax_b.set_yticks([0.0, 0.04, 0.08, 0.12, 0.16])
    ax_b.set_yticklabels(["0%", "4%", "8%", "12%", "16%"])
    ax_b.tick_params(labelbottom=False)
    ax_b.set_ylabel("Observed Rate", labelpad=3)
    ax_b.set_title("PhysioNet-Sepsis OOF Calibration (N=19,673)", pad=7)

    ax_b_hist.hist(np.clip(oof["TabPFN_v2.5"], 0, 0.16), bins=45, color=PALETTE["TabPFN v2.5"], alpha=0.30, edgecolor="none")
    ax_b_hist.hist(np.clip(p_tp_recal, 0, 0.16), bins=45, color=RECAL_COLOR, alpha=0.85, histtype="step", ls="--", lw=0.9)
    ax_b_hist.hist(np.clip(oof["XGBoost_Bag"], 0, 0.16), bins=45, color=PALETTE["XGBoost-Bag"], alpha=0.70, histtype="step", lw=0.9)
    h_leg = [
        Patch(facecolor=PALETTE["TabPFN v2.5"], alpha=0.45, edgecolor="none", label="TabPFN"),
        Patch(facecolor="none", edgecolor=RECAL_COLOR, ls="--", lw=0.9, label="TabPFN-Cal"),
        Patch(facecolor="none", edgecolor=PALETTE["XGBoost-Bag"], lw=0.9, label="XGB-Bag"),
    ]
    ax_b_hist.legend(
        handles=h_leg,
        loc="upper right",
        frameon=False,
        ncol=3,
        fontsize=4.5,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.65,
        borderpad=0.1,
    )
    ax_b_hist.spines["top"].set_visible(False)
    ax_b_hist.spines["right"].set_visible(False)
    ax_b_hist.spines["left"].set_color("#94A3B8")
    ax_b_hist.spines["bottom"].set_color("#334155")
    ax_b_hist.set_yticks([])
    ax_b_hist.set_ylabel("Dist.", fontsize=5.3, color="#334155", labelpad=12)
    ax_b_hist.set_xticks([0.0, 0.04, 0.08, 0.12, 0.16])
    ax_b_hist.set_xticklabels(["0%", "4%", "8%", "12%", "16%"])
    ax_b_hist.set_xlabel("Predicted Sepsis Probability", labelpad=2.5)

    # ---- Panel c: DCA + Zoomed 1π Inset with TabPFN-Cal overlay ----
    thresholds = np.linspace(0.01, 0.12, 111)
    prev = float(np.mean(y_true))
    nb_all = np.array([prev - (1.0 - prev) * (pt / (1.0 - pt)) for pt in thresholds])
    ax_c.axhline(0.0, color="#0F172A", lw=0.9, zorder=1)
    ax_c.plot(thresholds * 100, nb_all, color="#94A3B8", ls="--", lw=0.95, zorder=1)
    ax_c.axvline(prev * 100, color="#475569", ls=":", lw=1.0, zorder=2)

    curve_nbs = {}
    for m_lbl, probs in oof_specs:
        nbs = []
        for pt in thresholds:
            pred = probs >= pt
            tp = np.sum((pred == 1) & (y_true == 1))
            fp = np.sum((pred == 1) & (y_true == 0))
            nbs.append((tp / len(y_true)) - (fp / len(y_true)) * (pt / (1.0 - pt)))
        curve_nbs[m_lbl] = np.array(nbs)
        is_recal = m_lbl == RECAL_LABEL
        is_key = m_lbl in ("TabPFN v2.5", RECAL_LABEL, "LightGBM-Bag", "XGBoost-Bag")
        col = RECAL_COLOR if is_recal else PALETTE[m_lbl]
        ls = RECAL_LS if is_recal else LINESTYLES[m_lbl]
        ax_c.plot(
            thresholds * 100,
            curve_nbs[m_lbl],
            color=col,
            ls=ls,
            lw=1.85 if is_recal else (1.65 if m_lbl == "TabPFN v2.5" else (1.40 if is_key else 1.15)),
            zorder=6 if is_recal else (5 if m_lbl == "TabPFN v2.5" else (4 if is_key else 3)),
        )

    best_nb = np.maximum.reduce([curve_nbs[m] for m in curve_nbs])
    base_nb = np.maximum(0.0, nb_all)
    ax_c.fill_between(thresholds * 100, base_nb, best_nb, where=best_nb > base_nb, color="#E0F2FE", alpha=0.38, zorder=0)
    ax_c.text(prev * 100 - 0.20, 0.0322, f"1π={prev*100:.2f}%", fontsize=5.6, fontweight="bold", color="#334155", ha="right")
    ax_c.text(2.65, 0.0082, "Treat All", fontsize=5.3, color="#334155", rotation=-54, ha="center", va="center")
    ax_c.text(11.7, -0.0014, "Treat None", fontsize=5.4, color="#334155", ha="right", va="top")

    ax_c.axvspan(3.2, 5.2, color="#FEF3C7", alpha=0.25, zorder=0)
    ax_ins = ax_c.inset_axes([0.48, 0.46, 0.49, 0.49])
    ax_ins.set_facecolor("white")
    ax_ins.axvline(prev * 100, color="#475569", ls=":", lw=0.8, zorder=1)
    ax_ins.grid(True, linestyle="--", linewidth=0.4, color="#E2E8F0", alpha=0.7, zorder=0)
    zm = (thresholds >= 0.032) & (thresholds <= 0.052)
    for m_lbl, _ in oof_specs:
        is_recal = m_lbl == RECAL_LABEL
        col = RECAL_COLOR if is_recal else PALETTE[m_lbl]
        ls = RECAL_LS if is_recal else LINESTYLES[m_lbl]
        ax_ins.plot(
            thresholds[zm] * 100,
            curve_nbs[m_lbl][zm],
            color=col,
            ls=ls,
            lw=1.75 if is_recal else (1.55 if m_lbl in ("TabPFN v2.5", "LightGBM-Bag", "XGBoost-Bag") else 1.1),
            zorder=6 if is_recal else 4,
        )
    ax_ins.set_xlim(3.2, 5.2)
    ax_ins.set_ylim(0.0085, 0.0228)
    ax_ins.set_xticks([3.5, 4.14, 5.0])
    ax_ins.set_xticklabels(["3.5%", "4.14%", "5.0%"], fontsize=4.9)
    ax_ins.set_yticks([0.010, 0.015, 0.020])
    ax_ins.set_yticklabels(["0.010", "0.015", "0.020"], fontsize=5.0)
    ax_ins.set_title("Zoom around 1π (NB@1π)", fontsize=5.3, fontweight="bold", color="#1E293B", pad=2)

    nb_rc = s17d["TabPFN_v2.5_InterceptShift"]["nb_1pi"]["mean"]
    nb_tp = s17d["TabPFN_v2.5_raw"]["nb_1pi"]["mean"]
    nb_lg = s17d["LightGBM_Bag"]["nb_1pi"]["mean"]
    nb_xg = s17d["XGBoost_Bag"]["nb_1pi"]["mean"]
    ax_ins.text(
        0.96,
        0.95,
        f"TabPFN-Cal {nb_rc:.4f} (raw {nb_tp:.4f})\n"
        f"LGBM {nb_lg:.4f} · XGB {nb_xg:.4f}",
        transform=ax_ins.transAxes,
        ha="right",
        va="top",
        fontsize=4.75,
        fontweight="bold",
        color="#1E293B",
        linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
    )
    for sp in ("top", "right", "bottom", "left"):
        ax_ins.spines[sp].set_visible(True)
        ax_ins.spines[sp].set_color("#94A3B8")
        ax_ins.spines[sp].set_linewidth(0.6)

    ax_c.set_xlim(1.0, 12.0)
    ax_c.set_ylim(-0.007, 0.0355)
    ax_c.set_xticks([2, 4, 6, 8, 10, 12])
    ax_c.set_xticklabels(["2%", "4%", "6%", "8%", "10%", "12%"])
    ax_c.set_xlabel("Threshold Probability", labelpad=3)
    ax_c.set_ylabel("Clinical Net Benefit", labelpad=3)
    ax_c.set_title("PhysioNet-Sepsis OOF Decision Curve (DCA)", pad=7)

    # ---- Panel d: Single-GPU Log-Log Runtime Crossover (unchanged) ----
    ax_d.axvspan(400, 2600, color="#EFF6FF", alpha=0.60, zorder=0)
    ax_d.axvspan(7800, 23000, color="#FEF3C7", alpha=0.45, zorder=0)
    sorted_cohorts = sorted(cohorts, key=lambda x: x[3]["n_rows"])
    ns = [c[3]["n_rows"] for c in sorted_cohorts]
    for m_lbl, m_key in MODEL_KEY_MAP.items():
        med_ts = [
            max(0.02, float(np.median([r["seconds"] for r in c[3]["per_fold"] if r["model"] == m_key])))
            for c in sorted_cohorts
        ]
        ax_d.plot(
            ns,
            med_ts,
            color=PALETTE[m_lbl],
            marker=MARKERS[m_lbl],
            ls=LINESTYLES[m_lbl],
            lw=1.4,
            markersize=4.1,
            zorder=4 if m_lbl == "TabPFN v2.5" else 3,
        )

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(380, 26000)
    ax_d.set_ylim(0.04, 3400)
    ax_d.set_xticks([500, 1000, 2500, 5000, 10000, 20000])
    ax_d.set_xticklabels(["500", "1k", "2.5k", "5k", "10k", "20k"])
    ax_d.set_yticks([0.1, 1, 10, 100, 1000])
    ax_d.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax_d.text(1020, 2400, "N ≤ 2,500\nTabPFN 1.42s < Cat 9.78s", ha="center", va="top", fontsize=5.3, fontweight="bold", color="#075985")
    ax_d.text(13800, 2400, "N ≥ 8,000\nTabPFN 12–15× slower\nthan LGBM / XGB", ha="center", va="top", fontsize=5.2, fontweight="bold", color="#92400E")
    ax_d.text(
        0.97,
        0.05,
        "RTX 4060 · Peak VRAM 1.92 GiB (0 OOM)",
        transform=ax_d.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.85,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.55, alpha=0.92),
    )
    ax_d.set_xlabel("Cohort Size N (log scale)", labelpad=3)
    ax_d.set_ylabel("Median Fold Runtime (s)", labelpad=3)
    ax_d.set_title("Single-GPU Runtime Crossover", pad=7)

    return save_figure(fig, "fig4_calibration_icu_tradeoff_aiim", pad_inches=0.06)


if __name__ == "__main__":
    plot_fig4_aiim()
