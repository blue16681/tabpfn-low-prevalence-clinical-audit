from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
IN_16A = ROOT / "results" / "metrics" / "16a_fixed_causal_mechanisms.json"
IN_16B = ROOT / "results" / "metrics" / "16b_external_clinical_benchmark.json"
IN_17 = ROOT / "results" / "metrics" / "17_remediation_benchmark.json"
OOF_NPZ = ROOT / "results" / "metrics" / "checkpoints_17" / "physionet_5fold_oof_preds.npz"
FIG_DIR = ROOT / "manuscript" / "figures"
ARTIFACT_DIR = None

# Unified Okabe-Ito / Nature NPG Colorblind-Safe Palette
PALETTE = {
    "TabPFN v2.5": "#0072B2",
    "CatBoost-Bag": "#D55E00",
    "LightGBM-Bag": "#009E73",
    "XGBoost-Bag": "#E69F00",
    "LogReg-CV": "#CC79A7",
    "Neutral": "#4B5563",
    "LightGrey": "#E5E7EB",
    "PanelBg": "#F8FAFC",
}
MARKERS = {
    "TabPFN v2.5": "o",
    "CatBoost-Bag": "s",
    "LightGBM-Bag": "^",
    "XGBoost-Bag": "v",
    "LogReg-CV": "D",
}
LINESTYLES = {
    "TabPFN v2.5": "-",
    "CatBoost-Bag": "--",
    "LightGBM-Bag": "-.",
    "XGBoost-Bag": ":",
    "LogReg-CV": "-",
}

MODEL_KEY_MAP = {
    "TabPFN v2.5": "TabPFN_v2.5_default",
    "CatBoost-Bag": "CatBoost_HPO_Reg_5FoldBag",
    "LightGBM-Bag": "LightGBM_HPO_Reg_5FoldBag",
    "XGBoost-Bag": "XGBoost_HPO_Reg_5FoldBag",
    "LogReg-CV": "LogisticRegressionCV_NLL_Scaled",
}

MM_TO_IN = 1.0 / 25.4


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


VERSION_DIR = FIG_DIR / "versions"


def save_figure(fig: plt.Figure, stem: str, pad_inches: float = 0.07, version: str | None = None) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fc = fig.get_facecolor()
    for ext in ("pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=pad_inches, facecolor=fc)
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=pad_inches, facecolor=fc)
    if ARTIFACT_DIR is not None and ARTIFACT_DIR.exists():
        shutil.copy2(png_path, ARTIFACT_DIR / f"{stem}.png")
    if version:
        VERSION_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            shutil.copy2(FIG_DIR / f"{stem}.{ext}", VERSION_DIR / f"{stem}_{version}.{ext}")
        if ARTIFACT_DIR is not None and ARTIFACT_DIR.exists():
            shutil.copy2(png_path, ARTIFACT_DIR / f"{stem}_{version}.png")
    plt.close(fig)
    v_msg = f" [archived {version}]" if version else ""
    print(f"Saved {stem} (.pdf, .svg, 600-DPI .png){v_msg}", flush=True)
    return png_path


def style_axis_airy(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#334155")
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color="#CBD5E1", alpha=0.42, zorder=0)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, pvals[idx] * (m - rank))
        adj[idx] = min(1.0, rmax)
    return adj.tolist()


def load_unified_data():
    d16a = json.loads(IN_16A.read_text(encoding="utf-8"))
    d16b = json.loads(IN_16B.read_text(encoding="utf-8"))
    d17 = json.loads(IN_17.read_text(encoding="utf-8"))

    # Assemble 9 cohorts cleanly
    cohorts = [
        ("Esophageal", "esophageal_1.9pct", "Diagnostic", d17["datasets"]["esophageal_1.9pct"]),
        ("Mammography", "mammography_2.3pct", "Diagnostic", d17["datasets"]["mammography_2.3pct"]),
        ("CTG", "ctg_pathologic_8.3pct", "Dual-Use", {
            **d16b["datasets"]["ctg_pathologic_8.3pct"],
            "per_fold": d16b["datasets"]["ctg_pathologic_8.3pct"]["per_fold"] + d17["logregcv_nll_16b"]["ctg_pathologic_8.3pct"],
        }),
        ("HCV", "hcv_advanced_8.3pct", "External", {
            **d16b["datasets"]["hcv_advanced_8.3pct"],
            "per_fold": d16b["datasets"]["hcv_advanced_8.3pct"]["per_fold"] + d17["logregcv_nll_16b"]["hcv_advanced_8.3pct"],
        }),
        ("MI-VFib", "mi_vfib_4.2pct", "External", {
            **d16b["datasets"]["mi_vfib_4.2pct"],
            "per_fold": d16b["datasets"]["mi_vfib_4.2pct"]["per_fold"] + d17["logregcv_nll_16b"]["mi_vfib_4.2pct"],
        }),
        ("Cervical", "cervical_biopsy_6.4pct", "External", {
            **d16b["datasets"]["cervical_biopsy_6.4pct"],
            "per_fold": d16b["datasets"]["cervical_biopsy_6.4pct"]["per_fold"] + d17["logregcv_nll_16b"]["cervical_biopsy_6.4pct"],
        }),
        ("PhysioNet-Sepsis", "physionet2019_b_early6h_4.1pct", "External", d17["datasets"]["physionet2019_b_early6h_4.1pct"]),
        ("Heart-CAD", "heart_severe_no_site_14.7pct", "External", d17["datasets"]["heart_severe_no_site_14.7pct"]),
        ("Thoracic", "thoracic_1yr_14.9pct", "External", {
            **d16b["datasets"]["thoracic_1yr_14.9pct"],
            "per_fold": d16b["datasets"]["thoracic_1yr_14.9pct"]["per_fold"] + d17["logregcv_nll_16b"]["thoracic_1yr_14.9pct"],
        }),
    ]
    return d16a, d16b, d17, cohorts


# ==============================================================================
# FIGURE 1: Two-Stage Methodological Audit & Leakage-Free Evaluation Framework
# Minimalist BioRender-Grade Flat Medical Vector + Compact Card Edition (Critic-Verified)
# ==============================================================================
def plot_fig1() -> Path:
    fig = plt.figure(figsize=(198 * MM_TO_IN, 110 * MM_TO_IN), facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 106); ax.set_ylim(0, 60); ax.axis("off")

    def rbox(x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, ls="-", r=0.9, z=2):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
        )
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color="#475569", lw=1.2, ms=8.5, z=6):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=color, linewidth=lw, zorder=z,
        ))

    def person_icon(cx, cy, s=0.80, shirt="#475569", z=5):
        ax.add_patch(Wedge((cx, cy - 1.3 * s), 1.3 * s, 0, 180, fc=shirt, ec="white", lw=0.5, zorder=z))
        ax.add_patch(Circle((cx, cy + 0.52 * s), 0.68 * s, fc="#FDE68A", ec="#B45309", lw=0.35, zorder=z + 1))
        ax.add_patch(Wedge((cx, cy + 0.60 * s), 0.70 * s, 15, 165, fc="#334155", ec="none", zorder=z + 2))

    # 3 Main White Cards with wider inter-panel gutters for bold directional chevrons
    cards = [
        (1.5, 2.0, 31.2, 56.0, "a", "Stage 1: Pipeline Pitfall Audits"),
        (36.7, 2.0, 32.0, 56.0, "b", "Leakage Firewall & 9 Cohorts"),
        (72.7, 2.0, 31.8, 56.0, "c", "Stage 2: Modeling & Inference"),
    ]
    for cx, cy, cw, ch, lbl, title in cards:
        rbox(cx, cy, cw, ch, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, r=1.2, z=1)
        ax.text(cx + 1.4, cy + ch - 2.4, lbl, fontsize=10.5, fontweight="bold", color="#0F172A", va="center", zorder=3)
        ax.text(cx + 3.6, cy + ch - 2.4, title, fontsize=7.5, fontweight="bold", color="#1E293B", va="center", zorder=3)

    # ---------------- CARD A: 3 Unified-Header Pitfall Audits ----------------
    # 1. Bootstrap Duplicate Audit
    rbox(3.0, 37.8, 28.2, 15.0, fc="#F8FAFC", ec="#CBD5E1", r=0.85, z=2)
    ax.text(17.1, 51.0, "1. Bootstrap Duplicate Audit", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=4)
    cx, cy = 15.2, 45.2
    person_icon(cx - 3.6, cy + 0.15, s=0.78, shirt="#94A3B8", z=4)
    person_icon(cx - 2.3, cy - 0.10, s=0.83, shirt="#475569", z=7)
    rbox(cx - 1.7, cy + 0.72, 2.1, 1.32, fc="#DC2626", ec="white", lw=0.5, r=0.42, z=10)
    ax.text(cx - 0.65, cy + 1.38, "×2", ha="center", va="center", fontsize=4.9, fontweight="bold", color="white", zorder=11)
    arrow(cx + 0.8, cy + 0.1, cx + 2.8, cy + 0.1, color="#334155", lw=1.15, ms=7.5, z=9)
    person_icon(cx + 4.1, cy, s=0.82, shirt="#334155", z=4)
    person_icon(cx + 6.3, cy, s=0.82, shirt="#64748B", z=4)
    ax.add_patch(Circle((cx + 7.5, cy + 1.15), 0.62, fc="#10B981", ec="white", lw=0.5, zorder=10))
    ax.plot([cx + 7.22, cx + 7.45, cx + 7.82], [cy + 1.13, cy + 0.92, cy + 1.40], color="white", lw=0.95, zorder=11)
    ax.text(17.1, 41.0, "With-Rep (~37% dup)  →  Dedup (unique)", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#334155", zorder=4)
    ax.text(17.1, 39.2, "4 model families · 2,000-resample bootstrap", ha="center", va="center", fontsize=5.25, color="#64748B", zorder=4)

    # 2. Multi-Center Shortcut Audit (Heart-CAD)
    rbox(3.0, 20.8, 28.2, 15.0, fc="#F8FAFC", ec="#CBD5E1", r=0.85, z=2)
    ax.text(17.1, 34.0, "2. Multi-Center Shortcut Audit (Heart-CAD)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0F172A", zorder=4)
    cx, cy = 16.0, 28.2
    bx, by = cx - 4.7, cy - 1.5
    rbox(bx, by, 3.8, 3.05, fc="#E2E8F0", ec="#64748B", lw=0.6, r=0.35, z=4)
    rbox(bx + 0.9, by + 2.55, 2.0, 0.95, fc="#CBD5E1", ec="#64748B", lw=0.5, r=0.2, z=5)
    ax.add_patch(Rectangle((bx + 1.72, by + 2.70), 0.36, 0.65, fc="#DC2626", zorder=6))
    ax.add_patch(Rectangle((bx + 1.57, by + 2.85), 0.66, 0.35, fc="#DC2626", zorder=6))
    for wx in (bx + 0.55, bx + 1.55, bx + 2.55):
        ax.add_patch(Rectangle((wx, by + 1.45), 0.65, 0.68, fc="#94A3B8", ec="none", zorder=5))
    ax.add_patch(Rectangle((bx + 1.45, by + 0.05), 0.9, 0.98, fc="#475569", zorder=5))
    ax.add_patch(Circle((bx + 3.55, by + 2.85), 0.72, fc="#DC2626", ec="white", lw=0.55, zorder=8))
    ax.plot([bx + 3.24, bx + 3.86], [by + 2.54, by + 3.16], color="white", lw=1.0, zorder=9)
    ax.plot([bx + 3.24, bx + 3.86], [by + 3.16, by + 2.54], color="white", lw=1.0, zorder=9)
    arrow(cx + 0.1, cy + 0.1, cx + 2.1, cy + 0.1, color="#334155", lw=1.15, ms=7.5, z=8)
    px, py = cx + 3.0, cy - 1.55
    rbox(px, py, 3.2, 3.45, fc="#F1F5F9", ec="#334155", lw=0.8, r=0.4, z=4)
    rbox(px + 0.95, py + 3.10, 1.3, 0.58, fc="#334155", ec="none", r=0.2, z=6)
    xs = np.linspace(px + 0.4, px + 2.8, 9)
    ys = np.array([0, 0, 0.25, -0.35, 0.92, -0.52, 0.18, 0, 0]) + py + 1.88
    ax.plot(xs, ys, color="#0F172A", lw=1.15, zorder=6)
    ax.plot([px + 0.55, px + 2.45], [py + 0.85, py + 0.85], color="#94A3B8", lw=1.0, zorder=6)
    ax.plot([px + 0.55, px + 1.95], [py + 0.45, py + 0.45], color="#94A3B8", lw=1.0, zorder=6)
    ax.text(17.1, 24.0, "Remove hospital site  →  13 clinical features", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#334155", zorder=4)
    ax.text(17.1, 22.2, "Eliminates multi-center prevalence shortcut", ha="center", va="center", fontsize=5.25, color="#64748B", zorder=4)

    # 3. Linear Scoring Audit (LogReg-CV)
    rbox(3.0, 3.8, 28.2, 15.0, fc="#F8FAFC", ec="#CBD5E1", r=0.85, z=2)
    ax.text(17.1, 17.0, "3. Linear Scoring Audit (LogReg-CV)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=4)
    cx, cy = 16.3, 11.2
    for dx, bad in ((-3.0, True), (4.4, False)):
        gx, gy = cx + dx, cy - 0.65
        ax.add_patch(Wedge((gx, gy), 2.05, 0, 180, fc="#F8FAFC", ec="#64748B", lw=0.75, zorder=4))
        ax.add_patch(Wedge((gx, gy), 2.05, 130, 180, width=0.42, fc="#FCA5A5", ec="none", zorder=5))
        ax.add_patch(Wedge((gx, gy), 2.05, 65, 115, width=0.42, fc="#86EFAC", ec="none", zorder=5))
        ax.add_patch(Wedge((gx, gy), 2.05, 0, 50, width=0.42, fc="#FCA5A5", ec="none", zorder=5))
        ang = np.deg2rad(25 if bad else 90)
        ax.plot([gx, gx + 1.50 * np.cos(ang)], [gy, gy + 1.50 * np.sin(ang)], color="#DC2626" if bad else "#0F172A", lw=1.35, zorder=7)
        ax.add_patch(Circle((gx, gy), 0.27, fc="#1E293B", zorder=8))
    arrow(cx - 0.3, cy + 0.15, cx + 1.7, cy + 0.15, color="#334155", lw=1.15, ms=7.5, z=8)
    ax.text(17.1, 7.0, "Default accuracy  →  negative log-loss (NLL)", ha="center", va="center", fontsize=5.55, fontweight="bold", color="#334155", zorder=4)
    ax.text(17.1, 5.2, "Restores calibration slope (5.94 → 1.59)", ha="center", va="center", fontsize=5.25, color="#64748B", zorder=4)

    # ---------------- CARD B: Neutral Slate Firewall + Compact Tier Summary + Real-Data 9-Cohort Landscape ----------------
    rbox(38.2, 3.8, 29.0, 49.0, fc="#F8FAFC", ec="#475569", lw=1.15, ls="--", r=1.0, z=2)
    sx, sy = 41.6, 49.6
    pts = [(sx, sy + 1.55), (sx + 1.30, sy + 1.10), (sx + 1.10, sy - 0.38), (sx, sy - 1.45), (sx - 1.10, sy - 0.38), (sx - 1.30, sy + 1.10)]
    ax.add_patch(Polygon(pts, closed=True, fc="#334155", ec="#0F172A", lw=0.7, zorder=5))
    rbox(sx - 0.48, sy - 0.56, 0.96, 0.80, fc="white", ec="none", r=0.18, z=6)
    ax.add_patch(Arc((sx, sy + 0.22), 0.64, 0.76, angle=0, theta1=0, theta2=180, color="white", lw=1.0, zorder=6))
    ax.text(54.8, 50.4, "Fold-Isolated Firewall", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(54.8, 48.2, "Train-only: Impute → OneHot → Scale", ha="center", va="center", fontsize=5.3, color="#475569", zorder=4)

    # Compact 3-tier cohort metadata summary in upper half of Card b (exact N & π preserved!)
    tiers = [
        (41.6, 5.1, "#1E3A5F", "#FFFFFF", "-", "Diagnostic Anchor (M = 2)",
         "Esophageal (14,597, 1.9%) · Mammography (11,183, 2.3%)"),
        (35.8, 5.1, "#64748B", "#FFFFFF", "--", "Exploratory Dual-Use (M = 1)",
         "CTG (2,126, 8.3%, 22 cont.) · Exp. B (π × σ noise grid)"),
        (26.4, 8.6, "#334155", "#FFFFFF", "-", "Zero-Overlap External (M = 6)",
         "Sepsis (19,673, 4.1%, 6h) · MI-VFib (1,700, 4.2%)\nHeart-CAD (920, 14.7%, clean) · Cervical (858, 6.4%)\nHCV (615, 8.3%) · Thoracic (470, 14.9%)"),
    ]
    for ty, th, hcol, bfc, tls, htxt, btxt in tiers:
        rbox(39.4, ty, 26.6, th, fc=bfc, ec=hcol, lw=0.8, ls=tls, r=0.65, z=3)
        rbox(39.4, ty + th - 2.30, 26.6, 2.30, fc=hcol, ec="none", r=0.55, z=4)
        ax.text(52.7, ty + th - 1.15, htxt, ha="center", va="center", fontsize=5.6, fontweight="bold", color="white", zorder=5)
        ax.text(52.7, ty + (th - 2.30) / 2, btxt, ha="center", va="center", fontsize=4.65, color="#1E293B", linespacing=1.28, zorder=5)

    # Embedded Real-Data 9-Cohort Landscape (N vs. Event Prevalence π%) in lower half of Card b!
    ax_b_sc = fig.add_axes([0.412, 0.130, 0.215, 0.268], zorder=5)
    ax_b_sc.set_facecolor("#FFFFFF")
    ax_b_sc.grid(True, linestyle="--", linewidth=0.42, color="#CBD5E1", alpha=0.75, zorder=0)
    cohort_pts = [
        ("Esoph.", 14597, 1.90, "#1E3A5F", "s", (0.50, -1.35), True),
        ("Mammo.", 11183, 2.32, "#1E3A5F", "s", (0.50, 3.10), True),
        ("CTG", 2126, 8.28, "#64748B", "D", (1.28, 1.95), False),
        ("Sepsis", 19673, 4.14, "#334155", "o", (0.72, 2.55), False),
        ("MI-VFib", 1700, 4.18, "#334155", "o", (1.42, -1.75), False),
        ("Heart", 920, 14.67, "#334155", "o", (1.68, 0.15), False),
        ("Cervical", 858, 6.41, "#334155", "o", (0.56, -1.15), False),
        ("HCV", 615, 8.29, "#334155", "o", (0.64, 1.75), False),
        ("Thoracic", 470, 14.89, "#334155", "o", (1.02, -2.35), False),
    ]
    for cname, cn, cpi, ccol, cmk, (mx, dy), use_leader in cohort_pts:
        ax_b_sc.scatter([cn], [cpi], s=20 + 6.5 * np.log10(cn), color=ccol, marker=cmk,
                        alpha=0.92, edgecolor="white", lw=0.65, zorder=4)
        if use_leader:
            ax_b_sc.annotate(
                cname, xy=(cn, cpi), xytext=(cn * mx, cpi + dy),
                fontsize=4.65, fontweight="bold", color="#1E293B", ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6, shrinkA=1.5, shrinkB=2.8),
                zorder=5,
            )
        else:
            ax_b_sc.text(cn * mx, cpi + dy, cname, fontsize=4.65, fontweight="bold",
                         color="#1E293B", ha="center", va="center", zorder=5)
    ax_b_sc.set_xscale("log")
    ax_b_sc.set_xlim(250, 38000); ax_b_sc.set_ylim(-0.5, 19.2)
    ax_b_sc.set_xticks([500, 2000, 10000]); ax_b_sc.set_xticklabels(["500", "2k", "10k"], fontsize=5.1)
    ax_b_sc.set_yticks([2, 6, 10, 14]); ax_b_sc.set_yticklabels(["2%", "6%", "10%", "14%"], fontsize=5.1)
    ax_b_sc.set_xlabel("Cohort Size N (log scale)", fontsize=5.3, labelpad=1.5)
    ax_b_sc.set_ylabel("Prevalence π (%)", fontsize=5.3, labelpad=1.5)
    ax_b_sc.set_title("9-Cohort Landscape (N vs. π)", fontsize=5.7, fontweight="bold", color="#0F172A", pad=3)
    ax_b_sc.spines["top"].set_visible(False); ax_b_sc.spines["right"].set_visible(False)
    ax_b_sc.spines["left"].set_color("#64748B"); ax_b_sc.spines["bottom"].set_color("#64748B")
    sc_handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#1E3A5F", markersize=4.2, label="Anchor"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#64748B", markersize=4.2, label="Dual"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markersize=4.2, label="External"),
    ]
    ax_b_sc.legend(handles=sc_handles, loc="upper center", bbox_to_anchor=(0.50, 1.03),
                   ncol=3, frameon=False, fontsize=4.6, handletextpad=0.2, columnspacing=0.8)

    # ---------------- CARD C: 5 Model Families (12 Configs) -> 4D Evaluation -> Inference ----------------
    ax.text(88.6, 51.6, "5 Model Families · 12 Configurations", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#334155", zorder=4)

    # 1. TabPFN v2.5 (Blue #0072B2)
    rbox(74.2, 43.4, 28.8, 6.8, fc="#EFF6FF", ec="#0072B2", lw=1.0, r=0.8, z=3)
    gx, gy = 78.2, 46.8
    rbox(gx - 2.1, gy - 0.95, 4.2, 1.9, fc="#1E293B", ec="#38BDF8", lw=0.75, r=0.3, z=5)
    for fx in (gx - 0.92, gx + 0.92):
        ax.add_patch(Circle((fx, gy), 0.65, fc="#334155", ec="#94A3B8", lw=0.45, zorder=6))
        ax.add_patch(Circle((fx, gy), 0.18, fc="#38BDF8", ec="none", zorder=7))
    ax.text(91.6, 48.2, "TabPFN v2.5 (Zero-HPO, 1)", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#075985", zorder=4)
    ax.text(91.6, 45.4, "Full context (≤50k) · RTX 4060 8GB", ha="center", va="center", fontsize=5.2, color="#334155", zorder=4)

    # 2. Three GBDTs (9 configs — exact Okabe-Ito colors!)
    rbox(74.2, 33.8, 28.8, 8.6, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, r=0.8, z=3)
    for tx, gtxt, gcol in [(79.2, "CatBoost", "#D55E00"), (88.6, "LightGBM", "#009E73"), (98.0, "XGBoost", "#E69F00")]:
        ty = 39.8
        ax.add_patch(Rectangle((tx - 0.18, ty - 0.95), 0.36, 0.52, fc="#92400E", zorder=5))
        ax.add_patch(Polygon([(tx, ty + 0.98), (tx - 0.92, ty - 0.14), (tx + 0.92, ty - 0.14)], fc=gcol, ec="white", lw=0.35, zorder=6))
        ax.add_patch(Polygon([(tx, ty + 0.44), (tx - 1.05, ty - 0.48), (tx + 1.05, ty - 0.48)], fc=gcol, ec="white", lw=0.35, zorder=6))
        ax.text(tx, 37.3, gtxt, ha="center", va="center", fontsize=5.6, fontweight="bold", color=gcol, zorder=5)
    ax.text(88.6, 35.1, "3-Fold HPO + 5-Fold OOF → -Bag / -Temp / -Platt (9)", ha="center", va="center", fontsize=4.9, color="#475569", zorder=4)

    # 3. Linear Baselines (Restyled to light mauve tint so it matches TabPFN/GBDT visual weight!)
    rbox(74.2, 28.8, 28.8, 4.0, fc="#FDF2F8", ec="#CC79A7", lw=1.0, r=0.75, z=3)
    ax.text(88.6, 30.8, "LogReg-CV (5-fold NLL) + LogReg-Def (2)", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#701A55", zorder=4)

    # Explicit downward connector: Models -> 4 Evaluation Axes
    arrow(88.6, 28.5, 88.6, 25.8, color="#475569", lw=1.4, ms=9.0, z=6)

    # 4 Evaluation Dimensions (2x2 with neutral/restrained vector icons)
    evals = [
        (74.2, 19.2, "Discrimination", "AUPRC · AUROC", "target"),
        (89.1, 19.2, "Calibration", "Slope · AECE", "balance"),
        (74.2, 12.2, "Clinical Utility", "NB@1π · DCA", "heart"),
        (89.1, 12.2, "Compute", "GPU Runtime", "clock"),
    ]
    for ex, ey, etitle, esub, ekind in evals:
        rbox(ex, ey, 13.9, 6.0, fc="#F8FAFC", ec="#CBD5E1", lw=0.75, r=0.75, z=3)
        icx, icy = ex + 2.25, ey + 3.0
        if ekind == "target":
            for rad, col in ((1.02, "#334155"), (0.65, "white"), (0.32, "#0072B2")):
                ax.add_patch(Circle((icx, icy), rad, fc=col, ec="none", zorder=5))
        elif ekind == "balance":
            ax.plot([icx - 1.0, icx + 1.0], [icy + 0.32, icy + 0.32], color="#334155", lw=1.1, zorder=5)
            ax.plot([icx, icx], [icy - 0.80, icy + 0.68], color="#334155", lw=1.0, zorder=5)
            ax.add_patch(Polygon([(icx - 1.0, icy + 0.32), (icx - 1.38, icy - 0.30), (icx - 0.62, icy - 0.30)], fc="#CBD5E1", ec="#334155", lw=0.55, zorder=6))
            ax.add_patch(Polygon([(icx + 1.0, icy + 0.32), (icx + 0.62, icy - 0.30), (icx + 1.38, icy - 0.30)], fc="#CBD5E1", ec="#334155", lw=0.55, zorder=6))
        elif ekind == "heart":
            ax.add_patch(Circle((icx - 0.42, icy + 0.22), 0.52, fc="#475569", zorder=5))
            ax.add_patch(Circle((icx + 0.42, icy + 0.22), 0.52, fc="#475569", zorder=5))
            ax.add_patch(Polygon([(icx - 0.90, icy + 0.04), (icx + 0.90, icy + 0.04), (icx, icy - 0.94)], fc="#475569", zorder=5))
            ax.add_patch(Rectangle((icx - 0.12, icy - 0.32), 0.24, 0.66, fc="white", zorder=6))
            ax.add_patch(Rectangle((icx - 0.32, icy - 0.12), 0.66, 0.24, fc="white", zorder=6))
        elif ekind == "clock":
            ax.add_patch(Circle((icx, icy - 0.08), 0.95, fc="#F1F5F9", ec="#334155", lw=0.9, zorder=5))
            ax.add_patch(Rectangle((icx - 0.30, icy + 0.88), 0.60, 0.24, fc="#334155", zorder=5))
            ax.plot([icx, icx], [icy - 0.08, icy + 0.48], color="#0F172A", lw=0.95, zorder=6)
            ax.plot([icx, icx + 0.45], [icy - 0.08, icy - 0.08], color="#0F172A", lw=0.95, zorder=6)
        ax.text(ex + 8.9, ey + 4.05, etitle, ha="center", va="center", fontsize=5.65, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(ex + 8.9, ey + 1.85, esub, ha="center", va="center", fontsize=4.95, color="#475569", zorder=4)

    # Explicit downward connector: 4 Evaluation Axes -> Statistical Inference
    arrow(88.6, 11.9, 88.6, 9.2, color="#475569", lw=1.4, ms=9.0, z=6)

    # Bottom Inference Box (true math subscript p_NB!)
    rbox(74.2, 3.8, 28.8, 5.2, fc="#1E3A5F", ec="none", r=0.8, z=3)
    ax.text(88.6, 7.35, "Statistical Inference & Multiplicity Control", ha="center", va="center", fontsize=5.9, fontweight="bold", color="white", zorder=4)
    ax.text(88.6, 5.15, r"Nadeau–Bengio $p_{\mathrm{NB}}$ · 4-Family Holm (M = 6, 8, 9)", ha="center", va="center", fontsize=5.35, color="#E2E8F0", zorder=4)

    # Bold Inter-Panel Directional Arrows (clearly legible at 50% print scale!)
    arrow(33.2, 30.0, 36.2, 30.0, color="#1E293B", lw=1.9, ms=11.5)
    arrow(69.2, 30.0, 72.2, 30.0, color="#1E293B", lw=1.9, ms=11.5)

    return save_figure(fig, "fig1_methodological_framework", pad_inches=0.06)


# ==============================================================================
# FIGURE 2: Asymmetric Pipeline Bias Audit (Plan 1: Two-Tier Unified Causal Story)
# ==============================================================================
def plot_fig2(d16a: dict, d16b: dict, d17: dict, version: str | None = None) -> Path:
    fig = plt.figure(figsize=(198 * MM_TO_IN, 122 * MM_TO_IN), facecolor="#F8FAFC")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    # Shared Top Legend (unified with Style Anchor)
    handles = [
        Line2D([0], [0], color=PALETTE[m], marker=MARKERS[m], lw=1.6, markersize=4.6, label=m)
        for m in ("TabPFN v2.5", "CatBoost-Bag", "LightGBM-Bag", "XGBoost-Bag", "LogReg-CV")
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.985),
               ncol=5, frameon=True, edgecolor="#CBD5E1", facecolor="white",
               fontsize=6.4, handletextpad=0.5, columnspacing=1.2)

    cards = [
        (0.015, 0.495, 0.970, 0.435),  # a: Full-Width 3-Col Shared-Y Causal Mechanism Chain
        (0.015, 0.025, 0.445, 0.450),  # b: Heart-CAD All-5-Model Site Leakage Reversal
        (0.475, 0.025, 0.510, 0.450),  # c: All-9-Cohort LogReg-CV Calibration & Log-Loss Fix
    ]
    for cx, cy, cw, ch in cards:
        bg.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.0,rounding_size=0.013",
                                    facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.85, zorder=1))

    for (cx, cy, cw, ch), lbl in zip(cards, ("a", "b", "c")):
        bg.text(cx + 0.011, cy + ch - 0.016, lbl, fontsize=10.5, fontweight="bold", color="#0F172A", va="top", zorder=3)

    # ---- CARD A: 3-Column Shared-Y Causal Chain ----
    bg.text(0.50, 0.912, "Pitfall 1 — Asymmetric Bootstrap-Duplicate Sensitivity: Discrimination, Calibration & Compute",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0F172A", zorder=3)

    ax_a1 = fig.add_axes([0.115, 0.560, 0.255, 0.305], zorder=2)
    ax_a2 = fig.add_axes([0.398, 0.560, 0.280, 0.305], zorder=2)
    ax_a3 = fig.add_axes([0.708, 0.560, 0.255, 0.305], zorder=2)
    for ax in (ax_a1, ax_a2, ax_a3):
        style_axis_airy(ax, grid_axis="x")

    def get_ca(ds_key, mk, cond, field, fn=np.mean):
        return float(fn([r[field] for r in d16a["causal_a"][ds_key] if r["model"] == mk and r["condition"] == cond]))

    rows_a = [
        ("TabPFN (Esoph.)", "esophageal_1.9pct", "TabPFN_v2.5_default", PALETTE["TabPFN v2.5"], MARKERS["TabPFN v2.5"]),
        ("TabPFN (Mammo.)", "mammography_2.3pct", "TabPFN_v2.5_default", PALETTE["TabPFN v2.5"], MARKERS["TabPFN v2.5"]),
        ("CatBoost (Esoph.)", "esophageal_1.9pct", "CatBoost_default", PALETTE["CatBoost-Bag"], MARKERS["CatBoost-Bag"]),
        ("XGBoost (Esoph.)", "esophageal_1.9pct", "XGBoost_default", PALETTE["XGBoost-Bag"], MARKERS["XGBoost-Bag"]),
        ("LightGBM (Esoph.)", "esophageal_1.9pct", "LightGBM_default", PALETTE["LightGBM-Bag"], MARKERS["LightGBM-Bag"]),
    ]
    ya = np.arange(len(rows_a))[::-1]
    boot = d17["causal_a_esophageal_bootstrap"]

    # Col 1: Single-Rep Mean (×) vs 5-Rep Ensemble (marker + 95% CI) ΔAUROC
    ax_a1.axvline(0.0, color="#64748B", ls="--", lw=0.85, zorder=1)
    ax_a1.axvspan(0.0, 0.027, color="#EFF6FF", alpha=0.28, zorder=0)
    for yi, (lbl, dsk, mk, col, mkr) in zip(ya, rows_a):
        au_w = get_ca(dsk, mk, "Bootstrap_WithReplacement", "auroc", np.mean)
        au_d = get_ca(dsk, mk, "Bootstrap_Deduplicated", "auroc", np.mean)
        rep_d = au_d - au_w
        ax_a1.scatter([rep_d], [yi + 0.16], color=col, marker="x", s=24, lw=1.2, zorder=4)
        if dsk == "esophageal_1.9pct" and mk in boot:
            info = boot[mk]
            v, (lo, hi), pv = info["ens5_dAUROC"], info["ens5_dAUROC_ci95"], info["ens5_dAUROC_boot_p"]
            sig = pv < 0.05
            ax_a1.errorbar(v, yi - 0.10, xerr=[[v - lo], [hi - v]], fmt=mkr, color=col, ecolor=col,
                           alpha=1.0 if sig else 0.58, elinewidth=1.35 if sig else 1.15, capsize=2.5, markersize=4.8,
                           markeredgecolor="white", markeredgewidth=0.4, zorder=5)
            txt = f"{v:+.4f} (p={pv:.3f}*)" if sig else f"{v:+.4f} (ns)"
            ax_a1.text(hi + 0.0008, yi - 0.10, txt, va="center", ha="left", fontsize=4.85,
                       fontweight="bold" if sig else "normal", color=col if sig else "#64748B")
        else:
            ax_a1.text(rep_d + 0.0010, yi + 0.16, f"{rep_d:+.4f} (1-rep)", va="center", ha="left", fontsize=4.85, color=col)
    ax_a1.set_yticks(ya); ax_a1.set_yticklabels([r[0] for r in rows_a], fontsize=5.8)
    ax_a1.set_xlim(-0.008, 0.027); ax_a1.set_ylim(-0.6, 4.6)
    ax_a1.set_xlabel("ΔAUROC (Dedup − With-Rep)", fontsize=6.0, labelpad=2)
    ax_a1.set_title("1. Discrimination", fontsize=6.1, fontweight="bold", color="#334155", pad=4)
    a1_leg = [
        Line2D([0], [0], marker="x", color="none", markeredgecolor="#334155", markersize=4.2, markeredgewidth=1.1, label="1-Rep mean"),
        Line2D([0], [0], marker="o", color="#334155", markersize=3.8, lw=1.2, label="5-Rep (95% CI)"),
    ]
    ax_a1.legend(handles=a1_leg, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                 framealpha=0.95, fontsize=4.8, handlelength=1.4, handletextpad=0.4, borderpad=0.35, labelspacing=0.3)

    # Col 2: 4-Condition Slope Trajectory
    ax_a2.axvline(1.0, color="#64748B", ls="--", lw=0.85, zorder=1)
    for yi, (lbl, dsk, mk, col, mkr) in zip(ya, rows_a):
        sw = get_ca(dsk, mk, "Bootstrap_WithReplacement", "cal_slope")
        sd = get_ca(dsk, mk, "Bootstrap_Deduplicated", "cal_slope")
        sm = get_ca(dsk, mk, "Subsample_Clean_MatchedN", "cal_slope")
        ax_a2.plot([sw, sd], [yi, yi], color=col, lw=1.5, zorder=2)
        ax_a2.scatter([sw], [yi], color="white", edgecolor=col, s=26, lw=1.15, zorder=3)
        ax_a2.scatter([sd], [yi], color=col, edgecolor=col, s=26, zorder=4)
        ax_a2.scatter([sm], [yi], facecolor="none", edgecolor="#0F172A", marker="D", s=44, lw=0.9, zorder=5)
        if min(sw, sd) < 0.65:
            ax_a2.text(max(sw, sd, sm) + 0.045, yi, f"{sw:.2f}→{sd:.2f}", va="center", ha="left", fontsize=5.0, color="#334155")
        else:
            ax_a2.text(min(sw, sd, sm) - 0.035, yi, f"{sw:.2f}→{sd:.2f}", va="center", ha="right", fontsize=5.0, color="#334155")
    ax_a2.set_yticks(ya); ax_a2.set_yticklabels([])
    ax_a2.set_xlim(0.32, 1.09); ax_a2.set_ylim(-0.6, 4.6)
    ax_a2.set_xlabel("Calibration Slope (Ideal = 1.0)", fontsize=6.0, labelpad=2)
    ax_a2.set_title("2. Calibration Slope", fontsize=6.1, fontweight="bold", color="#334155", pad=4)
    a2_leg = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#334155", markersize=4.2, markeredgewidth=1.0, label="With-Rep"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#334155", markeredgecolor="#334155", markersize=4.2, label="Dedup"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none", markeredgecolor="#0F172A", markersize=4.6, markeredgewidth=0.9, label="Matched-N ctrl"),
    ]
    ax_a2.legend(handles=a2_leg, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                 framealpha=0.95, fontsize=4.8, handlelength=1.0, handletextpad=0.4, borderpad=0.35, labelspacing=0.3)

    # Col 3: Compute Savings (%)
    ax_a3.axvline(0.0, color="#64748B", ls="--", lw=0.85, zorder=1)
    for yi, (lbl, dsk, mk, col, mkr) in zip(ya, rows_a):
        tw = get_ca(dsk, mk, "Bootstrap_WithReplacement", "seconds", np.median)
        td = get_ca(dsk, mk, "Bootstrap_Deduplicated", "seconds", np.median)
        pct = 100.0 * (td - tw) / tw
        ax_a3.barh(yi, pct, height=0.52, color=col, alpha=0.88, zorder=3)
        tcol = "#B37700" if col == PALETTE["XGBoost-Bag"] else col
        ax_a3.text(pct - 2.2, yi, f"{pct:+.1f}% ({tw:.1f}s→{td:.1f}s)", va="center", ha="right", fontsize=4.9, fontweight="bold", color=tcol)
    ax_a3.set_yticks(ya); ax_a3.set_yticklabels([])
    ax_a3.set_xlim(-144, 10); ax_a3.set_ylim(-0.6, 4.6)
    ax_a3.set_xticks([-100, -75, -50, -25, 0])
    ax_a3.set_xlabel("Median Fold Runtime Change (%)", fontsize=6.0, labelpad=2)
    ax_a3.set_title("3. Compute Tax Eliminated by Dedup", fontsize=5.85, fontweight="bold", color="#334155", pad=4)

    # ---- CARD B (Bottom-Left): Heart-CAD All-5-Model Site Leakage Reversal ----
    ax_b = fig.add_axes([0.082, 0.095, 0.355, 0.310], zorder=2)
    style_axis_airy(ax_b, grid_axis="y")
    bg.text(0.245, 0.452, "Pitfall 2 — Heart-CAD Site Shortcut Reversal (All 5 Families)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#0F172A", zorder=3)
    h_w = d16b["datasets"]["heart_severe_14.7pct"]["per_fold"]
    h_n = d17["datasets"]["heart_severe_no_site_14.7pct"]["per_fold"]
    def _ma(rows, mk):
        return float(np.mean([r["auprc"] for r in rows if r["model"] == mk]))

    site_specs = [
        ("TabPFN v2.5", "TabPFN_v2.5_default", PALETTE["TabPFN v2.5"], 0.985, -0.0040),
        ("CatBoost-Bag", "CatBoost_HPO_Reg_5FoldBag", PALETTE["CatBoost-Bag"], 1.015, 0.0032),
        ("LightGBM-Bag", "LightGBM_HPO_Reg_5FoldBag", PALETTE["LightGBM-Bag"], 1.000, 0.0025),
        ("XGBoost-Bag", "XGBoost_HPO_Reg_5FoldBag", PALETTE["XGBoost-Bag"], 1.000, -0.0038),
    ]
    for lbl, mk, col, x1, yoff in site_specs:
        v0, v1 = _ma(h_w, mk), _ma(h_n, mk)
        ax_b.plot([0, x1], [v0, v1], color=col, lw=1.65, marker=MARKERS[lbl], markersize=4.8,
                  markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        tcol = "#B37700" if col == PALETTE["XGBoost-Bag"] else col
        ax_b.text(-0.06, v0, f"{v0:.3f}", ha="right", va="center", fontsize=5.3, color=tcol)
        ax_b.text(1.06, v1 + yoff, f"{v1:.3f} ({lbl.split('-')[0]}, {v1-v0:+.3f})", ha="left", va="center", fontsize=5.2, color=tcol)
    v_lr = _ma(h_n, "LogisticRegressionCV_NLL_Scaled")
    ax_b.scatter([1.0], [v_lr], color=PALETTE["LogReg-CV"], marker="D", s=30, edgecolor="white", lw=0.45, zorder=5)
    ax_b.text(1.06, v_lr + 0.001, f"{v_lr:.3f} (LogReg-CV, clean ref.)", ha="left", va="center",
              fontsize=5.3, fontweight="bold", color=PALETTE["LogReg-CV"])
    ax_b.set_xticks([0, 1]); ax_b.set_xticklabels(["With hospital site\n(spurious shortcut)", "Without site\n(13 clinical features)"], fontsize=5.9)
    ax_b.set_xlim(-0.32, 2.15); ax_b.set_ylim(0.395, 0.495)
    ax_b.set_ylabel("5-Fold Mean AUPRC", fontsize=6.2, labelpad=3)

    # ---- CARD C (Bottom-Right): All 9 Cohorts LogReg-CV Calibration Slope & ΔLog-Loss ----
    ax_c1 = fig.add_axes([0.555, 0.095, 0.240, 0.310], zorder=2)
    ax_c2 = fig.add_axes([0.812, 0.095, 0.155, 0.310], zorder=2)
    style_axis_airy(ax_c1, grid_axis="x"); style_axis_airy(ax_c2, grid_axis="x")
    bg.text(0.735, 0.452, "Pitfall 3 — LogReg-CV Scoring Fix Across All 9 Cohorts",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#0F172A", zorder=3)

    lr_specs = [
        ("Heart-CAD", "heart_severe_no_site_14.7pct", True),
        ("Thoracic", "thoracic_1yr_14.9pct", False),
        ("MI-VFib", "mi_vfib_4.2pct", False),
        ("Cervical", "cervical_biopsy_6.4pct", False),
        ("HCV", "hcv_advanced_8.3pct", False),
        ("CTG", "ctg_pathologic_8.3pct", False),
        ("PhysioNet", "physionet2019_b_early6h_4.1pct", True),
        ("Mammo.", "mammography_2.3pct", True),
        ("Esoph.", "esophageal_1.9pct", True),
    ]
    lr9 = []
    for disp, dsk, in_ds in lr_specs:
        if in_ds:
            rows = d17["datasets"][dsk]["per_fold"]
            acc_r = [r for r in rows if r["model"] == "LogisticRegressionCV_Scaled"]
            nll_r = [r for r in rows if r["model"] == "LogisticRegressionCV_NLL_Scaled"]
        else:
            acc_r, nll_r = d17["logregcv_16b"][dsk], d17["logregcv_nll_16b"][dsk]
        lr9.append((
            disp,
            float(np.mean([r["cal_slope"] for r in acc_r])),
            float(np.mean([r["cal_slope"] for r in nll_r])),
            float(np.mean([r["log_loss"] for r in nll_r]) - np.mean([r["log_loss"] for r in acc_r])),
        ))
    lr9.sort(key=lambda x: x[1], reverse=True)
    y9 = np.arange(len(lr9))[::-1]
    ax_c1.axvline(1.0, color="#64748B", ls="--", lw=0.85, zorder=1)
    ax_c2.axvline(0.0, color="#64748B", ls="--", lw=0.85, zorder=1)
    for yi, (disp, s_acc, s_nll, dll) in zip(y9, lr9):
        ax_c1.plot([s_acc, s_nll], [yi, yi], color=PALETTE["LogReg-CV"], lw=1.35, zorder=2)
        ax_c1.scatter([s_acc], [yi], color="white", edgecolor=PALETTE["LogReg-CV"], s=20, lw=1.05, zorder=3)
        ax_c1.scatter([s_nll], [yi], color=PALETTE["LogReg-CV"], s=22, zorder=4)
        ax_c1.text(max(s_acc, s_nll) + 0.18, yi, f"{s_acc:.2f}→{s_nll:.2f}", va="center", fontsize=4.75, color="#701A55")
        ax_c2.barh(yi, dll, height=0.58, color=PALETTE["LogReg-CV"] if dll <= 0 else "#64748B", alpha=0.88, zorder=3)
    ax_c1.set_yticks(y9); ax_c1.set_yticklabels([r[0] for r in lr9], fontsize=5.4)
    ax_c1.set_xticks([1, 2, 4, 6]); ax_c1.set_xlim(0.4, 7.9); ax_c1.set_ylim(-0.6, 8.6)
    ax_c1.set_xlabel("Calibration Slope (Ideal = 1.0)", fontsize=5.8, labelpad=2)
    c1_leg = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=PALETTE["LogReg-CV"], markersize=4.2, markeredgewidth=1.05, label="Accuracy-tuned"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["LogReg-CV"], markeredgecolor=PALETTE["LogReg-CV"], markersize=4.2, label="NLL-tuned"),
    ]
    ax_c1.legend(handles=c1_leg, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                 framealpha=0.95, fontsize=4.8, handlelength=1.0, handletextpad=0.4, borderpad=0.35, labelspacing=0.3)
    ax_c2.set_yticks(y9); ax_c2.set_yticklabels([])
    ax_c2.set_xlim(-0.045, 0.008); ax_c2.set_ylim(-0.6, 8.6)
    ax_c2.set_xticks([-0.04, -0.02, 0.0])
    ax_c2.set_xlabel("ΔLog-Loss (← better)", fontsize=5.8, labelpad=2)

    return save_figure(fig, "fig2_pipeline_bias_audit", pad_inches=0.06, version=version)


# ==============================================================================
# FIGURE 3: Debiased 9-Cohort Clinical Boundaries (Unified Compact Card Edition)
# ==============================================================================
def plot_fig3(d16a: dict, d16b: dict, d17: dict, cohorts: list, version: str | None = None) -> Path:
    fig = plt.figure(figsize=(194 * MM_TO_IN, 114 * MM_TO_IN), facecolor="#F8FAFC")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    cards = [
        (0.015, 0.028, 0.520, 0.880),
        (0.550, 0.485, 0.435, 0.423),
        (0.550, 0.028, 0.435, 0.440),
    ]
    for cx, cy, cw, ch in cards:
        bg.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.0,rounding_size=0.014",
                                    facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.85, zorder=1))

    # Shifted ax_a right to 0.178 for generous left-border clearance of tier labels
    ax_a = fig.add_axes([0.178, 0.112, 0.338, 0.728], zorder=2)
    ax_b = fig.add_axes([0.625, 0.562, 0.340, 0.285], zorder=2)
    ax_c = fig.add_axes([0.625, 0.105, 0.290, 0.268], zorder=2)
    ax_cb = fig.add_axes([0.928, 0.105, 0.014, 0.268], zorder=2)
    style_axis_airy(ax_a, grid_axis="x")
    style_axis_airy(ax_b, grid_axis="y")

    legend_handles = [
        Line2D([0], [0], color=PALETTE["TabPFN v2.5"], lw=2.0, label="TabPFN v2.5 (ref = 0)"),
        Line2D([0], [0], color=PALETTE["CatBoost-Bag"], marker="s", lw=0, markersize=5.0, label="CatBoost-Bag"),
        Line2D([0], [0], color=PALETTE["LightGBM-Bag"], marker="^", lw=0, markersize=5.3, label="LightGBM-Bag"),
        Line2D([0], [0], color=PALETTE["XGBoost-Bag"], marker="v", lw=0, markersize=5.3, label="XGBoost-Bag"),
        Line2D([0], [0], color=PALETTE["LogReg-CV"], marker="D", lw=0, markersize=4.8, label="LogReg-CV"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.975),
               ncol=5, frameon=True, edgecolor="#CBD5E1", facecolor="white",
               fontsize=6.4, handletextpad=0.45, columnspacing=1.1)

    for (cx, cy, cw, ch), lbl in zip(cards, ("a", "b", "c")):
        bg.text(cx + 0.012, cy + ch - 0.016, lbl, fontsize=10.5, fontweight="bold", color="#0F172A", va="top", zorder=3)

    ds_means = {}
    for disp, _, grp, dv in cohorts:
        ds_means[disp] = {}
        rows = dv["per_fold"]
        for m_lbl, m_key in MODEL_KEY_MAP.items():
            ds_means[disp][m_lbl] = float(np.mean([r["auprc"] for r in rows if r["model"] == m_key]))

    # ---- Panel a: 9-Cohort Multi-Model ΔAUPRC vs TabPFN v2.5 (with vertical dodging & ample padding) ----
    y_idx = np.arange(len(cohorts))[::-1]
    for yi in y_idx:
        if yi % 2 == 1:
            ax_a.axhspan(yi - 0.45, yi + 0.45, color="#F8FAFC", zorder=0)
    ax_a.axvline(0.0, color=PALETTE["TabPFN v2.5"], lw=1.4, zorder=2)

    # Widened Low-SNR Linear Fallback box so +0.039 has generous right padding
    ax_a.add_patch(FancyBboxPatch(
        (0.003, -0.46), 0.080, 1.92,
        boxstyle="round,pad=0.0,rounding_size=0.007",
        facecolor="#FDF2F8", edgecolor="#FBCFE8", linewidth=0.75, zorder=1,
    ))
    ax_a.text(0.043, 1.56, "Low-SNR\nLinear Fallback", ha="center", va="bottom",
              fontsize=5.7, fontweight="bold", color="#9D174D")

    comps = ["CatBoost-Bag", "LightGBM-Bag", "XGBoost-Bag", "LogReg-CV"]
    y_dodge = [-0.13, -0.045, 0.045, 0.13]
    for yi, (disp, _, grp, _) in zip(y_idx, cohorts):
        tp_v = ds_means[disp]["TabPFN v2.5"]
        deltas = [ds_means[disp][m] - tp_v for m in comps]
        ax_a.plot([min(deltas), max(deltas)], [yi, yi], color="#CBD5E1", lw=1.15, zorder=2)
        for m, dv, yd in zip(comps, deltas, y_dodge):
            ax_a.scatter([dv], [yi + yd], color=PALETTE[m], marker=MARKERS[m], s=26, edgecolor="white", linewidth=0.35, zorder=4)
        if disp in ("Heart-CAD", "Thoracic"):
            lr_d = ds_means[disp]["LogReg-CV"] - tp_v
            ax_a.text(lr_d + 0.005, yi + 0.13, f"{lr_d:+.3f}", va="center", ha="left",
                      fontsize=5.5, fontweight="bold", color="#9D174D")

    ax_a.axhline(6.5, color="#CBD5E1", lw=0.75)
    ax_a.axhline(5.5, color="#CBD5E1", lw=0.75)
    ytrans = ax_a.get_yaxis_transform()
    for y_lo, y_hi, y_mid, gtxt, gcol in [
        (6.72, 8.28, 7.5, "Anchor\n(M=2)", "#1E3A5F"),
        (5.70, 6.30, 6.0, "Dual\n(M=1)", "#64748B"),
        (-0.28, 5.28, 2.5, "Zero-Overlap External\n(M=6)", "#334155"),
    ]:
        ax_a.plot([-0.335, -0.335], [y_lo, y_hi], color=gcol, lw=1.5, transform=ytrans, clip_on=False)
        ax_a.text(-0.405, y_mid, gtxt, ha="center", va="center", fontsize=5.3,
                  fontweight="bold", color=gcol, rotation=90, transform=ytrans, clip_on=False)

    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels([c[0] for c in cohorts], fontsize=6.2)
    ax_a.set_xlim(-0.185, 0.090)
    ax_a.set_ylim(-0.55, 8.58)
    ax_a.set_xlabel("ΔAUPRC vs. TabPFN v2.5 (Model − TabPFN)", labelpad=3)
    ax_a.set_title("9-Cohort Multi-Model ΔAUPRC", fontsize=7.2, fontweight="bold", pad=7)
    ax_a.text(-0.004, 8.42, "← TabPFN higher", ha="right", va="top", fontsize=5.4, color=PALETTE["TabPFN v2.5"], style="italic")

    # ---- Panel b: TabM-Style Compact IQR Boxplot + Jittered Cohort Dots + Bold Mean Marker ----
    tiers = [
        ("External\n(M=6)", [c[0] for c in cohorts if c[2] == "External"]),
        ("Anchor+Ext\n(M=8)", [c[0] for c in cohorts if c[2] != "Dual-Use"]),
        ("All Cohorts\n(M=9)", [c[0] for c in cohorts]),
    ]
    x_base = np.arange(len(tiers))
    offsets = [-0.27, -0.09, 0.09, 0.27]
    ax_b.axhline(0.0, color="#334155", lw=0.85, zorder=2)

    rng = np.random.default_rng(42)
    for ti, (_, ds_sub) in enumerate(tiers):
        tp_arr = np.array([ds_means[d]["TabPFN v2.5"] for d in ds_sub])
        raw_ps, mean_ds, all_diffs = [], [], []
        for m in comps:
            diffs = np.array([ds_means[d][m] for d in ds_sub]) - tp_arr
            all_diffs.append(diffs)
            mean_ds.append(float(np.mean(diffs)))
            raw_ps.append(float(wilcoxon(diffs, zero_method="wilcox").pvalue))
        holm_ps = holm_bonferroni(raw_ps)
        for mi, (m, md, hp, diffs) in enumerate(zip(comps, mean_ds, holm_ps, all_diffs)):
            xp = x_base[ti] + offsets[mi]
            sig = hp < 0.05
            col = PALETTE[m]
            # Clip extreme visual outlier only for dot display if < -0.115 (still exact IQR/mean!)
            d_vis = np.clip(diffs, -0.112, 0.048)
            q25, med, q75 = np.percentile(diffs, [25, 50, 75])
            w_lo = max(-0.112, float(np.min(diffs)))
            w_hi = min(0.048, float(np.max(diffs)))

            # Subtle jittered cohort dots behind the box
            jit = rng.uniform(-0.032, 0.032, size=len(d_vis))
            ax_b.scatter(xp + jit, d_vis, color=col, alpha=0.28, s=9.5, edgecolor="none", zorder=1)
            # Crisp whisker + caps
            ax_b.plot([xp, xp], [w_lo, w_hi], color="#475569", lw=0.75, zorder=2)
            ax_b.plot([xp - 0.03, xp + 0.03], [w_lo, w_lo], color="#475569", lw=0.75, zorder=2)
            ax_b.plot([xp - 0.03, xp + 0.03], [w_hi, w_hi], color="#475569", lw=0.75, zorder=2)
            # Narrow IQR box (semi-transparent fill + crisp dark border, TabM style!)
            bw = 0.115
            box_lo = max(-0.110, q25)
            box_hi = min(0.046, q75)
            ax_b.add_patch(Rectangle(
                (xp - bw / 2, box_lo), bw, max(0.002, box_hi - box_lo),
                facecolor=col, alpha=0.38 if sig else 0.16, edgecolor="#1E293B", lw=0.75, zorder=3,
            ))
            ax_b.plot([xp - bw / 2, xp + bw / 2], [med, med], color="#0F172A", lw=0.9, zorder=4)
            # Bold Mean marker (filled = significant, open = not sig.)
            ax_b.scatter([xp], [md], color=col if sig else "white", edgecolor="#0F172A",
                         marker=MARKERS[m], s=30, lw=0.85, zorder=5)
            if sig:
                ax_b.text(xp, w_hi + 0.005, "*", ha="center", va="bottom",
                          fontsize=7.6, fontweight="bold", color="#0F172A", zorder=6)

    ax_b.set_xticks(x_base)
    ax_b.set_xticklabels([t[0] for t in tiers], fontsize=6.0)
    ax_b.set_ylim(-0.118, 0.064)
    ax_b.set_yticks([-0.10, -0.05, 0.00, 0.05])
    ax_b.set_yticklabels(["−0.10", "−0.05", "0.00", "+0.05"], fontsize=5.8)
    ax_b.set_ylabel("ΔAUPRC", fontsize=6.2, labelpad=2.5)
    ax_b.set_title("Cross-Cohort 4-Family Holm–Bonferroni", fontsize=6.9, fontweight="bold", pad=6)
    ax_b.text(0.02, 0.965, "↓ TabPFN higher", transform=ax_b.transAxes, ha="left", va="top",
              fontsize=5.4, color=PALETTE["TabPFN v2.5"], style="italic")
    b_leg = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#334155", markeredgecolor="#0F172A", markersize=4.2, label=r"* Mean ($p_{\mathrm{Holm}}<0.05$)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#0F172A", markersize=4.2, markeredgewidth=0.9, label="Mean (not sig.)"),
    ]
    ax_b.legend(handles=b_leg, loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                framealpha=0.95, fontsize=4.75, handlelength=0.9, handletextpad=0.35, borderpad=0.35,
                borderaxespad=0.5, labelspacing=0.25)

    # ---- Panel c: Clean Exploratory CTG Stress Test 2D Heatmap (no cluttered subtitle!) ----
    b_rows = d16a["causal_b"]
    sigs, pis = [0.0, 0.5, 1.0], [0.02, 0.04, 0.08]
    expb_mean = np.zeros((3, 3))
    for i, pv in enumerate(pis):
        for j, sv in enumerate(sigs):
            tp_f = sorted([r for r in b_rows if r["pi"] == pv and r["sigma"] == sv and r["model"] == "TabPFN_v2.5_default"], key=lambda x: x["fold"])
            lg_f = sorted([r for r in b_rows if r["pi"] == pv and r["sigma"] == sv and r["model"] == "LGBM_HPO_Reg_5FoldBag"], key=lambda x: x["fold"])
            expb_mean[i, j] = float(np.mean([a["auprc"] - b["auprc"] for a, b in zip(tp_f, lg_f)]))

    im = ax_c.imshow(expb_mean, cmap="Blues", aspect="auto", vmin=0.0, vmax=0.068)
    for i in range(3):
        for j in range(3):
            v = expb_mean[i, j]
            txt_col = "white" if v > 0.036 else "#0F172A"
            ax_c.text(j, i, f"{v:+.3f}", ha="center", va="center",
                      fontsize=6.2, fontweight="bold" if (i == 0 and j == 1) else "normal", color=txt_col)
    ax_c.add_patch(plt.Rectangle((0.5, -0.5), 1.0, 1.0, fill=False, edgecolor="#334155", ls="--", lw=1.0, zorder=5))
    ax_c.set_xticks([0, 1, 2]); ax_c.set_xticklabels(["σ = 0.0", "σ = 0.5", "σ = 1.0"], fontsize=5.9)
    ax_c.set_yticks([0, 1, 2]); ax_c.set_yticklabels(["π = 2%", "π = 4%", "π = 8%"], fontsize=5.9)
    ax_c.set_xlabel("Standardized Gaussian Noise (σ)", fontsize=6.0, labelpad=2.5)
    ax_c.set_ylabel("Prevalence (π)", fontsize=6.0, labelpad=2.5)
    ax_c.set_title("Exploratory CTG Stress Test (TabPFN − LGBM)", fontsize=6.5, fontweight="bold", pad=7)
    for sp in ("top", "right", "bottom", "left"):
        ax_c.spines[sp].set_visible(True); ax_c.spines[sp].set_color("#CBD5E1")

    cb = fig.colorbar(im, cax=ax_cb)
    cb.ax.tick_params(labelsize=5.0, colors="#475569", length=2)
    cb.outline.set_edgecolor("#CBD5E1")
    cb.set_ticks([0.00, 0.02, 0.04, 0.06])
    cb.set_ticklabels(["0.00", "+0.02", "+0.04", "+0.06"])
    cb.ax.set_title("ΔAUPRC", fontsize=5.0, color="#475569", pad=3)

    return save_figure(fig, "fig3_clinical_boundaries", pad_inches=0.06, version=version)


# ==============================================================================
# FIGURE 4: Sparse-Positive Calibration & Large-Scale ICU Utility–Compute Trade-Off
# Compact Asymmetric Nature Medicine Layout + Redesigned Panels b (Smooth Cal + Marginal) & c (DCA + Zoom Inset)
# ==============================================================================
def _kernel_calibration_curve(probs: np.ndarray, y: np.ndarray, x_grid: np.ndarray, bw: float = 0.014) -> np.ndarray:
    """Exact nonparametric Nadaraya-Watson kernel calibration smoother on real OOF data."""
    # Sub-bin onto 400 fine uniform bins first for exact O(400*len(grid)) speed over N=19,673
    edges = np.linspace(0.0, 0.20, 401)
    idx = np.clip(np.digitize(probs, edges) - 1, 0, 399)
    cnt = np.bincount(idx, minlength=400).astype(float)
    pos = np.bincount(idx, weights=y, minlength=400).astype(float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = cnt > 0
    c_nz, n_nz, p_nz = centers[mask], cnt[mask], pos[mask]

    ys = np.empty_like(x_grid)
    for i, x0 in enumerate(x_grid):
        w = n_nz * np.exp(-0.5 * ((c_nz - x0) / bw) ** 2)
        ys[i] = np.sum(w * (p_nz / n_nz)) / np.sum(w)
    return ys


def plot_fig4(d16b: dict, d17: dict, cohorts: list, version: str | None = None) -> Path:
    if not OOF_NPZ.exists():
        raise FileNotFoundError(f"Missing 5-fold OOF predictions: {OOF_NPZ}")
    oof = np.load(OOF_NPZ)
    y_true = oof["y_true"].astype(int)

    # Unified Compact Asymmetric Card Edition (190 x 112 mm)
    fig = plt.figure(figsize=(190 * MM_TO_IN, 112 * MM_TO_IN), facecolor="#F8FAFC")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    cards = [
        (0.018, 0.490, 0.422, 0.415),
        (0.456, 0.490, 0.526, 0.415),
        (0.018, 0.025, 0.526, 0.445),
        (0.560, 0.025, 0.422, 0.445),
    ]
    for cx, cy, cw, ch in cards:
        bg.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.0,rounding_size=0.014",
                                    facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.85, zorder=1))

    # Shifted ax_a right to 0.098 and lifted Panel b slightly (+0.015) for generous bottom border clearance!
    ax_a = fig.add_axes([0.098, 0.562, 0.322, 0.293], zorder=2)
    ax_b = fig.add_axes([0.525, 0.638, 0.435, 0.218], zorder=2)
    ax_b_hist = fig.add_axes([0.525, 0.570, 0.435, 0.054], zorder=2)
    ax_c = fig.add_axes([0.088, 0.105, 0.432, 0.305], zorder=2)
    ax_d = fig.add_axes([0.630, 0.105, 0.330, 0.305], zorder=2)

    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_axis_airy(ax, grid_axis="both")

    legend_handles = [
        Line2D([0], [0], color=PALETTE[m], marker=MARKERS[m], ls=LINESTYLES[m], lw=1.6, markersize=4.5, label=m)
        for m in ("TabPFN v2.5", "CatBoost-Bag", "LightGBM-Bag", "XGBoost-Bag", "LogReg-CV")
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.975),
               ncol=5, frameon=True, edgecolor="#CBD5E1", facecolor="white",
               fontsize=6.5, handletextpad=0.5, columnspacing=1.2)

    for (cx, cy, cw, ch), lbl in zip(cards, ("a", "b", "c", "d")):
        bg.text(cx + 0.012, cy + ch - 0.016, lbl, fontsize=10.5, fontweight="bold", color="#0F172A", va="top", zorder=3)

    # ---- Panel a: 27-Pair GBDT Calibration Scatter ----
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
                    ax_a.annotate("HCV (CatBoost)", xy=(pm, tm), xytext=(pm + 0.055, tm + 0.032),
                                  fontsize=5.5, color=PALETTE[m_lbl], fontweight="bold",
                                  arrowprops=dict(arrowstyle="->", color=PALETTE[m_lbl], lw=0.65))
                if disp == "Esophageal" and fam == "CatBoost":
                    ax_a.annotate("Esophageal (CatBoost)", xy=(pm, tm), xytext=(pm + 0.085, tm - 0.004),
                                  fontsize=5.5, color=PALETTE[m_lbl],
                                  arrowprops=dict(arrowstyle="->", color=PALETTE[m_lbl], lw=0.65))

    ax_a.text(0.96, 0.07, f"TempScale ≤ Platt\n({wins}/{total} pairs)", transform=ax_a.transAxes,
              ha="right", va="bottom", fontsize=6.1, fontweight="bold", color="#065F46")
    ax_a.set_xlim(lim_lo, lim_hi); ax_a.set_ylim(lim_lo, lim_hi)
    ax_a.set_xlabel("Platt Log-Loss (2-param)", labelpad=3)
    ax_a.set_ylabel("TempScale Log-Loss (1-param)", labelpad=3)
    ax_a.set_title("27-Pair GBDT Calibration", pad=7)

    # ---- Panel b: Smooth Calibration Curve + Decoupled Marginal Density ----
    oof_specs = [
        ("TabPFN v2.5", "TabPFN_v2.5"),
        ("CatBoost-Bag", "CatBoost_Bag"),
        ("LightGBM-Bag", "LightGBM_Bag"),
        ("XGBoost-Bag", "XGBoost_Bag"),
        ("LogReg-CV", "LogReg_CV"),
    ]
    diag_x = np.linspace(0.0, 0.16, 50)
    ax_b.fill_between(diag_x, np.maximum(0, diag_x - 0.012), diag_x + 0.012, color="#E2E8F0", alpha=0.45, zorder=0)
    ax_b.plot([0, 0.16], [0, 0.16], color="#475569", ls="--", lw=0.9, zorder=1)
    ax_b.text(0.155, 0.143, "Ideal", fontsize=5.3, color="#64748B", ha="right", va="top", rotation=26)

    for m_lbl, k in oof_specs:
        probs = oof[k]
        p_hi = min(0.145, float(np.percentile(probs, 98.8)))
        x_grid = np.linspace(0.004, p_hi, 80)
        y_smooth = _kernel_calibration_curve(probs, y_true, x_grid, bw=0.014)
        is_tp = (m_lbl == "TabPFN v2.5")
        ax_b.plot(x_grid, y_smooth, color=PALETTE[m_lbl], ls=LINESTYLES[m_lbl],
                  lw=2.0 if is_tp else 1.35, alpha=1.0 if is_tp else 0.90, zorder=5 if is_tp else 3)
        mx, my = [], []
        for q_lo, q_hi in zip([0.0, 0.45, 0.72, 0.88, 0.95], [0.45, 0.72, 0.88, 0.95, 1.0]):
            lo_v, hi_v = np.quantile(probs, [q_lo, q_hi])
            sel = (probs >= lo_v) & (probs <= hi_v)
            if np.sum(sel) > 0:
                mx.append(float(np.mean(probs[sel]))); my.append(float(np.mean(y_true[sel])))
        ax_b.scatter(mx, my, color=PALETTE[m_lbl], marker=MARKERS[m_lbl],
                     s=20 if is_tp else 14, edgecolor="white", lw=0.45, zorder=6 if is_tp else 4)

    pn_rows = d17["datasets"]["physionet2019_b_early6h_4.1pct"]["per_fold"]
    def _pn_stat(mkey: str, field: str) -> float:
        return float(np.mean([r[field] for r in pn_rows if r["model"] == mkey]))

    tp_int = _pn_stat("TabPFN_v2.5_default", "cal_intercept")
    tp_aece = _pn_stat("TabPFN_v2.5_default", "adaptive_ece_10")
    cb_aece = _pn_stat("CatBoost_HPO_Reg_5FoldBag", "adaptive_ece_10")
    lg_aece = _pn_stat("LightGBM_HPO_Reg_5FoldBag", "adaptive_ece_10")
    xg_aece = _pn_stat("XGBoost_HPO_Reg_5FoldBag", "adaptive_ece_10")
    lr_aece = _pn_stat("LogisticRegressionCV_NLL_Scaled", "adaptive_ece_10")

    # Vertical 1π = 4.14% reference line (unified #334155 dark slate matching Panel c!)
    prev_pn = float(np.mean(y_true))
    ax_b.axvline(prev_pn, color="#475569", ls=":", lw=0.95, zorder=1)
    ax_b.text(prev_pn - 0.0025, 0.156, f"1π={prev_pn*100:.2f}%", fontsize=5.1, fontweight="bold", color="#334155", ha="right", va="top")

    # Clean 3-model core callout with Intercept spelled out (full 5-model table in Supplement)
    ax_b.text(
        0.97, 0.07,
        f"TabPFN: Intercept {tp_int:+.3f}, AECE {tp_aece:.4f}\n"
        f"LGBM-Bag: AECE {lg_aece:.4f} · XGB-Bag: {xg_aece:.4f}",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.1, color="#1E293B", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.95),
    )
    ax_b.annotate("Underestimation", xy=(0.080, 0.112), xytext=(0.050, 0.136),
                  fontsize=5.3, fontweight="bold", color=PALETTE["TabPFN v2.5"],
                  arrowprops=dict(arrowstyle="->", color=PALETTE["TabPFN v2.5"], lw=0.8, connectionstyle="arc3,rad=-0.12"))
    ax_b.set_xlim(0.0, 0.16); ax_b.set_ylim(0.0, 0.165)
    ax_b.set_yticks([0.0, 0.04, 0.08, 0.12, 0.16]); ax_b.set_yticklabels(["0%", "4%", "8%", "12%", "16%"])
    ax_b.tick_params(labelbottom=False)
    ax_b.set_ylabel("Observed Rate", labelpad=3)
    ax_b.set_title("PhysioNet-Sepsis OOF Calibration (N=19,673)", pad=7)

    ax_b_hist.hist(np.clip(oof["TabPFN_v2.5"], 0, 0.16), bins=45, color=PALETTE["TabPFN v2.5"], alpha=0.32, edgecolor="none")
    ax_b_hist.hist(np.clip(oof["XGBoost_Bag"], 0, 0.16), bins=45, color=PALETTE["XGBoost-Bag"], alpha=0.70, histtype="step", lw=0.95)
    from matplotlib.patches import Patch
    h_leg = [
        Patch(facecolor=PALETTE["TabPFN v2.5"], alpha=0.45, edgecolor="none", label="TabPFN"),
        Patch(facecolor="none", edgecolor=PALETTE["XGBoost-Bag"], lw=0.95, label="XGB-Bag"),
    ]
    ax_b_hist.legend(handles=h_leg, loc="upper right", frameon=False, ncol=2, fontsize=4.6,
                     handlelength=0.9, handletextpad=0.35, columnspacing=0.8, borderpad=0.1)
    ax_b_hist.spines["top"].set_visible(False); ax_b_hist.spines["right"].set_visible(False)
    ax_b_hist.spines["left"].set_color("#94A3B8"); ax_b_hist.spines["bottom"].set_color("#334155")
    ax_b_hist.set_yticks([])
    ax_b_hist.set_ylabel("Dist.", fontsize=5.3, color="#334155", labelpad=12)
    ax_b_hist.set_xticks([0.0, 0.04, 0.08, 0.12, 0.16]); ax_b_hist.set_xticklabels(["0%", "4%", "8%", "12%", "16%"])
    ax_b_hist.set_xlabel("Predicted Sepsis Probability", labelpad=2.5)

    # ---- Panel c: DCA + Zoomed 1π Inset ----
    thresholds = np.linspace(0.01, 0.12, 111)
    prev = float(np.mean(y_true))
    nb_all = np.array([prev - (1.0 - prev) * (pt / (1.0 - pt)) for pt in thresholds])
    ax_c.axhline(0.0, color="#0F172A", lw=0.9, zorder=1)
    ax_c.plot(thresholds * 100, nb_all, color="#94A3B8", ls="--", lw=0.95, zorder=1)
    ax_c.axvline(prev * 100, color="#475569", ls=":", lw=1.0, zorder=2)

    curve_nbs = {}
    for m_lbl, k in oof_specs:
        probs = oof[k]
        nbs = []
        for pt in thresholds:
            pred = probs >= pt
            tp = np.sum((pred == 1) & (y_true == 1)); fp = np.sum((pred == 1) & (y_true == 0))
            nbs.append((tp / len(y_true)) - (fp / len(y_true)) * (pt / (1.0 - pt)))
        curve_nbs[m_lbl] = np.array(nbs)
        is_key = m_lbl in ("TabPFN v2.5", "LightGBM-Bag", "XGBoost-Bag")
        ax_c.plot(thresholds * 100, curve_nbs[m_lbl], color=PALETTE[m_lbl], ls=LINESTYLES[m_lbl],
                  lw=1.75 if m_lbl == "TabPFN v2.5" else (1.45 if is_key else 1.2),
                  zorder=5 if m_lbl == "TabPFN v2.5" else (4 if is_key else 3))

    best_nb = np.maximum.reduce([curve_nbs[m] for m in curve_nbs])
    base_nb = np.maximum(0.0, nb_all)
    ax_c.fill_between(thresholds * 100, base_nb, best_nb, where=best_nb > base_nb, color="#E0F2FE", alpha=0.38, zorder=0)
    ax_c.text(prev * 100 - 0.20, 0.0322, f"1π={prev*100:.2f}%", fontsize=5.6, fontweight="bold", color="#334155", ha="right")
    # Unified #334155 dark slate for Treat All matching 1π=4.14% and Dist.
    ax_c.text(2.65, 0.0082, "Treat All", fontsize=5.3, color="#334155", rotation=-54, ha="center", va="center")
    ax_c.text(11.7, -0.0014, "Treat None", fontsize=5.4, color="#334155", ha="right", va="top")

    ax_c.axvspan(3.2, 5.2, color="#FEF3C7", alpha=0.25, zorder=0)
    ax_ins = ax_c.inset_axes([0.50, 0.48, 0.47, 0.47])
    ax_ins.set_facecolor("white")
    ax_ins.axvline(prev * 100, color="#475569", ls=":", lw=0.8, zorder=1)
    ax_ins.grid(True, linestyle="--", linewidth=0.4, color="#E2E8F0", alpha=0.7, zorder=0)
    zm = (thresholds >= 0.032) & (thresholds <= 0.052)
    for m_lbl, _ in oof_specs:
        ax_ins.plot(thresholds[zm] * 100, curve_nbs[m_lbl][zm], color=PALETTE[m_lbl], ls=LINESTYLES[m_lbl],
                    lw=1.6 if m_lbl in ("TabPFN v2.5", "LightGBM-Bag", "XGBoost-Bag") else 1.15)
    ax_ins.set_xlim(3.2, 5.2); ax_ins.set_ylim(0.0085, 0.0205)
    ax_ins.set_xticks([3.5, 4.14, 5.0]); ax_ins.set_xticklabels(["3.5%", "4.14%", "5.0%"], fontsize=4.9)
    ax_ins.set_yticks([0.010, 0.015, 0.020]); ax_ins.set_yticklabels(["0.010", "0.015", "0.020"], fontsize=5.0)
    ax_ins.set_title("Zoom around 1π (NB@1π)", fontsize=5.35, fontweight="bold", color="#1E293B", pad=2)
    nb_lg = _pn_stat("LightGBM_HPO_Reg_5FoldBag", "nb_1pi")
    nb_xg = _pn_stat("XGBoost_HPO_Reg_5FoldBag", "nb_1pi")
    nb_tp = _pn_stat("TabPFN_v2.5_default", "nb_1pi")
    ax_ins.text(
        0.96, 0.94,
        f"LGBM {nb_lg:.4f} · XGB {nb_xg:.4f}\nTabPFN {nb_tp:.4f}",
        transform=ax_ins.transAxes, ha="right", va="top", fontsize=4.9, fontweight="bold", color="#334155", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
    )
    for sp in ("top", "right", "bottom", "left"):
        ax_ins.spines[sp].set_visible(True); ax_ins.spines[sp].set_color("#94A3B8"); ax_ins.spines[sp].set_linewidth(0.6)

    ax_c.set_xlim(1.0, 12.0); ax_c.set_ylim(-0.007, 0.0355)
    ax_c.set_xticks([2, 4, 6, 8, 10, 12]); ax_c.set_xticklabels(["2%", "4%", "6%", "8%", "10%", "12%"])
    ax_c.set_xlabel("Threshold Probability", labelpad=3)
    ax_c.set_ylabel("Clinical Net Benefit", labelpad=3)
    ax_c.set_title("PhysioNet-Sepsis OOF Decision Curve (DCA)", pad=7)

    # ---- Panel d: Single-GPU Log-Log Runtime Crossover ----
    ax_d.axvspan(400, 2600, color="#EFF6FF", alpha=0.60, zorder=0)
    ax_d.axvspan(7800, 23000, color="#FEF3C7", alpha=0.45, zorder=0)
    sorted_cohorts = sorted(cohorts, key=lambda x: x[3]["n_rows"])
    ns = [c[3]["n_rows"] for c in sorted_cohorts]
    for m_lbl, m_key in MODEL_KEY_MAP.items():
        med_ts = [max(0.02, float(np.median([r["seconds"] for r in c[3]["per_fold"] if r["model"] == m_key]))) for c in sorted_cohorts]
        ax_d.plot(ns, med_ts, color=PALETTE[m_lbl], marker=MARKERS[m_lbl], ls=LINESTYLES[m_lbl],
                  lw=1.4, markersize=4.1, zorder=4 if m_lbl == "TabPFN v2.5" else 3)

    ax_d.set_xscale("log"); ax_d.set_yscale("log")
    ax_d.set_xlim(380, 26000); ax_d.set_ylim(0.04, 3400)
    ax_d.set_xticks([500, 1000, 2500, 5000, 10000, 20000]); ax_d.set_xticklabels(["500", "1k", "2.5k", "5k", "10k", "20k"])
    ax_d.set_yticks([0.1, 1, 10, 100, 1000]); ax_d.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax_d.text(1020, 2400, "N ≤ 2,500\nTabPFN 1.42s < Cat 9.78s", ha="center", va="top", fontsize=5.3, fontweight="bold", color="#075985")
    ax_d.text(13800, 2400, "N ≥ 8,000\nTabPFN 12–15× slower\nthan LGBM / XGB", ha="center", va="top", fontsize=5.2, fontweight="bold", color="#92400E")
    ax_d.text(0.97, 0.05, "RTX 4060 · Peak VRAM 1.92 GiB (0 OOM)", transform=ax_d.transAxes,
              ha="right", va="bottom", fontsize=4.85, color="#475569",
              bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.55, alpha=0.92))
    ax_d.set_xlabel("Cohort Size N (log scale)", labelpad=3)
    ax_d.set_ylabel("Median Fold Runtime (s)", labelpad=3)
    ax_d.set_title("Single-GPU Runtime Crossover", pad=7)

    return save_figure(fig, "fig4_calibration_icu_tradeoff", pad_inches=0.06, version=version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--version", type=str, default=None, help="Optional version tag e.g. v1, v2, v3")
    args = parser.parse_args()

    setup_style()
    d16a, d16b, d17, cohorts = load_unified_data()

    if 1 in args.figs:
        plot_fig1()
    if 2 in args.figs:
        plot_fig2(d16a, d16b, d17, version=args.version)
    if 3 in args.figs:
        plot_fig3(d16a, d16b, d17, cohorts, version=args.version)
    if 4 in args.figs:
        plot_fig4(d16b, d17, cohorts, version=args.version)
