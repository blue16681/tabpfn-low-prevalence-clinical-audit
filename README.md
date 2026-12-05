# When Do Tabular Foundation Models Outperform Trees in Low-Prevalence Clinical Prediction? A Methodological Audit of Resampling Artifacts, Local Recalibration, and Compute Boundaries

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-EE4C2C.svg)](https://pytorch.org/)
[![TabPFN v2.5](https://img.shields.io/badge/TabPFN-v2.5%20(6.0.5)-0072B2.svg)](https://github.com/PriorLabs/TabPFN)

Official reproducibility repository for the manuscript *"When Do Tabular Foundation Models Outperform Trees in Low-Prevalence Clinical Prediction? A Methodological Audit of Resampling Artifacts, Local Recalibration, and Compute Boundaries"* (Zijie Lan, School of Future Technology, Xi'an Jiaotong University; ORCID: [0009-0007-5424-3955](https://orcid.org/0009-0007-5424-3955)).

---

## Key Contributions

1. **Causal Audit of Asymmetric Pipeline Biases:** Isolates three methodological artifacts that distort cross-family clinical tabular benchmarks:
   - *Bootstrap duplicate-row artifact*: With-replacement resampling ($\approx 37\%$ duplicate rows) selectively degrades in-context TabPFN v2.5 AUROC, calibration slope, and runtime while leaving GBDTs invariant (persisting even after 5-repeat ensembling, $p = 0.023$).
   - *Multi-center hospital-site shortcut leakage*: Retaining the hospital-site indicator in merged UCI Heart-CAD inflates apparent AUPRC and masks true ranking; removing it reverses the winner to log-loss-tuned logistic regression (`LogReg-CV`).
   - *Misspecified linear inner-CV scoring*: Switching `LogisticRegressionCV` from default classification accuracy to proper negative log-likelihood (`neg_log_loss`) eliminates severe logit compression across low-prevalence cohorts.
2. **Leakage-Free 9-Cohort Clinical Benchmark (Single Consumer GPU):** Evaluates **TabPFN v2.5** against symmetrically tuned GBDTs (**CatBoost**, **LightGBM**, **XGBoost**) and regularized linear baselines (**LogReg-CV**, **LogReg-Def**) across 9 public clinical cohorts ($N = 470\text{--}19,673$; prevalence $1.90\%\text{--}14.89\%$), stratified into Diagnostic Anchors ($M = 2$), Reused Exploratory ($M = 1$), and Zero-Overlap External cohorts ($M = 6$, including 19,673 PhysioNet ICU sepsis patients) under 4-family Holm--Bonferroni correction.
3. **Sparse-Event Calibration & Clinical Net Benefit:** Demonstrates that 1-parameter out-of-fold temperature scaling (`-Temp`) outperforms 2-parameter Platt scaling (`-Platt`) in 19/27 cohort $\times$ GBDT pairs while preserving AUPRC rankings, and examines local recalibration on PhysioNet-Sepsis ($N = 19,673$). In a retrospective, non-nested leave-one-fold-out ablation on 5-fold out-of-fold predictions, TabPFN-Cal increased prevalence-threshold net benefit from 0.01413 to 0.01607 without changing per-fold discrimination. TabPFN-Temp had the highest point estimate (0.01620). TabPFN's per-fold benchmark runtime was 12--15$\times$ that of LightGBM-Bag and XGBoost-Bag on this cohort.

---

## Repository Structure

```text
tabpfn-low-prevalence-clinical-audit/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── download_physionet2019.py                 # Download PhysioNet Challenge 2019 training_setB
│   ├── prepare_and_probe_physionet_b.py          # Extract first-6-h ICU sepsis summary features (N=19,673)
│   ├── run_exp16a_fixed_causal_mechanisms.py     # Causal Experiment A (4-condition bootstrap audit) & Exp B (CTG noise grid)
│   ├── run_exp16b_external_clinical_benchmark.py # Multi-cohort external clinical benchmark & Heart-CAD site audit
│   ├── run_exp17_final_remediation.py            # Unified 9-cohort, 5-family, 12-configuration benchmark (SEED=91311)
│   ├── run_exp17b_lrcv_nll.py                    # LogReg-CV inner-CV scoring audit (Accuracy vs. NLL)
│   ├── run_exp17c_physionet_oof_preds.py         # Export concatenated 5-fold OOF predictions for PhysioNet-Sepsis
│   ├── run_exp17d_physionet_tabpfn_recal.py     # Re-run the CPU-only post-hoc recalibration ablation
│   ├── plot_fig4_aiim.py                        # Reproduce AIIM Figure 4 with the TabPFN-Cal overlay
│   ├── analyze_exp16a.py                         # Statistical summaries for Experiment A & B
│   ├── analyze_exp16b.py                         # Statistical summaries for external benchmark
│   ├── analyze_exp17.py                          # Confirmatory 4-family Wilcoxon + Holm-Bonferroni & calibration tables
│   ├── plot_manuscript_figures.py                # Reproduce all 4 publication-grade vector figures (Figures 1–4)
│   └── run_exp{04,08,09,10,15}_*.py              # Shared preprocessing, metrics, and utility modules imported by exp16–17
├── results/
│   └── metrics/
│       ├── 16a_fixed_causal_mechanisms.json      # Locked Experiment A & B outputs
│       ├── 16b_external_clinical_benchmark.json  # Locked site-leakage & initial external audit outputs
│       ├── 17_remediation_benchmark.json         # Locked unified 9-cohort × 12-configuration benchmark outputs
│       ├── 17d_physionet_tabpfn_recal.json     # Locked recalibration metrics and per-fold parameters
│       └── checkpoints_17/
│           ├── physionet_5fold_oof_preds.npz    # Locked 5-fold OOF predictions (N=19,673)
│           └── physionet_oof_fold{1..5}.npz      # Held-out row indices for Exp 17d and AIIM Figure 4
└── manuscript/
    └── figures/
        ├── fig1_methodological_framework.{pdf,png}
        ├── fig2_pipeline_bias_audit.{pdf,png}
        ├── fig3_clinical_boundaries.{pdf,png}
        ├── fig4_calibration_icu_tradeoff.{pdf,png,svg}
        └── fig4_calibration_icu_tradeoff_aiim.{pdf,png,svg}
```

---

## Hardware & Software Environment

All experiments were executed on a single consumer workstation:
- **CPU / RAM:** 13th Gen Intel Core i7-13700H (14 cores / 20 threads), 32 GB RAM
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM; peak allocated VRAM 1.92 GiB on PhysioNet-Sepsis, 0 OOM errors)
- **Software:** Python 3.12.3, PyTorch 2.5.1+cu121 (CUDA 12.1), `tabpfn==6.0.5` (`tabpfn-v2.5-classifier-v2.5_default.ckpt`), `lightgbm==4.7.0`, `xgboost==2.1.4`, `catboost==1.2.10`, `scikit-learn==1.7.2`, `scipy==1.13.1`, `numpy==1.26.4`, `pandas==2.2.2`
- **Global Random Seed:** `SEED = 91311` (fold-specific seed `SEED + fold_id`)

```bash
python -m venv .venv
# Activate virtual environment, then install dependencies:
pip install -r requirements.txt
```

---

## CPU-Only Reproduction

Use the included locked results to rerun the statistical summaries and regenerate the figures without GPU training.
For this CPU-only workflow, the tested dependencies are NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.2, and Matplotlib 3.8.4.

```bash
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 matplotlib==3.8.4
```

```bash
# 1. Reproduce statistical analyses & confirmatory 4-family Holm-Bonferroni tests
python scripts/analyze_exp16a.py
python scripts/analyze_exp16b.py
python scripts/analyze_exp17.py

# 2. Regenerate Figures 1–3 and the AIIM version of Figure 4
python scripts/plot_manuscript_figures.py
python scripts/plot_fig4_aiim.py
```

To rerun the Exp 17d calibration fits and 2,000-draw paired bootstraps on a CPU, run the following command. It uses the included OOF predictions and held-out row indices and can take several minutes. The index archives contain only `te_idx` arrays reconstructed from the public OOF labels with the original split seed (91311).

```bash
python scripts/run_exp17d_physionet_tabpfn_recal.py
```

The script regenerates `results/metrics/17d_physionet_tabpfn_recal.json` and `results/reproduction_reports/19_physionet_tabpfn_recalibration.md`.

---

## Full End-to-End Reproduction (From Public Clinical Datasets)

All nine clinical cohorts are publicly available:

| Cohort | Role Tier | Public Source | $N$ (Positives / Prevalence) |
| :--- | :--- | :--- | :---: |
| **Esophageal** | Diagnostic Anchor | Shaktah et al. (2026) public repository (`Arasteh_esophagus`) | 14,597 (test 127 / 1.90%) |
| **Mammography** | Diagnostic Anchor | OpenML ID 310 | 11,183 (260 / 2.32%) |
| **CTG** | Exploratory-Reuse | UCI ML Repository ID 193 | 2,126 (176 / 8.28%) |
| **MI-VFib** | Zero-Overlap External | UCI ML Repository ID 579 | 1,700 (71 / 4.18%) |
| **Cervical** | Zero-Overlap External | UCI ML Repository ID 383 | 858 (55 / 6.41%) |
| **HCV** | Zero-Overlap External | UCI ML Repository ID 571 | 615 (51 / 8.29%) |
| **Heart-CAD** | Zero-Overlap External | UCI ML Repository ID 45 (site indicator removed) | 920 (135 / 14.67%) |
| **Thoracic** | Zero-Overlap External | UCI ML Repository ID 277 | 470 (70 / 14.89%) |
| **PhysioNet-Sepsis** | Zero-Overlap External | PhysioNet/CinC Challenge 2019 (`training_setB`) | 19,673 (815 / 4.14%) |

To re-run the full benchmark from scratch on a CUDA GPU:

```bash
# Download and preprocess PhysioNet-Sepsis (first-6-h ICU summary features)
python scripts/download_physionet2019.py
python scripts/prepare_and_probe_physionet_b.py

# Run Causal Experiments A & B
python scripts/run_exp16a_fixed_causal_mechanisms.py

# Run Multi-Cohort Benchmark & Remediation Audits
python scripts/run_exp16b_external_clinical_benchmark.py
python scripts/run_exp17_final_remediation.py
python scripts/run_exp17b_lrcv_nll.py
python scripts/run_exp17c_physionet_oof_preds.py
```

---

## Citation

If you find this audit framework or codebase useful in your research, please cite:

```bibtex
@article{lan2026tabpfn_audit,
  title   = {When Do Tabular Foundation Models Outperform Trees in Low-Prevalence Clinical Prediction? A Methodological Audit of Resampling Artifacts, Local Recalibration, and Compute Boundaries},
  author  = {Lan, Zijie},
  year    = {2026},
  note    = {Manuscript and associated reproducibility repository}
}
```

## License

This project is released under the [MIT License](LICENSE). All public datasets remain governed by their respective upstream licenses and terms of use.
