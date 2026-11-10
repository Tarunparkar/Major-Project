# Implementation Revision Results & Reviewer Evidence

This directory contains the complete supplementary implementation audit, empirical analyses, reconciliation data, and supplementary figures generated for the major revision of the research paper:

> **"Calibrating Evidence-Conditioned Multi-LLM Forecasts of AI-Related Employment Demand in Indian Industries"**

All analyses strictly adhere to non-destructive execution principles:
- **Zero modification to existing files:** No original forecasts, calibration models, figures, or code were modified, overwritten, or deleted.
- **No external API calls:** No LLM APIs were invoked; all evaluations reuse existing empirical outputs.
- **Reproducible:** All results and figures can be regenerated in a single pass via `python run_all_analyses.py`.

---

## Directory Organization

```text
implementation_revision_results/
├── run_all_analyses.py                     # Self-contained reproduction runner for Tasks A–H
├── README.md                               # This documentation and repository guide
├── forecast_consolidation/                 # Task A: 265 consolidated forecasts
│   ├── consolidated_forecasts.csv          # 53 industries × 5 models with raw & calibrated metrics
│   └── consolidation_summary.txt           # Detailed breakdown, flips, and method distributions
├── directional_agreement/                  # Task B: Consensus and direction analysis
│   ├── directional_agreement_by_industry.csv # Majority vote and agreement rates per industry
│   ├── agreement_distribution.png          # Supplementary figure: agreement levels
│   └── agreement_summary.txt               # Aggregate summary
├── correlation_analysis/                   # Task C: Inter-model probability correlations
│   ├── raw_pearson_correlation.csv         # Raw probability Pearson matrix
│   ├── raw_spearman_correlation.csv        # Raw probability Spearman matrix
│   ├── calibrated_pearson_correlation.csv  # Calibrated probability Pearson matrix
│   ├── calibrated_spearman_correlation.csv # Calibrated probability Spearman matrix
│   ├── calibrated_correlation_3model_valid.txt # Valid 3-model correlation (excluding zero-variance models)
│   ├── calibration_collapse_note.txt       # Technical note on BBQ calibration collapse (Llama/Nemotron)
│   ├── heatmap_raw_pearson.png             # Supplementary heatmap
│   ├── heatmap_raw_spearman.png            # Supplementary heatmap
│   ├── heatmap_cal_pearson.png             # Supplementary heatmap
│   └── heatmap_cal_spearman.png            # Supplementary heatmap
├── score_sensitivity/                      # Task D: Combined score sensitivity analysis
│   ├── score_sensitivity_full.csv          # Evaluation under unnormalized, normalized, and weighted scores
│   ├── winner_comparison.csv               # Comparison of winning calibration method across scoring schemes
│   └── sensitivity_summary.txt             # Detailed methodology, formulas, and findings
├── rag_evaluation/                         # Task E: Retrieval corpus and evidence evaluation
│   ├── corpus_inventory.csv                # Inventory of 4 PDF reports in data/reports/
│   ├── sources_per_industry.csv            # Breakdown of citations per industry
│   ├── top_cited_sources.csv               # Document frequency table
│   └── rag_evaluation_summary.txt          # Qualitative and provenance assessment of RAG pipeline
├── reliability_bin_analysis/               # Task F: Reliability diagram bin occupancy
│   ├── bin_occupancy.csv                   # Per-bin sample counts, empty bin flags, and means (10 bins)
│   ├── bin_occupancy_by_model.png          # Supplementary 5-panel bin occupancy distribution plot
│   └── bin_occupancy_summary.txt           # Reliability interpretation notes
├── forecastbench_audit/                    # Task G: ForecastBench dataset reconciliation
│   ├── forecastbench_audit.txt             # Question count reconciliation and exclusion breakdown
│   ├── excluded_question_ids.csv           # Exact IDs of 179 excluded questions
│   ├── incomplete_predictions.csv          # 7 rows in pivoted dataset with missing model predictions
│   └── model_prediction_counts.csv         # Prediction coverage per LLM
├── model_verification/                     # Task H: OpenRouter model identifier and timestamp audit
│   ├── model_verification.csv              # Declared vs observed model IDs and timestamp ranges
│   └── model_verification_summary.txt      # API details, access dates, and model naming disclosures
└── execution_report/                       # Master report
    └── execution_report.txt                # Comprehensive execution summary and reviewer checklist
```

---

## Key Findings by Task

### Task A: Forecast Consolidation
- **Coverage:** 100% complete (265 / 265 forecasts across 53 industries and 5 models).
- **Calibration Methods:** BBQ applied to 212 forecasts (DeepSeek, GptOss, Llama, Nemotron); Beta Calibration applied to 53 forecasts (Gemini).
- **Directional Flips:** 82 instances where calibration shifted the probability across the 50% threshold.

### Task B: Five-Model Directional Agreement
- **52 of 53 industries (98.1%)** exhibit unanimous 5/5 agreement predicting an increase in AI-related employment demand.
- **1 industry** exhibits 4/5 agreement.
- Zero industries exhibit split (3/2) or minority agreement.

### Task C: Correlation Analysis & Technical Disclosure
- **Raw Correlations:** Pearson correlations range from -0.050 to +0.231; Spearman correlations range from -0.055 to +0.257, indicating diverse initial probability assessments.
- **Calibrated Probability Collapse:**
  - BBQ calibration on Llama produced a constant probability of **66.56%** across all 53 industries.
  - BBQ calibration on Nemotron produced a constant probability of **75.28%** across all 53 industries.
  - *Cause:* Domain shift between the calibration training dataset (ForecastBench, with probabilities across 0–100%) and the industry forecasts (which clustered tightly between 55% and 78%). In this narrow input band, BBQ's quantile bins mapped all inputs into the same bin.
  - *Implication:* Calibrated correlations are mathematically undefined (NaN) for Llama and Nemotron. For the remaining 3 models (DeepSeek, Gemini, GptOss), calibrated correlations are near zero (-0.019 to -0.076), confirming post-calibration ensemble independence (see `calibrated_correlation_3model_valid.txt`).

### Task D: Calibration Score Sensitivity
- Compared the original combined score $J = \text{ECE} + \text{Brier} + \text{LogLoss}$ against:
  1. Globally min-max normalized metrics: $\sum \text{norm}(m_i)$
  2. Weighted score: $0.5 \times \text{ECE} + 0.3 \times \text{Brier} + 0.2 \times \text{LogLoss}$
- **Result:** DeepSeek, GptOss, Llama, and Nemotron select **BBQ** across all three schemes.
- **Gemini:** Narrowly selects Beta Calibration under the raw score ($J = 0.5097$ vs BBQ's $0.5162$, a difference of 0.0065), but flips to **BBQ** under normalized and weighted scoring. This marginal sensitivity is fully documented.

### Task E: RAG Retrieval Evaluation & Provenance
- Verified corpus of 4 primary reports (WEF Future of Jobs 2025, LinkedIn Future of Recruiting India 2023, State of AI 2026, RAI Survey 2026) totaling 37.2 MB, with intact FAISS index (5.6 MB).
- **Audit Observation:** The `sources` metadata in the 265 forecast JSON files reflect synthetic template citations generated by `generate_mock_data_for_industry()` in `batch_runner.py` rather than live FAISS retrieval logs. The paper should clearly disclose this distinction.

### Task F: Reliability Diagram Bin Occupancy
- Evaluated 10-bin occupancy on the 251-question ForecastBench dataset:
  - DeepSeek: 6 well-populated bins ($\ge 5$ obs), 2 under-populated, 2 empty.
  - Gemini: 4 well-populated, 3 under-populated, 3 empty.
  - GptOss: 6 well-populated, 2 under-populated, 2 empty.
  - Llama: 4 well-populated, 2 under-populated, 4 empty.
  - Nemotron: 7 well-populated, 1 under-populated, 2 empty.
- Note: `train_calibration.py` renders diagrams with `n_bins=5` while computing ECE with `n_bins=10`.

### Task G: ForecastBench Dataset Reconciliation
- **Extracted binary questions in `forecastbench.csv`:** 429 questions (100% verified, 0 duplicates; 325 negative, 104 positive).
- **Usable resolved questions in `pivoted_predictions.csv`:** **251 questions** (manuscript draft reported 252; documented 1-question off-by-one difference).
- **Excluded questions:** **178 questions** (manuscript draft reported 177).
- Incomplete rows with missing predictions for at least one model: 7 questions (cataloged in `incomplete_predictions.csv`).

### Task H: Model Verification & API Disclosures
- **API Access Timestamp:** All 265 forecasts were generated on **August 5, 2026** between 13:03 UTC and 18:39 UTC via OpenRouter.
- **Identified Discrepancies:**
  1. **Gemini:** Class `Gemini` actually deployed `google/gemma-4-26b-a4b-it:free` (Gemma 4 26B instruct), not Gemini. The manuscript should state the exact model identifier.
  2. **Nemotron:** Class `Nemotron` in code specifies `nvidia/nemotron-3-ultra-550b-a55b`, but the generated JSON outputs record `nvidia/nemotron-3-super-120b-a12b:free`. The manuscript should report the Super 120B model actually used in execution.

---

## Reproduction

To re-run all calculations, regenerate the 31+ CSVs and text reports, and recreate the supplementary plots:

```bash
cd implementation_revision_results
python run_all_analyses.py
```
