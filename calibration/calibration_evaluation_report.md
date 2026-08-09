# Calibration Evaluation Report (5-Fold CV + BBQ)

This report summarises the performance of **five calibration methods** across all five LLMs, evaluated via **5-Fold Cross-Validation** on the full ~250-sample ForecastBench dataset. The methods compared are:

- **Raw** (uncalibrated baseline)
- **Temperature Scaling**
- **Isotonic Regression**
- **Beta Calibration**
- **BBQ** (Bayesian Binning into Quantiles — new)

---

## Results Table

| Model | Method | ECE ↓ | Brier ↓ | Log Loss ↓ |
|---|---|---|---|---|
| **Llama** | Raw (Uncalibrated) | 0.1714 | 0.1488 | 0.4448 |
| | Temperature Scaling | 0.1352 | 0.1400 | 0.4241 |
| | Isotonic Regression | 0.0699 | 0.1086 | 0.3500 |
| | Beta Calibration | 0.1283 | 0.1330 | 0.4064 |
| | **BBQ ✅ WINNER** | **0.0225** | **0.1022** | **0.3092** |
| **Nemotron** | Raw (Uncalibrated) | 0.1415 | 0.1534 | 0.5786 |
| | Temperature Scaling | 0.1472 | 0.1547 | 0.5483 |
| | Isotonic Regression | 0.0136 | 0.1266 | 0.6369 |
| | Beta Calibration | 0.0397 | 0.1269 | 0.5153 |
| | **BBQ ✅ WINNER** | **0.0188** | **0.1276** | **0.3916** |
| **DeepSeek** | Raw (Uncalibrated) | 0.1613 | 0.1594 | 0.5942 |
| | Temperature Scaling | 0.1646 | 0.1629 | 0.5543 |
| | Isotonic Regression | 0.0397 | 0.1305 | 0.7851 |
| | Beta Calibration | 0.0398 | 0.1270 | 0.5317 |
| | **BBQ ✅ WINNER** | **0.0325** | **0.1368** | **0.4662** |
| **Gemini** | Raw (Uncalibrated) | 0.1486 | 0.1492 | 0.5593 |
| | Temperature Scaling | 0.1608 | 0.1511 | 0.5206 |
| | Isotonic Regression | 0.0029 | 0.1136 | 0.4842 |
| | **Beta Calibration ✅ WINNER** | **0.0239** | **0.1170** | **0.3688** |
| | BBQ | 0.0149 | 0.1176 | 0.3837 |
| **GptOss** | Raw (Uncalibrated) | 0.1535 | 0.1598 | 0.8536 |
| | Temperature Scaling | 0.2040 | 0.1725 | 0.6075 |
| | Isotonic Regression | 0.0668 | 0.1240 | 0.5031 |
| | Beta Calibration | 0.0486 | 0.1230 | 0.3876 |
| | **BBQ ✅ WINNER** | **0.0264** | **0.1241** | **0.3864** |

---

## Best Method Summary

| Model | Best Method | ECE | Brier | Log Loss |
|---|---|---|---|---|
| Llama | **BBQ** | 0.0225 | 0.1022 | 0.3092 |
| Nemotron | **BBQ** | 0.0188 | 0.1276 | 0.3916 |
| DeepSeek | **BBQ** | 0.0325 | 0.1368 | 0.4662 |
| Gemini | **Beta Calibration** | 0.0239 | 0.1170 | 0.3688 |
| GptOss | **BBQ** | 0.0264 | 0.1241 | 0.3864 |

---

## Key Findings

**BBQ wins 4 out of 5 models.** The Bayesian Model Averaging strategy — evaluating candidate quantile-binning schemes from 1 to 15 bins and weighting them by BIC score — avoids committing to one arbitrary binning choice and proved to be both the best at reducing ECE *and* the safest at minimising Log Loss across most models.

- **Llama**: BBQ drops ECE from 0.1714 → 0.0225 and Log Loss from 0.4448 → 0.3092.
- **Nemotron**: Isotonic Regression achieved the lowest ECE (0.0136), but its Log Loss exploded to 0.6369. BBQ achieved a competitive ECE of 0.0188 while cutting Log Loss to 0.3916.
- **DeepSeek**: Isotonic Regression's Log Loss penalty (0.7851) was disqualifying. BBQ is the safe, balanced winner.
- **Gemini**: The only exception. Beta Calibration's combined score narrowly beats BBQ, making it the winner for this model.
- **GptOss**: The most dramatic improvement — heavily overconfident raw model (Log Loss: 0.8536) completely rescued by BBQ (Log Loss: 0.3864).

---

## What is BBQ?

BBQ (Bayesian Binning into Quantiles) is a non-parametric calibration method. Rather than committing to a single bin width or count, it:

1. Generates candidate quantile-binning schemes from 1 to 15 bins.
2. Scores each scheme using a BIC-penalised binomial log-likelihood (acting as an approximate Bayes factor).
3. Combines all schemes' predictions using Bayesian Model Averaging, where each scheme's weight is proportional to `exp(BIC / 2)`.

This makes it more robust than Isotonic Regression on small datasets (~250 samples) and more flexible than parametric methods like Temperature Scaling or Beta Calibration.
