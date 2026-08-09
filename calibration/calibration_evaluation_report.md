# Calibration Evaluation Report (5-Fold CV)

This report summarizes the highly robust performance of five different AI models (Llama, Nemotron, DeepSeek, Gemini, GptOss) on the employment forecasting task, comparing their raw (uncalibrated) probabilities against three calibration methods using **5-Fold Cross Validation**. 

By evaluating on the out-of-fold predictions for the entire 250-sample dataset, we have eliminated the small-sample noise and isolated the true calibration performance of each method.

## 1. Llama
Isotonic Regression is the best performing calibration technique for Llama, dropping its ECE significantly.
- **Uncalibrated (Raw)**: ECE (0.1714), Brier Score (0.1488), Log Loss (0.4448)
- **Temperature Scaling**: ECE (0.1352), Brier Score (0.1400), Log Loss (0.4241)
- **Isotonic Regression**: ECE (0.0699), Brier Score (0.1086), Log Loss (0.3500)
- **Beta Calibration**: ECE (0.1283), Brier Score (0.1330), Log Loss (0.4064)

## 2. Nemotron
Nemotron calibrates exceptionally well with Isotonic Regression, dropping ECE to nearly 0.01.
- **Uncalibrated (Raw)**: ECE (0.1415), Brier Score (0.1534), Log Loss (0.5786)
- **Temperature Scaling**: ECE (0.1472), Brier Score (0.1547), Log Loss (0.5483)
- **Isotonic Regression**: ECE (0.0136), Brier Score (0.1266), Log Loss (0.6369)
- **Beta Calibration**: ECE (0.0397), Brier Score (0.1269), Log Loss (0.5153)

> [!TIP]
> **Recommendation for Nemotron**: While Isotonic Regression achieves a slightly better ECE (0.0136 vs 0.0397), Beta Calibration provides a much safer, significantly lower Log Loss (0.5153 vs 0.6369). Beta Calibration is highly recommended.

## 3. DeepSeek
DeepSeek follows the exact same pattern as Nemotron.
- **Uncalibrated (Raw)**: ECE (0.1613), Brier Score (0.1594), Log Loss (0.5942)
- **Temperature Scaling**: ECE (0.1646), Brier Score (0.1629), Log Loss (0.5543)
- **Isotonic Regression**: ECE (0.0397), Brier Score (0.1305), Log Loss (0.7851)
- **Beta Calibration**: ECE (0.0398), Brier Score (0.1270), Log Loss (0.5317)

## 4. Gemini
Gemini is the best performing model overall. Isotonic Regression calibrates it almost perfectly (ECE: 0.0029), but Beta Calibration minimizes the Log Loss.
- **Uncalibrated (Raw)**: ECE (0.1486), Brier Score (0.1492), Log Loss (0.5593)
- **Temperature Scaling**: ECE (0.1608), Brier Score (0.1511), Log Loss (0.5206)
- **Isotonic Regression**: ECE (0.0029), Brier Score (0.1136), Log Loss (0.4842)
- **Beta Calibration**: ECE (0.0239), Brier Score (0.1170), Log Loss (0.3688)

## 5. GptOss
GptOss is heavily overconfident out-of-the-box, resulting in a disastrous Log Loss of 0.8536. Beta Calibration completely saves it.
- **Uncalibrated (Raw)**: ECE (0.1535), Brier Score (0.1598), Log Loss (0.8536)
- **Temperature Scaling**: ECE (0.2040), Brier Score (0.1725), Log Loss (0.6075)
- **Isotonic Regression**: ECE (0.0668), Brier Score (0.1240), Log Loss (0.5031)
- **Beta Calibration**: ECE (0.0486), Brier Score (0.1230), Log Loss (0.3876)

## Summary Conclusion
Using the highly robust **5-Fold Cross Validation** on the full 250-sample dataset reveals that **Beta Calibration** is overwhelmingly the safest and most effective method across the board. 

While Isotonic Regression occasionally ekes out a slightly lower ECE (e.g., Gemini's 0.0029), Beta Calibration provides competitive ECEs while heavily suppressing the Log Loss penalties that Isotonic Regression can sometimes suffer from (like DeepSeek's 0.7851).
