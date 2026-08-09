import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import sys
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize
from scipy.special import expit, logit
from betacal import BetaCalibration

# Add calibration package to path for BBQ import
calibration_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calibration")
sys.path.insert(0, calibration_dir)
from models.bbq import BBQCalibrator


# ── Helpers ────────────────────────────────────────────────────────────────────

class TemperatureScaling:
    def __init__(self):
        self.temperature = 1.0

    def fit(self, y_prob, y_true):
        y_prob_clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)
        logits = logit(y_prob_clipped)
        def objective(t):
            return log_loss(y_true, expit(logits / t[0]))
        res = minimize(objective, [1.0], bounds=[(0.01, 10.0)])
        self.temperature = res.x[0]
        return self

    def predict(self, y_prob):
        y_prob_clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)
        logits = logit(y_prob_clipped)
        return expit(logits / self.temperature)


def compute_combined_score(y_true, y_prob):
    """ECE + Brier + LogLoss — lower is better."""
    from sklearn.metrics import brier_score_loss
    bins = np.linspace(0., 1., 11)
    binids = np.digitize(y_prob, bins) - 1
    ece = 0.0
    for i in range(10):
        mask = (binids == i)
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_prob)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    brier = brier_score_loss(y_true, y_prob)
    ll = log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15))
    return ece + brier + ll


def select_best_calibrator(y, y_prob):
    """
    Use 5-Fold CV to determine which calibration method gives the lowest
    combined score (ECE + Brier + LogLoss) for this model's data.
    Returns (best_method_name, trained_calibrator_on_full_data).
    """
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n = len(y)
    scores = {
        "Temperature Scaling": np.zeros(n),
        "Isotonic Regression": np.zeros(n),
        "Beta Calibration":    np.zeros(n),
        "BBQ":                 np.zeros(n),
    }

    for train_idx, test_idx in kf.split(y_prob, y):
        X_tr, X_te = y_prob[train_idx], y_prob[test_idx]
        y_tr = y[train_idx]

        ts = TemperatureScaling().fit(X_tr, y_tr)
        scores["Temperature Scaling"][test_idx] = ts.predict(X_te)

        ir = IsotonicRegression(out_of_bounds='clip').fit(X_tr, y_tr)
        scores["Isotonic Regression"][test_idx] = ir.predict(X_te)

        bc = BetaCalibration(parameters="abm").fit(X_tr.reshape(-1, 1), y_tr)
        scores["Beta Calibration"][test_idx] = bc.predict(X_te.reshape(-1, 1))

        bbq = BBQCalibrator(max_bins=15).fit(X_tr, y_tr)
        scores["BBQ"][test_idx] = bbq.predict(X_te)

    combined = {name: compute_combined_score(y, probs) for name, probs in scores.items()}
    best_name = min(combined, key=combined.get)
    print(f"    Combined scores: { {k: round(v, 4) for k, v in combined.items()} }")
    print(f"    -> Winner: {best_name}")

    # Retrain the winner on the FULL calibration dataset
    if best_name == "Temperature Scaling":
        cal = TemperatureScaling().fit(y_prob, y)
        predictor = cal.predict
    elif best_name == "Isotonic Regression":
        cal = IsotonicRegression(out_of_bounds='clip').fit(y_prob, y)
        predictor = cal.predict
    elif best_name == "Beta Calibration":
        cal = BetaCalibration(parameters="abm").fit(y_prob.reshape(-1, 1), y)
        predictor = lambda p: cal.predict(np.array(p).reshape(-1, 1))
    else:  # BBQ
        cal = BBQCalibrator(max_bins=15).fit(y_prob, y)
        predictor = cal.predict

    return best_name, predictor


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # 1. Load ForecastBench calibration data
    print("Loading calibration dataset...")
    calib_data_path = os.path.join("..", "calibration", "data", "pivoted_predictions.csv")
    df = pd.read_csv(calib_data_path)

    models_to_eval = ['Llama', 'Nemotron', 'DeepSeek', 'Gemini', 'GptOss']
    calibrators = {}

    for model in models_to_eval:
        if model not in df.columns:
            continue
        model_df = df.dropna(subset=['actual', model])
        y = model_df['actual'].values
        y_prob = model_df[model].values / 100.0

        print(f"\n[{model}] — selecting best calibration method via 5-Fold CV...")
        best_name, predictor = select_best_calibrator(y, y_prob)
        calibrators[model] = {"name": best_name, "predictor": predictor}

    # 2. Apply Calibrators to all 265 JSON files (safely)
    forecast_dir = "forecasts"
    output_dir = "calibrated_forecasts"
    os.makedirs(output_dir, exist_ok=True)

    plot_data_raw  = {m: [] for m in models_to_eval}
    plot_data_cal  = {m: [] for m in models_to_eval}

    print(f"\nApplying calibration -> saving to '{output_dir}/'...")
    processed = 0
    for filename in os.listdir(forecast_dir):
        if not filename.endswith(".json"):
            continue
        model_name = None
        for key in calibrators:
            if filename.endswith(f"_{key}.json"):
                model_name = key
                break
        if not model_name:
            continue

        filepath = os.path.join(forecast_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = json.load(f)

            if 'probability' in content:
                raw_prob  = content['probability'] / 100.0
                cal_prob  = float(calibrators[model_name]["predictor"](np.array([raw_prob]))[0])
                cal_prob  = round(np.clip(cal_prob, 0.0, 1.0) * 100.0, 2)

                content['calibrated_probability'] = cal_prob
                content['calibration_method']     = calibrators[model_name]["name"]

                out_path = os.path.join(output_dir, filename)
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(content, f, indent=2)

                plot_data_raw[model_name].append(content['probability'])
                plot_data_cal[model_name].append(cal_prob)
                processed += 1

        except Exception as e:
            print(f"  [ERROR] {filename}: {e}")

    print(f"Done — {processed} files calibrated.")

    # 3. Plot Before / After distributions side-by-side
    fig, axes = plt.subplots(2, 5, figsize=(24, 9), sharey=False)
    for col, model in enumerate(models_to_eval):
        raw_s = pd.Series(plot_data_raw[model])
        cal_s = pd.Series(plot_data_cal[model])

        sns.histplot(raw_s, bins=15, kde=True, ax=axes[0, col],
                     color='steelblue', edgecolor='black')
        axes[0, col].set_title(f"{model}\n(Raw)", fontsize=11, fontweight='bold')
        axes[0, col].set_xlabel("Probability (%)")
        axes[0, col].set_xlim(0, 100)

        sns.histplot(cal_s, bins=15, kde=True, ax=axes[1, col],
                     color='darkorchid', edgecolor='black')
        best_name = calibrators[model]["name"]
        axes[1, col].set_title(f"{model}\n({best_name})", fontsize=10, fontweight='bold')
        axes[1, col].set_xlabel("Probability (%)")
        axes[1, col].set_xlim(0, 100)

    axes[0, 0].set_ylabel("Frequency (Raw)")
    axes[1, 0].set_ylabel("Frequency (Calibrated)")
    plt.tight_layout()

    out_file = 'calibrated_forecast_distributions.png'
    plt.savefig(out_file, dpi=300)
    print(f"\nSaved comparison plot to {out_file}")

    # 4. Print final selection table
    print("\n" + "=" * 50)
    print("   CALIBRATION METHOD APPLIED PER LLM")
    print("=" * 50)
    for model in models_to_eval:
        if model in calibrators:
            print(f"  {model:<12} -> {calibrators[model]['name']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
