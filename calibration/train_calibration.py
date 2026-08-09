import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from scipy.optimize import minimize
from scipy.special import expit, logit
from betacal import BetaCalibration
import sys
import os

# Add calibration package root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.bbq import BBQCalibrator

# --- Helper Functions ---
def compute_ece(y_true, y_prob, n_bins=10):
    """Computes Expected Calibration Error (ECE)"""
    bins = np.linspace(0., 1., n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    
    ece = 0.0
    for i in range(n_bins):
        bin_idx = (binids == i)
        if np.sum(bin_idx) > 0:
            bin_true_prob = np.mean(y_true[bin_idx])
            bin_pred_prob = np.mean(y_prob[bin_idx])
            bin_weight = np.sum(bin_idx) / len(y_prob)
            ece += bin_weight * np.abs(bin_true_prob - bin_pred_prob)
    return ece

def evaluate_calibration(y_true, y_prob, model_name):
    """Computes and prints evaluation metrics"""
    ece = compute_ece(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    # Clip probabilities to prevent log(0)
    y_prob_clipped = np.clip(y_prob, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_prob_clipped)
    
    print(f"--- {model_name} ---")
    print(f"ECE:         {ece:.4f}")
    print(f"Brier Score: {brier:.4f}")
    print(f"Log Loss:    {ll:.4f}\n")
    return ece, brier, ll

# Temperature Scaling Class
class TemperatureScaling:
    def __init__(self):
        self.temperature = 1.0
        
    def fit(self, y_prob, y_true):
        # Convert probabilities back to logits
        # Clip to avoid infinity
        y_prob_clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)
        logits = logit(y_prob_clipped)
        
        # Optimization objective: minimize log loss
        def objective(t):
            calibrated_probs = expit(logits / t[0])
            return log_loss(y_true, calibrated_probs)
            
        res = minimize(objective, [1.0], bounds=[(0.01, 10.0)])
        self.temperature = res.x[0]
        return self
        
    def predict_proba(self, y_prob):
        y_prob_clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)
        logits = logit(y_prob_clipped)
        return expit(logits / self.temperature)

def main():
    # 1. Load Data
    data_path = os.path.join("data", "pivoted_predictions.csv")
    df = pd.read_csv(data_path)
    
    models_to_eval = ['Llama', 'Nemotron', 'DeepSeek', 'Gemini', 'GptOss']

    # Track best methods for summary table
    best_methods_summary = {}
    
    for model in models_to_eval:
        if model not in df.columns:
            continue
            
        print(f"\n**************** {model.upper()} ****************")
        
        # Filter out missing predictions and missing actuals
        model_df = df.dropna(subset=['actual', model])
        
        # Extract Actual and Probability
        # Note: AI predictions are [0, 100], we need [0, 1]
        y = model_df['actual'].values
        y_prob = model_df[model].values / 100.0
        
        print(f"Total valid samples: {len(y)}")
        
        # 2. Initialize Arrays for CV Predictions
        cv_prob_uncalib = np.zeros_like(y_prob)
        cv_prob_temp    = np.zeros_like(y_prob)
        cv_prob_iso     = np.zeros_like(y_prob)
        cv_prob_beta    = np.zeros_like(y_prob)
        cv_prob_bbq     = np.zeros_like(y_prob)
        
        # 3. K-Fold Cross Validation
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(y_prob, y)):
            X_train, X_test = y_prob[train_idx], y_prob[test_idx]
            y_train = y[train_idx]
            
            # Uncalibrated baseline
            cv_prob_uncalib[test_idx] = X_test
            
            # A. Temperature Scaling
            temp_scaler = TemperatureScaling()
            temp_scaler.fit(X_train, y_train)
            cv_prob_temp[test_idx] = temp_scaler.predict_proba(X_test)
            
            # B. Isotonic Regression
            iso_reg = IsotonicRegression(out_of_bounds='clip')
            iso_reg.fit(X_train, y_train)
            cv_prob_iso[test_idx] = iso_reg.predict(X_test)
            
            # C. Beta Calibration
            beta_cal = BetaCalibration(parameters="abm")
            beta_cal.fit(X_train.reshape(-1, 1), y_train)
            cv_prob_beta[test_idx] = beta_cal.predict(X_test.reshape(-1, 1))
            
            # D. BBQ Calibration (Bayesian Binning into Quantiles)
            bbq_cal = BBQCalibrator(max_bins=15)
            bbq_cal.fit(X_train, y_train)
            cv_prob_bbq[test_idx] = bbq_cal.predict(X_test)
            
        # 4. Evaluate All Methods on Entire Dataset (Out-of-Fold)
        print("================ EVALUATION (5-FOLD CV) ================")
        ece_raw,  bs_raw,  ll_raw  = evaluate_calibration(y, cv_prob_uncalib, f"Uncalibrated ({model} Raw)")
        ece_temp, bs_temp, ll_temp = evaluate_calibration(y, cv_prob_temp,    "Temperature Scaling")
        ece_iso,  bs_iso,  ll_iso  = evaluate_calibration(y, cv_prob_iso,     "Isotonic Regression")
        ece_beta, bs_beta, ll_beta = evaluate_calibration(y, cv_prob_beta,    "Beta Calibration")
        ece_bbq,  bs_bbq,  ll_bbq  = evaluate_calibration(y, cv_prob_bbq,     "BBQ")

        # 5. Determine Best Method (combined score: ECE + Brier + LogLoss)
        method_scores = {
            "Temperature Scaling": ece_temp + bs_temp + ll_temp,
            "Isotonic Regression": ece_iso  + bs_iso  + ll_iso,
            "Beta Calibration":    ece_beta + bs_beta + ll_beta,
            "BBQ":                 ece_bbq  + bs_bbq  + ll_bbq,
        }
        best_method = min(method_scores, key=method_scores.get)
        best_methods_summary[model] = {
            "method": best_method,
            "ECE":    {"Temperature Scaling": ece_temp, "Isotonic Regression": ece_iso,
                       "Beta Calibration": ece_beta, "BBQ": ece_bbq}[best_method],
            "Brier":  {"Temperature Scaling": bs_temp,  "Isotonic Regression": bs_iso,
                       "Beta Calibration": bs_beta,  "BBQ": bs_bbq}[best_method],
            "LogLoss":{"Temperature Scaling": ll_temp,  "Isotonic Regression": ll_iso,
                       "Beta Calibration": ll_beta,  "BBQ": ll_bbq}[best_method],
        }
        
        # 6. Generate Reliability Diagram (5 lines now)
        plt.figure(figsize=(10, 8))
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        
        n_bins = 5
        cal_models = [
            ("Uncalibrated",        cv_prob_uncalib, "steelblue"),
            ("Temperature Scaling", cv_prob_temp,    "darkorange"),
            ("Isotonic Regression", cv_prob_iso,     "green"),
            ("Beta Calibration",    cv_prob_beta,    "red"),
            ("BBQ",                 cv_prob_bbq,     "purple"),
        ]
        
        for name, probs, color in cal_models:
            prob_true, prob_pred = calibration_curve(y, probs, n_bins=n_bins)
            plt.plot(prob_pred, prob_true, "s-", label=name, color=color)
            
        plt.ylabel("Fraction of positives")
        plt.xlabel("Mean predicted value")
        plt.title(f"Reliability Diagram (5-Fold CV) - {model}")
        plt.legend(loc="lower right")
        
        diagram_filename = f"reliability_diagram_{model.lower()}.png"
        plt.savefig(diagram_filename, dpi=300)
        plt.close()
        print(f"Reliability diagram saved to {diagram_filename}\n")

    # 7. Print Best Method Summary Table
    print("\n" + "=" * 60)
    print("          BEST METHOD SUMMARY (per LLM)")
    print("=" * 60)
    print(f"{'Model':<12} {'Best Method':<22} {'ECE':>7} {'Brier':>7} {'LogLoss':>9}")
    print("-" * 60)
    for model, info in best_methods_summary.items():
        print(f"{model:<12} {info['method']:<22} {info['ECE']:>7.4f} {info['Brier']:>7.4f} {info['LogLoss']:>9.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
