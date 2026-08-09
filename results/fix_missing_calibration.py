"""
Quick fix script: calibrate the one missing file —
    Semiconductors_-_Electronics_DeepSeek.json
using the BBQ calibrator trained on the full ForecastBench dataset.
"""
import os, json, sys, numpy as np, pandas as pd

calibration_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calibration")
sys.path.insert(0, calibration_dir)
from models.bbq import BBQCalibrator

# Train BBQ on full DeepSeek calibration data
calib_path = os.path.join("..", "calibration", "data", "pivoted_predictions.csv")
df = pd.read_csv(calib_path).dropna(subset=['actual', 'DeepSeek'])
y      = df['actual'].values
y_prob = df['DeepSeek'].values / 100.0

bbq = BBQCalibrator(max_bins=15)
bbq.fit(y_prob, y)
print("BBQ trained on DeepSeek calibration data.")

# Calibrate the missing file
src = os.path.join("forecasts", "Semiconductors_-_Electronics_DeepSeek.json")
dst = os.path.join("calibrated_forecasts", "Semiconductors_-_Electronics_DeepSeek.json")

with open(src, 'r', encoding='utf-8') as f:
    content = json.load(f)

raw_prob = content['probability'] / 100.0
cal_prob = float(bbq.predict(np.array([raw_prob]))[0])
cal_prob_pct = round(np.clip(cal_prob, 0.0, 1.0) * 100.0, 2)

content['calibrated_probability'] = cal_prob_pct
content['calibration_method']     = "BBQ"

with open(dst, 'w', encoding='utf-8') as f:
    json.dump(content, f, indent=2)

print(f"Calibrated:  raw={content['probability']}%  ->  calibrated={cal_prob_pct}%")
print(f"Saved to:    {dst}")

# Verify count
n = len([x for x in os.listdir("calibrated_forecasts") if x.endswith(".json")])
print(f"Total calibrated forecasts: {n} / 265")
