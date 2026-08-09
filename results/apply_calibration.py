import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from sklearn.isotonic import IsotonicRegression
from betacal import BetaCalibration

def main():
    # 1. Train the Optimal Calibrators
    print("Training calibration models on ForecastBench dataset...")
    calib_data_path = os.path.join("..", "calibration", "data", "pivoted_predictions.csv")
    df = pd.read_csv(calib_data_path)
    
    calibrators = {}
    models_to_eval = ['Llama', 'Nemotron', 'DeepSeek', 'Gemini', 'GptOss']
    
    for model in models_to_eval:
        if model not in df.columns: continue
        model_df = df.dropna(subset=['actual', model])
        y = model_df['actual'].values
        y_prob = model_df[model].values / 100.0
        
        if model in ['Llama', 'Gemini']:
            # Use Isotonic Regression
            cal = IsotonicRegression(out_of_bounds='clip')
            cal.fit(y_prob, y)
            calibrators[model] = {'type': 'iso', 'model': cal}
        else:
            # Use Beta Calibration
            cal = BetaCalibration(parameters="abm")
            cal.fit(y_prob.reshape(-1, 1), y)
            calibrators[model] = {'type': 'beta', 'model': cal}
            
    print("Calibration models trained successfully.")
            
    # 2. Apply Calibrators to the 265 JSON Forecast Files (Safely)
    forecast_dir = "forecasts"
    output_dir = "calibrated_forecasts"
    os.makedirs(output_dir, exist_ok=True)
    
    # Store calibrated probabilities for plotting
    plot_data = {'Llama': [], 'Nemotron': [], 'DeepSeek': [], 'Gemini': [], 'GptOss': []}
    
    print(f"Applying calibration and saving to {output_dir}/...")
    
    for filename in os.listdir(forecast_dir):
        if not filename.endswith(".json"): continue
        
        model_name = None
        for key in calibrators.keys():
            if filename.endswith(f"_{key}.json"):
                model_name = key
                break
                
        if not model_name: continue
        
        filepath = os.path.join(forecast_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = json.load(f)
                
            if 'probability' in content:
                raw_prob = content['probability'] / 100.0
                
                cal_info = calibrators[model_name]
                if cal_info['type'] == 'iso':
                    cal_prob = float(cal_info['model'].predict([raw_prob])[0])
                else:
                    cal_prob = float(cal_info['model'].predict(np.array([[raw_prob]]))[0])
                    
                cal_prob_percent = round(cal_prob * 100.0, 2)
                content['calibrated_probability'] = cal_prob_percent
                plot_data[model_name].append(cal_prob_percent)
                
                # Save to new safe directory
                out_filepath = os.path.join(output_dir, filename)
                with open(out_filepath, 'w', encoding='utf-8') as f:
                    json.dump(content, f, indent=2)
                    
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    print("Calibration applied to all files successfully.")

    # 3. Plot the New Calibrated Distributions
    print("Plotting the new calibrated distributions...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, model in enumerate(plot_data.keys()):
        probs = pd.Series(plot_data[model])
        if len(probs) == 0: continue
            
        sns.histplot(probs, bins=15, kde=True, ax=axes[i], color='darkorchid', edgecolor='black')
        
        mean_val = probs.mean()
        median_val = probs.median()
        axes[i].axvline(mean_val, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean: {mean_val:.1f}%')
        axes[i].axvline(median_val, color='orange', linestyle='dotted', linewidth=1.5, label=f'Median: {median_val:.1f}%')
        
        axes[i].set_title(f'{model} Calibrated (n={len(probs)} Jobs)', fontsize=14, fontweight='bold')
        axes[i].set_xlabel('Calibrated Probability (%)')
        axes[i].set_ylabel('Frequency')
        axes[i].set_xlim(0, 100)
        axes[i].legend()

    fig.delaxes(axes[5])
    plt.tight_layout()
    out_file = 'calibrated_forecast_distributions.png'
    plt.savefig(out_file, dpi=300)
    print(f"Saved calibrated distribution plot to {out_file}")

if __name__ == "__main__":
    main()
