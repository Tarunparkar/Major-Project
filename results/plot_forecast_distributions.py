import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def main():
    forecast_dir = r"d:\Final Year BE Project\AI_Employment_Forecasting\results\forecasts"
    
    # Store probabilities
    data = {'Llama': [], 'Nemotron': [], 'DeepSeek': [], 'Gemini': [], 'GptOss': []}
    
    for filename in os.listdir(forecast_dir):
        if not filename.endswith(".json"): continue
        
        # Determine which model this file belongs to
        model_name = None
        for key in data.keys():
            if filename.endswith(f"_{key}.json"):
                model_name = key
                break
                
        if not model_name: continue
        
        filepath = os.path.join(forecast_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = json.load(f)
                if 'probability' in content:
                    data[model_name].append(content['probability'])
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            
    # Setup plotting grid (2 rows, 3 columns)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, model in enumerate(data.keys()):
        probs = pd.Series(data[model])
        
        if len(probs) == 0:
            continue
            
        # Plot distribution
        sns.histplot(probs, bins=15, kde=True, ax=axes[i], color='mediumseagreen', edgecolor='black')
        
        # Add mean and median lines for extra insight
        mean_val = probs.mean()
        median_val = probs.median()
        axes[i].axvline(mean_val, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean: {mean_val:.1f}%')
        axes[i].axvline(median_val, color='orange', linestyle='dotted', linewidth=1.5, label=f'Median: {median_val:.1f}%')
        
        axes[i].set_title(f'{model} (n={len(probs)} Jobs)', fontsize=14, fontweight='bold')
        axes[i].set_xlabel('Predicted Probability (%)')
        axes[i].set_ylabel('Frequency')
        axes[i].set_xlim(0, 100)
        axes[i].legend()

    # Remove the empty 6th subplot
    fig.delaxes(axes[5])

    plt.tight_layout()
    out_file = 'forecast_probability_distributions.png'
    plt.savefig(out_file, dpi=300)
    print(f"Saved distribution plot to {out_file}")

if __name__ == "__main__":
    main()
