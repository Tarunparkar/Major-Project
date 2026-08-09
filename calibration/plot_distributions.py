import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    # Load data
    data_path = os.path.join("data", "pivoted_predictions.csv")
    df = pd.read_csv(data_path)

    models = ['Llama', 'Nemotron', 'DeepSeek', 'Gemini', 'GptOss']

    # Setup plotting grid (2 rows, 3 columns)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, model in enumerate(models):
        if model in df.columns:
            # Extract valid predictions (drop NaNs)
            probs = df[model].dropna()
            
            # Plot distribution
            sns.histplot(probs, bins=20, kde=True, ax=axes[i], color='steelblue', edgecolor='black')
            
            # Add mean and median lines for extra insight
            mean_val = probs.mean()
            median_val = probs.median()
            axes[i].axvline(mean_val, color='red', linestyle='dashed', linewidth=1.5, label=f'Mean: {mean_val:.1f}%')
            axes[i].axvline(median_val, color='orange', linestyle='dotted', linewidth=1.5, label=f'Median: {median_val:.1f}%')
            
            axes[i].set_title(f'{model} Probability Distribution', fontsize=14, fontweight='bold')
            axes[i].set_xlabel('Predicted Probability (%)')
            axes[i].set_ylabel('Frequency')
            axes[i].set_xlim(0, 100)
            axes[i].legend()

    # Remove the empty 6th subplot
    fig.delaxes(axes[5])

    plt.tight_layout()
    out_file = 'probability_distributions.png'
    plt.savefig(out_file, dpi=300)
    print(f"Saved distribution plot to {out_file}")

if __name__ == "__main__":
    main()
