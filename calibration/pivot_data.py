import csv
from pathlib import Path

def pivot_predictions():
    data_dir = Path(r"d:\Final Year BE Project\AI_Employment_Forecasting\calibration\data")
    input_file = data_dir / "raw_predictions.csv"
    output_file = data_dir / "pivoted_predictions.csv"
    
    models = ["Gemini", "GptOss", "DeepSeek", "Llama", "Nemotron"]
    data = {}
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            q_id = row['id']
            if q_id not in data:
                data[q_id] = {
                    'id': q_id,
                    'actual': row['actual']
                }
            
            data[q_id][row['model']] = row['probability']
            
    fieldnames = ['id', 'actual'] + models
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for q_id, row_data in data.items():
            writer.writerow(row_data)
            
    print(f"Data successfully pivoted and saved to {output_file.name}")

if __name__ == '__main__':
    pivot_predictions()
