import os
import json
import glob
import csv
from pathlib import Path

def main():
    base_dir = Path("forecastbench-datasets/datasets")
    question_files = glob.glob(str(base_dir / "question_sets" / "*.json"))
    resolution_files = glob.glob(str(base_dir / "resolution_sets" / "*.json"))
    
    print(f"Found {len(question_files)} question files and {len(resolution_files)} resolution files.")
    
    # Map id -> question data
    questions = {}
    
    for qf in question_files:
        with open(qf, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                for q in data.get('questions', []):
                    # Only grab those with a clear question string
                    if 'id' in q and 'question' in q:
                        questions[q['id']] = {
                            'id': q['id'],
                            'question': q['question'],
                            'background': q.get('background', ''),
                            'source': q.get('source', 'ForecastBench')
                        }
            except Exception as e:
                pass
                
    print(f"Loaded {len(questions)} unique questions.")
    
    resolved_count = 0
    binary_resolved = []
    
    for rf in resolution_files:
        with open(rf, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                for r in data.get('resolutions', []):
                    q_id = r.get('id')
                    if q_id in questions and r.get('resolved') == True:
                        res_val = r.get('resolved_to')
                        if res_val in [0, 1, 0.0, 1.0]:
                            q_data = questions[q_id]
                            # Make sure we don't add duplicates
                            if 'answer' not in q_data:
                                q_data['answer'] = int(res_val)
                                binary_resolved.append(q_data)
            except Exception as e:
                pass
                
    print(f"Found {len(binary_resolved)} resolved binary questions.")
    
    # We want exactly 429 questions as per user request (or all of them if less)
    target_count = min(429, len(binary_resolved))
    subset = binary_resolved[:target_count]
    
    out_dir = Path("calibration/data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "forecastbench.csv"
    
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'question', 'background', 'answer', 'source'])
        writer.writeheader()
        writer.writerows(subset)
        
    print(f"Saved {len(subset)} questions to {out_csv}")

if __name__ == "__main__":
    main()
