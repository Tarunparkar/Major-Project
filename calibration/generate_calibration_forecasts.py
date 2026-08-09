import os
import sys
import json
import csv
import time
from pathlib import Path
from dotenv import load_dotenv

# Ensure project root is in sys.path so we can import forecasting.models
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from forecasting.models.gemini import Gemini
from forecasting.models.gptoss import GptOss
from forecasting.models.deepseek import DeepSeek
from forecasting.models.llama import Llama
from forecasting.models.nemotron import Nemotron

def main():
    data_dir = Path(__file__).parent / "data"
    input_csv = data_dir / "forecastbench.csv"
    output_csv = data_dir / "raw_predictions.csv"
    prompt_file = Path(__file__).parent / "prompts" / "calibration_prompt.txt"
    
    if not input_csv.exists():
        print(f"Input file {input_csv} not found.")
        return
        
    if not prompt_file.exists():
        print(f"Prompt file {prompt_file} not found.")
        return
        
    with open(prompt_file, 'r', encoding='utf-8') as f:
        prompt_template = f.read()

    # Read all questions
    questions = []
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(row)
            
    print(f"Loaded {len(questions)} questions from {input_csv}.")
    
    # Separate by answer
    ones = [q for q in questions if str(q.get("answer")) == "1"]
    zeros = [q for q in questions if str(q.get("answer")) == "0"]
    
    # Maximize 1s, and fill the rest of the 250 with 0s
    questions_to_run = ones + zeros[:(250 - len(ones))]
    
    print(f"Running on {len(questions_to_run)} questions (1s: {len(ones)}, 0s: {len(questions_to_run) - len(ones)}).")
    
    # Run Gemini and GptOss to finish their missing questions
    models = [
        Nemotron(temperature=0.0)
    ]
    
    # Expected columns by user
    fieldnames = ["id", "question", "actual", "model", "probability", "confidence", "reasoning", "raw_response"]
    
    processed_pairs = set()
    if output_csv.exists():
        with open(output_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_pairs.add((row.get("id"), row.get("model")))
    else:
        # If the file doesn't exist, write headers
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    for model in models:
        model_name = model.__class__.__name__
        print(f"\n=== Processing all questions for {model_name} ===")
        
        for i, q in enumerate(questions_to_run, 1):
            q_id = q.get("id")
            q_text = q.get("question")
            q_bg = q.get("background")
            actual = q.get("answer")
            
            if (q_id, model_name) in processed_pairs:
                print(f"  Skipping Question [{i}/{len(questions_to_run)}] (already processed for {model_name})...")
                continue
                
            print(f"\n--- Question [{i}/{len(questions_to_run)}] ID: {q_id} ---")
            
            filled_prompt = prompt_template.replace("{question}", str(q_text)).replace("{background}", str(q_bg))
            
            print(f"  Querying {model_name}...")
            
            # Brief rate limiting delay
            time.sleep(2.0)
            
            prob = None
            conf = None
            reasoning = None
            raw_resp = ""
            
            try:
                result_json = model.forecast(filled_prompt)
                
                if "error" in result_json:
                    print(f"    [FAIL] {model_name} returned error: {result_json['error']}")
                    raw_resp = json.dumps(result_json)
                else:
                    # Normalize [0, 1] scale to [0, 100] scale
                    for key in ["probability", "confidence"]:
                        val = result_json.get(key)
                        if val is not None:
                            try:
                                num_val = float(val)
                                if 0.0 <= num_val <= 1.0:
                                    result_json[key] = num_val * 100
                            except (ValueError, TypeError):
                                pass
                                
                    prob = result_json.get("probability")
                    conf = result_json.get("confidence")
                    reasoning_list = result_json.get("reasoning", [])
                    reasoning = "\n".join(reasoning_list) if isinstance(reasoning_list, list) else str(reasoning_list)
                    raw_resp = json.dumps(result_json)
                    print(f"    [OK] Prob: {prob}, Conf: {conf}")
                
            except Exception as e:
                print(f"    [FAIL] Exception during {model_name} execution: {e}")
                raw_resp = f"Exception: {str(e)}"
                
            # Save incrementally only if we got a valid probability
            if prob is not None:
                row_data = {
                    "id": q_id,
                    "question": q_text,
                    "actual": actual,
                    "model": model_name,
                    "probability": prob,
                    "confidence": conf,
                    "reasoning": reasoning,
                    "raw_response": raw_resp
                }
                
                with open(output_csv, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writerow(row_data)
            else:
                print(f"    [SKIP] Not saving to CSV because probability is None (will retry later).")

    print(f"\nCompleted {len(questions_to_run)} questions. Results appended to {output_csv}.")

if __name__ == "__main__":
    main()
