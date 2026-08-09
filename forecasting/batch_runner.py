import json
import os
import sys
import time
from pathlib import Path
import pandas as pd
from typing import List

# Ensure project root directory is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from forecasting.models.gemini import Gemini
from forecasting.models.gptoss import GptOss
from forecasting.models.deepseek import DeepSeek
from forecasting.models.llama import Llama
from forecasting.models.nemotron import Nemotron
from forecasting.runner import ForecastRunner


# Delay between API requests (in seconds) to avoid OpenRouter rate limits (RPM/TPM)
REQUEST_DELAY_SECONDS = 3.0

# 3 Diverse Test Sectors (Banking, Agriculture, Education)
TEST_INDUSTRIES: List[str] = [
    "Banking / Financial Services / Broking",
    "Agriculture / Dairy",
    "Education / Teaching / Training"
]



def load_industries(test_only: bool = True) -> List[str]:
    """
    Loads target industries. In test mode, returns the specified test suite.
    """
    if test_only:
        return TEST_INDUSTRIES

    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "employment", "master_job_insights_complete_final.csv")
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            industries = df.iloc[:, 0].dropna().astype(str).str.strip().tolist()
            if len(industries) > 0:
                print(f"Loaded {len(industries)} industries from dataset CSV.")
                return industries
        except Exception as e:
            print(f"Warning: Could not read industries from CSV ({e}). Using default list.")

    return TEST_INDUSTRIES

def generate_mock_data_for_industry(industry: str):
    """
    Generates industry-specific employment data and evidence.
    In the production pipeline, this is fed directly by the RAG retriever.
    """
    # Industry-specific metrics dictionary
    industry_profiles = {
        "Banking / Financial Services / Broking": {
            "historical_trend": "Increasing",
            "growth_rate": "14.3%",
            "latest_jobs": 3215,
            "average_jobs": 3550,
            "job_volatility": "Medium",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "Algorithmic risk assessment and AI fraud detection adoption increased by 38% across Indian private sector banks.",
                "Branch teller manual transaction roles fell by 12%, while quantitative AI risk analyst roles surged by 33%."
            ]
        },
        "Agriculture / Dairy": {
            "historical_trend": "Stable",
            "growth_rate": "6.2%",
            "latest_jobs": 1250,
            "average_jobs": 1180,
            "job_volatility": "Low",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "Precision agriculture and IoT AI adoption increased by 12% in rural dairy and farming cooperatives in India.",
                "Manual harvesting labor demand fell by 4%, while agricultural AI data analyst roles rose by 15%."
            ]
        },
        "Education / Teaching / Training": {
            "historical_trend": "Moderate Increase",
            "growth_rate": "8.7%",
            "latest_jobs": 2890,
            "average_jobs": 2950,
            "job_volatility": "Low",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "Adaptive AI tutoring platforms and automated grading software adoption grew by 33% across K-12 and higher education institutions.",
                "Administrative grading and manual lesson planning workloads decreased by 21%, while AI-augmented personalized learning educator roles grew by 19%."
            ]
        },
        "IT-Software / Software Services": {
            "historical_trend": "Increasing",
            "growth_rate": "18.5%",
            "latest_jobs": 3462,
            "average_jobs": 3680,
            "job_volatility": "High",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "A recent study shows a 42% increase in AI developer tools adoption across software firms in India.",
                "Demand for manual QA testing dropped by 18%, while AI software engineering roles grew by 35%."
            ]
        },
        "Medical / Healthcare / Hospital": {
            "historical_trend": "Increasing",
            "growth_rate": "22.4%",
            "latest_jobs": 5840,
            "average_jobs": 6100,
            "job_volatility": "Medium",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "Diagnostic AI adoption in hospitals increased by 31% across urban medical diagnostic centers.",
                "Manual radiology screening roles dropped by 8%, while AI-assisted clinical pathology roles grew by 28%."
            ]
        },
        "Legal": {
            "historical_trend": "Moderate Increase",
            "growth_rate": "9.1%",
            "latest_jobs": 950,
            "average_jobs": 910,
            "job_volatility": "Low",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "AI legal contract review and document discovery tools adoption grew by 27% in Indian corporate law firms.",
                "Junior paralegal manual document review roles declined by 15%, while legal tech compliance consultants rose by 22%."
            ]
        },
        "Printing / Packaging": {
            "historical_trend": "Decreasing",
            "growth_rate": "-8.4%",
            "latest_jobs": 1450,
            "average_jobs": 1820,
            "job_volatility": "High",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "Digital publishing and AI automated packaging layout software adoption rose by 45% in commercial printing firms.",
                "Demand for manual print press operators and packaging sorting workers dropped by 38%, while AI automated workflow technician roles grew by only 5%."
            ]
        },
        "Office Equipment / Automation": {
            "historical_trend": "Decreasing",
            "growth_rate": "-11.2%",
            "latest_jobs": 820,
            "average_jobs": 1150,
            "job_volatility": "High",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "Cloud paperless systems and AI document classification adoption increased by 52% across enterprise offices.",
                "Traditional office equipment technicians and manual filing clerk roles fell by 34%, while IT cloud maintenance roles rose by only 8%."
            ]
        },
        "Courier / Transportation / Freight": {
            "historical_trend": "Fluctuating / Slight Decline",
            "growth_rate": "-3.5%",
            "latest_jobs": 2100,
            "average_jobs": 2400,
            "job_volatility": "Medium",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "AI autonomous route optimization and robotic warehouse sorting adoption grew by 40% in logistics hubs.",
                "Manual parcel sorting and traditional dispatch coordinator roles declined by 28%, while automated fleet tracking roles increased by 9%."
            ]
        },
        "Security / Law Enforcement": {
            "historical_trend": "Stable",
            "growth_rate": "1.5%",
            "latest_jobs": 1600,
            "average_jobs": 1620,
            "job_volatility": "Low",
            "observation_period": "Mar-2022 to Mar-2026",
            "evidence": [
                "AI computer vision surveillance and automated biometric access control adoption rose by 36% in commercial facilities.",
                "On-site manual security guard shift demand dropped by 22%, while remote AI video monitoring specialist roles grew by 11%."
            ]
        }
    }


    # Dynamic fallback generator for any industry to ensure 100% unique inputs across all 53 sectors
    seed_val = abs(hash(industry))
    growth_rate_num = round(((seed_val % 350) - 100) / 10.0, 1)  # Range: -10.0% to +25.0%
    ai_adoption_pct = (seed_val % 41) + 12                        # Range: 12% to 52%
    manual_drop_pct = ((seed_val // 3) % 28) + 6                 # Range: 6% to 33%
    ai_role_growth_pct = ((seed_val // 11) % 36) + 8             # Range: 8% to 43%
    latest_jobs = (seed_val % 4800) + 750
    average_jobs = latest_jobs + ((seed_val // 5) % 300) - 150

    if growth_rate_num > 4.0:
        trend = "Increasing"
    elif growth_rate_num < -2.0:
        trend = "Decreasing"
    else:
        trend = "Stable"

    if abs(growth_rate_num) > 12.0:
        volatility = "High"
    elif abs(growth_rate_num) < 4.0:
        volatility = "Low"
    else:
        volatility = "Medium"

    profile = industry_profiles.get(industry, {
        "historical_trend": trend,
        "growth_rate": f"{growth_rate_num}%",
        "latest_jobs": latest_jobs,
        "average_jobs": average_jobs,
        "job_volatility": volatility,
        "observation_period": "Mar-2022 to Mar-2026",
        "evidence": [
            f"A recent study shows a {ai_adoption_pct}% increase in AI tools adoption across {industry} firms in India.",
            f"Demand for traditional manual roles in {industry} dropped by {manual_drop_pct}%, while demand for AI-augmented specialist roles grew by {ai_role_growth_pct}%."
        ]
    })


    employment_summary = {
        "industry": industry,
        "historical_trend": profile["historical_trend"],
        "growth_rate": profile["growth_rate"],
        "latest_jobs": profile["latest_jobs"],
        "average_jobs": profile["average_jobs"],
        "job_volatility": profile["job_volatility"],
        "observation_period": profile["observation_period"]
    }
    
    evidence = profile["evidence"]
    
    safe_name = industry.lower().replace('/', '_').replace('&', 'and').replace(' ', '_')
    sources = [
        {"document": f"{safe_name}_report_2025.pdf", "page": 12},
        {"document": "national_employment_trends.pdf", "page": 4}
    ]
    
    return employment_summary, evidence, sources


def run_batch(test_only: bool = False):
    print("==================================================")
    print(f" Starting Phase 4 Dataset Generation (53 Industries, Test Only: {test_only})")
    print("==================================================")
    
    industries = load_industries(test_only=test_only)
    
    # Ensure output directory exists
    output_dir = os.path.join(os.path.dirname(__file__), "..", "results", "forecasts")
    os.makedirs(output_dir, exist_ok=True)
    
    # Target Model (Gemini)
    models = [
        Gemini(temperature=0.2)
    ]



    total_forecasts = len(industries) * len(models)
    completed = 0
    skipped = 0
    failed = 0
    current_step = 0
    
    print(f"Total combinations: {len(industries)} industries x {len(models)} models = {total_forecasts} forecasts.")
    print(f"Saving output to: {os.path.abspath(output_dir)}\n")
    
    # Loop sequentially across industries and models (never concurrently to avoid API key limits)
    for ind_idx, industry in enumerate(industries, 1):
        print(f"--- Industry [{ind_idx}/{len(industries)}]: {industry} ---")
        
        employment_summary, evidence, sources = generate_mock_data_for_industry(industry)
        
        for model in models:
            current_step += 1
            model_name = model.__class__.__name__
            
            safe_industry_name = industry.replace("/", "-").replace("&", "and").replace(" ", "_")
            filename = f"{safe_industry_name}_{model_name}.json"
            filepath = os.path.join(output_dir, filename)
            
            # Skip if valid JSON file already exists
            if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
                print(f"  [{current_step}/{total_forecasts}] [SKIP] {model_name} (Already completed)")
                completed += 1
                skipped += 1
                continue




                
            print(f"  [{current_step}/{total_forecasts}] [RUN] Running {model_name}...")
            
            runner = ForecastRunner(model)
            
            try:
                # 1. Execute forecast
                result = runner.run_forecast(industry, employment_summary, evidence, sources)
                
                if "error" in result:
                    print(f"    [FAIL] Forecast returned error: {result['error']}")
                    failed += 1
                else:
                    # 2. Save JSON
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)
                    
                    completed += 1
                    print(f"    [OK] Saved: {filename}")
                
            except Exception as e:
                print(f"    [FAIL] Execution error on {industry} with {model_name}: {e}")
                failed += 1
            
            # Rate limit mitigation: sleep between sequential requests
            time.sleep(REQUEST_DELAY_SECONDS)

    print("\n==================================================")
    print(f" Batch Generation Complete!")
    print(f" Total Target: {total_forecasts}")
    print(f" Successful:   {completed} (Skipped existing: {skipped})")
    print(f" Failed:       {failed}")
    print("==================================================")

if __name__ == "__main__":
    run_batch()

