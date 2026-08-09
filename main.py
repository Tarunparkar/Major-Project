import json
from forecasting.models.gemini import Gemini
from forecasting.runner import ForecastRunner


def main():
    # 1. Setup the model (Gemini)
    model = Gemini()

    
    # 2. Setup the runner
    runner = ForecastRunner(model)
    
    # 3. Define the inputs
    industry = "IT-Software / Software Services"
    employment_summary = {
        "industry": "IT-Software / Software Services",
        "historical_trend": "Increasing",
        "growth_rate": "18.5%",
        "latest_jobs": 3462,
        "average_jobs": 3680,
        "job_volatility": "Medium",
        "observation_period": "Mar-2022 to Mar-2026"
    }
    evidence = [
        "A recent study shows a 25% increase in AI tools adoption across software firms in India.",
        "Demand for manual QA testing has dropped by 10%, while demand for automation engineering has risen by 30%."
    ]
    
    sources = [
        {"document": "ai_adoption_report_2025.pdf", "page": 12},
        {"document": "tech_employment_trends.pdf", "page": 4}
    ]
    
    # 4. Run the forecast
    print(f"Running forecast with {model.__class__.__name__}...")
    result = runner.run_forecast(industry, employment_summary, evidence, sources)
    
    # 5. Output the result
    print("Forecast Result:")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
