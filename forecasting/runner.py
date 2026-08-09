from typing import Dict, Any, List
from .models.base import BaseModel
from prompts.builder import PromptBuilder
import datetime

class ForecastRunner:
    def __init__(self, model: BaseModel):
        self.model = model
        self.prompt_builder = PromptBuilder()

    def run_forecast(self, industry: str, employment_summary: Dict[str, Any], evidence: List[str], sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Runs the forecasting process using the provided model.
        """
        prompt = self.prompt_builder.build_prompt(industry, employment_summary, evidence)
        result = self.model.forecast(prompt)
        
        # Inject sources deterministically
        if "error" not in result:
            result["sources"] = sources
            
            # Inject metadata
            result["model"] = getattr(self.model, "model_name", self.model.__class__.__name__)
            result["temperature"] = getattr(self.model, "temperature", 0.0)
            result["timestamp"] = datetime.datetime.utcnow().isoformat() + "Z"
            
        return result
