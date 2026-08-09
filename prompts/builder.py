import json
from typing import Dict, Any, List

class PromptBuilder:
    def __init__(self):
        self.system_prompt = """You are an expert AI forecasting analyst.
Your task is: Based only on the provided employment trends and retrieved evidence, predict the net impact of AI on employment demand for professionals in the specified industry in India by 2030.

Please follow this step-by-step analytical sequence before generating your JSON forecast:
Step 1: Summarize employment trend based on the provided data.
Step 2: Summarize retrieved evidence.
Step 3: Identify positive key drivers pushing for employment growth or transformation.
Step 4: Identify negative key drivers or job displacement risks.
Step 5: Assess uncertainties and limiting factors.
Step 6: Predict whether net employment direction will be "Increase", "Decrease", or "Stable".
Step 7: Estimate the probability that your predicted employment direction (Increase, Decrease, or Stable) will be correct by 2030. The probability should represent your overall judgment after considering all available evidence and uncertainty."""

    def build_prompt(self, industry: str, employment_summary: Dict[str, Any], evidence: List[str]) -> str:
        """
        Builds the complete prompt string.
        """
        prompt = self.system_prompt + "\n\n"
        
        prompt += f"### Industry\n{industry}\n\n"
        
        prompt += "### Employment Summary\n"
        prompt += json.dumps(employment_summary, indent=2) + "\n\n"
        
        prompt += "### Evidence\n"
        for i, doc in enumerate(evidence, 1):
            prompt += f"Document {i}:\n{doc}\n\n"
            
        prompt += """### Forecasting Constraints
- Use ONLY the provided evidence and employment trends.
- Do not use outside knowledge.
- If evidence is insufficient, reduce confidence instead of making assumptions.
- If the evidence contains conflicting signals, reflect this in BOTH the probability and confidence.
- Do not directly reuse percentages or statistics from the retrieved documents as the forecast probability or confidence. Instead, synthesize all evidence into an independent probabilistic judgment.
- Estimate the probability (0.0–100.0%) that your predicted employment direction (Increase, Decrease, or Stable) is correct. The probability should reflect the strength, consistency, and uncertainty of the provided evidence. Do not rely on fixed probability ranges.
- Provide 3–5 concise reasoning statements directly supported by the supplied evidence.

### Required Output Format (JSON Only)
Return ONLY a JSON object with the following exact structure:
{
  "industry": "<industry name>",
  "employment_direction": "Increase | Decrease | Stable",
  "probability": <float 0.0 to 100.0>,
  "confidence": <float 0.0 to 100.0>,
  "reasoning": [
    "<reasoning statement 1>",
    "<reasoning statement 2>",
    "<reasoning statement 3>",
    "..."
  ],
  "key_drivers": [
    "<positive drivers>",
    "<negative drivers>"
  ],
  "uncertainties": [
    "<uncertainty assessment>",
    "..."
  ],
  "evidence_summary": "<concise summary of findings>",
  "sources": []
}"""
        return prompt
