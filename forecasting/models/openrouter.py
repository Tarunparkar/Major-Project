import json
import requests
import re
import time
import os
from typing import Dict, Any
from .base import BaseModel

class OpenRouterModel(BaseModel):
    """
    Base model implementation for OpenRouter API with rate-limit protection and exponential backoff.
    """
    _key_index = 0
    _keys = [
        os.getenv("OPENROUTER_API_KEY", ""),
        os.getenv("OPENROUTER_API_KEY_2", ""),
        os.getenv("OPENROUTER_API_KEY_3", ""),
        os.getenv("OPENROUTER_API_KEY_4", ""),
        os.getenv("OPENROUTER_API_KEY_5", "")
    ]
    _keys = [k for k in _keys if k] # Remove any empty keys

    def __init__(self, model_name: str, temperature: float = 0.0, max_retries: int = 5):
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "AI Employment Forecasting"
        }

    def _get_next_key(self):
        key = self._keys[OpenRouterModel._key_index % len(self._keys)]
        OpenRouterModel._key_index += 1
        return key

    def forecast(self, prompt: str) -> Dict[str, Any]:
        """
        Executes the forecast prompt using OpenRouter API with retry & rate limit protection.
        """
        data = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": 3500,
            "temperature": self.temperature

        }

        for attempt in range(1, self.max_retries + 1):
            try:
                headers = self.base_headers.copy()
                headers["Authorization"] = f"Bearer {self._get_next_key()}"
                
                response = requests.post(self.url, headers=headers, json=data, timeout=15)
                
                # Check for rate limits (429) or server errors (5xx)
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After")
                    wait_time = int(retry_after) if retry_after and retry_after.isdigit() else (5 * (2 ** (attempt - 1)))
                    print(f"  [WARN] [Rate Limit / Server Error {response.status_code}] Details: {response.text[:200]}. Retrying in {wait_time}s (Attempt {attempt}/{self.max_retries})...")
                    time.sleep(wait_time)
                    continue

                response.raise_for_status()
                
                result_text = response.json()["choices"][0]["message"]["content"]
                
                # Extract JSON object even if model wraps in markdown or surrounding text
                match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', result_text, re.DOTALL)
                if match:
                    result_text = match.group(1)
                else:
                    match = re.search(r'(\{.*\})', result_text, re.DOTALL)
                    if match:
                        result_text = match.group(1)
                
                return json.loads(result_text)
                
            except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
                wait_time = 5 * (2 ** (attempt - 1))
                print(f"  [WARN] [Request Exception ({self.model_name})]: {e}. Retrying in {wait_time}s (Attempt {attempt}/{self.max_retries})...")
                time.sleep(wait_time)
            except json.JSONDecodeError as e:
                print(f"JSON Parse Error ({self.model_name}): {e}")
                return {"error": f"Failed to parse JSON response for {self.model_name}"}

        return {"error": f"API Request Failed for {self.model_name} after {self.max_retries} retries."}

