from .openrouter import OpenRouterModel

class Gemini(OpenRouterModel):
    """
    Gemini model via OpenRouter.
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__(model_name="google/gemma-4-26b-a4b-it:free", temperature=temperature)





