from .openrouter import OpenRouterModel

class Llama(OpenRouterModel):
    """
    Llama 3.3 70B Instruct model via OpenRouter.
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__(model_name="meta-llama/llama-3.3-70b-instruct", temperature=temperature)
