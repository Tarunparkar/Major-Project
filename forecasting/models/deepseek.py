from .openrouter import OpenRouterModel

class DeepSeek(OpenRouterModel):
    """
    DeepSeek V4 Flash model via OpenRouter.
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__(model_name="deepseek/deepseek-v4-flash", temperature=temperature)

