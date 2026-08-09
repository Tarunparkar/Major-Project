from .openrouter import OpenRouterModel

class GptOss(OpenRouterModel):
    """
    GPT OSS model via OpenRouter.
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__(model_name="openai/gpt-oss-20b:free", temperature=temperature)


