from .openrouter import OpenRouterModel

class Nemotron(OpenRouterModel):
    """
    Nvidia Nemotron model via OpenRouter.
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__(model_name="nvidia/nemotron-3-ultra-550b-a55b", temperature=temperature)





