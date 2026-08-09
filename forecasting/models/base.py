from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseModel(ABC):
    """
    Abstract base class for forecasting models.
    """
    @abstractmethod
    def forecast(self, prompt: str) -> Dict[str, Any]:
        """
        Takes a prompt string and returns the structured forecast as a dictionary.
        """
        pass
