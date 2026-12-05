from abc import ABC, abstractmethod
import numpy as np


class Activation(ABC):
    """Abstract base class for all activation functions."""

    @abstractmethod
    def forward(self, z: np.ndarray) -> np.ndarray:
        """Apply the activation function."""
        pass

    def __call__(self, z: np.ndarray) -> np.ndarray:
        """Allow using the object like a function: activation(z)"""
        return self.forward(z)

    