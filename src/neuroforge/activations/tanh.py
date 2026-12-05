import numpy as np
from .base import Activation

class Tanh(Activation):
    def forward(self, z: np.ndarray) -> np.ndarray:
        print("\nActivation function is tanh")
        return np.tanh(z)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.forward(z)