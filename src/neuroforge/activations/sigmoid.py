import numpy as np
from .base import Activation

class Sigmoid(Activation):
    def forward(self, z: np.ndarray) -> np.ndarray:
        # Numerically stable version
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))