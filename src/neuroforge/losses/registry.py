import numpy as np
from neuroforge.losses.mse import Mse



# Mapping from string name → class
LOSS_REGISTRY = {
    "mse": Mse
}


def get_loss_function(loss):

    if loss is None:
        return None

    # Case 1: String name
    if isinstance(loss, str):

        name = loss.lower()

        if name not in LOSS_REGISTRY:
            raise ValueError(
                f"Unknown loss '{loss}'. "
                f"Available: {list(LOSS_REGISTRY.keys())}"
            )

        return LOSS_REGISTRY[name]()
