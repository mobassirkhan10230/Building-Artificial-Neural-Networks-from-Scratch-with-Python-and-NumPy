from .sigmoid import Sigmoid
from .relu import ReLU
from .tanh import Tanh
# from .base import Activation

# Mapping from string name → class
ACTIVATION_REGISTRY = {
    "sigmoid": Sigmoid,
    "relu": ReLU,
    "tanh": Tanh,
}

def get_activation(activation: str):
    """
    Accepts either:
    - string name ("relu")
    - Activation instance (ReLU())
    - Activation class (ReLU)
    """
    if activation is None:
        return None

    # Case 1: string name
    if isinstance(activation, str):
        name = activation.lower()
        if name not in ACTIVATION_REGISTRY:
            raise ValueError(
                f"Unknown activation '{activation}'. "
                f"Available: {list(ACTIVATION_REGISTRY.keys())}"
            )
        return ACTIVATION_REGISTRY[name]()   # ← create instance

    # below functionality is commented for now 
    # willl use it in future for inputs like below 
    # from neuroforge.activations import ReLU, Tanh
    # layer4 = dense(64, activation=ReLU())
    # layer5 = dense(32, activation=Tanh())

    
    #     if isinstance(activation, type) and issubclass(activation, Activation):
    #         return activation()

    #     if isinstance(activation, Activation):
    #         return activation

    # raise TypeError("activation must be a string, Activation class, or instance")

    