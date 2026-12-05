
import numpy as np

from neuroforge.layers.Dense import dense

# Three input samples, each with three features
X = np.array([
    [0.5, 0.3, 0.2],
    [0.2, 0.4, 0.6],
    [0.7, 0.1, 0.3]
])

# Create Dense layer
layer = dense(
        units=4,
        activation_function="relu"

)

# Forward propagation
output = layer.forward(X)

print("Input Shape:", X.shape)
print("Weight Shape:", layer.weights.shape)
print("Bias Shape:", layer.biases.shape)
print("Weighted Sum Shape:", layer.z.shape)
print("Output Shape:", output.shape)

print("\nPredictions:")
print(output)