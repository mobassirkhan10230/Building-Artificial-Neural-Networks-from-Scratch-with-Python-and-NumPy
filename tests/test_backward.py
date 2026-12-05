import numpy as np
from neuroforge.layers.Dense import dense

layer = dense(
    units=2,
    activation_function="sigmoid"
)

X = np.array([[1.0, 2.0]])

# First forward pass initializes the weights
layer.forward(X)

# Assign known weights for numerical verification
layer.weights = np.array([
    [0.1, 0.2],
    [0.3, 0.4]
])

layer.biases = np.array([[0.0, 0.0]])

# Forward pass with known weights
output = layer.forward(X)

# Incoming gradient from the next layer
dA = np.array([[0.5, -0.4]])

# Backward propagation
dX = layer.backward(dA)

print("Output:")
print(output)

print("Weight Gradient (dW):")
print(layer.dW)

print("Bias Gradient (db):")
print(layer.db)

print("Input Gradient (dX):")
print(dX)


