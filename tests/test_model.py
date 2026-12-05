import numpy as np

from neuroforge.models.neural_network import NeuralNetwork
from neuroforge.layers.Dense import dense

X = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 3.0, 4.0],
    [3.0, 4.0, 5.0]
])

y_true = np.array([
    [1.0],
    [0.0],
    [1.0]
])


model = NeuralNetwork(loss="mse")

model.add(dense(units=4, activation_function="relu"))
model.add(dense(units=2, activation_function="relu"))
model.add(dense(units=1, activation_function="sigmoid"))

# Input data
output = model.forward(X)

# Calculate loss
error = model.calculate_loss(y_true, output)

print("Predictions:", o utput)
print("Training Loss:", error)