
import numpy as np

from neuroforge.models.neural_network import NeuralNetwork
from neuroforge.layers.Dense import dense


# ==========================================
# 1. Training Dataset
# ==========================================

X = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 1.0, 1.0],
    [3.0, 2.0, 1.0]
])

y = np.array([
    [1.0],
    [0.0],
    [1.0]
])


# ==========================================
# 2. Create Neural Network
# ==========================================

model = NeuralNetwork(loss="mse")

model.add(dense(units=4, activation_function="relu"))
model.add(dense(units=2, activation_function="relu"))
model.add(dense(units=1, activation_function="sigmoid"))

# ==========================================
# 3. Evaluate Training Results
# ==========================================

# Train the model
history = model.fit(
    X,
    y,
    epochs=100,
    learning_rate=0.01,
    verbose=5
)

print("\n========== TRAINING RESULTS ==========")

print("Initial loss:", history["loss"][0])
print("Final recorded loss:", history["loss"][-1])
print("Final loss after training:", history["final_loss"])
print("Total epochs:", len(history["loss"]))

# Make predictions
predictions = model.predict(X)

print("\n========== PREDICTIONS ==========")
print("Predictions:")
print(predictions)

print("\nActual values:")
print(y)