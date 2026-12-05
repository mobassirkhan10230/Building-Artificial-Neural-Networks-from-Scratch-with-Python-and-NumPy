
import numpy as np

from neuroforge.models.neural_network import NeuralNetwork
from neuroforge.layers.Dense import dense


# ==========================================
# 1. Prepare Training Data
# ==========================================

X = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 1.0, 1.0],
    [3.0, 2.0, 1.0]
])

y_true = np.array([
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
# 3. Forward Propagation
# ==========================================

predictions = model.forward(X)

print("\n========== FORWARD PROPAGATION ==========")

print("Predictions:")
print(predictions)

print("Prediction shape:", predictions.shape)


# ==========================================
# 4. Calculate Loss Before Update
# ==========================================

loss_before = model.calculate_loss(y_true, predictions)

print("\n========== LOSS BEFORE UPDATE ==========")

print("Loss:", loss_before)


# ==========================================
# 5. Backpropagation
# ==========================================

input_gradient = model.backward(y_true)

print("\n========== BACKPROPAGATION ==========")

for index, layer in enumerate(model.layers):

    print(f"\nLayer {index + 1}")

    print("Weight gradient (dW):")
    print(layer.dW)

    print("Bias gradient (db):")
    print(layer.db)

print("\nInput gradient (dX):")
print(input_gradient)


# ==========================================
# 6. Store Old Weights
# ==========================================

old_weights = []

for layer in model.layers:
    old_weights.append(layer.weights.copy())


# ==========================================
# 7. Update Parameters
# ==========================================

learning_rate = 0.01

model.update_parameters(learning_rate=learning_rate)


# ==========================================
# 8. Compare Old and New Weights
# ==========================================

print("\n========== PARAMETER UPDATE ==========")

for index, layer in enumerate(model.layers):

    print(f"\nLayer {index + 1}")

    print("Old weights:")
    print(old_weights[index])

    print("New weights:")
    print(layer.weights)

    updated = not np.array_equal(
        old_weights[index],
        layer.weights
    )

    print("Weights updated:", updated)


# ==========================================
# 9. Calculate Loss After Update
# ==========================================

new_predictions = model.forward(X)

loss_after = model.calculate_loss(y_true, new_predictions)

print("\n========== LOSS COMPARISON ==========")

print("Loss before update:", loss_before)
print("Loss after update:", loss_after)
