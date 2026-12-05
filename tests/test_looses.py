import numpy as np

from neuroforge.losses.mse import Mse

# y_true = np.array([100, 200, 300])
# y_pred = np.array([90, 210, 280])

# loss = mean_squared_error(y_true, y_pred)

# print("MSE:", loss)


# y_true = np.array([100, 200, 300])
# y_pred = np.array([90, 210, 280])

# loss_function = Mse()

# loss = loss_function.calculate(y_true, y_pred)

# print("MSE:", loss)


loss = Mse()

y_true = np.array([[1.0], [0.0], [1.0]])
y_pred = np.array([[0.8], [0.3], [0.6]])

print("Loss:", loss.calculate(y_true, y_pred))
print("Gradient:", loss.gradient(y_true, y_pred))