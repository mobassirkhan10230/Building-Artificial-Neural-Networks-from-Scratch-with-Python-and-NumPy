import numpy as np


class Mse:

    def calculate(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape}, "
                f"y_pred {y_pred.shape}"
            )

        return np.mean((y_true - y_pred) ** 2)

    def gradient(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                "Actual and predicted values must have the same shape"
            )

        return 2 * (y_pred - y_true) / y_true.size