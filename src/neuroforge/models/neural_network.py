from neuroforge.losses.registry import get_loss_function
import numpy as np


class NeuralNetwork:

    def __init__(self, loss="mse"):

        self.loss_function = get_loss_function(loss)
        self.output = None

        self.layers = []

    def add(self, layer):

        self.layers.append(layer)

    def forward(self, X):

        output = np.asarray(X, dtype=float)

        for layer in self.layers:
            output = layer.forward(output)

        self.output = output

        return self.output


    def calculate_loss(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)

        return self.loss_function.calculate(
            y_true,
            y_pred
        )


    # ==========================================
    # Backward Propagation
    # ==========================================

    def backward(self, y_true):

        if self.output is None:
            raise RuntimeError(
                "Run forward() before backward()."
            )

        y_true = np.asarray(y_true, dtype=float)

        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

        if y_true.shape != self.output.shape:
            raise ValueError(
                f"Target shape {self.output.shape} expected, "
                f"but received {y_true.shape}."
            )

        # Gradient of loss with respect to predictions
        dA = self.loss_function.gradient(
            y_true,
            self.output
        )

        # Pass gradients backward through every layer
        for layer in reversed(self.layers):

            dA = layer.backward(dA)

        # Gradient with respect to original input
        return dA
    
    def update_parameters(self, learning_rate=0.01):

        for layer in self.layers:
            layer.update_parameters(learning_rate)

    
    def fit(self, X, y, epochs=100, learning_rate=0.01, verbose=1):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if not isinstance(verbose, int) or isinstance(verbose, bool) or verbose < 0:
            raise ValueError("verbose must be a non-negative integer.")

        #  store the history in a dictionary
        self.history = { "loss": [] }

        for epoch in range(epochs):

            # 1. Forward propagation
            predictions = self.forward(X)

            # 2. Calculate loss
            loss = self.calculate_loss(y, predictions)

            # 3. Backward propagation
            self.backward(y)

            # 4. Update weights and biases
            self.update_parameters(learning_rate)

            # 5. Store loss
            self.history["loss"].append(loss)

            # Display progress
            if verbose > 0 and ( (epoch + 1) % verbose == 0 or epoch == 0 ):
                
                print(
                    f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.6f}"
                )

        final_predictions = self.forward(X)

        final_loss = self.calculate_loss(y, final_predictions)

        self.history["final_loss"] = final_loss

        if verbose > 0:
            print("\nTraining completed.")
            print(f"Final loss: {final_loss:.6f}")

        return self.history


    def predict(self, X):

        if not self.layers:
            raise RuntimeError(
                "Cannot predict because the model has no layers."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        predictions = self.forward(X)

        return predictions

    