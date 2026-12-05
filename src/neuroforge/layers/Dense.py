import numpy as np
from neuroforge.activations import get_activation


class dense :

    def __init__(self, units, activation_function="sigmoid"):
        self.units = units

        # Store activation name for backward propagation
        self.activation_function = activation_function.lower()
    
        print("Requested activation:", activation_function)
    
        self.activation = get_activation(activation_function)
        self.weights = None
    
        print("Activation object:", self.activation)
        print("Type:", type(self.activation))


    def forward(self, X):

        # Convert input into NumPy array
        X = np.asarray(X, dtype=float)

        # Validate input dimensions
        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        # Initialize weights and biases only once
        if self.weights is None:

            self.input_dim = X.shape[1]

            # Xavier Glorot Uniform initialization
            limit = np.sqrt(
                6.0 / (self.units + self.input_dim)
            )

            self.weights = np.random.uniform(
                -limit,
                limit,
                size=(self.input_dim, self.units)
            )

            self.biases = np.zeros((1, self.units))

            print("Weights and biases initialized.")

        # Validate input features against initialized weights
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} input features, "
                f"but received {X.shape[1]}."
            )

        # Store input for backpropagation
        self.input = X

        # Linear transformation
        self.z = np.dot(X, self.weights) + self.biases

        # Activation
        self.output = self.activation(self.z)

        return self.output

    def activation_derivative(self):

        if self.activation_function == "sigmoid":

            return self.output * (1 - self.output)

        elif self.activation_function == "relu":

            return (self.z > 0).astype(float)

        elif self.activation_function == "tanh":

            return 1 - self.output ** 2

        else:
            raise NotImplementedError(
                f"Derivative not implemented for "
                f"{self.activation_function}"
            )


    def backward(self, dA):

        if self.input is None or self.weights is None:
            raise RuntimeError(
                "Run forward() before backward()."
            )

        dA = np.asarray(dA, dtype=float)

        if dA.shape != self.output.shape:
            raise ValueError(
                f"Expected gradient shape {self.output.shape}, "
                f"but received {dA.shape}."
            )

        # Step 1: Gradient through activation
        dZ = dA * self.activation_derivative()

        # Step 2: Gradient of weights
        self.dW = self.input.T @ dZ

        # Step 3: Gradient of biases
        self.db = np.sum(
            dZ,
            axis=0,
            keepdims=True
        )

        # Step 4: Gradient passed to previous layer
        dX = dZ @ self.weights.T

        return dX


    def update_parameters(self, learning_rate=0.01):

        if self.dW is None or self.db is None:
            raise RuntimeError(
                "Run backward() before updating parameters."
            )

        self.weights -= learning_rate * self.dW
        self.biases -= learning_rate * self.db


    