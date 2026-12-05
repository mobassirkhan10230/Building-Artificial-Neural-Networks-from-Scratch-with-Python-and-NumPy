# NeuroForge

NeuroForge is a lightweight educational neural-network library built with NumPy. It provides dense (fully connected) layers, configurable activation functions, mean squared error loss, forward and backward propagation, manual parameter updates, and a small training/prediction API.

The project is designed to make the mechanics of a neural network visible and easy to experiment with. It currently supports:

- Dense (fully connected) layers
- Sigmoid, ReLU, and tanh activations
- Mean squared error (MSE) loss
- Xavier/Glorot uniform weight initialization
- Forward propagation
- Backward propagation
- Gradient-based parameter updates
- A complete `fit()` training loop
- Batch training with NumPy arrays

## Requirements

- Python 3.13 or newer
- NumPy 2.5.5 or newer
- pytest 9.2.0 or newer for development tests

## Installation

Clone the repository and create a virtual environment:

```powershell
git clone <your-repository-url>
cd NeuroForge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pytest
```

Because the package uses a `src` layout, install it in editable mode when developing:

```powershell
python -m pip install -e .
```

If `uv` is available, dependencies can also be installed from the project manifest:

```powershell
uv sync
```

## Quick Start

```python
import numpy as np

from neuroforge.models.neural_network import NeuralNetwork
from neuroforge.layers.Dense import dense

X = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 1.0, 1.0],
    [3.0, 2.0, 1.0],
])

y = np.array([
    [1.0],
    [0.0],
    [1.0],
])

model = NeuralNetwork(loss="mse")
model.add(dense(units=4, activation_function="relu"))
model.add(dense(units=2, activation_function="relu"))
model.add(dense(units=1, activation_function="sigmoid"))

history = model.fit(
    X,
    y,
    epochs=100,
    learning_rate=0.01,
    verbose=10,
)

predictions = model.predict(X)
print(predictions)
print(history["final_loss"])
```

Input data must be a 2D NumPy-compatible array with shape `(samples, features)`. One-dimensional target arrays are reshaped to `(samples, 1)` automatically during training and loss calculation.

## Manual Training

The training stages can also be run separately:

```python
predictions = model.forward(X)
loss = model.calculate_loss(y, predictions)
model.backward(y)
model.update_parameters(learning_rate=0.01)
```

Call `forward()` before `backward()` or `update_parameters()`. The network stores intermediate outputs and gradients on each dense layer so that they can be used during backpropagation and parameter updates.

## API Overview

### `NeuralNetwork`

`NeuralNetwork(loss="mse")`

Creates a sequential network using the named loss function.

Key methods:

- `add(layer)` — append a layer to the network.
- `forward(X)` — run forward propagation and return predictions.
- `calculate_loss(y_true, y_pred)` — calculate the configured loss.
- `backward(y_true)` — calculate gradients and propagate them through the layers.
- `update_parameters(learning_rate=0.01)` — update all trainable layer parameters.
- `fit(X, y, epochs=100, learning_rate=0.01, verbose=1)` — train for a positive number of epochs and return training history.
- `predict(X)` — run inference and return predictions.

Training history contains:

- `history["loss"]` — loss at the end of each epoch.
- `history["final_loss"]` — loss after a final forward pass.

### `dense`

`dense(units, activation_function="sigmoid")`

Creates a fully connected layer.

- `units`: number of output neurons.
- `activation_function`: one of `"sigmoid"`, `"relu"`, or `"tanh"`.

Weights are initialized lazily on the first forward pass, once the input feature dimension is known. Biases start at zero. Dense weights use Xavier/Glorot uniform initialization.

### Losses

- `mse` — mean squared error.

The MSE implementation calculates:

```text
mean((y_true - y_pred) ** 2)
```

### Activations

- `sigmoid`
- `relu`
- `tanh`

Activation names are case-insensitive and are resolved through NeuroForge's activation registry.

## Examples

Run the included examples:

```powershell
python examples\simple_ann.py
python tests\test_training.py
python tests\test_fit.py
```

The `tests/test_training.py` and `tests/test_fit.py` scripts demonstrate a complete three-layer training workflow and print training progress and final predictions.

## Running Tests

From the project root:

```powershell
pytest
```

The test suite contains checks for dense-layer initialization and shape handling, forward and backward propagation, loss calculation, parameter updates, and training.

## Project Structure

```text
NeuroForge/
├── examples/
│   └── simple_ann.py          # Dense-layer forward propagation example
├── src/neuroforge/
│   ├── activations/           # Activation implementations and registry
│   ├── layers/                # Dense layer implementation
│   ├── losses/                # MSE loss implementation and registry
│   ├── models/                # NeuralNetwork training API
│   └── optimizers/            # Reserved package for future optimizers
├── tests/                     # Training and component tests
├── pyproject.toml             # Package metadata and dependencies
├── Requirements.txt
└── README.md
```

## Current Scope and Limitations

NeuroForge is a small NumPy-based learning implementation rather than a production deep-learning framework.

- Only dense (fully connected) layers are implemented.
- Only MSE loss is registered.
- Training uses full-batch gradient descent; no mini-batch or shuffle option is provided.
- Learning rate updates are applied directly; optimizer classes are not yet implemented.
- The dense layer currently expects 2D input batches.
- Random weight initialization is not seeded by the library.

## Contributing

Contributions that extend the educational API are welcome. Useful areas for future work include additional loss functions and activations, mini-batch training, optimizer implementations, model serialization, validation helpers, and broader test coverage.

Before submitting a change, run:

```powershell
pytest
```

## License

No license file is currently included in this repository.

## Author

Mobassir Khan  
mobassirkhan10230@gmail.com
