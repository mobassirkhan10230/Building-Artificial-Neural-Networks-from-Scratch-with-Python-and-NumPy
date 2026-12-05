import numpy as np
import pytest

from neuroforge.layers.dense import dense


def test_dense_initialization():

    layer = dense(
        units=4,
        activation_function="sigmoid"
    )

    #  Python evaluates the expression after assert.
    # If the expression is True → nothing happens (the program continues).
    # If the expression is False → Python raises an AssertionError and stops execution.


    assert layer.units == 4
    

    print("Dense layer initialized successfully!")

def test_batch_forward():

    X = np.array([
        [0.5, 0.3, 0.2],
        [0.2, 0.4, 0.6],
        [0.7, 0.1, 0.3]
    ])

    layer = dense(
        units=4,
        activation_function="sigmoid"
    )

    output = layer.forward(X)

    assert layer.weights.shape == (3, 4)
    assert layer.biases.shape == (1, 4)

    assert output.shape == (3, 4)
    assert layer.input_dim == 3
    print("Dense multilayer initialized successfully!")

def test_invalid_input_features():

    layer = dense(
        units=4,
        input_dim=3
    )

    X = np.array([[0.5, 0.3]])

    with pytest.raises(ValueError):
        layer.forward(X)





test_dense_initialization()
test_batch_forward()
