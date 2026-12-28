from collections.abc import Callable
from typedef import Array
import numpy as np

type ActivationFn = Callable[[Array], Array]


class Activation:
    func: ActivationFn
    dfunc: ActivationFn

    def __init__(self, func: ActivationFn, dfunc: ActivationFn) -> None:
        self.func = func
        self.dfunc = dfunc


def sigmoid(x: Array) -> Array:
    return 1 / (1 + np.exp(-x))


def derivative_sigmoid(x: Array) -> Array:
    s = sigmoid(x)
    return s * (1 - s)


def relu(x: Array) -> Array:
    return np.maximum(0, x)


def derivative_relu(x: Array) -> Array:
    return (x > 0).astype(np.float64)


def linear(x: Array) -> Array:
    return x


def derivative_linear(x: Array) -> Array:
    return np.ones_like(x)


SIGMOID = Activation(sigmoid, derivative_sigmoid)
RELU = Activation(relu, derivative_relu)
DEFAULT = Activation(linear, derivative_linear)
