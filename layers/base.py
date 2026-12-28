from abc import ABC, abstractmethod
from typedef import Array
from func import Activation


class Gradient:
    def __init__(self, weights: Array, biases: Array) -> None:
        self.weights = weights
        self.biases = biases


class Layer(ABC):
    def __init__(
        self, weights: Array, biases: Array, activation: Activation, seed=None
    ) -> None:
        self.weights = weights
        self.biases = biases

        self.activation = activation

    @abstractmethod
    def feedforward(self, X: Array) -> tuple[Array, Array]:
        raise NotImplementedError()

    @abstractmethod
    def backtrack(
        self, delta: Array, z: Array, prev_a: Array
    ) -> tuple[Array, Gradient]:
        raise NotImplementedError()
