from abc import ABC, abstractmethod
from func import Activation
import numpy as np
from typedef import Array

class Gradient:
    def __init__(self, weights: Array, biases: Array) -> None:
        self.weights = weights
        self.biases = biases

class Layer(ABC):
    def __init__(self, i: int, o: int, activation: Activation, seed=None) -> None:
        rng = np.random.default_rng(seed)
        
        self.weights = rng.standard_normal((i, o)) * np.sqrt(2 / i)
        self.biases = np.zeros(o)
        
        self.activation = activation
        
    @abstractmethod
    def feedforward(self, X: Array) -> tuple[Array, Array]:
        raise NotImplementedError()
    
    @abstractmethod
    def backtrack(self, delta: Array, z: Array, prev_a: Array) -> tuple[Array, Gradient]:
        raise NotImplementedError()