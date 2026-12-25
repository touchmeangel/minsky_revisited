from abc import ABC, abstractmethod
from func import Activation
import numpy as np

class Gradient:
    def __init__(self, weights: np.ndarray, biases: np.ndarray) -> None:
        self.weights = weights
        self.biases = biases

class Layer(ABC):
    def __init__(self, i: int, o: int, activation: Activation, seed=None) -> None:
        rng = np.random.default_rng(seed)
        
        self.weights = rng.standard_normal((i, o)) * np.sqrt(2 / i)
        self.biases = np.zeros(o)
        
        self.activation = activation
        
    @abstractmethod
    def feedforward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError()
    
    @abstractmethod
    def backtrack(self, delta: np.ndarray, z: np.ndarray, prev_a: np.ndarray) -> tuple[np.ndarray, Gradient]:
        raise NotImplementedError()