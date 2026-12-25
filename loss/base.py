from abc import ABC, abstractmethod
from func import Activation
import numpy as np

class Loss(ABC):
    def __init__(self, activations: list[Activation]) -> None:
        self.activations = activations
    
    @abstractmethod
    def __call__(self, out: np.ndarray, Y: np.ndarray) -> float:
        raise NotImplementedError
    
    @abstractmethod
    def derivative(self, z_last: np.ndarray, Y: np.ndarray) -> np.ndarray:
        raise NotImplementedError