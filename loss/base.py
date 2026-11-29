from abc import ABC, abstractmethod
import numpy as np

class Loss(ABC):
    def __init__(self, funcs: tuple[list, list]) -> None:
        self.func = funcs[0]
        self.dfunc = funcs[1]
    
    @abstractmethod
    def __call__(self, out: np.ndarray, Y: np.ndarray) -> float:
        raise NotImplementedError
    
    @abstractmethod
    def derivative(self, z_last: np.ndarray, Y: np.ndarray) -> np.ndarray:
        raise NotImplementedError