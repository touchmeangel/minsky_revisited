from abc import ABC, abstractmethod
from func import Activation
from typedef import Array

class Loss(ABC):
    def __init__(self, activations: list[Activation]) -> None:
        self.activations = activations
    
    @abstractmethod
    def __call__(self, out: Array, Y: Array) -> float:
        raise NotImplementedError
    
    @abstractmethod
    def derivative(self, z_last: Array, Y: Array) -> Array:
        raise NotImplementedError