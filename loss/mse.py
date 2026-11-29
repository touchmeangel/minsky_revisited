from loss.base import Loss
import numpy as np

class MSE(Loss):
    def __init__(self, funcs: tuple[list, list]) -> None:
        super().__init__(funcs)
    
    def __call__(self, out: np.ndarray, Y: np.ndarray) -> float:
        return float(np.mean(np.sum((out - Y) ** 2, axis=1)))
    
    def derivative(self, z_last: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return 2 * (self.func[-1](z_last) - Y) * self.dfunc[-1](z_last)
        