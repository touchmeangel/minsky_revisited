from loss.base import Loss
import numpy as np

class MSE(Loss):
    def __call__(self, out: np.ndarray, Y: np.ndarray) -> float:
        return float(np.mean(np.sum((out - Y) ** 2, axis=1)))
    
    def derivative(self, z_last: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return 2 * (self.activations[-1].func(z_last) - Y)
        