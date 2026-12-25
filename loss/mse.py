from loss.base import Loss
import numpy as np
from typedef import Array

class MSE(Loss):
    def __call__(self, out: Array, Y: Array) -> float:
        return float(np.mean(np.sum((out - Y) ** 2, axis=1)))
    
    def derivative(self, z_last: Array, Y: Array) -> Array:
        return 2 * (self.activations[-1].func(z_last) - Y)
        