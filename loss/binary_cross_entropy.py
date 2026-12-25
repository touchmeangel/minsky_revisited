from loss.base import Loss
import numpy as np
from typedef import Array

EPS = 1e-12


class BCE(Loss):
    def __call__(self, out: Array, Y: Array) -> float:
        out = np.clip(out, EPS, 1 - EPS)
        ce = -Y * np.log(out) - (1 - Y) * np.log1p(-out)
        return float(np.mean(np.sum(ce, axis=1)))

    def derivative(self, z_last: Array, Y: Array) -> Array:
        a = np.clip(self.activations[-1].func(z_last), EPS, 1 - EPS)
        dC_da = -Y / a + (1 - Y) / (1 - a)
        return dC_da
