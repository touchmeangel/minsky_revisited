from loss.base import Loss
import numpy as np

EPS = 1e-12

class BCE(Loss):
    def __init__(self, funcs: tuple[list, list]) -> None:
        super().__init__(funcs)
    
    def __call__(self, out: np.ndarray, Y: np.ndarray) -> float:
        out = np.clip(out, EPS, 1 - EPS)
        ce = -Y*np.log(out) - (1-Y)*np.log1p(-out)
        return float(np.mean(np.sum(ce, axis=1)))
    
    def derivative(self, z_last: np.ndarray, Y: np.ndarray) -> np.ndarray:
        a = np.clip(self.func[-1](z_last), EPS, 1 - EPS)
        dC_da = -Y/a + (1-Y)/(1-a)
        return dC_da * self.dfunc[-1](z_last)