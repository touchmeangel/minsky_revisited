from optimizers.base import Optimizer
from loss.base import Loss
import numpy as np

# the idea is that we compute Hinv @ v
# (V H0 Vᵀ + rho s sᵀ) v  =  V · H0 · (Vᵀ v)  +  rho s (sᵀ v)
def two_loop(g, S, Y, gamma=1.0):
    q = g.copy()
    rhos = [1.0 / (y @ s) for s, y in zip(S, Y)]
    alphas = [0.0] * len(S)
    for i in reversed(range(len(S))):
        alphas[i] = rhos[i] * (S[i] @ q)
        q = q - alphas[i] * Y[i]  # Vᵀ v = v − rho y (s·v) = v − α y, where α = rho (s·v).
    r = gamma * q
    for i in range(len(S)):
        beta = rhos[i] * (Y[i] @ r)
        r = r + S[i] * (alphas[i] - beta) # V r = r − rho s (y·r) = r − β s, where β = rho (y·r).
    return r # result = r − β s + α s = r + s (α − β)

class LBFGS(Optimizer):
    def __init__(
        self,
        params,
        gamma=1.0
    ):
        super().__init__(params, gamma)

        self.S = []
        self.Y = []

    def step(self, loss: Loss, outputs: np.ndarray, Y: np.ndarray):
        grads = self._prepare_grads(grads)

        # for grad in grads:        
            g = grad(w)
            step = -two_loop(g, S, Y)
            t = 1.0 # IMPORTANT, HALF THE STEP SIZE, BECAUSE APPARENTLY ESTIMATIONS MIGHT OVERSHOOT, WHILE UNDERSHOOTING ON THE OTHER HAND WONT CAUSE ANY PROBLEMS
            while f(w + t * step) > f(w): t /= 2
            step = t * step
            w += step
            y = grad(w) - g
            if y @ step > 0: # yHy=curvature at y, negative curvature describes local maximums
                S.append(step)
                Y.append(y)

            if len(S) > 10: S = S[1:]
            if len(Y) > 10: Y = Y[1:] 