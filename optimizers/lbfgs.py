from collections import deque
import numpy as np
from typedef import Array
from optimizers.base import Optimizer

class LBFGS(Optimizer):
    def __init__(self, params, f, lr: float = 1.0, history: int = 10):
        super().__init__(params, lr)
        self.f = f
        self.hist: deque[tuple[Array, Array]] = deque(maxlen=history)
        self.prev: tuple[Array, Array] | None = None

    def _two_loop(self, g):
        q, alphas = g.copy(), []
        for s, y in reversed(self.hist):
            a = (s @ q) / (y @ s)
            alphas.append(a)
            q -= a * y
        if self.hist:
            s, y = self.hist[-1]
            q *= (s @ y) / (y @ y)
        for (s, y), a in zip(self.hist, reversed(alphas)):   # oldest -> newest
            b = (y @ q) / (y @ s)
            q += (a - b) * s
        return q

    def _set(self, w: Array):
        i = 0
        for p in self.params:
            p[...] = w[i:i + p.size].reshape(p.shape)
            i += p.size

    def step(self, grads: list[Array]):
        prepared = self._prepare_grads(grads)
        g = np.concatenate([a.ravel() for a in prepared])

        if self.prev is not None:            # curvature pair from the previous move
            g_old, s = self.prev
            y = g - g_old
            if y @ s > 0:
                self.hist.append((s, y))

        step = -self._two_loop(g)
        w = np.concatenate([a.ravel() for a in self.params])
        f0, t = self.f(), self.lr

        self._set(w + t * step)
        while self.f() > f0:
            t /= 2
            self._set(w + t * step)

        self.prev = (g, t * step)