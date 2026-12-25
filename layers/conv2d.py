from layers.base import Gradient, Layer
from typedef import Array
import numpy as np


class Conv2D(Layer):
    def feedforward(self, X: Array) -> tuple[Array, Array]:
        # z = np.zero

        z = X @ self.weights + self.biases
        return z, z

    def backtrack(
        self, delta: Array, z: Array, prev_a: Array
    ) -> tuple[Array, Gradient]:
        # a = z
        # zij = b + ∑ W*a^L-1[i:i+n, j:j+m]
        # ∂a/∂W = ?
        # ∂a/∂z = 1
        # ∂z/∂W = ∑ ∂zij/∂W
        # ∂zij/∂W = a^L-1[i:i+n, j:j+m]
        # ∂z/∂a^L-1 = ∑ W

        delta *= self.activation.dfunc(z)
        grad_W = (prev_a.T @ delta) / prev_a.shape[0]
        grad_b = delta.mean(axis=0)

        delta = delta @ self.weights.T

        return (delta, Gradient(grad_W, grad_b))
