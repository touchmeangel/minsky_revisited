from layers.base import Gradient, Layer
from typedef import Array
from func import Activation

import numpy as np


class Conv2D(Layer):
    def __init__(
        self,
        i: int,
        o: int,
        kernel_shape: tuple[int, int],
        activation: Activation,
        seed=None,
    ) -> None:
        rng = np.random.default_rng(seed)

        self.input_channels = i
        self.output_channels = o
        super().__init__(
            rng.standard_normal((o, i, *kernel_shape)), np.zeros((o,)), activation
        )

    def feedforward(self, X: Array) -> tuple[Array, Array]:
        input_channels, x, y = X.shape
        if input_channels != self.input_channels:
            raise RuntimeError("Incorrect input channels shape")

        n = x - self.weights.shape[2] + 1
        m = y - self.weights.shape[3] + 1
        z = np.zeros((self.output_channels, n, m))

        for i in range(self.output_channels):
            for j in range(n):
                for k in range(m):
                    z[i][j][k] = (
                        np.sum(
                            self.weights[i]
                            * X[
                                :,
                                j : j + self.weights.shape[2],
                                k : k + self.weights.shape[3],
                            ]
                        )
                        + self.biases[i]
                    )

        return self.activation.func(z), z

    def backtrack(
        self, delta: Array, z: Array, prev_a: Array
    ) -> tuple[Array, Gradient]:
        # a = f(z)
        # zij = b + ∑ W*a^L-1[i:i+n, j:j+m]
        # ∂a/∂W = ?
        # ∂a/∂z = f'(z)
        # ∂z/∂W = ∑ ∂zij/∂W
        # ∂zij/∂W = a^L-1[i:i+n, j:j+m]
        # ∂z/∂a^L-1 = ∑ W

        delta *= self.activation.dfunc(z)

        output_channels, n, m = z.shape

        grad_W = np.zeros_like(self.weights)
        grad_b = delta.sum(axis=(1, 2)).reshape((-1,))
        for i in range(self.input_channels):
            for o in range(self.output_channels):
                for j in range(n):
                    for k in range(m):
                        grad_W[o][i] += (
                            delta[o, j, k]
                            * prev_a[
                                i,
                                j : j + self.weights.shape[2],
                                k : k + self.weights.shape[3],
                            ]
                        )

        new_delta = np.zeros_like(prev_a)
        for i in range(self.output_channels):
            for j in range(n):
                for k in range(m):
                    new_delta[
                        :, j : j + self.weights.shape[2], k : k + self.weights.shape[3]
                    ] += delta[i, j, k] * self.weights[i]

        return (new_delta, Gradient(grad_W, grad_b))
