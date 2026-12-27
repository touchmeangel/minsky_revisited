from layers.base import Gradient, Layer
from typedef import Array
from func import Activation

import numpy as np

class Conv2D(Layer):
    def __init__(self, kernel_shape: tuple[int, int], activation: Activation, seed=None) -> None:
        rng = np.random.default_rng(seed)

        super().__init__(rng.standard_normal(kernel_shape), np.zeros(1), activation)
    
    def feedforward(self, X: Array) -> tuple[Array, Array]:
        n = X.shape[0] - self.weights.shape[0] + 1
        m = X.shape[1] - self.weights.shape[1] + 1
        z = np.zeros((n, m))
        
        for i in range(n):
            for j in range(m):
                z[i][j] = np.sum(self.weights*X[i:i+self.weights.shape[0], j:j+self.weights.shape[1]]) + self.biases.item()

        return self.activation.func(z), z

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

        delta = delta * self.activation.dfunc(z)
        
        n, m = z.shape

        grad_W = np.zeros_like(self.weights)
        grad_b = delta.sum().reshape((1,))
        for i in range(n):
            for j in range(m):
                grad_W += delta[i][j] * prev_a[i:i+self.weights.shape[0], j:j+self.weights.shape[1]]
        
        new_delta = np.zeros_like(prev_a)
        for i in range(n):
            for j in range(m):
                new_delta[i:i+self.weights.shape[0], j:j+self.weights.shape[1]] += delta[i][j] * self.weights
                
        return (new_delta, Gradient(grad_W, grad_b))
