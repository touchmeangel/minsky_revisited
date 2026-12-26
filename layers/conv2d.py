from layers.base import Gradient, Layer
from typedef import Array
from func import DEFAULT

import numpy as np

class Conv2D(Layer):
    def __init__(self, kernel_shape: tuple[int, int], seed=None) -> None: # how multiple layers work, and how do i implment all the features pytorch has
        rng = np.random.default_rng(seed)

        super().__init__(rng.standard_normal(kernel_shape), np.zeros(kernel_shape), DEFAULT)
    
    def feedforward(self, X: Array) -> tuple[Array, Array]: # X is matrix that represents an image
        n = X.shape[0] - self.weights.shape[0] + 1
        m = X.shape[1] - self.weights.shape[1] + 1
        z = np.zeros((n, m)) # how pytorch does this?
        
        for i in range(n):
            for j in range(m):
                z[i][j] = np.sum(self.weights*X[i:i+self.weights.shape[0], j:j+self.weights.shape[1]] + self.biases)

        # do they also skip activation func?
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

        n = prev_a.shape[0] - self.weights.shape[0] + 1
        m = prev_a.shape[1] - self.weights.shape[1] + 1

        dz_dW = np.zeros_like(self.weights)
        for i in range(n):
            for j in range(m):
                dz_dW += prev_a[i:i+self.weights.shape[0], j:j+self.weights.shape[1]]
            
        grad_W = (dz_dW.T @ delta) / dz_dW.shape[0]
        grad_b = delta.mean(axis=0)

        dz_da = np.zeros_like(prev_a)
        for i in range(n):
            for j in range(m):
                dz_da[i:i+self.weights.shape[0], j:j+self.weights.shape[1]] += self.weights
                
        delta = delta @ dz_da.T

        return (delta, Gradient(grad_W, grad_b))
