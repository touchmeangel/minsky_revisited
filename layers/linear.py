from layers.base import Gradient, Layer
from typedef import Array

class Linear(Layer):
    def feedforward(self, X: Array) -> tuple[Array, Array]:
        z = X @ self.weights + self.biases
        return self.activation.func(z), z

    def backtrack(self, delta: Array, z: Array, prev_a: Array) -> tuple[Array, Gradient]:
        # sigmoid(aW + b)-y)**2 = 2(sigmoid(aW + b)-y)) * sigmoid'(aW + b) * a^L-1
        # ∂C/∂a = 2(sigmoid(aW + b)-y))
        
        # ∂a/∂z = sigmoid'(aW + b)
        # ∂z/∂W = a^L-1
        # ∂z/∂b = 1
        # ∂z/∂a^L-1 = W
        # W, b
        
        # ∂a^L-1/∂z^L-1 = relu'(z^L-1)
        # ∂z^L-1/∂W^L-1 = a^L-2
        # W^L-1
        
        delta *= self.activation.dfunc(z)
        grad_W = (prev_a.T @ delta) / prev_a.shape[0]
        grad_b = delta.mean(axis=0)

        delta = (delta @ self.weights.T)
        
        return (delta, Gradient(grad_W, grad_b))
    
