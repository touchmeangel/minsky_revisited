import numpy as np

from func import RELU, SIGMOID
from layers.linear import Linear
from optimizers.base import Optimizer
from layers.base import Layer, Gradient
from loss.base import Loss
from typedef import Array

class MLP:
    def __init__(
        self,
        loss: type[Loss],
        layers: list[Layer]
    ) -> None:
        self.layers = layers        
        self.loss = loss([layer.activation for layer in layers])
        
    def feedforward(self, X: Array) -> tuple[Array, list[Array], list[Array]]:
        a = X
        zs = []
        activations = [X]
        for layer in self.layers:
            a, z = layer.feedforward(a)
            zs.append(z)
            activations.append(a)
        return a, zs, activations
        
    def evaluate(self, X: Array, Y: Array) -> float:
        out = self.feedforward(X)[0]
        return self.loss(out, Y)

    def parameters(self) -> list[Array]:
        return [param for layer in self.layers for param in (layer.weights, layer.biases)]
    
    # sq = np.array([[1., 3.],
    #            [2., 2.]])    # 2 samples, 2 outputs

    # np.mean(sq)                       # 8 / 4 = 2.0  -> divides by N * K (samples * outputs)
    # np.mean(np.sum(sq, axis=1))       # (4 + 4) / 2 = 4.0  -> divides by N only
    
    def gradients(self, zs: list[Array], activations: list[Array], Y: Array) -> list[Gradient]:

        # Conv
        # a = z
        # zij = b + ∑ W*a^L-1[i:i+n, j:j+m]
        # ∂a/∂W = ?
        # ∂a/∂z = 1
        # ∂z/∂W = ∑ ∂zij/∂W
        # ∂zij/∂W = a^L-1[i:i+n, j:j+m]
        # ∂z/∂a^L-1 = ∑ W
        
        grads: list[Gradient] = []
        delta = self.loss.derivative(zs[-1], Y)
        for i in reversed(range(len(self.layers))):
            delta, grad = self.layers[i].backtrack(delta, zs[i], activations[i])
            grads.append(grad)

        grads.reverse()
        return grads

    def train(self, X: Array, Y: Array, optimizer: Optimizer, epochs: int = 5000, log_every: int = 500):
        for epoch in range(epochs):
            _, zs, activations = self.feedforward(X)
            if epoch % log_every == 0:
                print(epoch, self.evaluate(X, Y))

            grads = self.gradients(zs, activations, Y)
            optimizer.step([array for grad in grads for array in (grad.weights, grad.biases)])

    def save(self, path: str) -> None:
        arrays: dict[str, Array] = {}
        for i, layer in enumerate(self.layers):
            arrays[f"W{i}"] = layer.weights
            arrays[f"b{i}"] = layer.biases
        np.savez(path, allow_pickle=False, **arrays)

    @staticmethod
    def load(path: str, loss: type[Loss]) -> "MLP":
        layers: list[Layer] = []
        with np.load(path) as arrays:
            n = len(arrays.files) // 2
            for i in range(n):
                weights = arrays[f"W{i}"]
                activation = SIGMOID if i == n - 1 else RELU
                inputs, outputs = weights.shape
                layer = Linear(inputs, outputs, activation)
                layer.weights = weights
                layer.biases = arrays[f"b{i}"]
                layers.append(layer)
        return MLP(loss, layers)
