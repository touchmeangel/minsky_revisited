from optimizers.base import Optimizer
from layers.base import Layer, Gradient
from loss.base import Loss
import numpy as np

class MLP:
    def __init__(
        self,
        loss: type[Loss],
        layers: list[Layer]
    ) -> None:
        self.layers = layers        
        self.loss = loss([layer.activation for layer in layers])
        
    def feedforward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        a = X
        zs = []
        activations = [X]
        for layer in self.layers:
            a, z = layer.feedforward(a)
            zs.append(z)
            activations.append(a)
        return a, zs, activations
        
    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> float:
        out = self.feedforward(X)[0]
        return self.loss(out, Y)

    def parameters(self) -> list[np.ndarray]:
        return self.weights + self.biases # combining everything into one list
    
    # sq = np.array([[1., 3.],
    #            [2., 2.]])    # 2 samples, 2 outputs

    # np.mean(sq)                       # 8 / 4 = 2.0  -> divides by N * K (samples * outputs)
    # np.mean(np.sum(sq, axis=1))       # (4 + 4) / 2 = 4.0  -> divides by N only
    
    def gradients(self, zs: list[np.ndarray], activations: list[np.ndarray], Y: np.ndarray) -> list[Gradient]:

        # Conv
        # a = z
        # zij = b + ∑ W*a^L-1[i:i+n, j:j+m]
        # ∂a/∂W = ?
        # ∂a/∂z = 1
        # ∂z/∂W = ∑ ∂zij/∂W
        # ∂zij/∂W = a^L-1[i:i+n, j:j+m]
        # ∂z/∂a^L-1 = ∑ W
        
        L = len(self.layers)
        print(f"a: {len(activations)}, L: {L}")

        grads = [Gradient()] * L

        delta = self.loss.derivative(zs[-1], Y)
        for i in reversed(range(L)):
            delta, grads[i] = self.layers[i].backtrack(delta, zs[i], activations[i])

        return grads

    def train(self, X: np.ndarray, Y: np.ndarray, optimizer: Optimizer, epochs: int = 5000, log_every: int = 500):
        N = X.shape[0]
        for epoch in range(epochs):
            _, zs, activations = self.feedforward(X)
            if epoch % log_every == 0:
                print(epoch, self.evaluate(X, Y))

            grads = self.gradients(zs, activations, Y)
            optimizer.step(grads)

    # def save(self, path: str) -> None:
    #     arrays = {}
    #     for i, (W, b) in enumerate(zip(self.weights, self.biases)):
    #         arrays[f"W{i}"] = W
    #         arrays[f"b{i}"] = b
    #     np.savez(path, **arrays) 
    
    # @staticmethod
    # def load(path: str, loss: type[Loss]) -> "MLP":
    #     with np.load(path) as f:
    #         n = len(f.files) // 2
    #         weights = [f[f"W{i}"] for i in range(n)]
    #         biases = [f[f"b{i}"] for i in range(n)]
    #     sizes = (weights[0].shape[0], *[W.shape[1] for W in weights])
    #     model = MLP(loss, sizes)
    #     model.weights, model.biases = weights, biases
    #     return model
