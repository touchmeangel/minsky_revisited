from optimizers.base import Optimizer
from func import relu, sigmoid, derivative_relu, derivative_sigmoid
from loss.base import Loss
import numpy as np

class MLP:
    def __init__(
        self,
        loss: type[Loss],
        sizes=(2, 5, 5, 1),
        seed=None,
    ) -> None:
        rng = np.random.default_rng(seed)

        self.weights = [
            rng.standard_normal((i, o)) * np.sqrt(2 / i)
            for i, o in zip(sizes[:-1], sizes[1:])
        ]
        self.biases = [np.zeros(o) for o in sizes[1:]]

        hidden = len(sizes) - 2
        self.func = [relu] * hidden + [sigmoid]
        self.dfunc = [derivative_relu] * hidden + [derivative_sigmoid]

        self.loss = loss((self.func, self.dfunc))
        
    def feedforward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        a = X
        zs = []
        activations = [X]
        for W, b, f in zip(self.weights, self.biases, self.func):
            z = a @ W + b
            a = f(z)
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
    
    def gradients(self, zs: list[np.ndarray], activations: list[np.ndarray], Y: np.ndarray) -> list[np.ndarray]:
        # sigmoid(aW + b)-y)**2 = 2(sigmoid(aW + b)-y)) * sigmoid'(aW + b) * a^L-1
        # ∂C/∂a = 2(sigmoid(aW + b)-y))
        # ∂a/∂z = sigmoid'(aW + b)
        # ∂z/∂W = a^L-1
        # ∂z/∂b = 1
        # W, b
        
        # ∂z/∂a^L-1 = W
        # ∂a^L-1/∂z^L-1 = relu'(z^L-1)
        # ∂z^L-1/∂W^L-1 = a^L-2
        # W^L-1
        N = activations[0].shape[0]
        L = len(self.weights)

        grad_W = [np.zeros_like(self.weights[i]) for i in range(L)]
        grad_b = [np.zeros_like(self.biases[i]) for i in range(L)]

        delta = self.loss.derivative(zs[-1], Y)
        for i in reversed(range(L)):
            grad_W[i] = (activations[i].T @ delta) / N
            grad_b[i] = delta.mean(axis=0)

            if i > 0:
                delta = (self.dfunc[i-1](zs[i-1]) * (delta @ self.weights[i].T))

        return grad_W + grad_b

    def train(self, X: np.ndarray, Y: np.ndarray, optimizer: Optimizer, epochs: int = 5000, log_every: int = 500):
        N = X.shape[0]
        for epoch in range(epochs):
            _, zs, activations = self.feedforward(X)
            if epoch % log_every == 0:
                print(epoch, self.evaluate(X, Y))

            grads = self.gradients(zs, activations, Y)
            optimizer.step(grads)

    def save(self, path: str) -> None:
        arrays = {}
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{i}"] = W
            arrays[f"b{i}"] = b
        np.savez(path, **arrays) 
    
    @staticmethod
    def load(path: str, loss: type[Loss]) -> "MLP":
        with np.load(path) as f:
            n = len(f.files) // 2
            weights = [f[f"W{i}"] for i in range(n)]
            biases = [f[f"b{i}"] for i in range(n)]
        sizes = (weights[0].shape[0], *[W.shape[1] for W in weights])
        model = MLP(loss, sizes)
        model.weights, model.biases = weights, biases
        return model
