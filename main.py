from pathlib import Path
from func import RELU, SIGMOID
from layers.base import Layer
from layers.linear import Linear
from optimizers.base import Optimizer
from optimizers.sgd import SGD
from optimizers.adam import Adam
from loss.binary_cross_entropy import BCE
from mlp import MLP
import numpy as np

# XOR
PATH = "model.npz"

model_file = Path(PATH)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)


def make_layers() -> list[Layer]:
    return [
        Linear(2, 5, RELU, seed=42),
        Linear(5, 5, RELU, seed=43),
        Linear(5, 1, SIGMOID, seed=44),
    ]

if model_file.exists():
    nn = MLP.load(PATH, BCE, make_layers())
    print(f"loaded model at {PATH}")
    loss = nn.evaluate(X, Y)
    print(f"loss: {loss:.6f}")
else:
    nn = MLP(
        BCE,
        make_layers()
    )
    nn.save(PATH)
    print("no model exists, starting training...")

    before_loss = nn.evaluate(X, Y)
    print(f"loss before: {before_loss:.6f}")
    opt: Optimizer = SGD(nn.parameters())
    nn.train(X, Y, opt, epochs=5000)
    loss = nn.evaluate(X, Y)
    print(
        f"[SGD] loss after ({(before_loss - loss) * 100 / before_loss:.6f}% improvement): {loss:.6f}"
    )

    nn = MLP.load(PATH, BCE, make_layers())
    before_loss = nn.evaluate(X, Y)
    print(f"loss before: {before_loss:.6f}")
    opt = Adam(nn.parameters())
    nn.train(X, Y, opt, epochs=5000)

    nn.save(PATH)
    loss = nn.evaluate(X, Y)
    print(
        f"[ADAM] loss after ({(before_loss - loss) * 100 / before_loss:.6f}% improvement): {loss:.6f}"
    )

for x, prediction in zip(X, nn.feedforward(X)[0]):
    print(x, prediction.squeeze())
