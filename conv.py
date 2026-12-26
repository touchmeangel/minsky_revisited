import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate2d

from layers.conv2d import Conv2D


def numeric_grad(f, arr, eps=1e-6):
    """Nudge each element of arr up and down and see how f() changes."""
    grad = np.zeros_like(arr)
    for idx in np.ndindex(arr.shape):
        old = arr[idx]
        arr[idx] = old + eps
        plus = f()
        arr[idx] = old - eps
        minus = f()
        arr[idx] = old
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


def compare(name, mine, ref):
    mine, ref = np.squeeze(mine), np.squeeze(ref)
    if mine.shape != ref.shape:
        print(f"FAIL {name}: shape {mine.shape}, expected {ref.shape}")
        return
    diff = np.abs(mine - ref)
    status = "ok  " if diff.max() < 1e-6 else "FAIL"
    print(f"{status} {name}: max error {diff.max():.1e}")
    if mine.ndim != 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    titles = ("yours", "reference", "difference")
    for ax, img, title in zip(axes, (mine, ref, diff), titles):
        fig.colorbar(ax.imshow(img), ax=ax)
        ax.set_title(f"{name}: {title}")
    plt.show()


rng = np.random.default_rng(0)
layer = Conv2D((3, 2), seed=1)
layer.biases[...] = 0.5          # a zero bias would hide bias bugs
X = rng.standard_normal((6, 7))  # nothing square, so swapped axes show up

# 1. forward
z = layer.feedforward(X)[0]
compare("forward", z, correlate2d(X, layer.weights, mode="valid") + 0.5)

# 2. backward: pretend the loss is sum(z * T), so dC/dz is exactly T
T = rng.standard_normal((4, 6))


def loss():
    return np.sum(layer.feedforward(X)[0] * T)


delta, grad = layer.backtrack(T, z, X)
grad_W, grad_b = grad.weights, grad.biases
compare("dC/dW", grad_W, numeric_grad(loss, layer.weights))
compare("dC/db", grad_b, numeric_grad(loss, layer.biases))
compare("dC/dX", delta, numeric_grad(loss, X))