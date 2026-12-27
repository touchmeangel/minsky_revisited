import matplotlib.pyplot as plt
import numpy as np
from layers.conv2d import Conv2D
from func import DEFAULT, RELU

X = np.zeros((9, 15))
X[:, 5:10] = 1

layer = Conv2D((3, 3), RELU, seed=0)
layer.weights[:] = np.tile([-1., 0., 1.], (3, 1)) / 3

a, z = layer.feedforward(X)

fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")

axes[0].imshow(X, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Input")

raw = axes[1].imshow(z, cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_title("Before ReLU")

axes[2].imshow(a, cmap="RdBu_r", vmin=-1, vmax=1)
axes[2].set_title("After ReLU")

fig.colorbar(raw, ax=axes[1:])
plt.show()