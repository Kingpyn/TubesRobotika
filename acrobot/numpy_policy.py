"""PyTorch-free loader for the trained SAC actors.

`torch.save` writes a zip archive that contains a pickle plus raw little-endian
tensors. This module reads the six actor tensors directly, so the trained
policies can be evaluated (not trained) with numpy only.
"""
import io
import pickle
import zipfile
from collections import OrderedDict

import numpy as np

from .env import observe

_DTYPES = {"FloatStorage": np.float32}


class _Reader(pickle.Unpickler):
    """Unpickler restricted to what a plain state_dict needs."""

    def __init__(self, archive, prefix):
        super().__init__(io.BytesIO(archive.read(f"{prefix}/data.pkl")))
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        raise pickle.UnpicklingError(f"unexpected object {module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        return np.frombuffer(self.archive.read(f"{self.prefix}/data/{key}"), dtype=dtype)


def _rebuild(storage, offset, size, stride, *_):
    n = int(np.prod(size))
    expected = tuple(int(np.prod(size[i + 1:])) for i in range(len(size)))
    if tuple(stride) != expected:
        raise ValueError("only contiguous tensors are supported")
    return storage[offset:offset + n].reshape(size).copy()


def load_actor(path):
    """Return the actor's state_dict as numpy arrays."""
    with zipfile.ZipFile(path) as z:
        prefix = z.namelist()[0].split("/")[0]
        return _Reader(z, prefix).load()["actor"]


class NumpySACPolicy:
    """Deterministic SAC actor; same interface and switching rule as SACPolicy."""

    name = "SAC+LQR"

    def __init__(self, path, u_max, balance=None):
        sd = load_actor(path)
        self.layers = [(sd[f"net.{i}.weight"], sd[f"net.{i}.bias"]) for i in (0, 2, 4)]
        self.u_max, self.lqr = u_max, balance

    def swing_up(self, x):
        h = observe(x)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < 2:
                h = np.maximum(h, 0.0)
        return np.tanh(h[..., 0]).astype(float) * self.u_max

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        u = self.swing_up(x)
        if self.lqr is not None:
            u = np.where(self.lqr.lqr_cost(x) < self.lqr.cfg.switch_level, self.lqr.balance(x), u)
        return np.clip(u, -self.u_max, self.u_max)
