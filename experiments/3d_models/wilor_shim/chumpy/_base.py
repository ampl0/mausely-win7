import numpy as np


class _Ch:
    """A chumpy array: keeps its data in `x` and acts like a NumPy array."""

    # Leave __getattr__ to subclasses that rebuild data lazily (Select).
    _lazy = False

    def __init__(self, *args, **kwargs):
        self.x = np.asarray(kwargs.get("x", 0.0))

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __array__(self, dtype=None):
        return np.asarray(self.x, dtype=dtype)

    def __getattr__(self, name):
        if name == "x":
            raise AttributeError("x")
        d = self.__dict__
        if name == "toarray":
            return lambda: np.asarray(d.get("x"))
        x = d.get("x")
        if x is not None:
            return getattr(x, name)
        raise AttributeError(name)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]

    def __setitem__(self, i, v):
        self.x[i] = v

    def __repr__(self):
        return repr(self.x)
