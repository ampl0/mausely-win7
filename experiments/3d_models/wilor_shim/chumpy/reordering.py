import numpy as np

from ._base import _Ch


class Select(_Ch):
    """A chumpy index selection: `a` (a Ch) indexed by `idxs`, with a
    `preferred_shape`. Rebuild as a plain NumPy array when pickled."""

    def _rebuild(self):
        if "x" in self.__dict__:
            return np.asarray(self.__dict__["x"])
        a = self.__dict__.get("a")
        idxs = self.__dict__.get("idxs")
        arr = np.asarray(a)
        if idxs is None:
            out = arr
        else:
            idx = np.asarray(idxs)
            out = arr.ravel()
            if idx.size and (idx.max() >= out.size or idx.min() < 0):
                # indices point into the flattened array in Fortran order
                out = arr.flatten(order="F")
            try:
                out = out[idx.astype(int)]
            except Exception:
                out = arr.ravel()[idx.astype(int) % out.size]
        pref = self.__dict__.get("preferred_shape")
        if pref is not None:
            try:
                out = np.reshape(out, tuple(int(p) for p in np.asarray(pref)))
            except Exception:
                pass
        return out

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __getattr__(self, name):
        if name == "x":
            return self._rebuild()
        if name in ("shape", "ndim", "size", "dtype", "T"):
            return getattr(self._rebuild(), name)
        raise AttributeError(name)

    def __array__(self, dtype=None):
        return np.asarray(self._rebuild(), dtype=dtype)


class Reordering(_Ch):
    pass
