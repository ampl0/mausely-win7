"""Tiny pure-NumPy stand-in for `chumpy` (only what MANO_RIGHT.pkl needs).

The official `chumpy` package does not build on new Python. MANO_RIGHT.pkl
stores its arrays as `chumpy.ch.Ch` objects. This shim rebuilds them as plain
NumPy arrays so `pickle.load` and `smplx` work.
"""
from ._base import _Ch  # noqa: F401
from . import ch, reordering  # noqa: F401
