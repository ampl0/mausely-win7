import numpy as np

from ._base import _Ch


class Ch(_Ch):
    pass


def array(x):
    c = Ch()
    c.x = np.asarray(x)
    return c
