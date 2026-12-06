"""Run a project script on Windows, where NumPy 1.x makes dtype=int 32-bit.

The edist 1.2.2 Cython kernels require 64-bit index arrays, which they get
for free on Linux. Usage: python win_compat.py experiment.py [args...]
"""
import runpy
import sys

import numpy as np


class _Int64Numpy:
    def __getattr__(self, name):
        attr = getattr(np, name)
        if not callable(attr) or isinstance(attr, type):
            return attr

        def call(*args, **kwargs):
            args = tuple(np.int64 if a is int else a for a in args)
            if kwargs.get("dtype") is int:
                kwargs["dtype"] = np.int64
            return attr(*args, **kwargs)
        return call


def patch_edist():
    if np.dtype(int).itemsize == 8:
        return
    import edist.ted
    import edist.tree_utils
    edist.ted.np = _Int64Numpy()
    edist.tree_utils.np = _Int64Numpy()


patch_edist()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
