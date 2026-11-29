"""Helpers shared by every family's Rust generator.

* :class:`Blob`: the little-endian ``f64`` weight blob a generated module
  embeds with ``include_bytes!`` (read back by ``mlip_core::weights``);
* :func:`f64`: a Python float as an exact Rust ``f64`` literal.
"""

from __future__ import annotations

import os

import numpy as np


class Blob:
    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.size = 0
        self._by_id: dict[int, tuple[int, np.ndarray]] = {}
        self.flushed_subnormals = 0

    def add(self, arr: np.ndarray) -> int:
        a = np.ascontiguousarray(arr, dtype="<f8").ravel().copy()
        # Some checkpoints (MACE-MP-0 small) contain subnormal float64
        # weights (down to ~6e-320). Their contribution is ~1e-308 relative
        # to O(1) sums, i.e. invisible in double precision, but every FMA
        # that touches one takes a microcode assist on x86 (measured: the
        # layer-1 linear of MACE-MP-0 small ran 200x slower). Flush them.
        sub = (a != 0.0) & (np.abs(a) < np.finfo(np.float64).tiny)
        if os.environ.get("MLIP_KEEP_SUBNORMALS"):  # for the A/B measurement only
            sub[:] = False
        self.flushed_subnormals += int(sub.sum())
        a[sub] = 0.0
        off = self.size
        self.parts.append(a)
        self.size += a.size
        self._by_id[id(arr)] = (off, arr)  # keep arr alive so ids stay unique
        return off

    def offset_of(self, arr: np.ndarray) -> int:
        return self._by_id[id(arr)][0]

    def bytes(self) -> bytes:
        return b"".join(p.tobytes() for p in self.parts)


def f64(x: float) -> str:
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"non-finite constant {x}")
    r = repr(x)
    if "e" not in r and "." not in r:
        r += ".0"
    return f"{r}_f64"
