"""Fixed-step integrators on pytrees (design rule 7).

``f(x) -> (x_dot, aux)`` where ``x`` and ``x_dot`` share the same pytree
structure. ``aux`` (outputs) is taken from the first stage, i.e. it describes
the state at the beginning of the step.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax

PyTree = Any


def _axpy(a: float, x: PyTree, y: PyTree) -> PyTree:
    return jax.tree.map(lambda xi, yi: yi + a * xi, x, y)


def euler(f: Callable[[PyTree], tuple[PyTree, Any]], x: PyTree, dt: float) -> tuple[PyTree, Any]:
    k1, aux = f(x)
    return _axpy(dt, k1, x), aux


def rk4(f: Callable[[PyTree], tuple[PyTree, Any]], x: PyTree, dt: float) -> tuple[PyTree, Any]:
    k1, aux = f(x)
    k2, _ = f(_axpy(0.5 * dt, k1, x))
    k3, _ = f(_axpy(0.5 * dt, k2, x))
    k4, _ = f(_axpy(dt, k3, x))
    incr = jax.tree.map(lambda a, b, c, d: (a + 2 * b + 2 * c + d) / 6.0, k1, k2, k3, k4)
    return _axpy(dt, incr, x), aux


INTEGRATORS = {"euler": euler, "rk4": rk4}
