"""Differentiable table interpolation (design rule 6).

* Breakpoints may be non-uniform but must be strictly increasing.
* Extrapolation is *clamped*: outside the grid the edge value is held
  (the gradient w.r.t. the query is then 0, w.r.t. table values it is not).
* ``interp1d`` / ``interpnd`` are multilinear (piecewise-differentiable).
* ``interp1d_cubic`` is a C1 cubic Hermite (Catmull-Rom style slopes) for
  smoother gradients w.r.t. the query; ``interp2d_cubic`` is its tensor product.

Table *values* are ordinary arrays and therefore differentiable parameters,
which is what makes gradient-based sys-ID of aero tables possible.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def _locate(x: Array, xp: Array) -> tuple[Array, Array]:
    """Return (segment index i, local coordinate t in [0, 1]) for query x."""
    n = xp.shape[0]
    i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, n - 2)
    x0 = xp[i]
    x1 = xp[i + 1]
    t = (x - x0) / (x1 - x0)
    # Limited only at the ends of the table. Exactly on a breakpoint inside, where t = 0, a limit
    # would halve the gradient; at an end that is right, the mean of both sides.
    t = jnp.where(i > 0, t, jnp.maximum(t, 0.0))
    t = jnp.where(i < n - 2, t, jnp.minimum(t, 1.0))
    return i, t


def interp1d(x: Array, xp: Array, fp: Array) -> Array:
    """Linear interpolation of ``fp`` (shape (n, ...)) at scalar ``x``."""
    i, t = _locate(x, xp)
    t = t.reshape(t.shape + (1,) * (fp.ndim - 1))
    return fp[i] * (1.0 - t) + fp[i + 1] * t


def interp1d_cubic(x: Array, xp: Array, fp: Array) -> Array:
    """C1 cubic Hermite interpolation with finite-difference slopes (clamped)."""
    n = xp.shape[0]
    h = jnp.diff(xp)
    d = jnp.diff(fp, axis=0) / h.reshape((-1,) + (1,) * (fp.ndim - 1))
    # Interior slopes: weighted average of neighbouring secants; one-sided at the ends.
    hl = h[:-1].reshape((-1,) + (1,) * (fp.ndim - 1))
    hr = h[1:].reshape((-1,) + (1,) * (fp.ndim - 1))
    m_int = (hr * d[:-1] + hl * d[1:]) / (hl + hr)
    m = jnp.concatenate([d[:1], m_int, d[-1:]], axis=0) if n > 2 else jnp.concatenate([d, d])
    i, t = _locate(x, xp)
    hi = h[i]
    t = t.reshape(t.shape + (1,) * (fp.ndim - 1))
    hi = hi.reshape(hi.shape + (1,) * (fp.ndim - 1))
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return h00 * fp[i] + h10 * hi * m[i] + h01 * fp[i + 1] + h11 * hi * m[i + 1]


def _hermite_weights(x: Array, xp: Array) -> tuple[Array, Array]:
    """The four nodes around ``x`` and their weights, so that ``interp1d_cubic(x, xp, fp)`` ==
    ``sum(w * fp[idx])``. Needs at least three nodes."""
    n = xp.shape[0]
    i, t = _locate(x, xp)
    h = xp[i + 1] - xp[i]
    hl = jnp.where(i > 0, xp[i] - xp[jnp.maximum(i - 1, 0)], 1.0)
    hr = jnp.where(i < n - 2, xp[jnp.minimum(i + 2, n - 1)] - xp[i + 1], 1.0)
    t2, t3 = t * t, t * t * t
    h01 = 3 * t2 - 2 * t3
    a, b = h * (t3 - 2 * t2 + t), h * (t3 - t2)  # factors of the slopes at both ends
    # slope = l * (secant on the left) + r * (secant on the right); one-sided at the edges
    l0, r0 = jnp.where(i > 0, h / (hl + h), 0.0), jnp.where(i > 0, hl / (hl + h), 1.0)
    l1, r1 = jnp.where(i < n - 2, hr / (h + hr), 1.0), jnp.where(i < n - 2, h / (h + hr), 0.0)
    left, mid, right = a * l0 / hl, (a * r0 + b * l1) / h, b * r1 / hr
    w = jnp.stack([-left, 1.0 - h01 + left - mid, h01 + mid - right, right])
    return jnp.clip(i + jnp.arange(-1, 3), 0, n - 1), w


def interp2d_cubic(x: Array, y: Array, xp: Array, yp: Array, fp: Array) -> Array:
    """C1 cubic interpolation of ``fp`` (shape (nx, ny, ...)) at scalars ``x``, ``y`` (clamped)."""
    ix, wx = _hermite_weights(x, xp)
    iy, wy = _hermite_weights(y, yp)
    patch = fp[ix[:, None], iy[None, :]]  # (4, 4, ...)
    return jnp.tensordot(wx[:, None] * wy[None, :], patch, axes=2)


def interpnd(xs: tuple[Array, ...], grids: tuple[Array, ...], values: Array) -> Array:
    """Multilinear interpolation on a rectilinear grid (any dimension, clamped).

    ``values`` has shape (len(grid_0), ..., len(grid_{d-1}), *trailing).
    """
    d = len(grids)
    assert len(xs) == d
    locs = [_locate(x, g) for x, g in zip(xs, grids, strict=True)]
    out = 0.0
    for corner in range(2**d):
        w = 1.0
        idx = []
        for k in range(d):
            bit = (corner >> k) & 1
            i, t = locs[k]
            idx.append(i + bit)
            w = w * (t if bit else (1.0 - t))
        v = values[tuple(idx)]
        w = jnp.asarray(w)
        out = out + w.reshape(w.shape + (1,) * (v.ndim - w.ndim)) * v
    return out
