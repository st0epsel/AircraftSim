"""The height of the ground as the physics sees it: a small square grid of heights around the
aircraft, smooth in between. It is data like the wind, so another map or another place never
compiles again. Flat ground is the smallest such grid.

Between the points a Catmull-Rom surface: it goes through every point, and its slope has no
jumps, so wheels roll over the grid without a kick and gradients exist everywhere. Beyond the
grid the heights of its edge go on; whoever moves the aircraft has to keep the grid around it
(``sources/fdm_source.py``). See docs/concepts/ground-contact-and-crashes.md.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

Array = jax.Array


class Terrain(eqx.Module):
    z: Array  # (n, n) NED z of the ground [m]; rows go north, columns east; n >= 4
    corner: Array  # (2,) north and east of the first point [m]
    step: Array  # () distance between points [m]

    @staticmethod
    def flat(z: float = 0.0, n: int = 4) -> Terrain:
        f = lambda x: jnp.asarray(x, jnp.result_type(float))
        return Terrain(jnp.full((n, n), f(z)), f([-0.5 * n, -0.5 * n]), f(1.0))


def _weights(t: Array) -> tuple[Array, Array]:
    """Shares of the four points around a place, ``t`` from the second to the third, and their
    derivatives. (..., 4)"""
    w = jnp.stack(
        [
            t * (-1.0 + t * (2.0 - t)),
            2.0 + t * t * (3.0 * t - 5.0),
            t * (1.0 + t * (4.0 - 3.0 * t)),
            t * t * (t - 1.0),
        ],
        -1,
    )
    dw = jnp.stack(
        [
            -1.0 + t * (4.0 - 3.0 * t),
            t * (9.0 * t - 10.0),
            1.0 + t * (8.0 - 9.0 * t),
            t * (3.0 * t - 2.0),
        ],
        -1,
    )
    return 0.5 * w, 0.5 * dw


def ground(terrain: Terrain, at: Array) -> tuple[Array, Array]:
    """NED z of the ground below places ``at`` (..., 2) [north, east], and its slope
    (..., 2): dz/dnorth, dz/deast."""
    n = terrain.z.shape[0]
    u = (at - terrain.corner) / terrain.step
    u = jnp.clip(u, 1.0, n - 2.0)  # the outermost points only shape the curve
    i = jnp.clip(jax.lax.stop_gradient(jnp.floor(u)), 1, n - 3)
    w, dw = _weights(u - i)  # (..., 2, 4)
    k = i.astype(jnp.int32)[..., None] + jnp.arange(-1, 3)  # (..., 2, 4)
    z = terrain.z[k[..., 0, :, None], k[..., 1, None, :]]  # (..., 4, 4)
    total = lambda a, b: jnp.einsum("...i,...ij,...j->...", a, z, b)
    slope = jnp.stack([total(dw[..., 0, :], w[..., 1, :]), total(w[..., 0, :], dw[..., 1, :])], -1)
    return total(w[..., 0, :], w[..., 1, :]), slope / terrain.step
