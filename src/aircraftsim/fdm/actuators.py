"""Actuator dynamics: first-order lag with a smooth rate limit.

    x_dot = rate_max * tanh((x_cmd - x) / (tau * rate_max))

For small errors this is the linear lag (x_cmd - x) / tau; for large errors the
rate saturates smoothly at +-rate_max. Position limits are applied to the
command with a smooth clamp.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .smooth import soft_clip

Array = jax.Array


def first_order_rate_limited(x: Array, x_cmd: Array, tau: Array, rate_max: Array) -> Array:
    return rate_max * jnp.tanh((x_cmd - x) / (tau * rate_max))


def limit_command(x_cmd: Array, lo: Array, hi: Array, sharpness: float = 200.0) -> Array:
    return soft_clip(x_cmd, lo, hi, sharpness)
