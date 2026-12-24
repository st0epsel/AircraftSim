"""Smooth, NaN-safe primitives used throughout the differentiable core.

Design rules 4 and 5 (see research/flight-simulation-research.md, section 10):
no hard ``sign``/``abs``/``max`` where gradients matter, and no NaN gradients at
singular points (zero airspeed, zero vectors). Every function here is pure and
works on arrays of any shape (``vmap``-friendly).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

Array = jax.Array


def safe_norm(x: Array, axis: int = -1, eps: float = 1e-12, keepdims: bool = False) -> Array:
    """Euclidean norm with a finite gradient at x = 0 (``sqrt(|x|^2 + eps)``)."""
    return jnp.sqrt(jnp.sum(x * x, axis=axis, keepdims=keepdims) + eps)


def safe_normalize(x: Array, axis: int = -1, eps: float = 1e-12) -> Array:
    """``x / |x|`` with a safe norm; returns ~0 for x ~ 0 instead of NaN."""
    return x / safe_norm(x, axis=axis, eps=eps, keepdims=True)


def safe_atan2(y: Array, x: Array, eps: float = 1e-12) -> Array:
    """``atan2`` whose value and gradient are 0 at the origin (double-where trick)."""
    small = (x * x + y * y) < eps
    xs = jnp.where(small, 1.0, x)
    ys = jnp.where(small, 0.0, y)
    return jnp.where(small, 0.0, jnp.arctan2(ys, xs))


def safe_sqrt(x: Array, eps: float = 1e-12) -> Array:
    """``sqrt(max(x, 0) + eps)``: finite gradient at 0."""
    return jnp.sqrt(jnp.maximum(x, 0.0) + eps)


def smooth_abs(x: Array, eps: float = 1e-3) -> Array:
    """``sqrt(x^2 + eps^2) - eps``: C-infinity, exact 0 at x = 0."""
    return jnp.sqrt(x * x + eps * eps) - eps


def smooth_sign(x: Array, eps: float = 1e-3) -> Array:
    """``tanh(x / eps)``, the convention used for Coulomb friction in the thesis."""
    return jnp.tanh(x / eps)


def softplus(x: Array, sharpness: float = 1.0) -> Array:
    """Smooth ``max(x, 0)``; approaches the hard ramp as ``sharpness`` grows."""
    return jax.nn.softplus(sharpness * x) / sharpness


def smooth_max(a: Array, b: Array, sharpness: float = 1.0) -> Array:
    return b + softplus(a - b, sharpness)


def smooth_min(a: Array, b: Array, sharpness: float = 1.0) -> Array:
    return a - softplus(a - b, sharpness)


def soft_clip(x: Array, lo: Array | float, hi: Array | float, sharpness: float = 50.0) -> Array:
    """Smooth clamp to [lo, hi] (difference of two softplus ramps).

    Identity in the interior (up to O(1/sharpness)), flat outside, C-infinity.
    """
    return lo + softplus(x - lo, sharpness) - softplus(x - hi, sharpness)


def tanh_saturate(x: Array, limit: Array | float) -> Array:
    """Symmetric smooth saturation ``limit * tanh(x / limit)`` (slope 1 at 0)."""
    return limit * jnp.tanh(x / limit)


def hard_clip(x: Array, lo: Array | float, hi: Array | float) -> Array:
    """Explicit, documented hard clamp (gradient 0 outside). Use only where intended."""
    return jnp.clip(x, lo, hi)


def sigmoid(x: Array) -> Array:
    return jax.nn.sigmoid(x)


def wrap_angle(a: Array) -> Array:
    """Wrap to (-pi, pi]; smooth everywhere except at the branch cut."""
    return safe_atan2(jnp.sin(a), jnp.cos(a))
