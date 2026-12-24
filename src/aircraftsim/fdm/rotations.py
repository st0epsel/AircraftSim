"""Quaternion and frame utilities.

Conventions (used everywhere in the core):

* Inertial frame: local NED (north, east, down), origin at a local reference point.
* Body frame: FRD (forward, right, down), origin at the centre of gravity.
* Quaternion ``q = [w, x, y, z]`` (scalar first) rotates body vectors into NED:
  ``v_ned = R(q) @ v_body``.
* Euler angles are ZYX (yaw psi, pitch theta, roll phi). They are only used
  for initial conditions, outputs and controllers, never as integrated states.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .smooth import safe_atan2, safe_norm

Array = jax.Array


def quat_mul(a: Array, b: Array) -> Array:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_conj(q: Array) -> Array:
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_normalize(q: Array) -> Array:
    return q / safe_norm(q, keepdims=True)


def quat_to_dcm(q: Array) -> Array:
    """Rotation matrix R (body -> NED) from a unit quaternion."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = jnp.stack(
        [
            jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )
    return r


def rotate(q: Array, v_body: Array) -> Array:
    """Body -> NED."""
    return quat_to_dcm(q) @ v_body


def rotate_inv(q: Array, v_ned: Array) -> Array:
    """NED -> body."""
    return quat_to_dcm(q).T @ v_ned


def quat_derivative(q: Array, omega_body: Array) -> Array:
    """dq/dt = 0.5 * q ⊗ [0, omega] for body angular rate omega."""
    w0 = jnp.concatenate(
        [jnp.zeros(omega_body.shape[:-1] + (1,), omega_body.dtype), omega_body], -1
    )
    return 0.5 * quat_mul(q, w0)


def quat_from_euler(phi: Array, theta: Array, psi: Array) -> Array:
    cr, sr = jnp.cos(phi / 2), jnp.sin(phi / 2)
    cp, sp = jnp.cos(theta / 2), jnp.sin(theta / 2)
    cy, sy = jnp.cos(psi / 2), jnp.sin(psi / 2)
    return jnp.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        axis=-1,
    )


def euler_from_quat(q: Array) -> Array:
    """ZYX Euler angles [phi, theta, psi]; NaN-safe (pitch via atan2, not asin)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    phi = safe_atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    s = jnp.clip(2 * (w * y - x * z), -1.0, 1.0)
    theta = safe_atan2(s, jnp.sqrt(jnp.maximum(1 - s * s, 0.0) + 1e-12))
    psi = safe_atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return jnp.stack([phi, theta, psi], axis=-1)


def quat_to_rotvec(q: Array) -> Array:
    """Rotation vector (axis * angle) of q, choosing the short way (w >= 0)."""
    q = jnp.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = safe_norm(v, keepdims=True)
    angle = 2 * safe_atan2(s[..., 0], q[..., 0])[..., None]
    # angle / s -> 2 as s -> 0; use a series-safe ratio.
    ratio = jnp.where(s > 1e-6, angle / s, 2.0)
    return v * ratio


def skew(v: Array) -> Array:
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = jnp.zeros_like(x)
    return jnp.stack(
        [jnp.stack([o, -z, y], -1), jnp.stack([z, o, -x], -1), jnp.stack([-y, x, o], -1)], -2
    )
