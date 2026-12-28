"""Soft spring-damper ground contact (design rule 4: no impulses, no events).

Each contact point (wheel or skid) is a spring-damper along the ground normal
with smooth (tanh-like) friction in the wheel's rolling and lateral directions,
the same structure as JSBSim's FGLGear. Flat ground at NED z = ground_z.

* penetration  d = z_point - ground_z  (> 0 when below ground)
* normal force N = softplus(k * softplus(d) + c * gate(d) * z_dot)   (never pulls)
* friction     F = -mu * N * v / sqrt(v^2 + eps^2)                     per direction
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .rotations import quat_to_dcm
from .smooth import safe_normalize, softplus

Array = jax.Array

# Rolling friction of wheels on grass. RC transmitters rarely have a brake channel, so this
# alone has to stop the aircraft (docs/concepts/ground-contact-and-crashes.md).
MU_ROLL_GRASS = 0.10


class ContactParams(eqx.Module):
    points: Array  # (n, 3) body-frame positions relative to CG [m]
    stiffness: Array  # (n,) [N/m]
    damping: Array  # (n,) [N s/m]
    mu_roll: Array  # (n,) rolling (longitudinal) friction coefficient
    mu_lat: Array  # (n,) lateral friction coefficient
    mu_brake: Array  # (n,) extra longitudinal friction at full brake
    steer_gain: Array  # (n,) steering angle per unit steer command [rad]
    force_scale: Array  # () smoothing scale for the normal force [N]
    pen_scale: Array  # () smoothing scale for penetration [m]
    v_eps: Array  # () friction smoothing velocity [m/s]


def make_contacts(
    points,
    mass: float,
    g: float = 9.81,
    static_deflection: float = 0.02,
    zeta: float = 0.7,
    load_share=None,
    mu_roll=MU_ROLL_GRASS,
    mu_lat=0.8,
    mu_brake=0.0,
    steer_gain=0.0,
):
    """Build contact params; stiffness from a target static deflection and load share."""
    pts = jnp.asarray(points, dtype=jnp.result_type(float))
    n = pts.shape[0]
    share = jnp.full((n,), 1.0 / n) if load_share is None else jnp.asarray(load_share)
    load = share * mass * g
    k = load / static_deflection
    m_eff = share * mass
    c = 2.0 * zeta * jnp.sqrt(k * m_eff)
    b = lambda v: jnp.broadcast_to(jnp.asarray(v, dtype=pts.dtype), (n,))
    return ContactParams(
        points=pts,
        stiffness=k,
        damping=c,
        mu_roll=b(mu_roll),
        mu_lat=b(mu_lat),
        mu_brake=b(mu_brake),
        steer_gain=b(steer_gain),
        force_scale=jnp.asarray(0.01 * mass * g),
        pen_scale=jnp.asarray(static_deflection * 0.05),
        v_eps=jnp.asarray(0.05),
    )


def concat_contacts(*cs: ContactParams) -> ContactParams:
    return ContactParams(
        points=jnp.concatenate([c.points for c in cs]),
        stiffness=jnp.concatenate([c.stiffness for c in cs]),
        damping=jnp.concatenate([c.damping for c in cs]),
        mu_roll=jnp.concatenate([c.mu_roll for c in cs]),
        mu_lat=jnp.concatenate([c.mu_lat for c in cs]),
        mu_brake=jnp.concatenate([c.mu_brake for c in cs]),
        steer_gain=jnp.concatenate([c.steer_gain for c in cs]),
        force_scale=cs[0].force_scale,
        pen_scale=cs[0].pen_scale,
        v_eps=cs[0].v_eps,
    )


def contact_wrench(
    c: ContactParams,
    pos: Array,
    vel_b: Array,
    quat: Array,
    omega: Array,
    steer: Array,
    brake: Array,
    ground_z: Array | float = 0.0,
):
    """Total contact force and moment (body axes, about CG), per-point normal loads and
    per-point kinematics ``{"depth": (n,) penetration [m] (> 0 below ground),
    "vn": (n,) velocity into the ground [m/s] (> 0 moving down)}``.

    The kinematics are diagnostics (crash / touchdown detection in ``sim/crash.py``); they
    do not feed back into the dynamics."""
    r = quat_to_dcm(quat)
    p_ned = pos[None, :] + c.points @ r.T  # (n, 3)
    v_b_pts = vel_b[None, :] + jnp.cross(omega[None, :], c.points)
    v_ned = v_b_pts @ r.T  # (n, 3)

    d = p_ned[:, 2] - ground_z
    pen = softplus(d, 1.0 / c.pen_scale)
    gate = jax.nn.sigmoid(d / c.pen_scale)
    n_raw = c.stiffness * pen + c.damping * gate * v_ned[:, 2]
    normal = softplus(n_raw, 1.0 / c.force_scale) * gate

    # Wheel rolling direction: body x rotated by the steering angle, projected on ground.
    ang = c.steer_gain * steer
    dir_b = jnp.stack([jnp.cos(ang), jnp.sin(ang), jnp.zeros_like(ang)], -1)
    dir_ned = dir_b @ r.T
    dir_h = safe_normalize(dir_ned[:, :2])
    lat_h = jnp.stack([-dir_h[:, 1], dir_h[:, 0]], -1)
    v_h = v_ned[:, :2]
    v_long = jnp.sum(v_h * dir_h, -1)
    v_lat = jnp.sum(v_h * lat_h, -1)
    mu_long = c.mu_roll + c.mu_brake * brake
    eps = c.v_eps
    f_long = -mu_long * normal * v_long / jnp.sqrt(v_long * v_long + eps * eps)
    f_lat = -c.mu_lat * normal * v_lat / jnp.sqrt(v_lat * v_lat + eps * eps)
    f_h = f_long[:, None] * dir_h + f_lat[:, None] * lat_h
    f_ned = jnp.concatenate([f_h, -normal[:, None]], -1)
    f_b = f_ned @ r  # rows: R^T f
    force = jnp.sum(f_b, 0)
    moment = jnp.sum(jnp.cross(c.points, f_b), 0)
    return force, moment, normal, {"depth": d, "vn": v_ned[:, 2]}
