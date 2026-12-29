"""Differentiable trim and linearisation.

* ``trim_fixed_wing``: straight-and-level (wings-level, flight-path angle 0) at a
  given airspeed and altitude. Unknowns z = [alpha, beta, da, de, dr, throttle, propeller
  speeds...]; residuals = [u_dot, v_dot, w_dot, p_dot, q_dot, r_dot, propeller speeds_dot...].
  Solved with Levenberg-Marquardt using ``jax.jacfwd`` (exact Jacobians).
* ``linearize``: exact A, B matrices of the continuous dynamics around a point
  (for LQR / gain design), again via ``jax.jacfwd``.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .rigid_body import RigidBodyState
from .rotations import quat_from_euler
from .types import Command, Environment, SimState
from .vehicle import step

Array = jax.Array

W_SCALE = 100.0  # propeller speeds are ~1e2..1e3, everything else ~1


def _n_props(vehicle) -> int:
    return getattr(vehicle, "n_props", 1)


def _gains(vehicle):
    """Of wing flight; an aircraft that can hover, too, has others besides."""
    law = getattr(vehicle, "law", None)
    return vehicle.gains if law is None else law.wing


class TrimResult(eqx.Module):
    state: SimState
    act_cmd: Array  # [da, de, dr, df, throttle], virtual surfaces (before any mixer)
    alpha: Array
    beta: Array
    residual_norm: Array
    iterations: int = eqx.field(static=True)

    def command(self, vehicle) -> Command:
        """Manual-mode command (sticks centred + trim offsets) that holds this trim. The switch
        for the transition stands on wing flight, for aircraft that also hover."""
        g = _gains(vehicle)
        da, de, dr, _, thr = (self.act_cmd[i] for i in range(5))
        trim = jnp.stack([da / g.da_max, -de / g.de_max, -dr / g.dr_max])
        return Command(
            sticks=jnp.stack([0.0 * thr, 0.0 * thr, 0.0 * thr, thr]),
            mode=jnp.zeros(()),
            trim=trim,
            aux=jnp.array([0.0, 0.0, 1.0, 1.0]),
        )


def _fw_state(vehicle, z, airspeed, altitude, env: Environment, heading):
    alpha, beta, da, de, dr, thr = (z[i] for i in range(6))
    vel = airspeed * jnp.stack(
        [jnp.cos(alpha) * jnp.cos(beta), jnp.sin(beta), jnp.sin(alpha) * jnp.cos(beta)]
    )
    quat = quat_from_euler(0.0 * alpha, alpha, heading + 0.0 * alpha)
    pos = jnp.stack([0.0 * alpha, 0.0 * alpha, -(altitude - env.origin_alt) + 0.0 * alpha])
    rb = RigidBodyState(pos, vel, quat, jnp.zeros(3))
    surf_v = jnp.stack([da, de, dr, 0.0 * da])  # virtual surfaces [da, de, dr, df]
    if hasattr(vehicle, "trim_act"):  # with the motors' ESCs
        act = act_cmd = vehicle.trim_act(surf_v, thr)
    else:
        act = vehicle.mix_surfaces(surf_v)  # physical actuators (identity unless mixed)
        act_cmd = jnp.concatenate([act, thr[None]])
    s = vehicle.make_state(rb, act=act, ext=vehicle.trim_ext(z[6:]))
    return s, act_cmd, jnp.concatenate([surf_v, thr[None]])


def _fw_residual(vehicle, z, airspeed, altitude, env, heading):
    s, act_cmd, _ = _fw_state(vehicle, z, airspeed, altitude, env, heading)
    cmd = Command.make()
    (rb_dot, _act_dot, ext_dot), _ = vehicle.dynamics(s.rb, s.act, s.ext, act_cmd, cmd, env, s.gust)
    # ext = [prop speeds, (charge), aero states...]; the charge is not in equilibrium, and the
    # aero states start in it (make_state).
    return jnp.concatenate([rb_dot.vel, rb_dot.omega, ext_dot[: _n_props(vehicle)] / W_SCALE])


def trim_fixed_wing(
    vehicle,
    airspeed: float,
    altitude: float,
    env: Environment | None = None,
    heading: float = 0.0,
    z0=None,
    iters: int = 60,
) -> TrimResult:
    env = Environment.make(origin_alt=0.0) if env is None else env
    if z0 is None:
        speeds = getattr(vehicle, "typical_prop_speeds", lambda: [300.0])()
        z0 = [0.05, 0.0, 0.0, -0.05, 0.0, 0.6, *(float(w) / W_SCALE for w in speeds)]
    zs = jnp.asarray(z0, dtype=jnp.result_type(float))
    scale = jnp.asarray([1.0] * 6 + [W_SCALE] * _n_props(vehicle), dtype=zs.dtype)

    def res(zs_):
        return _fw_residual(vehicle, zs_ * scale, airspeed, altitude, env, heading)

    res_j = jax.jit(res)
    jac_j = jax.jit(jax.jacfwd(res))
    lam = 1e-3
    r = res_j(zs)
    cost = float(r @ r)
    it = 0
    for it in range(iters):  # noqa: B007
        jm = jac_j(zs)
        a = jm.T @ jm
        gvec = jm.T @ r
        dz = -jnp.linalg.solve(a + lam * jnp.diag(jnp.diag(a) + 1e-9), gvec)
        z_new = zs + dz
        r_new = res_j(z_new)
        c_new = float(r_new @ r_new)
        if c_new < cost:
            zs, r, cost = z_new, r_new, c_new
            lam = max(lam / 3, 1e-9)
        else:
            lam = min(lam * 10, 1e6)
        if cost < 1e-14:
            break
    z = zs * scale
    s, _, act_virtual = _fw_state(vehicle, z, airspeed, altitude, env, heading)
    return TrimResult(s, act_virtual, z[0], z[1], jnp.sqrt(cost), it + 1)


def linearize(vehicle, env: Environment, state: SimState, cmd: Command, dt: float = 1e-3):
    """Discrete-time Jacobians of one physics step w.r.t. flat state and stick vector.

    Returns (A, B, unflatten) where x_{k+1} ≈ x* + A dx + B du.
    """
    from jax.flatten_util import ravel_pytree

    x0, unravel = ravel_pytree(state)
    key = jax.random.PRNGKey(0)

    def f(x, u):
        c = eqx.tree_at(lambda c_: c_.sticks, cmd, u)
        s2, _ = step(vehicle, env, unravel(x), c, key, dt)
        return ravel_pytree(s2)[0]

    a = jax.jacfwd(f, 0)(x0, cmd.sticks)
    b = jax.jacfwd(f, 1)(x0, cmd.sticks)
    return a, b, unravel
