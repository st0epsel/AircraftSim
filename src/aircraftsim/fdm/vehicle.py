"""Vehicle interface and the generic physics step.

A *vehicle* is an ``equinox.Module`` whose array leaves are its (differentiable)
parameters and whose static fields are its configuration (design rule 2). It
implements

* ``controller(state, cmd, dt) -> (act_cmd, ctrl_next, outputs)``: the onboard
  flight controller / command mapping, evaluated once per physics step (ZOH);
* ``dynamics(rb, act, ext, act_cmd, cmd, env, gust) -> ((rb_dot, act_dot, ext_dot), outputs)``:
  the continuous dynamics integrated by RK4;
* ``initial_state(...)`` helpers.

``step`` is the single pure function the rest of the code builds on (design rule 1)::

    state_next, outputs = step(vehicle, env, state, cmd, key, dt)
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .atmosphere import isa, turbulence_step
from .integrators import INTEGRATORS
from .rigid_body import RigidBodyState
from .rotations import euler_from_quat, quat_to_dcm
from .smooth import safe_atan2, safe_norm
from .terrain import ground
from .types import Command, Environment, SimState

Array = jax.Array


class Vehicle(eqx.Module):
    """Base class; see module docstring."""

    def controller(self, state: SimState, cmd: Command, dt: float):  # pragma: no cover - abstract
        raise NotImplementedError

    def control(self, state: SimState, cmd: Command, dt: float, env: Environment):
        """The same for a controller that also measures the airspeed."""
        return self.controller(state, cmd, dt)

    def dynamics(self, rb, act, ext, act_cmd, cmd, env, gust):  # pragma: no cover - abstract
        raise NotImplementedError

    def from_torque(self, u, cmd, env=None, state=None) -> Array:  # pragma: no cover - abstract
        """``act_cmd`` for flight code that commands [roll, pitch, yaw, throttle]."""
        raise NotImplementedError

    def from_actuators(self, u, cmd, env=None, state=None) -> Array:  # pragma: no cover
        """``act_cmd`` for flight code that commands every actuator as a share of its range."""
        raise NotImplementedError

    def make_state(self, rb: RigidBodyState, act=None, ext=None, ctrl=None) -> SimState:
        z = lambda n: jnp.zeros((n,), dtype=rb.pos.dtype)
        return SimState(
            rb=rb,
            act=z(self.n_act) if act is None else jnp.asarray(act, rb.pos.dtype),
            ext=z(self.n_ext) if ext is None else jnp.asarray(ext, rb.pos.dtype),
            ctrl=z(self.n_ctrl) if ctrl is None else jnp.asarray(ctrl, rb.pos.dtype),
            gust=z(3),
            t=jnp.zeros((), rb.pos.dtype),
        )


class AirData(eqx.Module):
    rho: Array
    speed_of_sound: Array
    v_rel_b: Array  # body-axis velocity relative to the air mass
    airspeed: Array
    airspeed_safe: Array  # sqrt(Va^2 + v0^2): used in non-dimensional rates
    alpha: Array
    beta: Array
    qbar: Array
    mach: Array
    altitude: Array  # MSL altitude [m]
    height_agl: Array  # height above the ground below [m]


def air_data(rb: RigidBodyState, env: Environment, gust: Array) -> AirData:
    r = quat_to_dcm(rb.quat)
    wind_b = r.T @ (env.wind_ned + gust)
    v = rb.vel - wind_b
    va = safe_norm(v)
    alpha = safe_atan2(v[2], v[0])
    beta = safe_atan2(v[1], jnp.sqrt(v[0] * v[0] + v[2] * v[2] + 1e-12))
    h_agl = ground(env.terrain, rb.pos[:2])[0] - rb.pos[2]
    alt = env.origin_alt + (-rb.pos[2])
    atm = isa(alt, env.delta_temperature)
    qbar = 0.5 * atm.rho * va * va
    return AirData(
        rho=atm.rho,
        speed_of_sound=atm.speed_of_sound,
        v_rel_b=v,
        airspeed=va,
        airspeed_safe=jnp.sqrt(va * va + 0.25),
        alpha=alpha,
        beta=beta,
        qbar=qbar,
        mach=va / atm.speed_of_sound,
        altitude=alt,
        height_agl=h_agl,
    )


def step(
    vehicle: Vehicle,
    env: Environment,
    state: SimState,
    cmd: Command,
    key: Array,
    dt: float,
    integrator: str = "rk4",
) -> tuple[SimState, dict]:
    """Advance one physics step of length ``dt`` (pure, jit/vmap/grad-able)."""
    act_cmd, ctrl_next, ctrl_out = vehicle.control(state, cmd, dt, env)
    return advance(vehicle, env, state, cmd, act_cmd, ctrl_next, ctrl_out, key, dt, integrator)


def advance(
    vehicle: Vehicle,
    env: Environment,
    state: SimState,
    cmd: Command,
    act_cmd: Array,
    ctrl_next: Array,
    ctrl_out: dict,
    key: Array,
    dt: float,
    integrator: str = "rk4",
) -> tuple[SimState, dict]:
    """The physics of one step, with the actuator command of whichever controller flies."""
    ad0 = air_data(state.rb, env, state.gust)
    gust_next = turbulence_step(state.gust, ad0.airspeed, env.turb_sigma, env.turb_length, key, dt)

    def f(x):
        rb, act, ext = x
        return vehicle.dynamics(rb, act, ext, act_cmd, cmd, env, state.gust)

    (rb, act, ext), out = INTEGRATORS[integrator](f, (state.rb, state.act, state.ext), dt)
    rb = rb.normalized()
    out = dict(out)
    out.update(ctrl_out)
    out["act_cmd"] = act_cmd
    return SimState(rb, act, ext, ctrl_next, gust_next, state.t + dt), out


def substeps(vehicle, env, state, cmd, key, dt, n: int, integrator: str = "rk4", peaks=None):
    """``n`` physics steps under a constant command (zero-order hold) via ``lax.scan``.

    Returns the final state and the outputs of the *last* substep. ``peaks(outputs) ->
    pytree`` (optional) is evaluated at every substep and its element-wise maximum over the
    ``n`` substeps is returned as ``outputs["peaks"]``, so short events (a touchdown spike)
    are not missed when only one output per frame is kept.
    """
    keys = jax.random.split(key, n)

    def body(s, k):
        s2, out = step(vehicle, env, s, cmd, k, dt, integrator)
        return s2, (out if peaks is None else (out, peaks(out)))

    state, outs = jax.lax.scan(body, state, keys)
    if peaks is not None:
        outs, pk = outs
    last = jax.tree.map(lambda x: x[-1], outs)
    if peaks is not None:
        last = dict(last)
        last["peaks"] = jax.tree.map(lambda x: jnp.max(x, axis=0), pk)
    return state, last


def standard_outputs(rb: RigidBodyState, ad: AirData) -> dict:
    return {
        "airspeed": ad.airspeed,
        "alpha": ad.alpha,
        "beta": ad.beta,
        "altitude": ad.altitude,
        "height_agl": ad.height_agl,
        "qbar": ad.qbar,
        "mach": ad.mach,
        "euler": euler_from_quat(rb.quat),
        "vel_ned": quat_to_dcm(rb.quat) @ rb.vel,
    }
