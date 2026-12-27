"""Quadrotor: hover, Acro / Angle controller behaviour, ground handling and the
differentiability rules (check_grads, NaN-free gradients at edge states, vmap)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from aircraftsim.aircraft import quad_x250
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import step, substeps

DT = 1 / 480
KEY = jax.random.PRNGKey(0)
DEG = np.pi / 180


@pytest.fixture(scope="module")
def quad():
    v = quad_x250.build()
    return v, Environment.make(), float(v.hover_throttle())


def _trace(v, env, s, cmd, seconds):
    """Physics steps under a constant command; returns the final state and the stacked
    (state, outputs) history."""

    def body(s, _):
        s2, out = step(v, env, s, cmd, KEY, DT)
        return s2, (s2, out)

    return jax.lax.scan(body, s, None, length=int(round(seconds / DT)))


_trace = eqx.filter_jit(_trace)


def _with_attitude(s, phi, theta, psi):
    return eqx.tree_at(lambda x: x.rb.quat, s, quat_from_euler(phi, theta, psi))


@pytest.mark.parametrize("mode", [0.0, 1.0])
def test_hover_holds(quad, mode):
    v, env, thr = quad
    s0 = v.hover_state(10.0)
    s, _ = _trace(v, env, s0, Command.make(throttle=thr, mode=mode), 5.0)
    np.testing.assert_allclose(np.asarray(s.rb.pos), [0, 0, -10.0], atol=0.05)
    assert float(jnp.max(jnp.abs(s.rb.omega))) < 1e-3


@pytest.mark.parametrize("axis, stick", [(0, "roll"), (1, "pitch"), (2, "yaw")])
def test_acro_tracks_rate_with_correct_sign(quad, axis, stick):
    v, env, thr = quad
    cmd = Command.make(throttle=thr, mode=0.0, **{stick: 0.5})
    s, (hist, out) = _trace(v, env, v.hover_state(20.0), cmd, 0.5)
    des = float(out["rates_des"][-1, axis])
    assert des > 0  # roll right / pitch up / yaw right are positive body rates
    np.testing.assert_allclose(float(s.rb.omega[axis]), des, rtol=0.08)
    others = np.delete(np.asarray(s.rb.omega), axis)
    assert np.max(np.abs(others)) < 0.05 * des  # little cross-coupling


@pytest.mark.parametrize("axis, stick", [(0, "roll"), (1, "pitch")])
def test_angle_mode_reaches_tilt_without_oscillation(quad, axis, stick):
    v, env, thr = quad
    cmd = Command.make(throttle=thr, mode=1.0, **{stick: 0.5})
    _, (hist, out) = _trace(v, env, v.hover_state(20.0), cmd, 2.0)
    ang = np.asarray(out["euler"][:, axis])
    target = 0.5 * float(v.gains.tilt_max)
    assert abs(ang[-1] - target) < 0.5 * DEG
    assert ang.max() < target + 1.0 * DEG  # no overshoot to speak of
    late = ang[int(1.0 / DT) :]
    assert np.ptp(late) < 0.5 * DEG  # settled, no sustained oscillation


def test_angle_mode_recovers_from_inverted(quad):
    v, env, _ = quad
    s0 = _with_attitude(v.hover_state(30.0), np.pi - 0.05, 0.1, 0.3)
    s, (_, out) = _trace(v, env, s0, Command.make(throttle=0.5, mode=1.0), 2.0)
    eul = np.asarray(out["euler"][-1])
    assert abs(eul[0]) < 1 * DEG and abs(eul[1]) < 1 * DEG


def test_airmode_keeps_attitude_authority_at_full_throttle(quad):
    v, env, _ = quad
    cmd = Command.make(throttle=1.0, roll=1.0, mode=0.0)
    s, (_, out) = _trace(v, env, v.hover_state(50.0), cmd, 0.3)
    w = np.asarray(s.act)
    assert w.max() <= float(v.w_max) * 1.01  # motors limited
    assert float(s.rb.omega[0]) > 0.8 * float(out["rates_des"][-1, 0])  # roll still tracked


def test_ground_rest_arming_and_takeoff(quad):
    v, env, thr = quad
    z0 = -float(jnp.max(v.contacts.points[:, 2]))
    s0 = v.make_state(RigidBodyState.make(pos=(0.0, 0.0, z0)))
    s, (_, out) = _trace(v, env, s0, Command.make(throttle=0.0, arm=0.0), 2.0)
    mg = float(v.mass) * float(env.g)
    np.testing.assert_allclose(float(out["gear_load"][-1]), mg, rtol=0.02)
    assert float(jnp.max(s.act)) < 1e-6  # disarmed: motors off
    s, _ = _trace(v, env, s, Command.make(throttle=0.0, arm=1.0, mode=1.0), 1.0)
    assert abs(float(s.rb.pos[2]) - z0) < 0.01 and float(jnp.max(jnp.abs(s.rb.omega))) < 1e-2
    s, _ = _trace(v, env, s, Command.make(throttle=thr + 0.1, arm=1.0, mode=1.0), 2.0)
    assert -float(s.rb.pos[2]) > 1.0  # lifted off


def _final_scalar(v, env, s, cmd, n):
    s2, _ = substeps(v, env, s, cmd, KEY, DT, n)
    return s2.rb.pos[2] + s2.rb.vel[0] + jnp.sum(s2.rb.omega) + 1e-3 * jnp.sum(s2.act)


def test_check_grads_wrt_params_state_controls(x64):
    v = quad_x250.build()
    env = Environment.make()
    s = _with_attitude(v.hover_state(10.0), 0.2, -0.1, 0.3)
    s = eqx.tree_at(lambda x: x.rb.omega, s, jnp.array([0.3, -0.2, 0.1]))
    cmd = Command.make(roll=0.2, pitch=-0.1, yaw=0.1, throttle=0.35, mode=0.5)
    # Physical parameters span 1e-7 (k_T) to 1e3 (w_max): check gradients w.r.t. *relative*
    # changes p * (1 + d), the natural parameterisation for sys-ID, so one finite-difference
    # step size fits every leaf.
    params, static = eqx.partition(v, eqx.is_inexact_array)

    def f(d, ss, cc):
        vv = eqx.combine(jax.tree.map(lambda x, di: x * (1 + di), params, d), static)
        return _final_scalar(vv, env, ss, cc, 3)

    d0 = jax.tree.map(jnp.zeros_like, params)
    check_grads(f, (d0, s, cmd), order=1, modes=("rev",), atol=1e-5, rtol=1e-5, eps=1e-6)


EDGE_STATES = {
    "on_ground_disarmed": dict(pos=(0, 0, -0.03), vel=(0, 0, 0), eul=(0, 0, 0), arm=0.0),
    "on_ground_armed": dict(pos=(0, 0, -0.03), vel=(0, 0, 0), eul=(0, 0, 0), arm=1.0),
    "inverted": dict(pos=(0, 0, -20), vel=(0, 0, 0), eul=(np.pi, 0, 0), arm=1.0),
    "vertical": dict(pos=(0, 0, -20), vel=(5, 0, 0), eul=(0, np.pi / 2, 0), arm=1.0),
    "fast_forward": dict(pos=(0, 0, -20), vel=(30, 2, -3), eul=(0, -0.6, 0), arm=1.0),
    "free_fall_off": dict(pos=(0, 0, -20), vel=(0, 0, 10), eul=(0.3, 0, 0), arm=0.0),
}

_edge_grad = eqx.filter_jit(
    jax.grad(lambda vv, ss, cc, env: _final_scalar(vv, env, ss, cc, 5), argnums=(0, 1, 2))
)


@pytest.mark.parametrize("name", list(EDGE_STATES))
def test_no_nan_gradients_at_edge_states(name):
    v = quad_x250.build()
    env = Environment.make()
    e = EDGE_STATES[name]
    rb = RigidBodyState.make(pos=e["pos"], vel=e["vel"], quat=quat_from_euler(*e["eul"]))
    s = v.make_state(rb)
    for mode, thr in ((0.0, 0.0), (1.0, 0.5)):
        cmd = Command.make(throttle=thr, mode=mode, arm=e["arm"])
        leaves = jax.tree.leaves(_edge_grad(v, s, cmd, env))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves), (name, mode)


def test_vmap_many_quads():
    v = quad_x250.build()
    env = Environment.make()
    n = 1024
    s0 = v.hover_state(10.0)
    rolls = jnp.linspace(-1, 1, n)
    batch = jax.vmap(
        lambda r: substeps(v, env, s0, Command.make(roll=r, throttle=0.3, mode=1.0), KEY, DT, 48)
    )
    s, out = jax.jit(batch)(rolls)
    assert s.rb.pos.shape == (n, 3)
    assert bool(jnp.all(jnp.isfinite(s.rb.pos)))
    phi = np.asarray(out["euler"][:, 0])
    assert phi[0] < 0 < phi[-1]  # left stick rolls left, right stick rolls right


@pytest.mark.parametrize("lock, sent", [(0.0, 1.0), (1.0, 0.0)])
def test_mode_lock_overrides_the_switch(lock, sent):
    v = quad_x250.build(mode_lock=lock)
    env = Environment.make()
    s = v.hover_state(10.0)
    cmd = Command.make(roll=0.5, throttle=float(v.hover_throttle()), mode=sent)
    _, out = step(v, env, s, cmd, KEY, DT)
    assert float(out["mode"]) == lock
    s, _ = _trace(v, env, s, cmd, 1.5)
    phi = float(np.arctan2(2 * (s.rb.quat[0] * s.rb.quat[1] + s.rb.quat[2] * s.rb.quat[3]),
                           1 - 2 * (s.rb.quat[1] ** 2 + s.rb.quat[2] ** 2)))  # fmt: skip
    if lock == 1.0:  # Angle: holds roll * tilt_max = 22.5 deg
        assert abs(phi - 0.5 * float(v.gains.tilt_max)) < 3 * DEG
    else:  # Acro: keeps rolling at the commanded rate (flips past the tilt limit)
        assert abs(float(s.rb.omega[0])) > 1.0
