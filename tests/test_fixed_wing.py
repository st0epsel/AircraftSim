"""Differentiability rules + flight-dynamics sanity checks for the fixed-wing core."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from aircraftsim.aircraft import aerosonde
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps

DT = 1 / 240
KEY = jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def trimmed():
    v = aerosonde.build()
    env = Environment.make()
    tr = trim_fixed_wing(v, 25.0, 100.0, env)
    return v, env, tr


def run(v, env, s, cmd, seconds):
    n = int(round(seconds / DT))
    f = jax.jit(lambda s: substeps(v, env, s, cmd, KEY, DT, n))
    return f(s)


def test_trim_converges_and_holds_altitude(trimmed):
    v, env, tr = trimmed
    assert float(tr.residual_norm) < 1e-4
    assert 0.0 < float(tr.alpha) < 0.15
    s, out = run(v, env, tr.state, tr.command(v), 30.0)
    assert abs(float(out["altitude"]) - 100.0) < 3.0
    assert abs(float(out["airspeed"]) - 25.0) < 1.0


@pytest.mark.parametrize(
    "stick,idx,sign",
    [(1, 1, +1), (0, 0, +1), (2, 2, +1)],  # pitch back -> +q, roll right -> +p, yaw right -> +r
)
def test_control_response_signs(trimmed, stick, idx, sign):
    v, env, tr = trimmed
    cmd = tr.command(v)
    sticks = cmd.sticks.at[stick].set(0.3)
    cmd = eqx.tree_at(lambda c: c.sticks, cmd, sticks)
    s, _ = run(v, env, tr.state, cmd, 0.3)
    assert sign * float(s.rb.omega[idx]) > 0.05


def test_stabilised_mode_levels_wings(trimmed):
    v, env, tr = trimmed
    rb = eqx.tree_at(lambda r: r.quat, tr.state.rb, quat_from_euler(0.6, tr.alpha, 0.0))
    s0 = eqx.tree_at(lambda s: s.rb, tr.state, rb)
    cmd = eqx.tree_at(lambda c: c.mode, tr.command(v), jnp.ones(()))
    _, out = run(v, env, s0, cmd, 8.0)
    assert abs(float(out["euler"][0])) < 0.05


def _final_scalar(v, env, s, cmd, n):
    s2, _ = substeps(v, env, s, cmd, KEY, DT, n)
    return s2.rb.pos[2] + s2.rb.vel[0] + jnp.sum(s2.rb.omega) + s2.ext[0] * 1e-3


def test_check_grads_step_wrt_state_params_controls(x64):
    v = aerosonde.build()
    env = Environment.make()
    tr = trim_fixed_wing(v, 25.0, 100.0, env)
    cmd = tr.command(v)
    f = lambda vv, ss, cc: _final_scalar(vv, env, ss, cc, 3)
    check_grads(f, (v, tr.state, cmd), order=1, modes=("rev",), atol=1e-5, rtol=1e-5, eps=1e-6)


EDGE_STATES = {
    "rest_on_ground": dict(pos=(0, 0, -0.35), vel=(0, 0, 0), eul=(0, 0, 0)),
    "zero_airspeed_air": dict(pos=(0, 0, -50), vel=(0, 0, 0), eul=(0, 0, 0)),
    "inverted": dict(pos=(0, 0, -50), vel=(20, 0, 0), eul=(np.pi, 0, 0)),
    "deep_stall": dict(pos=(0, 0, -50), vel=(10, 0, 17), eul=(0, 0.2, 0)),
    "vertical": dict(pos=(0, 0, -50), vel=(15, 0, 0), eul=(0, np.pi / 2, 0)),
    "tail_slide": dict(pos=(0, 0, -50), vel=(-8, 0, 0), eul=(0, 1.2, 0)),
}


# One compiled gradient shared by every edge state and mode (same shapes -> no re-tracing).
_edge_grad = eqx.filter_jit(
    jax.grad(lambda vv, ss, cc, env: _final_scalar(vv, env, ss, cc, 5), argnums=(0, 1))
)


@pytest.mark.parametrize("name", list(EDGE_STATES))
def test_no_nan_gradients_at_edge_states(name):
    v = aerosonde.build()
    env = Environment.make()
    e = EDGE_STATES[name]
    rb = RigidBodyState.make(
        pos=e["pos"], vel=e["vel"], quat=quat_from_euler(*map(float, e["eul"]))
    )
    s = v.make_state(rb)
    for mode in (0.0, 1.0):
        cmd = Command.make(throttle=0.5, mode=mode)
        leaves = jax.tree.leaves(_edge_grad(v, s, cmd, env))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves), name


def test_vmap_4096_envs(trimmed):
    v, env, tr = trimmed
    n = 4096
    keys = jax.random.split(KEY, n)
    dv = jax.random.normal(KEY, (n, 3)) * 0.5
    states = jax.vmap(lambda d: eqx.tree_at(lambda s: s.rb.vel, tr.state, tr.state.rb.vel + d))(dv)
    cmd = tr.command(v)
    f = jax.jit(jax.vmap(lambda s, k: substeps(v, env, s, cmd, k, DT, 24)))
    s2, out = f(states, keys)
    assert s2.rb.pos.shape == (n, 3)
    assert bool(jnp.all(jnp.isfinite(s2.rb.pos)))


def test_bptt_gradient_matches_finite_differences(x64):
    v = aerosonde.build()
    env = Environment.make()
    tr = trim_fixed_wing(v, 25.0, 100.0, env)
    cmd0 = tr.command(v)
    n = int(5.0 / DT)

    def final_alt(de_trim):
        cmd = eqx.tree_at(lambda c: c.trim, cmd0, cmd0.trim.at[1].add(de_trim))
        s2, _ = substeps(v, env, tr.state, cmd, KEY, DT, n)
        return -s2.rb.pos[2]

    g = jax.grad(final_alt)(0.0)
    h = 1e-4
    fd = (final_alt(h) - final_alt(-h)) / (2 * h)
    assert np.isfinite(float(g)) and float(g) > 0  # pulling (positive pitch trim) climbs
    np.testing.assert_allclose(float(g), float(fd), rtol=1e-3)
