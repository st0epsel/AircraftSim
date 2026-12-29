"""The one model for every aircraft of the editor (docs/concepts/control-setups.md): hover,
transition and wing flight, tilting motors, gradients, and flight code on it."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from aircraftsim.aircraft import lookup
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import step, substeps
from aircraftsim.hangar import hover, spec

VTOL = ("winged_quad", "tiltrotor")
ENV, KEY, DT = Environment.make(), jax.random.PRNGKey(0), 1 / 480


@pytest.fixture(scope="module", params=VTOL)
def vtol(request):
    return request.param, lookup(request.param).build()


def command(roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, transition=0.0, mode=1.0, arm=1.0):
    return Command(
        sticks=jnp.array([roll, pitch, yaw, throttle], jnp.result_type(float)),
        mode=jnp.asarray(mode, jnp.result_type(float)),
        trim=jnp.zeros(3),
        aux=jnp.zeros(10).at[jnp.array([2, 3])].set(jnp.array([arm, transition])),
    )


@eqx.filter_jit
def fly(v, s, cmd, seconds):
    """State and outputs over a whole flight with constant sticks."""

    def body(s, _):
        s2, o = step(v, ENV, s, cmd, KEY, DT)
        return s2, (s2.rb, o["euler"], o["airspeed"], o["wing_share"], s2.act)

    return jax.lax.scan(body, s, None, length=int(seconds / DT))


def test_abilities_follow_from_the_parts():
    can = lambda n: (lookup(n).hovers, lookup(n).glides)
    assert can("winged_quad") == can("tiltrotor") == (True, True)
    assert can("ultra_stick") == (False, True)
    s = spec.load("winged_quad")
    lifting = [p for p, up in zip(hover.thrusters(s), hover.lifting(s), strict=True) if up]
    assert len(lifting) == 4 and s.hovers
    gone = {p.id for p in lifting[:2]}
    less = s.model_copy(update={"parts": [p for p in s.parts if p.id not in gone]})
    assert not less.hovers and hover.why_not(less) and less.glides


def test_hover_holds(vtol):
    _, v = vtol
    assert 0.2 < float(v.hover_throttle()) < 0.8
    s, (rb, euler, *_) = fly(v, v.hover_state(20.0), command(throttle=v.hover_throttle()), 3.0)
    assert float(jnp.max(jnp.abs(rb.pos[:, 2] + 20))) < 0.5
    assert float(jnp.max(jnp.abs(euler[:, :2]))) < np.radians(5)
    np.testing.assert_allclose(s.rb.omega, 0, atol=0.03)


def test_full_throttle_climb_stays_upright(vtol):
    """The air on its tail from above pulls the nose up; Angle mode, their default, holds it."""
    from aircraftsim.hangar import setups

    name, v = vtol
    assert setups.of(name).first.mode == "angle"
    s, (rb, euler, *_) = fly(v, v.hover_state(20.0), command(throttle=1.0), 5.0)
    assert float(s.rb.pos[2]) < -40 and float(jnp.max(jnp.abs(euler[:, :2]))) < np.radians(35)


@pytest.mark.parametrize("axis", ["roll", "pitch", "yaw"])
def test_signs_in_hover(vtol, axis):
    _, v = vtol
    v = eqx.tree_at(lambda q: q.law.lock, v, -jnp.ones(()))  # Acro, which their setup rules out
    cmd = command(throttle=v.hover_throttle(), mode=0.0, **{axis: 0.4})
    _, (rb, *_) = fly(v, v.hover_state(20.0), cmd, 0.6)
    i = ("roll", "pitch", "yaw").index(axis)
    rate = np.asarray(rb.omega[-1])
    assert rate[i] > 0.1 and rate[i] == max(rate, key=abs), rate


def test_transition_and_back(vtol):
    """From hover to flying on the wing and back again, with nothing but the switch."""
    name, v = vtol
    s, (rb, euler, speed, share, act) = fly(
        v, v.hover_state(30.0), command(throttle=0.75, transition=1.0), 10.0
    )
    assert float(share[0]) < 0.1 and float(share[-1]) > 0.98
    assert float(speed[-1]) > float(v.law.speeds[1])
    assert -60 < float(rb.pos[:, 2].min()) and float(rb.pos[:, 2].max()) < -20
    assert float(jnp.max(jnp.abs(euler[:, :2]))) < np.radians(40)
    lifting = np.asarray((v.lift > 0) & (v.forward == 0))
    np.testing.assert_allclose(np.asarray(act[-1, -v.n_motors :])[lifting], 0, atol=0.02)
    if name == "tiltrotor":
        tilt = np.degrees(act[:, v.n_surf : v.n_surf + v.n_tilt])
        assert np.all(tilt[0] > 85) and np.all(np.abs(tilt[-1]) < 5)
    s, (rb, euler, speed, share, _) = fly(v, s, command(throttle=v.hover_throttle()), 14.0)
    assert float(share[-1]) < 0.02 and float(speed[-1]) < 0.6 * float(v.law.speeds[0])
    assert float(jnp.max(jnp.abs(euler[-960:, :2]))) < np.radians(12)
    assert float(rb.pos[:, 2].max()) < -5


def test_wing_flight_is_trimmed(vtol):
    name, v = vtol
    tr = trim_fixed_wing(v, lookup(name).cruise_speed, 100.0)
    assert float(tr.residual_norm) < 0.05
    cmd = tr.command(v)
    s, o = substeps(v, ENV, tr.state, cmd, KEY, DT, 480)
    assert abs(float(s.rb.pos[2] - tr.state.rb.pos[2])) < 1.5


def test_a_tilting_motor_reacts_on_the_aircraft():
    """Thrust line and hub follow the servo; the momentum of the propeller pushes back."""
    v = lookup("tiltrotor").build()
    up, ahead = v.tilts.hover, v.tilts.wing
    pos0, axis0, *_ = v.thrusters(up)
    pos1, axis1, *_ = v.thrusters(ahead)
    turning = np.asarray(v.forward) > 0
    np.testing.assert_allclose(np.asarray(axis0)[turning], [[0, 0, -1]] * 2, atol=0.03)
    np.testing.assert_allclose(np.asarray(axis1)[turning], [[1, 0, 0]] * 2, atol=0.03)
    assert np.all(np.linalg.norm(np.asarray(pos1 - pos0), axis=1)[turning] > 0.01)
    np.testing.assert_allclose(np.asarray(pos1)[~turning], np.asarray(pos0)[~turning], atol=1e-6)


def test_thrust_falls_in_a_climb():
    """The same motor commands lift less in a climb and more in a descent, unlike the old quad's."""
    v = lookup("winged_quad").build()
    s, duty = v.hover_state(20.0), float(v.hover_throttle())
    push = []
    for climb in (-3.0, 0.0, 6.0):
        rb = eqx.tree_at(lambda r: r.vel, s.rb, jnp.array([0.0, 0.0, -climb]))
        out = v.dynamics(rb, s.act, s.ext, s.act, command(throttle=duty), ENV, jnp.zeros(3))[-1]
        push.append(float(jnp.sum(out["thrust"])))
    assert push[0] > 1.03 * push[1] and push[2] < 0.93 * push[1], push


def test_flight_code_levels(vtol):
    _, v = vtol
    s, h = v.hover_state(20.0), float(v.hover_throttle())
    cmd = command(throttle=h)
    n, k = v.n_surf, v.n_surf + v.n_tilt
    lifting = np.asarray(v.lift) > 0
    still = np.asarray(v.from_torque(jnp.array([0, 0, 0, 0.4]), cmd, ENV, s))
    for axis, arm in ((0, -v.prop.pos[:, 1]), (1, v.prop.pos[:, 0])):
        u = jnp.array([0, 0, 0, 0.4]).at[axis].set(0.3)
        more = np.asarray(v.from_torque(u, cmd, ENV, s)) - still
        side = np.asarray(arm)
        far = lifting & (np.abs(side) > 0.1)
        assert np.all(np.sign(more[k:][far]) == np.sign(side[far])), (axis, more)
        assert np.abs(more[:n]).max() > 0.02  # the surfaces help
    u = jnp.concatenate([jnp.ones(n), jnp.ones(k - n), jnp.full(v.n_motors, 0.3)])
    act = np.asarray(v.from_actuators(u, cmd, ENV, s))
    np.testing.assert_allclose(act[:k], v.act_max[:k], atol=0.03)
    np.testing.assert_allclose(act[k:], 0.3, atol=0.01)
    assert np.all(np.asarray(v.from_actuators(u, command(arm=0.0), ENV, s))[k:] == 0)


# ----------------------------------------------------------------------- differentiability
def _end(v, s, cmd, n):
    s, _ = substeps(v, ENV, s, cmd, KEY, DT, n)
    return jnp.sum(s.rb.pos**2) * 1e-3 + jnp.sum(s.rb.vel) + jnp.sum(s.rb.omega) + s.rb.quat[1]


@pytest.mark.parametrize("name", VTOL)
def test_check_grads(name, x64):
    # An aircraft that an earlier test has loaded is kept, in float32.
    v = jax.tree.map(
        lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, lookup(name).build()
    )
    s = v.hover_state(20.0)
    s = eqx.tree_at(lambda x: x.rb.vel, s, jnp.array([9.0, 0.5, 0.3]))  # half way to the wing
    s = eqx.tree_at(lambda x: x.rb.quat, s, quat_from_euler(0.1, 0.05, 0.3))
    params, static = eqx.partition(v, eqx.is_inexact_array)

    def f(d, ss, cc):
        w = eqx.combine(jax.tree.map(lambda x, di: x * (1 + di), params, d), static)
        return _end(w, ss, cc, 2)

    d0 = jax.tree.map(jnp.zeros_like, params)
    cmd = command(0.2, -0.1, 0.1, 0.5, 0.7, mode=0.5)
    check_grads(f, (d0, s, cmd), order=1, modes=("rev",), atol=1e-4, rtol=1e-4, eps=1e-6)


EDGES = {
    "at rest, not armed": ((0, 0, 0), (0, 0, 0), 0.0, 0.0),
    "at rest, wing flight": ((0, 0, 0), (0, 0, 0), 1.0, 1.0),
    "upside down": ((0, 0, 0), (np.pi, 0, 0), 1.0, 0.0),
    "nose up": ((0, 0, -5), (0, np.pi / 2, 0), 1.0, 0.5),
    "fast": ((35, 2, 1), (0.2, -0.2, 0), 1.0, 1.0),
    "falling": ((0, 0, 15), (0, 0, 0), 0.0, 0.0),
}
_edge_grad = eqx.filter_jit(jax.grad(lambda v, s, c: _end(v, s, c, 3), argnums=(0, 1, 2)))


def test_no_nan_gradients_at_the_edges(vtol):
    _, v = vtol
    for name, (vel, euler, arm, transition) in EDGES.items():
        rb = RigidBodyState.make(pos=(0, 0, -20.0), vel=vel, quat=quat_from_euler(*euler))
        for throttle in (0.0, 1.0):
            cmd = command(throttle=throttle, transition=transition, arm=arm)
            leaves = jax.tree.leaves(_edge_grad(v, v.make_state(rb), cmd))
            assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves), (name, throttle)


def test_vmap_over_sticks_and_aircraft(vtol):
    _, v = vtol
    s0, h = v.hover_state(20.0), v.hover_throttle()
    rolls = jnp.linspace(-1, 1, 64)
    end = jax.jit(jax.vmap(lambda r: substeps(v, ENV, s0, command(r, throttle=h), KEY, DT, 48)))
    s, out = end(rolls)
    assert bool(jnp.all(jnp.isfinite(s.rb.pos)))
    phi = np.asarray(out["euler"][:, 0])
    assert phi[0] < 0 < phi[-1]
