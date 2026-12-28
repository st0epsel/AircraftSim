"""Flying wing: CFD-fitted / VLM-generated derivatives, elevon mixing, ground effect, launch
spawn, and the differentiability rules (check_grads, NaN-free edge states, vmap)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from aircraftsim.aircraft import aerosonde, flying_wing
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import AirData, step, substeps

DT = 1 / 240
KEY = jax.random.PRNGKey(0)
DEG = np.pi / 180


@pytest.fixture(scope="module")
def trimmed():
    v = flying_wing.build()
    env = Environment.make()
    return v, env, trim_fixed_wing(v, 14.0, 60.0, env)


def airdata_at(alpha, V=14.0, rho=1.225):
    a = jnp.asarray(alpha)
    return AirData(
        rho=jnp.asarray(rho),
        speed_of_sound=jnp.asarray(340.3),
        v_rel_b=V * jnp.stack([jnp.cos(a), 0.0 * a, jnp.sin(a)]),
        airspeed=jnp.asarray(V),
        airspeed_safe=jnp.sqrt(jnp.asarray(V) ** 2 + 0.25),
        alpha=a,
        beta=0.0 * a,
        qbar=jnp.asarray(0.5 * rho * V * V),
        mach=jnp.asarray(V / 340.3),
        altitude=jnp.asarray(100.0),
        height_agl=jnp.asarray(100.0),
    )


def run(v, env, s, cmd, seconds):
    n = int(round(seconds / DT))
    return jax.jit(lambda s: substeps(v, env, s, cmd, KEY, DT, n))(s)


def test_spec_is_physical():
    spec = flying_wing.load_spec()
    k = spec["coefficients"]
    # CFD drag polar: CD = CD0 + CL^2 / (pi e AR) lumps the induced drag and the profile-drag
    # rise with lift, so e is well below a planform's Oswald factor
    assert 0.2 < k["e"] < 1.0 and 0.01 < k["CD0"] < 0.04
    assert k["Cma"] < 0 and k["Cmq"] < 0  # statically stable, pitch damping
    assert k["Clb"] < 0 and k["Cnb"] > 0  # dihedral effect (sweep + 6 deg), weathercock (winglets)
    assert k["Clp"] < 0 and k["Cnr"] < 0  # roll and yaw damping
    assert k["Clda"] > 0 and k["Cmde"] < 0  # +da rolls right, +de (TE down) pitches down
    assert 0.08 < spec["static_margin"] < 0.12
    assert abs(spec["geometry"]["dihedral_deg"] - 6.0) < 1e-9  # as built and in the CFD runs
    v = flying_wing.build()
    assert abs(float(v.mass) - 0.85) < 1e-6
    j = np.asarray(v.inertia)
    assert np.all(np.linalg.eigvalsh(j) > 0) and j[2, 2] > j[0, 0] > j[1, 1]
    bat_x = flying_wing.mass_items(spec)[-1][1][0]
    assert -0.08 < bat_x < 0.20  # battery fits in the pod


def test_model_reproduces_cfd():
    """The fitted lift / drag / moment curves match the CFD runs they came from (0..12 deg)."""
    spec = flying_wing.load_spec()
    k, pts = spec["coefficients"], spec["cfd_fit"]["points"]
    aero = flying_wing.build().aero
    ar = spec["reference"]["b"] ** 2 / spec["reference"]["S"]
    # the model's CL0 / Cm0 are about the reflexed elevon neutral: undo the reflex
    r = spec["elevon_reflex_deg"] * DEG
    for a, cl, cd, cm in zip(pts["alpha"], pts["CL"], pts["CD"], pts["Cm_cg"], strict=True):
        ad = airdata_at(a)
        c_d, _, c_l, _, c_m, _ = (
            float(x) for x in aero.coefficients(ad, jnp.zeros(3), jnp.asarray([0.0, -r, 0, 0]))
        )
        assert abs(c_l - cl) < 0.04, (a, c_l, cl)
        if a <= 8.01 * DEG:
            assert abs(c_m - cm) < 0.01, (a, c_m, cm)
            # drag polar (the model evaluates it about the rigged neutral, where it flies)
            cd_polar = k["CD0"] + c_l * c_l / (np.pi * k["e"] * ar)
            assert abs(cd_polar - cd) < 0.006, (a, cd_polar, cd)  # within ~6 %
            assert c_d > 0
    assert abs(k["CLa"] - 3.06) < 0.3 and ar > 5.5


def test_trim_holds_hands_off(trimmed):
    v, env, tr = trimmed
    # no rudder and wings-level trim: the elevon roll trim against the prop torque leaves a
    # small side force / yaw imbalance (the 20 s hold below is the real check)
    assert float(tr.residual_norm) < 1e-2
    assert 2 * DEG < float(tr.alpha) < 8 * DEG
    # elevons rigged reflexed (trailing edge up) for hands-off trim at cruise
    assert flying_wing.load_spec()["elevon_reflex_deg"] < -2.0
    assert abs(float(tr.act_cmd[1])) < 1.5 * DEG
    assert tr.state.act.shape == (2,)
    s, out = run(v, env, tr.state, tr.command(v), 20.0)
    assert abs(float(out["altitude"]) - 60.0) < 3.0
    assert abs(float(out["airspeed"]) - 14.0) < 1.0


@pytest.mark.parametrize(
    "stick, rate_idx, elevon_sign",
    [("roll", 0, (+1, -1)), ("pitch", 1, (-1, -1))],
)
def test_elevon_mixing_signs(trimmed, stick, rate_idx, elevon_sign):
    v, env, tr = trimmed
    cmd = tr.command(v)
    i = {"roll": 0, "pitch": 1}[stick]
    cmd = eqx.tree_at(lambda c: c.sticks, cmd, cmd.sticks.at[i].set(0.3))
    s, out = run(v, env, tr.state, cmd, 0.25)
    assert float(s.rb.omega[rate_idx]) > 0.05  # roll right / pitch up
    d = np.asarray(s.act) - np.asarray(tr.state.act)
    assert np.sign(d[0]) == elevon_sign[0] and np.sign(d[1]) == elevon_sign[1]


def test_elevons_saturate_individually(trimmed):
    v, env, tr = trimmed
    cmd = Command.make(roll=1.0, pitch=1.0, throttle=0.5)
    act_cmd, _, _ = v.controller(tr.state, cmd, DT)
    surf = np.asarray(act_cmd[:-1])
    assert np.all(surf <= 25.5 * DEG) and np.all(surf >= -25.5 * DEG)
    assert surf[1] < -24 * DEG  # right elevon: -de - da both up, clipped at the limit


def test_ground_effect_factors():
    for v in (flying_wing.build(), aerosonde.build()):
        aero = v.aero
        lift_far, drag_far = aero.ground_effect(jnp.asarray(200.0))
        assert abs(float(lift_far) - 1) < 1e-4 and abs(float(drag_far) - 1) < 1e-4
        hb = jnp.asarray(0.1) * aero.b
        lift, drag = aero.ground_effect(hb)
        assert 1.02 < float(lift) < 1.25 and 0.4 < float(drag) < 0.9
        g = jax.grad(lambda h, a=aero: sum(a.ground_effect(h)))
        for h in (-0.5, 0.0, 0.01):  # penetrating / touching the ground stays finite
            assert np.isfinite(float(g(jnp.asarray(h))))
        off = eqx.tree_at(lambda a: a.k_ge, aero, jnp.asarray(0.0))
        assert all(abs(float(x) - 1) < 1e-6 for x in off.ground_effect(hb))


def test_launch_trim_in_ground_effect_and_climb():
    v, env = flying_wing.build(), Environment.make()
    tr = trim_fixed_wing(v, 11.0, 1.8, env)
    assert float(tr.residual_norm) < 1e-2  # see test_trim_holds_hands_off
    cmd = eqx.tree_at(lambda c: c.sticks, tr.command(v), jnp.array([0.0, 0.15, 0.0, 1.0]))
    s, out = run(v, env, tr.state, cmd, 3.0)
    assert float(out["height_agl"]) > 4.0  # full throttle + a little up elevator climbs out


def _final_scalar(v, env, s, cmd, n):
    s2, _ = substeps(v, env, s, cmd, KEY, DT, n)
    return s2.rb.pos[2] + s2.rb.vel[0] + jnp.sum(s2.rb.omega) + 1e-3 * jnp.sum(s2.ext)


def test_check_grads_relative_params(x64):
    v = flying_wing.build()
    env = Environment.make()
    tr = trim_fixed_wing(v, 14.0, 60.0, env)
    s = eqx.tree_at(lambda x: x.rb.omega, tr.state, jnp.array([0.1, -0.05, 0.03]))
    cmd = eqx.tree_at(lambda c: c.sticks, tr.command(v), jnp.array([0.2, 0.1, 0.0, 0.6]))
    params, static = eqx.partition(v, eqx.is_inexact_array)

    def f(d, ss, cc):
        vv = eqx.combine(jax.tree.map(lambda x, di: x * (1 + di), params, d), static)
        return _final_scalar(vv, env, ss, cc, 3)

    d0 = jax.tree.map(jnp.zeros_like, params)
    check_grads(f, (d0, s, cmd), order=1, modes=("rev",), atol=1e-5, rtol=1e-5, eps=1e-6)


EDGE_STATES = {
    "rest_on_belly": dict(pos=(0, 0, -0.03), vel=(0, 0, 0), eul=(0, 0, 0)),
    "zero_airspeed_air": dict(pos=(0, 0, -50), vel=(0, 0, 0), eul=(0, 0, 0)),
    "inverted": dict(pos=(0, 0, -50), vel=(15, 0, 0), eul=(np.pi, 0, 0)),
    "deep_stall": dict(pos=(0, 0, -50), vel=(6, 0, 8), eul=(0, 0.3, 0)),
    "tail_slide": dict(pos=(0, 0, -50), vel=(-5, 0, 0), eul=(0, 1.2, 0)),
}

_edge_grad = eqx.filter_jit(
    jax.grad(lambda vv, ss, cc, env: _final_scalar(vv, env, ss, cc, 5), argnums=(0, 1))
)


@pytest.mark.parametrize("name", list(EDGE_STATES))
def test_no_nan_gradients_at_edge_states(name):
    v, env = flying_wing.build(), Environment.make()
    e = EDGE_STATES[name]
    rb = RigidBodyState.make(pos=e["pos"], vel=e["vel"], quat=quat_from_euler(*e["eul"]))
    s = v.make_state(rb)
    for mode in (0.0, 1.0):
        cmd = Command.make(throttle=0.5, mode=mode)
        leaves = jax.tree.leaves(_edge_grad(v, s, cmd, env))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves), (name, mode)


def test_vmap_many_wings(trimmed):
    v, env, tr = trimmed
    n = 1024
    dv = jax.random.normal(KEY, (n, 3)) * 0.5
    states = jax.vmap(lambda d: eqx.tree_at(lambda s: s.rb.vel, tr.state, tr.state.rb.vel + d))(dv)
    cmd = tr.command(v)
    f = jax.jit(jax.vmap(lambda s: step(v, env, s, cmd, KEY, DT)[0]))
    s2 = f(states)
    assert bool(jnp.all(jnp.isfinite(s2.rb.pos)))
