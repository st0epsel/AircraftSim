"""Cessna 172P with JSBSim's tables: aero forces, trim and dynamic response against values
recorded from JSBSim, and the differentiability rules for this (table-heavy) model.

``data/c172p_jsbsim.npz`` was recorded with JSBSim 1.3.3. ``aero``: 25 random states; ``trim``:
4 of speed and altitude; ``doublet``: the response to doublets at 30 Hz. Its propeller file was
corrected first: without a version number JSBSim reverses the gyroscopic moment."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from aircraftsim.aircraft import c172p
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import AirData, step, substeps

FT, KT, D = 0.3048, 0.514444, np.pi / 180
DT = 1 / 240
KEY = jax.random.PRNGKey(0)
JSBSIM = np.load(Path(__file__).parent / "data/c172p_jsbsim.npz")


@pytest.fixture(scope="module")
def model():
    return c172p.build()


def test_inertia_matches_point_mass_buildup():
    """JSBSim's inertia (empty + pilot + fuel), converted to body axes, equals a parallel-axis
    build-up from the XML; checks the products-of-inertia sign convention."""
    inch, lb, slugft2 = 0.0254, 0.45359237, 14.5939029 * FT**2
    pts = [
        (1500, (41, 0, 36.5)),
        (180, (36, -14, 24)),
        (100, (56, -112, 59.4)),
        (100, (56, 112, 59.4)),
    ]
    m = np.array([p[0] for p in pts]) * lb
    r = np.array([p[1] for p in pts]) * inch
    cg = (m[:, None] * r).sum(0) / m.sum()
    j = np.diag([948.0, 1346.0, 1967.0]) * slugft2
    for mi, ri in zip(m, r, strict=True):
        dd = ri - cg
        j = j + mi * (dd @ dd * np.eye(3) - np.outer(dd, dd))
    flip = np.diag([-1.0, 1.0, -1.0])  # structural (x aft, z up) -> body (x fwd, z down)
    np.testing.assert_allclose(c172p.load_spec()["mass"]["inertia_kgm2"], flip @ j @ flip, atol=0.2)


# ------------------------------------------------------- agreement with JSBSim
def test_aero_forces_and_moments_match_jsbsim(model):
    aero = model.aero
    for row in JSBSIM["aero"]:
        rho, v, vt, alpha, beta, qbar, mach, agl = *row[:1], row[1:4], *row[4:10]
        om, act, alpha_dot, stalled, thrust = row[10:13], row[13:17], *row[17:20]
        f_ref, m_ref = row[20:23], row[23:26]
        ad = AirData(
            rho=jnp.asarray(rho),
            speed_of_sound=jnp.asarray(340.0),
            v_rel_b=jnp.asarray(v),
            airspeed=jnp.asarray(vt),
            airspeed_safe=jnp.sqrt(vt * vt + 0.25),
            alpha=jnp.asarray(alpha),
            beta=jnp.asarray(beta),
            qbar=jnp.asarray(qbar),
            mach=jnp.asarray(mach),
            altitude=jnp.asarray(1524.0),
            height_agl=jnp.asarray(agl),
        )
        x = jnp.asarray([alpha - float(aero.alpha_tau) * alpha_dot, stalled])
        area = np.pi * float(model.prop.D) ** 2 / 4
        fb, mb, _ = aero.forces_moments(
            ad, jnp.asarray(om), jnp.asarray(act), ad.height_agl, x=x,
            thrust=jnp.asarray(thrust), prop_area=area,
        )  # fmt: skip
        qs = float(ad.qbar) * float(aero.S)
        assert np.abs(np.asarray(fb) - f_ref).max() < 1e-3 * qs
        assert np.abs(np.asarray(mb) - m_ref).max() < 1e-3 * qs * float(aero.c)


@pytest.mark.parametrize("row", JSBSIM["trim"], ids=lambda r: f"{r[0]:.0f} m/s, {r[1]:.0f} m")
def test_trim_matches_jsbsim(model, row):
    speed, height, alpha, elevator, rpm_ref, throttle = row
    tr = trim_fixed_wing(model, speed, height, Environment.make())
    assert float(tr.residual_norm) < 1e-5
    assert abs(float(tr.alpha) - alpha) < 0.1 * D
    assert abs(float(tr.act_cmd[1]) - elevator) < 0.2 * D
    rpm = float(tr.state.ext[0]) * 60 / (2 * np.pi)
    assert abs(rpm - rpm_ref) < 0.01 * rpm  # same prop tables
    # Simplified engine: throttle setting differs (documented in aircraft/c172p.py).
    assert abs(float(tr.act_cmd[4]) - throttle) < 0.12


def _doublet(t, t0, amp, width=1.0):
    on = (t >= t0) & (t < t0 + width)
    back = (t >= t0 + width) & (t < t0 + 2 * width)
    return np.where(on, amp, np.where(back, -amp, 0.0))


def test_doublet_responses_match_jsbsim(model):
    """Elevator doublet at 1 s, aileron doublet at 30 s, from each simulator's own trim at
    100 kt / 3000 ft. Short period and roll mode within ~10 % of peak, phugoid within 30 %."""
    hz, t_end = 120, 45.0
    t = np.arange(int(t_end * hz)) / hz
    d_de = _doublet(t, 1.0, -2 * D)
    d_da = _doublet(t, 30.0, 5 * D)

    names = ("theta", "q", "vt", "h", "phi", "p", "r")
    ref = dict(zip(names, JSBSIM["doublet"].T, strict=True))

    env = Environment.make()
    tr = trim_fixed_wing(model, 100 * KT, 3000 * FT, env)
    cmd0, g = tr.command(model), model.gains
    sticks = jnp.stack(
        [jnp.asarray(d_da / float(g.da_max)), jnp.asarray(-d_de / float(g.de_max))], 1
    )

    def body(s, u):
        c = eqx.tree_at(lambda c: c.sticks, cmd0, cmd0.sticks.at[0].set(u[0]).at[1].set(u[1]))
        out0 = (s.rb.pos[2], s.rb.quat, s.rb.omega, s.rb.vel)  # logged before stepping
        for _ in range(2):
            s, _ = step(model, env, s, c, KEY, 1.0 / (2 * hz))
        return s, out0

    _, (z, quat, om, vel) = jax.jit(lambda s, u: jax.lax.scan(body, s, u))(tr.state, sticks)
    from aircraftsim.fdm.rotations import euler_from_quat

    eul = np.asarray(jax.vmap(euler_from_quat)(quat))
    ours = {
        "theta": eul[:, 1],
        "q": np.asarray(om[:, 1]),
        "vt": np.linalg.norm(np.asarray(vel), axis=1),
        "h": -(np.asarray(z) - float(tr.state.rb.pos[2])),
        "phi": eul[:, 0],
        "p": np.asarray(om[:, 0]),
        "r": np.asarray(om[:, 2]),
    }
    windows = {
        "theta": [(0, 10, 0.08)],
        "q": [(0, 10, 0.12)],
        "phi": [(30, 40, 0.08)],
        "p": [(30, 40, 0.12)],
        "r": [(30, 40, 0.15)],
        "vt": [(0, 45, 0.30)],
        "h": [(0, 45, 0.30)],
    }
    for name, wins in windows.items():
        a, b = ref[name] - ref[name][0], (ours[name] - ours[name][0])[::4]
        for lo, hi, tol in wins:
            sl = slice(lo * 30, hi * 30)
            peak = np.abs(a[sl]).max()
            err = np.abs(a[sl] - b[sl]).max()
            assert err < tol * peak, f"{name} {lo}-{hi}s: err {err:.4g} vs peak {peak:.4g}"


# ------------------------------------------------------ differentiability rules
def _final_scalar(v, env, s, cmd, n):
    s2, _ = substeps(v, env, s, cmd, KEY, DT, n)
    return s2.rb.pos[2] + s2.rb.vel[0] + jnp.sum(s2.rb.omega) + 1e-3 * jnp.sum(s2.ext)


def test_check_grads_relative_params(x64):
    v = c172p.build()
    env = Environment.make()
    tr = trim_fixed_wing(v, 50.0, 500.0, env)
    s = eqx.tree_at(lambda x: x.rb.omega, tr.state, jnp.array([0.05, -0.03, 0.02]))
    cmd = eqx.tree_at(lambda c: c.sticks, tr.command(v), jnp.array([0.1, 0.05, -0.1, 0.7]))
    params, static = eqx.partition(v, eqx.is_inexact_array)

    def f(d, ss, cc):
        vv = eqx.combine(jax.tree.map(lambda x, di: x * (1 + di), params, d), static)
        return _final_scalar(vv, env, ss, cc, 3)

    d0 = jax.tree.map(jnp.zeros_like, params)
    check_grads(f, (d0, s, cmd), order=1, modes=("rev",), atol=1e-5, rtol=1e-5, eps=1e-6)


EDGE_STATES = {
    "rest_on_ground": dict(pos=(0, 0, -1.40), vel=(0, 0, 0), eul=(0, 0, 0)),
    "zero_airspeed_air": dict(pos=(0, 0, -300), vel=(0, 0, 0), eul=(0, 0, 0)),
    "inverted": dict(pos=(0, 0, -300), vel=(50, 0, 0), eul=(np.pi, 0, 0)),
    "deep_stall": dict(pos=(0, 0, -300), vel=(15, 0, 20), eul=(0, 0.3, 0)),
    "vertical": dict(pos=(0, 0, -300), vel=(30, 0, 0), eul=(0, np.pi / 2, 0)),
    "tail_slide": dict(pos=(0, 0, -300), vel=(-10, 0, 0), eul=(0, 1.2, 0)),
}

_edge_grad = eqx.filter_jit(
    jax.grad(lambda vv, ss, cc, env: _final_scalar(vv, env, ss, cc, 5), argnums=(0, 1))
)


@pytest.mark.parametrize("name", list(EDGE_STATES))
def test_no_nan_gradients_at_edge_states(model, name):
    env = Environment.make()
    e = EDGE_STATES[name]
    rb = RigidBodyState.make(pos=e["pos"], vel=e["vel"], quat=quat_from_euler(*e["eul"]))
    s = model.make_state(rb, ext=jnp.array([150.0]))
    for mode in (0.0, 1.0):
        cmd = Command.make(throttle=0.5, mode=mode)
        leaves = jax.tree.leaves(_edge_grad(model, s, cmd, env))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves), (name, mode)


def test_stall_hysteresis_state_switches_and_holds(model):
    aero = model.aero
    lo, hi = (float(x) for x in aero.hyst_limits)
    ad = lambda a: AirData(  # noqa: E731
        rho=jnp.asarray(1.2),
        speed_of_sound=jnp.asarray(340.0),
        v_rel_b=jnp.asarray([30 * np.cos(a), 0.0, 30 * np.sin(a)]),
        airspeed=jnp.asarray(30.0),
        airspeed_safe=jnp.asarray(30.0),
        alpha=jnp.asarray(a),
        beta=jnp.asarray(0.0),
        qbar=jnp.asarray(540.0),
        mach=jnp.asarray(0.09),
        altitude=jnp.asarray(300.0),
        height_agl=jnp.asarray(300.0),
    )
    zero = jnp.zeros(3)
    act = jnp.zeros(4)
    # beyond alpha_max the flag rises, between the limits it holds, below alpha_min it decays
    for a, h, sign in ((hi + 0.05, 0.0, +1), (0.5 * (lo + hi), 0.3, 0), (lo - 0.05, 1.0, -1)):
        _, _, info = aero.forces_moments(
            ad(a), zero, act, jnp.asarray(300.0), x=jnp.asarray([a, h])
        )
        h_dot = float(info["x_dot"][1])
        assert (h_dot > 1.0) if sign > 0 else (h_dot < -1.0) if sign < 0 else abs(h_dot) < 1e-6
