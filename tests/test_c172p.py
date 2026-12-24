"""Cessna 172P from JSBSim's definition: importer, aero / trim / dynamic agreement with
JSBSim itself, and the differentiability rules for the imported (table-heavy) model."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jsbsim = pytest.importorskip("jsbsim")

from aircraftsim.aircraft import c172p  # noqa: E402
from aircraftsim.fdm.rigid_body import RigidBodyState  # noqa: E402
from aircraftsim.fdm.rotations import quat_from_euler  # noqa: E402
from aircraftsim.fdm.trim import trim_fixed_wing  # noqa: E402
from aircraftsim.fdm.types import Command, Environment  # noqa: E402
from aircraftsim.fdm.vehicle import AirData, step, substeps  # noqa: E402
from aircraftsim.importers.jsbsim import import_aircraft  # noqa: E402

FT, KT, LBF, D = 0.3048, 0.514444, 4.4482216152605, np.pi / 180
DT = 1 / 240
KEY = jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def model():
    return c172p.build()


def _fdm(root=None):
    fdm = jsbsim.FGFDMExec(root or jsbsim.get_default_root_dir())
    fdm.set_debug_level(0)
    fdm.load_model("c172p")
    return fdm


def corrected_gyro_root() -> str:
    """JSBSim root whose c172p propeller computes the gyroscopic moment with the physical
    sign: JSBSim keeps a legacy, reversed sign for propeller files without a version
    attribute > 1.0 (documented in FGPropeller); we use the physical one."""
    src = Path(jsbsim.get_default_root_dir())
    dst = Path(tempfile.mkdtemp(prefix="jsbsim-root-"))
    for sub in ("aircraft", "systems", "scripts"):
        if (src / sub).exists():
            os.symlink(src / sub, dst / sub)
    (dst / "engine").mkdir()
    for f in (src / "engine").iterdir():
        if f.name == "prop_75in2f.xml":
            text = f.read_text().replace("<propeller name=", '<propeller version="1.1" name=', 1)
            (dst / "engine" / f.name).write_text(text)
        else:
            os.symlink(f, dst / "engine" / f.name)
    return str(dst)


# ---------------------------------------------------------------- importer
def test_shipped_spec_matches_fresh_import():
    fresh = import_aircraft("c172p")
    shipped = c172p.load_spec()
    for key in ("metrics", "aerorp_b_m", "hysteresis", "functions", "axes", "fcs"):
        assert fresh[key] == shipped[key], key
    np.testing.assert_allclose(fresh["mass"]["inertia_kgm2"], shipped["mass"]["inertia_kgm2"])
    assert [g["name"] for g in fresh["gear"]] == [g["name"] for g in shipped["gear"]]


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
    fdm = _fdm()
    get, put = fdm.get_property_value, fdm.set_property_value
    rng = np.random.default_rng(0)
    for _ in range(25):
        v = rng.uniform(25, 65) / FT
        a, b = rng.uniform(-0.08, 0.34), rng.uniform(-0.25, 0.25)
        put("ic/h-sl-ft", 5000)
        put("ic/u-fps", v * np.cos(a) * np.cos(b))
        put("ic/v-fps", v * np.sin(b))
        put("ic/w-fps", v * np.sin(a) * np.cos(b))
        for ax in "pqr":
            put(f"ic/{ax}-rad_sec", rng.uniform(-0.6, 0.6))
        put("fcs/elevator-cmd-norm", rng.uniform(-1, 1))
        put("fcs/aileron-cmd-norm", rng.uniform(-1, 1))
        put("fcs/rudder-cmd-norm", rng.uniform(-1, 1))
        put("fcs/flap-cmd-norm", rng.choice([0.0, 0.33, 0.66, 1.0]))
        fdm.run_ic()
        for _ in range(3):
            fdm.run()
        vt = get("velocities/vt-fps") * FT
        ad = AirData(
            rho=jnp.asarray(get("atmosphere/rho-slugs_ft3") * 515.378818),
            speed_of_sound=jnp.asarray(340.0),
            v_rel_b=jnp.asarray([get(f"velocities/{c}-aero-fps") * FT for c in "uvw"]),
            airspeed=jnp.asarray(vt),
            airspeed_safe=jnp.sqrt(vt * vt + 0.25),
            alpha=jnp.asarray(get("aero/alpha-rad")),
            beta=jnp.asarray(get("aero/beta-rad")),
            qbar=jnp.asarray(get("aero/qbar-psf") * 47.880258980336),
            mach=jnp.asarray(get("velocities/mach")),
            altitude=jnp.asarray(1524.0),
            height_agl=jnp.asarray(get("position/h-agl-ft") * FT),
        )
        om = jnp.asarray([get(f"velocities/{c}-aero-rad_sec") for c in "pqr"])
        act = jnp.asarray(
            [
                get("fcs/left-aileron-pos-rad"),
                get("fcs/elevator-pos-rad"),
                get("fcs/rudder-pos-rad"),
                get("fcs/flap-pos-deg") * D,
            ]
        )
        x = jnp.asarray(
            [
                get("aero/alpha-rad") - float(aero.alpha_tau) * get("aero/alphadot-rad_sec"),
                get("aero/stall-hyst-norm"),
            ]
        )
        thrust = jnp.asarray(get("propulsion/engine/thrust-lbs") * LBF)
        area = np.pi * float(model.prop.D) ** 2 / 4
        fb, mb, _ = aero.forces_moments(
            ad, om, act, ad.height_agl, x=x, thrust=thrust, prop_area=area
        )
        f_ref = np.array([get(f"forces/fb{c}-aero-lbs") for c in "xyz"]) * LBF
        m_ref = np.array([get(f"moments/{c}-aero-lbsft") for c in "lmn"]) * LBF * FT
        qs = float(ad.qbar) * float(aero.S)
        assert np.abs(np.asarray(fb) - f_ref).max() < 1e-3 * qs
        assert np.abs(np.asarray(mb) - m_ref).max() < 1e-3 * qs * float(aero.c)


@pytest.mark.parametrize("kt, hft", [(100, 3000), (80, 3000), (115, 3000), (70, 1000)])
def test_trim_matches_jsbsim(model, kt, hft):
    fdm = _fdm()
    get, put = fdm.get_property_value, fdm.set_property_value
    put("ic/h-sl-ft", hft)
    put("ic/vt-kts", kt)
    put("ic/gamma-deg", 0)
    fdm.run_ic()
    put("propulsion/set-running", -1)
    put("fcs/mixture-cmd-norm", 1.0)
    put("simulation/do_simple_trim", 1)
    tr = trim_fixed_wing(model, kt * KT, hft * FT, Environment.make())
    assert float(tr.residual_norm) < 1e-5
    assert abs(float(tr.alpha) - get("aero/alpha-rad")) < 0.1 * D
    assert abs(float(tr.act_cmd[1]) - get("fcs/elevator-pos-rad")) < 0.2 * D
    rpm = float(tr.state.ext[0]) * 60 / (2 * np.pi)
    assert abs(rpm - get("propulsion/engine/engine-rpm")) < 0.01 * rpm  # same prop tables
    # Simplified engine: throttle setting differs (documented in aircraft/c172p.py).
    assert abs(float(tr.act_cmd[4]) - get("fcs/throttle-cmd-norm")) < 0.12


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

    fdm = _fdm(corrected_gyro_root())
    get, put = fdm.get_property_value, fdm.set_property_value
    fdm.set_dt(1.0 / hz)
    put("ic/h-sl-ft", 3000)
    put("ic/vt-kts", 100)
    put("ic/gamma-deg", 0)
    fdm.run_ic()
    put("propulsion/set-running", -1)
    put("fcs/mixture-cmd-norm", 1)
    put("simulation/do_simple_trim", 1)
    de0, da0 = get("fcs/elevator-pos-rad"), get("fcs/left-aileron-pos-rad")
    pt, rt = get("fcs/pitch-trim-cmd-norm"), get("fcs/roll-trim-cmd-norm")
    h0 = get("position/h-sl-ft") * FT
    names = ("theta", "q", "vt", "h", "phi", "p", "r")
    ref = {k: [] for k in names}
    for k in range(len(t)):
        de, da = de0 + d_de[k], da0 + d_da[k]
        put("fcs/elevator-cmd-norm", (de / (23 * D) if de > 0 else de / (28 * D)) - pt)
        put("fcs/aileron-cmd-norm", (da / (15 * D) if da > 0 else da / (20 * D)) - rt)
        for name, prop, scale in (
            ("theta", "attitude/theta-rad", 1.0),
            ("q", "velocities/q-rad_sec", 1.0),
            ("vt", "velocities/vt-fps", FT),
            ("phi", "attitude/phi-rad", 1.0),
            ("p", "velocities/p-rad_sec", 1.0),
            ("r", "velocities/r-rad_sec", 1.0),
        ):
            ref[name].append(get(prop) * scale)
        ref["h"].append(get("position/h-sl-ft") * FT - h0)
        fdm.run()
    ref = {k: np.asarray(v) for k, v in ref.items()}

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
        a, b = ref[name] - ref[name][0], ours[name] - ours[name][0]
        for lo, hi, tol in wins:
            sl = slice(int(lo * hz), int(hi * hz))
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
