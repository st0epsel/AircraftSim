"""Own aircraft in the air: estimate against the built-in wing, flight, quad."""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import entries, lookup, quad_x250, stats
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps
from aircraftsim.hangar import build, estimate, spec
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame

from . import hangar_models as models

pytest.importorskip("aerosandbox")
RAD = np.pi / 180


@pytest.fixture(scope="module")
def hangar(tmp_path_factory):
    old = spec.root()
    spec.set_root(tmp_path_factory.mktemp("hangar"))
    s, mesh = models.wing()
    spec.save(s)
    mesh.save(spec.folder("wing") / "mesh.npz")
    estimate.run("wing")
    spec.save(models.quad())
    yield spec.root()
    spec.set_root(old)


def test_estimate_against_the_built_in_wing(hangar):
    """The same shape as ``aircraft/data/flying_wing.json``. Its neutral point is from CFD, its
    other derivatives from AeroSandbox's lattice."""
    ref = json.loads(models.maker().SPEC.read_text())
    a = spec.load_aero("wing", "estimate")
    s = spec.load("wing")
    cg = np.array([-0.08 - ref["x_cg_from_root_le"], 0, 0.05])  # nose of the pod: x = 0
    lon = build.longitudinal(a, cg)
    k = ref["coefficients"]
    # The winglets act as end plates (e = 1 + 1.9 h/b): without friction the slope is 4.5. The
    # CFD says 3.06, the built-in wing uses that.
    assert 4.2 < lon["CLa"] < 4.6
    x_np = -lon["x_np"] - 0.08  # 3.6 % of the chord behind the CFD's
    assert x_np == pytest.approx(ref["x_np_from_root_le"], abs=0.045 * ref["reference"]["c"])
    assert 0.010 < lon["CD"].min() < 0.025
    assert 1.0 < lon["CLmax"] < 1.35
    at2 = a["alpha_deg"].index(2.0)
    st, j0 = np.array(a["static"]), a["beta_deg"].index(0.0)
    side = (st[at2, j0 + 1] - st[at2, j0 - 1]) / (10 * RAD)
    # AeroSandbox's lattice leaves a gap between wing and winglets, so it finds less of both.
    assert 1.0 < side[3] / k["Clb"] < 1.7 and side[5] == pytest.approx(k["Cnb"], rel=0.3)
    np.testing.assert_allclose(st[:, j0, [1, 3, 5]], 0, atol=1e-9)
    rate = np.array(a["rates"])[at2]
    assert rate[0, 3] == pytest.approx(k["Clp"], rel=0.12)
    assert rate[1, 4] < -0.5 and rate[2, 5] < 0
    d = a["delta_deg"]
    up, dn = d.index(10.0), d.index(-10.0)
    one = [np.array(a["surfaces"][x.id])[at2] for x in s.surfaces]
    slope = [(t[up] - t[dn]) / (20 * RAD) for t in one]
    assert slope[0][2] + slope[1][2] == pytest.approx(k["CLde"], rel=0.25)
    assert abs(slope[0][3] - slope[1][3]) == pytest.approx(k["Clda"], rel=0.25)
    np.testing.assert_allclose(slope[0], slope[1] * [1, -1, 1, -1, 1, -1], atol=1e-3)


def test_upturned_tips_in_one_piece_with_the_wing():
    """Winglets that belong to the wing's body are found, and give what separate ones give."""
    s, mesh = models.wing()
    apart = estimate.lifting_surfaces(s, mesh)
    joined = s.model_copy(deep=True)
    for b in joined.bodies:
        b.role = "wing" if b.role == "fin" else b.role
    one = estimate.lifting_surfaces(joined, mesh)
    assert [x.name for x in one] == ["wing", "wing tip left", "wing tip right"]
    assert one[0].thickness.max() < 0.1
    for a, b in zip(apart, one, strict=True):
        p, q = a.planform(), b.planform()
        assert q["area"] == pytest.approx(p["area"], rel=0.05)
        assert q["mac"] == pytest.approx(p["mac"], rel=0.05)
        np.testing.assert_allclose(q["quarter"], p["quarter"], atol=0.012)
    a, b = (estimate.estimate(x, mesh, 12.0) for x in (s, joined))
    np.testing.assert_allclose(np.array(b["static"])[4:12], np.array(a["static"])[4:12], atol=0.012)
    assert not b["notes"]


def test_report(hangar):
    s, mesh = spec.load("wing"), spec.load_mesh("wing")
    r = build.report(s, mesh)
    assert r["ready"] and not r["aero_outdated"], r
    assert r["mass"] == pytest.approx(0.728, abs=0.01) and 0.03 < r["margin"] < 0.25
    assert abs(r["trim"]["elevator"]) < 15 and 5 < r["speeds"]["stall"] < 9
    assert 20 < r["endurance"] < 60
    # weight at the back: warned; no motor, no battery: not ready; new hinge: outdated
    s.parts[0].pos = (-0.45, 0, 0.09)
    assert any("behind the neutral point" in w for w in build.report(s, mesh)["warnings"])
    bare = s.model_copy(update={"parts": s.parts[1:2]})
    assert len(build.report(bare, mesh)["problems"]) >= 2
    s.surfaces[0].hinge = ((-0.5, -0.6, 0.01), (-0.33, -0.2, 0.07))
    assert build.report(s, mesh)["aero_outdated"]


def test_flies(hangar):
    e = lookup("wing")
    assert e in entries() and stats("wing")["span"] == pytest.approx(1.255, abs=0.005)
    src = FDMSource(e)
    src.reset("air")
    thr = float(src._trim_cmd.sticks[3])

    def fly(sticks, mode, seconds):
        src.reset("air")
        for _ in range(int(seconds * 60)):
            f = src.step(ControlFrame(sticks=[*sticks, thr], mode=mode), 1 / 60)
        return f

    f = fly([0, 0, 0], 0, 5)  # hands off
    assert f["height_agl"] == pytest.approx(60, abs=1.0)
    assert np.abs(np.degrees(f["euler"][0])) < 3
    f = fly([0.5, 0, 0], 1, 3)  # stabilised: right stick banks right, and holds
    assert 15 < np.degrees(f["euler"][0]) < 32
    f = src.reset("ground")
    assert f["contact"]["on_ground"] and abs(np.degrees(f["euler"][0])) < 2


def hands_off(s, mesh, speed, seconds=6.0):
    """Largest change of the pitch angle [deg] after a start at ``speed`` with centred sticks."""
    spec.save(s)
    src = FDMSource(lookup("wing"))
    src.reset("air")
    thr = float(src._trim_cmd.sticks[3])
    rb = src.state.rb
    v = np.asarray(rb.vel) * speed / np.linalg.norm(rb.vel)
    src.state = eqx.tree_at(lambda x: x.rb.vel, src.state, jnp.asarray(v, rb.vel.dtype))
    pitch = [
        np.degrees(src.step(ControlFrame(sticks=[0, 0, 0, thr]), 1 / 60)["euler"][1])
        for _ in range(int(60 * seconds))
    ]
    return float(np.ptp(pitch))


def test_zero_points(hangar):
    """Worked out for a speed and taken over as own angles, the aircraft flies the same."""
    s, mesh = spec.load("wing"), spec.load_mesh("wing")
    first = s.model_copy(deep=True)
    try:
        cruise = build.report(s, mesh)["speeds"]["cruise"]
        fast = 1.3 * cruise
        at_cruise = hands_off(s, mesh, fast)
        s.control.trim_speed = fast
        r = build.report(s, mesh)
        assert r["zero"]["speed"] == pytest.approx(fast)
        calm = hands_off(s, mesh, fast)
        assert calm < 0.7 * at_cruise, (calm, at_cruise)

        auto = FDMSource(lookup("wing"))
        auto.reset("air")  # an air start begins at the speed it is trimmed for
        assert np.linalg.norm(auto.state.rb.vel) == pytest.approx(fast, rel=1e-3)
        s.control.trim = "own"
        for x in s.surfaces:
            x.neutral = r["zero"]["angles"][x.id]
        r = build.report(s, mesh)
        assert r["zero"]["hands_off"] == pytest.approx(fast, rel=0.05)
        spec.save(s)
        own = FDMSource(lookup("wing"))
        own.reset("air")
        assert np.all(own.base_trim == 0)
        n = len(s.surfaces)
        assert np.all(auto.base.law.zero[:n] == 0)
        b = own.base.law.zero[:n]
        np.testing.assert_allclose(np.degrees(b), [x.neutral for x in s.surfaces], atol=1e-3)
        # The report leaves out small things (the slipstream), so its angles differ a little.
        flown = float(np.degrees(auto.tune[0].zero[0]))
        assert flown == pytest.approx(r["zero"]["angles"][s.surfaces[0].id], abs=0.3)
        # That is a few degrees of pitch, against a start that was trimmed exactly.
        assert hands_off(s, mesh, fast) < min(6, 0.7 * at_cruise)
    finally:
        spec.save(first)


def test_simple_thrust_unit(hangar):
    s, mesh = spec.load("wing"), spec.load_mesh("wing")
    first = s.model_copy(deep=True)
    try:
        motor = s.of("motor")[0]
        unit = spec.Part(id="unit", kind="thruster", name="Unit", mass=0.1, size=(0.04, 0.03, 0.03),
                         pos=motor.pos, data={"t0": 0.0, "t1": 6.0})  # fmt: skip
        both = s.model_copy(update={"parts": [*s.parts, unit]})
        assert any("not both" in p for p in build.report(both, mesh)["problems"])
        s.of("battery")[0].kind = "ballast"  # it needs none, but its weight balances the wing
        s.parts = [unit, *(p for p in s.parts if p.kind not in ("motor", "esc"))]
        r = build.report(s, mesh)
        assert r["ready"], r["problems"]
        assert r["power"] == {"thrust": 6.0} and r["endurance"] is None
        spec.save(s)
        src = FDMSource(lookup("wing"))
        src.reset("air")
        thr = float(src._trim_cmd.sticks[3])
        for _ in range(180):
            f = src.step(ControlFrame(sticks=[0, 0, 0, thr]), 1 / 60)
        assert f["height_agl"] == pytest.approx(60, abs=2.0)

        v, env = src.vehicle, Environment.make()

        def height(t1):
            w = eqx.tree_at(lambda x: x.prop.T1, v, t1)
            cmd = Command.make(throttle=thr)
            out, _ = substeps(w, env, src.state, cmd, jax.random.PRNGKey(0), 1 / 240, 60)
            return out.rb.vel[0]

        g = jax.grad(height)(v.prop.T1)
        assert np.all(np.isfinite(g)) and np.all(np.asarray(g) > 0)
        many = jax.vmap(height)(jnp.array([[4.0], [6.0], [8.0]]))
        assert np.all(np.diff(np.asarray(many)) > 0)
    finally:
        spec.save(first)


def test_moving_weight_needs_no_new_aerodynamics(hangar):
    s = spec.load("wing")
    before = build.report(s, spec.load_mesh("wing"))
    esc = next(p for p in s.parts if p.id == "esc")  # inside the pod, before and after
    esc.mass += 0.03
    esc.pos = (-0.21, 0, 0.09)
    after = build.report(s, spec.load_mesh("wing"))
    moved = after["cg"][0] - before["cg"][0]
    assert abs(moved) > 0.001 and not after["aero_outdated"]
    c = spec.load_aero("wing", "estimate")["reference"]["c"]
    assert after["margin"] - before["margin"] == pytest.approx(moved / c, abs=2e-3)


def test_quad_from_parts_flies_like_the_built_in_one(hangar):
    v, ref = lookup("quad").build(), quad_x250.build()
    assert float(v.mass) == pytest.approx(0.6)
    ratio = float(np.sum(v.top)) / (0.6 * 9.80665)
    assert 3.0 < ratio < 9.0
    assert 0.02 < float(v.motor_tau) < 0.045
    env = Environment.make()

    def response(q, sticks, mode, seconds):
        cmd = Command.make(*sticks, throttle=float(q.hover_throttle()), mode=mode)
        run = jax.jit(
            lambda s, n=int(seconds * 480): substeps(
                q, env, s, cmd, jax.random.PRNGKey(0), 1 / 480, n
            )
        )
        return run(q.hover_state(30.0))

    for q in (v, ref):
        s, out = response(q, (0, 0, 0), 1.0, 2.0)
        assert float(out["height_agl"]) == pytest.approx(30.0, abs=0.1)
    (a, _), (b, _) = (response(q, (0.3, 0, 0), 0.0, 0.3) for q in (v, ref))
    assert float(a.rb.omega[0]) == pytest.approx(float(b.rb.omega[0]), rel=0.1)
    (_, a), (_, b) = (response(q, (0.4, 0.2, 0), 1.0, 1.0) for q in (v, ref))
    np.testing.assert_allclose(np.degrees(a["euler"][:2]), np.degrees(b["euler"][:2]), atol=2.5)
