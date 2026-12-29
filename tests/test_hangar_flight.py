"""Own aircraft in the air: estimate against the built-in wing, flight, quad."""

import json

import jax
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


def test_moving_weight_needs_no_new_aerodynamics(hangar):
    s = spec.load("wing")
    before = build.report(s, spec.load_mesh("wing"))
    s.parts[0].pos = (-0.02, 0, 0.09)
    after = build.report(s, spec.load_mesh("wing"))
    moved = after["cg"][0] - before["cg"][0]
    assert moved > 0.002 and not after["aero_outdated"]
    c = spec.load_aero("wing", "estimate")["reference"]["c"]
    assert after["margin"] - before["margin"] == pytest.approx(moved / c, abs=2e-3)


def test_quad_from_parts_flies_like_the_built_in_one(hangar):
    v, ref = lookup("quad").build(), quad_x250.build()
    assert float(v.mass) == pytest.approx(0.6)
    ratio = 4 * float(v.rotor_thrust_max()) / (0.6 * 9.80665)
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
        assert float(out["height_agl"]) == pytest.approx(30.0, abs=0.02)
    (a, _), (b, _) = (response(q, (0.3, 0, 0), 0.0, 0.3) for q in (v, ref))
    assert float(a.rb.omega[0]) == pytest.approx(float(b.rb.omega[0]), rel=0.1)
    (_, a), (_, b) = (response(q, (0.4, 0.2, 0), 1.0, 1.0) for q in (v, ref))
    np.testing.assert_allclose(np.degrees(a["euler"][:2]), np.degrees(b["euler"][:2]), atol=2.5)
