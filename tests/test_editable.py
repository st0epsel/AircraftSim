"""Copies of the built-in aircraft in the editor's format (tools/make_editable.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY, lookup
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps
from aircraftsim.hangar import build, controllers, spec
from aircraftsim.viz.hangar_api import RESERVED

PLANES = ("aerosonde", "flying_wing", "c172p")
QUADS = ("quad_x250", "quad_x250_acro", "quad_x250_angle")
ENV = Environment.make()


@pytest.fixture(autouse=True)
def hangar(tmp_path):
    before = spec.root()
    spec.set_root(tmp_path)
    yield tmp_path
    spec.set_root(before)


def copied(name):
    s = spec.duplicate(name, f"My {name}", RESERVED)
    return s, spec.load_mesh(s.name), lookup(s.name)


def test_every_built_in_aircraft_has_one():
    assert {n for n in REGISTRY if spec.editable(n)} == set(REGISTRY) == {*PLANES, *QUADS}
    for n in REGISTRY:
        assert (spec.EDITABLE / n / "SOURCES.md").is_file() and not spec.shipped(n)
        assert spec.source_title(n) == REGISTRY[n].title
    with pytest.raises(KeyError):
        spec.duplicate("no_such_aircraft", "x")


def flight(v, seconds, dt=1 / 240):
    n, key = int(seconds / dt), jax.random.PRNGKey(0)
    return jax.jit(lambda s, cmd: substeps(v, ENV, s, cmd, key, dt, n)[0].rb)


@pytest.mark.parametrize("name", PLANES)
def test_copy_flies_like_the_original(name):
    s, mesh, e = copied(name)
    w, v, m = REGISTRY[name].build(), e.build(battery=False), build.total_mass(s, mesh)
    assert e.extra["own"] and s.name.startswith("my_") and not build.report(s, mesh)["problems"]
    np.testing.assert_allclose(m.mass, w.mass, rtol=1e-4)
    np.testing.assert_allclose(m.inertia, w.inertia, atol=2e-3 * float(np.max(w.inertia)))
    np.testing.assert_allclose(v.aero.ref, 0, atol=1e-3 * float(w.aero.b))

    speed = REGISTRY[name].cruise_speed
    a, b = (trim_fixed_wing(q, speed, 200.0) for q in (w, v))
    assert np.degrees(float(b.alpha - a.alpha)) == pytest.approx(0, abs=0.15)
    ends = []
    for q, tr in ((w, a), (v, b)):
        c, fly = tr.command(q), flight(q, 1.0)
        base = fly(tr.state, c)
        # right and nose up, one after the other, for as long as the motion is still small
        part = {"roll": [0.2, 0, 0], "pitch": [0, 0.15, 0], "yaw": [0, 0, 0.3]}
        out = []
        for d in part.values():
            sticks = c.sticks + jnp.array([*d, 0.0])
            cmd = Command(sticks=sticks, mode=c.mode, trim=c.trim, aux=c.aux)
            out.append(np.asarray(fly(tr.state, cmd).omega - base.omega))
        ends.append(out)
    old, new = np.array(ends)
    assert old[0, 0] > 0.05 and old[1, 1] > 0.02  # it does answer
    # The Cessna's original has the slipstream on its whole tail, not only behind the propeller.
    share = 0.25 if name == "c172p" else 0.12
    allowed = share * np.abs(old).max(axis=1, keepdims=True) + 0.004
    assert np.all(np.abs(new - old) <= allowed), f"{old}\n{new}"


@pytest.mark.parametrize("name", PLANES)
def test_wheels_or_belly_hold_the_copy(name):
    _, _, e = copied(name)
    from aircraftsim.sources.fdm_source import FDMSource
    from aircraftsim.viz.protocol import ControlFrame

    src = FDMSource(e)
    f = src.reset("runway" if "runway" in e.spawns else "ground")
    for _ in range(60):
        f = src.step(ControlFrame(), 1 / 60)
    assert np.abs(f["euler"][:2]).max() < np.radians(15) and np.linalg.norm(f["vel_ned"]) < 0.1


@pytest.mark.parametrize("name", QUADS)
def test_quad_copy(name):
    s, mesh, e = copied(name)
    w, v = REGISTRY[name].build(), e.build()
    np.testing.assert_allclose(v.mass, w.mass, rtol=1e-4)
    np.testing.assert_allclose(v.inertia, w.inertia, atol=2e-5)
    for k in ("k_thrust", "k_torque", "w_max", "motor_tau"):
        assert float(getattr(v, k)) == pytest.approx(float(getattr(w, k)), rel=0.02), k
    np.testing.assert_allclose(v.rotor_pos, w.rotor_pos, atol=2e-3)
    assert s.controller == name and controllers.design_of(s.name).name == name
    assert e.visual["cameras"]["fpv"]["rot"][1] == 25
    if name != "quad_x250":
        return
    # Half a second of full roll in Acro.
    cmd = Command.make(roll=1.0, throttle=0.35)
    ends = [flight(q, 0.5, 1 / 480)(q.hover_state(20.0), cmd) for q in (w, v)]
    np.testing.assert_allclose(ends[1].omega, ends[0].omega, atol=0.25)
    np.testing.assert_allclose(ends[1].pos, ends[0].pos, atol=0.05)
