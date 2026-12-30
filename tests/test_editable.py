"""The aircraft that exist in Python too, in the editor's format (tools/make_editable.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY, lookup
from aircraftsim.fdm.models.airframe import Airframe
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps
from aircraftsim.hangar import build, setups, spec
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
    assert {n for n in REGISTRY if spec.shipped(n)} == set(REGISTRY) == {*PLANES, *QUADS}
    for n in REGISTRY:
        assert (spec.SHIPPED / n / "SOURCES.md").is_file()
        assert spec.load(n).title == REGISTRY[n].title
        assert isinstance(lookup(n).build(), Airframe)  # what flies is the common model
    with pytest.raises(KeyError):
        spec.duplicate("no_such_aircraft", "x")


def flight(v, seconds, dt=1 / 240):
    n, key = int(seconds / dt), jax.random.PRNGKey(0)
    return jax.jit(lambda s, cmd: substeps(v, ENV, s, cmd, key, dt, n)[0].rb)


@pytest.mark.parametrize("name", PLANES)
def test_copy_flies_like_the_original(name):
    s, mesh, e = copied(name)
    w, v, m = REGISTRY[name].build(), e.build(battery=False), build.total_mass(s, mesh)
    assert s.name.startswith("my_") and not build.report(s, mesh)["problems"]
    np.testing.assert_allclose(m.mass, w.mass, rtol=1e-4)
    # The weight sits in the bodies and one load, so the inertia is only similar.
    np.testing.assert_allclose(np.diag(m.inertia), np.diag(w.inertia), rtol=0.3)
    np.testing.assert_allclose(v.aero.ref, 0, atol=0.01 * float(w.aero.b))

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
    # The inertia is only similar, and the Cessna's original has the slipstream on its whole tail.
    allowed = 0.3 * np.abs(old).max(axis=1, keepdims=True) + 0.004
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
    np.testing.assert_allclose(v.top, float(w.rotor_thrust_max()), rtol=0.03)
    # The copy knows how high its propellers are above the CG; the original has them at its CG.
    np.testing.assert_allclose(v.prop.pos[:, :2], w.rotor_pos[:, :2], atol=2e-3)
    assert -0.04 < float(v.prop.pos[0, 2]) < 0
    assert float(v.hover_throttle()) == pytest.approx(float(w.hover_throttle()), abs=0.01)
    a, b = (setups.design(setups.of(n).first) for n in (name, s.name))
    assert a.model_dump() == b.model_dump()  # it flies with the same values
    assert e.visual["cameras"]["fpv"]["rot"][1] == 25
    np.testing.assert_allclose(v.aero.cd_area, w.cd_area, rtol=1e-3)
    # Only while the shape is the one that the drag belongs to.
    bare = [b.model_copy(update={"airflow": b.name != "Canopy"}) for b in s.bodies]
    other = build.drag_areas(s.model_copy(update={"bodies": bare}), mesh, build.table(s))
    # (Without the canopy: the silhouettes of the arms and of the components that stick out.)
    assert np.all(other < 0.6 * np.asarray(w.cd_area))
    if name != "quad_x250":
        return
    # Half a second of full roll in Acro.
    cmd = Command.make(roll=1.0, throttle=0.35)
    ends = [flight(q, 0.5, 1 / 480)(q.hover_state(20.0), cmd) for q in (w, v)]
    np.testing.assert_allclose(ends[1].omega, ends[0].omega, atol=0.25)
    # Height differs more: the copy's propellers lose thrust when they climb, the original's don't.
    np.testing.assert_allclose(ends[1].pos, ends[0].pos, atol=0.15)
    np.testing.assert_allclose(ends[1].pos[:2], ends[0].pos[:2], atol=0.05)
