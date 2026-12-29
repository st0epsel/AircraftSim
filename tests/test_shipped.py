"""The aircraft that come in the editor's format (aircraft/shipped, docs/concepts/
aircraft-editor.md, section 8)."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import entries, lookup, stats
from aircraftsim.fdm.trim import linearize, trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.hangar import build, spec
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame

NAMES = ("pylon_racer", "racing_wing", "ultra_stick")


def test_they_are_there_and_small():
    assert tuple(spec.shipped_names()) == NAMES
    listed = {e.name: e for e in entries()}
    for n in NAMES:
        s = stats(n)
        assert not listed[n].extra["own"] and s["span"] < 2 and s["mass"] < 2
        r = build.report(spec.load(n), spec.load_mesh(n))
        assert r["ready"] and not r["problems"] and 0.05 < r["margin"] < 0.2, (n, r)
        assert (spec.folder(n) / "SOURCES.md").is_file()
        assert "spawns" in dir(listed[n]) and listed[n].description


@pytest.mark.parametrize("name", NAMES)
def test_hinges_and_parts_are_inside_the_model(name):
    """They once stood 2 to 4 cm above or below the wing, and turned the surfaces about there."""
    s, mesh = spec.load(name), spec.load_mesh(name)
    for q in s.surfaces:
        p = mesh.triangles(q.body).reshape(-1, 3)
        low, high = p.min(0) - 0.004, p.max(0) + 0.004
        assert np.all((np.array(q.hinge) > low) & (np.array(q.hinge) < high)), q.name
    points = np.concatenate([mesh.triangles(i) for i in range(len(s.bodies))]).reshape(-1, 3)
    for q in s.parts:
        if q.kind in ("battery", "servo", "receiver", "esc"):
            near = points[np.linalg.norm((points - q.pos)[:, :2], axis=1) < 0.08, 2]
            assert near.min() - 0.005 < q.pos[2] < near.max() + 0.005, q.name


def test_read_only_but_can_be_copied(tmp_path):
    old = spec.root()
    spec.set_root(tmp_path)
    try:
        assert not spec.names() and spec.shipped("ultra_stick")
        with pytest.raises(ValueError, match="copy"):
            spec.save(spec.load("ultra_stick"))
        with pytest.raises(KeyError):
            spec.delete("ultra_stick")
        new = spec.duplicate("ultra_stick", "Ultra stick")
        assert new.name != "ultra_stick" and spec.names() == [new.name]
        assert spec.folder(new.name).parent == tmp_path
        assert lookup(new.name).extra["own"]
        spec.save(new.model_copy(update={"title": "Mine"}))
        assert spec.load("ultra_stick").title == "Ultra Stick 25e"
    finally:
        spec.set_root(old)


def test_published_values_come_out():
    """Slopes of the flown table about the CG, against the source."""
    t = spec.load_aero("ultra_stick", "estimate")
    s, mesh = spec.load("ultra_stick"), spec.load_mesh("ultra_stick")
    m = build.total_mass(s, mesh)
    assert m.mass == pytest.approx(1.959, abs=2e-3)
    np.testing.assert_allclose(np.diag(m.inertia), [0.0715, 0.0864, 0.1536], rtol=0.06)
    a, b = np.radians(t["alpha_deg"]), np.radians(t["beta_deg"])
    lon = build.longitudinal(t, m.center)
    ok, few = (a > -0.05) & (a < 0.12), np.abs(b) < 0.18
    slope = lambda y: np.polyfit(a[ok], np.array(y)[ok], 1)[0]
    assert slope(lon["CL"]) == pytest.approx(4.58, rel=0.02)
    # their moment is about a point 4.5 mm ahead of the CG
    assert slope(lon["Cm"]) == pytest.approx(-0.723 + 4.58 * 0.0045 / 0.25, rel=0.06)
    st, rt = np.array(t["static"])[ok], np.array(t["rates"])[ok].mean(0)
    for k, want in ((1, -0.4889), (3, -0.0545), (5, 0.0723)):
        assert np.polyfit(b[few], st[:, few, k].mean(0), 1)[0] == pytest.approx(want, rel=0.03)
    for i, k, want in ((0, 3, -0.4496), (1, 4, -13.5664), (2, 5, -0.1833), (0, 5, 0.118)):
        assert rt[i, k] == pytest.approx(want, rel=0.05)


@pytest.mark.parametrize("name", NAMES)
def test_fast_modes_are_damped(name):
    """Trimmed at cruise, every oscillation is damped and only the slow spiral may grow, no
    faster than on the Aerosonde (doubling in 7 s)."""
    v, env = lookup(name).build(False), Environment.make(origin_alt=0.0)
    t = trim_fixed_wing(v, lookup(name).cruise_speed, 100.0)
    assert float(t.residual_norm) < 0.01 and 0.2 < float(t.act_cmd[4]) < 0.95
    a, _, _ = linearize(v, env, t.state, t.command(v), 1e-3)
    w = np.log(np.linalg.eigvals(np.array(a, float)).astype(complex) + 1e-300) / 1e-3
    fast = w[(np.abs(w.imag) > 1.0) & (np.abs(w) < 100)]
    assert len(fast) and np.all(-fast.real / np.abs(fast) > 0.05), fast
    assert w[np.abs(w) < 100].real.max() < 0.3  # (single precision blurs the slow ones)


@pytest.mark.parametrize("name", ("pylon_racer", "ultra_stick"))
def test_takes_off_straight(name):
    """Full throttle, hands off but for a pull on the elevator: it stays on the 30 m runway."""
    src = FDMSource(lookup(name), frame_hz=50.0)
    f, off, up = src.reset("runway"), 0.0, None
    for i in range(300):
        pull = 0.35 if i > 60 else 0.0
        f = src.step(ControlFrame(sticks=[0, pull, 0, 1.0], mode=1.0), 0.02)
        if up is None:
            off = max(off, abs(f["pos"][1]))
            if -f["pos"][2] > 1.5:
                up = f["pos"][0]
    assert up is not None and up < 60 and off < 6, (up, off)


def test_differentiable_and_batched():
    """The gradient of a short flight with respect to the elevator is finite, also in a batch."""
    e = lookup("racing_wing")
    v = e.build(False)
    s = trim_fixed_wing(v, e.cruise_speed, 100.0).state
    env = Environment.make(origin_alt=0.0)

    def height(pull):
        from aircraftsim.fdm.vehicle import substeps

        cmd = Command.make(pitch=pull, throttle=0.5)
        out, _ = substeps(v, env, s, cmd, jax.random.PRNGKey(0), 1 / 240, 48)
        return -out.rb.pos[2]

    g = jax.vmap(jax.grad(height))(jnp.array([-0.2, 0.0, 0.3]))
    assert np.all(np.isfinite(g)) and np.all(np.asarray(g) > 0)


def test_files_are_plain_data():
    for n in NAMES:
        d = json.loads((spec.folder(n) / "aircraft.json").read_text())
        assert not d["source"]["files"] and "/home/" not in json.dumps(d)
