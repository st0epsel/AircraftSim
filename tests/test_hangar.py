"""Own aircraft: import, masses, sections, estimate, build (docs/concepts/aircraft-editor.md)."""

import gzip
import json

import numpy as np
import pytest

from aircraftsim.hangar import airflow, build, estimate, mass, parts, spec, stl
from aircraftsim.hangar.surfaces import (
    CHORD_GRID,
    Flap,
    Lifting,
    hinge_axis,
    lifting,
    pin_axis,
    silhouettes,
    suggest_hinge,
)
from aircraftsim.hangar.vlm import Lattice

from . import hangar_models as models

RAD = np.pi / 180


@pytest.fixture
def hangar(tmp_path):
    old = spec.root()
    spec.set_root(tmp_path / "hangar")
    yield tmp_path / "hangar"
    spec.set_root(old)


# --------------------------------------------------------------------------------- shapes
def box_mesh(size, center=(0, 0, 0)):
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) - 0.5
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]  # fmt: skip
    return (v * size + center)[np.array(f)]


def revolved(profile, n=96):
    """Closed body around the x axis through (x, radius) points that start and end at radius 0."""
    t = 2 * np.pi * np.arange(n) / n
    p = np.array([[[x, r * np.cos(a), r * np.sin(a)] for a in t] for x, r in profile])
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(n), indexing="ij")
    a, b = p[i, j], p[i, (j + 1) % n]
    c, d = p[i + 1, j], p[i + 1, (j + 1) % n]
    tri = np.concatenate(
        [np.stack([a, c, d], 2).reshape(-1, 3, 3), np.stack([a, d, b], 2).reshape(-1, 3, 3)]
    )
    size = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).min(1)
    return tri[size > 1e-9]


def binary(tri, scale=1000.0):
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tri * scale
    return b"\0" * 80 + len(tri).to_bytes(4, "little") + rec.tobytes()


def ascii_stl(solids):
    out = []
    for name, tri in solids:
        out.append(f"solid {name}")
        for t in tri:
            out.append("facet normal 0 0 0\nouter loop")
            out += [f"vertex {x:.6e} {y:.6e} {z:.6e}" for x, y, z in t]
            out.append("endloop\nendfacet")
        out.append(f"endsolid {name}")
    return "\n".join(out).encode()


def one(tri):
    return stl.assemble([("a.stl", binary(tri))], "mm", "+x", "+z").body(0)


def test_box_cylinder_and_sphere_against_formulas():
    v, f = one(box_mesh((0.3, 0.2, 0.1)))
    vol, _, j = mass.solid(v, f)
    assert vol == pytest.approx(0.006, rel=1e-5)
    np.testing.assert_allclose(np.diag(j), np.array([0.05, 0.10, 0.13]) / 12, rtol=1e-4)
    area, _, js = mass.shell(v, f)
    assert area == pytest.approx(2 * (0.06 + 0.03 + 0.02), rel=1e-5)
    assert np.all(np.diag(js) > np.diag(j))  # the same weight further out

    v, f = one(revolved([(0, 0), (0, 0.05), (0.4, 0.05), (0.4, 0)]))
    vol, _, j = mass.solid(v, f)
    assert vol == pytest.approx(np.pi * 0.05**2 * 0.4, rel=2e-3)
    want = [0.05**2 / 2, *[0.05**2 / 4 + 0.4**2 / 12] * 2]
    np.testing.assert_allclose(np.diag(j), want, rtol=3e-3)

    t = np.linspace(0, np.pi, 60)
    v, f = one(revolved(np.stack([0.1 * (1 - np.cos(t)), 0.1 * np.sin(t)], 1)))
    vol, center, j = mass.solid(v, f)
    assert vol == pytest.approx(4 / 3 * np.pi * 1e-3, rel=5e-3)
    np.testing.assert_allclose(np.diag(j), 0.4 * 0.01, rtol=6e-3)
    np.testing.assert_allclose(center, [-0.1, 0, 0], atol=1e-4)


def test_parallel_axes():
    """Two half boxes weigh and turn like the whole one."""
    whole = mass.box(2.0, (0, 0, 0), (0.4, 0.2, 0.1))
    halves = [mass.box(1.0, (x, 0, 0), (0.2, 0.2, 0.1)) for x in (-0.1, 0.1)]
    m = mass.total(halves)
    np.testing.assert_allclose(m.inertia, whole.inertia, atol=1e-9)
    assert m.mass == 2.0


def test_open_body_counts_as_its_hull():
    v, f = one(box_mesh((0.3, 0.2, 0.1))[2:])  # one side missing
    p = mass.body_properties(v, f)
    assert not p["closed"] and p["volume"] == pytest.approx(0.006, rel=1e-4)


def test_weight_from_the_material():
    a, wall, rho = 0.1, 0.002, 1000.0
    v, f = one(box_mesh((a, a, a)))
    body = lambda **kw: spec.Body(name="cube", computed=True, density=rho, **kw)
    item = lambda **kw: mass.body_item(body(**kw), v, f)
    # solid; only a skin; a skin with a filling of 20 %, as printed
    solid, skin, both = item(), item(wall=wall, fill=0), item(wall=wall, fill=0.2)
    assert solid.mass == pytest.approx(rho * a**3)
    assert skin.mass == pytest.approx(rho * 6 * a**2 * wall)
    assert both.mass == pytest.approx(skin.mass + 0.2 * (solid.mass - skin.mass))
    # a cube: m a^2 / 6 filled, 5 m a^2 / 18 as a shell
    np.testing.assert_allclose(solid.inertia, np.eye(3) * solid.mass * a**2 / 6, atol=1e-12)
    np.testing.assert_allclose(skin.inertia, np.eye(3) * skin.mass * a**2 * 5 / 18, atol=1e-12)
    core = both.mass - skin.mass
    np.testing.assert_allclose(both.inertia, skin.inertia + solid.inertia * core / solid.mass)
    assert item(wall=0.09).mass == pytest.approx(solid.mass)  # no thicker than the body itself
    with pytest.raises(ValueError, match="choose a material"):
        spec.Body(name="cube", computed=True)
    for m in parts.catalogue()["materials"]:
        spec.Body(name="x", material=m["name"], computed=True,
                  **{k: m[k] for k in ("density", "wall", "fill")})  # fmt: skip


def test_turned_parts():
    size = (0.1, 0.03, 0.02)
    part = lambda rot: spec.Part(id="b", kind="battery", name="B", mass=0.2, size=size, rot=rot)
    inertia = lambda rot: mass.box(0.2, (0, 0, 0), size, part(rot).turned).inertia
    # a quarter turn swaps two axes
    for rot, order in (((90, 0, 0), [0, 2, 1]), ((0, 90, 0), [2, 1, 0]), ((0, 0, 90), [1, 0, 2])):
        np.testing.assert_allclose(
            inertia(rot), np.diag(np.diag(inertia((0, 0, 0)))[order]), atol=1e-12
        )
    # senses as in flight: nose up, nose right, right wing down
    ahead, right = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert (part((0, 10, 0)).turned @ ahead)[2] < 0 < (part((0, 0, 10)).turned @ ahead)[1]
    assert (part((10, 0, 0)).turned @ right)[2] > 0
    t = part((20, 30, 40)).turned
    np.testing.assert_allclose(t @ t.T, np.eye(3), atol=1e-12)


def test_lights_and_cameras(hangar):
    s, mesh = models.wing()
    old = s.model_dump() | {"format": 1}
    (hangar / s.name).mkdir(parents=True)
    mesh.save(hangar / s.name / "mesh.npz")
    (hangar / s.name / "aircraft.json").write_text(json.dumps(old))
    # Aircraft from before get the lights they had, without weight.
    now = spec.load(s.name)
    assert [p.color for p in now.of("light")] == ["#ff3030", "#30ff60"]
    assert now.of("light")[0].pos[1] == pytest.approx(mesh.verts[:, 1].min(), abs=1e-4)
    m0, m1 = build.total_mass(s, mesh), build.total_mass(now, mesh)
    assert m0.mass == m1.mass and np.array_equal(m0.center, m1.center)
    spec.save(now)
    assert spec.load(s.name) == now
    out = build.visual(now, mesh, m1.center)
    assert len(out["lights"]) == 2 and "cameras" not in out
    cams = [
        spec.Part(id="c", kind="camera", name="C", pos=(-0.02, 0, -0.01), rot=(0, 20, 0),
                  data={"fov": 90}),
        spec.Part(id="f", kind="chase", name="F", pos=(-5, 0, -2), data={"aim": 1}),
    ]  # fmt: skip
    v = build.visual(now.model_copy(update={"parts": [*now.parts, *cams]}), mesh, m1.center)
    assert v["cameras"]["fpv"] == {
        "pos": (-0.02, 0, -0.01),
        "rot": (0, 20, 0),
        "fov": 90,
        "aim": False,
    }
    assert v["cameras"]["chase"]["aim"] and v["length"] == out["length"]


def test_formats_units_and_axes():
    tri = box_mesh((0.5, 1.2, 0.1))
    same = [
        stl.assemble([("a.stl", binary(tri))], "mm", "+x", "+z"),
        stl.assemble([("a.stl", binary(tri, 1.0))], "m", "+x", "+z"),
        stl.assemble([("a.stl", ascii_stl([("a", tri)]))], "m", "+x", "+z"),
    ]
    for m in same:
        np.testing.assert_allclose(np.ptp(m.verts, axis=0), [0.5, 1.2, 0.1], atol=1e-6)
        assert m.verts[:, 0].max() == pytest.approx(0) and m.names == ["a"]
    with pytest.raises(ValueError, match="not an STL"):
        stl.read_stl(b"PK\x03\x04 a zip file" * 10)
    with pytest.raises(ValueError, match="cut off"):
        stl.read_stl(binary(tri)[:-60])
    for fwd, up in (("+x", "+z"), ("-y", "+z"), ("+z", "+y"), ("-x", "-y")):
        assert np.linalg.det(stl.rotation(fwd, up)) == pytest.approx(1.0)


def test_touching_bodies_are_told_apart():
    """Two boxes with one side in common, and a third apart from them, in a single file."""
    tri = np.concatenate(
        [box_mesh((1, 1, 1)), box_mesh((1, 1, 1), (1, 0, 0)), box_mesh((1, 1, 1), (5, 0, 0))]
    )
    m = stl.assemble([("three.stl", binary(tri))], "mm", "+x", "+z")
    assert len(m) == 3
    for i in range(3):
        p = mass.body_properties(*m.body(i))
        assert p["closed"] and p["volume"] == pytest.approx(1.0, rel=1e-5)
    named = stl.read_stl(ascii_stl([("left", box_mesh((1, 1, 1))), ("right", box_mesh((1, 1, 1)))]))
    assert [n for n, _ in named] == ["left", "right"]


def test_suggests_unit_and_axes():
    tri = np.concatenate([stl.read_stl(d)[0][1] for _, d in models.wing_files()])
    assert stl.suggest_axes(tri) == {"unit": "mm", "forward": "+z", "up": "+y"}
    mirrored = tri * np.array([1, 1, -1])
    assert stl.suggest_axes(mirrored)["forward"] == "-z"


def test_silhouettes():
    area, center = silhouettes(revolved([(0, 0), (0, 0.05), (0.4, 0.05), (0.4, 0)]))
    np.testing.assert_allclose(area, [np.pi * 0.05**2, 0.04, 0.04], rtol=0.03)
    np.testing.assert_allclose(center[2, :2], [0.2, 0], atol=2e-3)


# ------------------------------------------------------------------- sections and hinges
def test_sections_of_the_flying_wing():
    _, mesh = models.wing()
    s = lifting("wing", np.concatenate([mesh.triangles(i) for i in range(3)]))
    p = s.planform()
    assert p["area"] == pytest.approx(0.2573, rel=0.01)
    assert p["mac"] == pytest.approx(0.2101, rel=0.01)
    twist = np.degrees(np.arctan2(s.te[:, 2] - s.le[:, 2], s.le[:, 0] - s.te[:, 0]))
    at = lambda y: float(np.interp(y, s.at, twist))
    assert at(0.0) == pytest.approx(4.0, abs=0.3) and at(0.6) == pytest.approx(-0.35, abs=0.4)
    camber = s.camber[len(s.camber) // 2].max()
    assert camber == pytest.approx(0.030, abs=0.004)  # SD7037: 3.0 %


def test_hinge_suggestion_and_pin():
    _, mesh = models.wing()
    a, b = suggest_hinge(mesh.triangles(mesh.names.index("elevon right")))
    g = json.loads(models.maker().SPEC.read_text())["geometry"]
    for q in (a, b):
        chord = g["root_chord"] + (g["tip_chord"] - g["root_chord"]) * q[1] / (g["span"] / 2)
        x = -0.08 - q[1] * np.tan(g["sweep_le_deg"] * RAD) - 0.754 * chord  # nose of the pod: 0
        assert q[0] == pytest.approx(x, abs=0.003)
    rod = revolved([(0, 0), (0, 0.001), (0.3, 0.001), (0.3, 0)])
    t = 0.3
    rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    p, q = pin_axis((rod @ rot.T + [0.1, 0.2, 0.3]).reshape(-1, 3))
    ends = sorted([p, q], key=lambda e: e[0])
    np.testing.assert_allclose(ends[0], [0.1, 0.2, 0.3], atol=2e-4)
    np.testing.assert_allclose(ends[1], np.array([0.1, 0.2, 0.3]) + 0.3 * rot[:, 0], atol=2e-4)


def test_signs_of_surfaces():
    def signs(a, b):
        s = spec.Surface(id="s", name="s", hinge=(a, b))
        e = build.effect_signs(s, np.zeros(3))
        return [e[k] for k in ("roll", "pitch", "yaw", "flap")]

    left, right = signs((-0.2, -0.5, 0), (-0.2, -0.1, 0)), signs((-0.2, 0.1, 0), (-0.2, 0.5, 0))
    assert left[:2] == [1, 1] and right[:2] == [-1, 1] and left[3] == right[3] == 1
    assert signs((0.4, -0.2, 0), (0.4, 0.2, 0))[1] == -1  # canard: trailing edge down pitches up
    assert signs((-0.8, 0, -0.3), (-0.8, 0, 0))[2] == -1  # rudder to the right yaws right
    np.testing.assert_allclose(hinge_axis([0, 1, 0], [0, 0, 0]), [0, 1, 0])


# ---------------------------------------------------------------------------- vortex lattice
def flat_wing(ar=6.0, sweep=0.0, dihedral=0.0, span=1.2):
    y = np.linspace(-span / 2, span / 2, 41)
    c = span / ar
    le = np.stack([-np.abs(y) * np.tan(sweep), y, -np.abs(y) * np.tan(dihedral)], 1)
    z = np.zeros((41, len(CHORD_GRID)))
    return Lifting("wing", "y", y, le, le - [c, 0, 0], z, z), c


def test_lattice_against_theory():
    """Lift slope of a rectangular wing (lifting-surface theory: 4.27 for AR 6), span efficiency,
    pitch damping about the quarter chord, and the flap effect of thin-airfoil theory."""
    s, c = flat_wing()
    lat = Lattice([s])
    a = 0.05
    v = np.array([[np.cos(a), 0, np.sin(a)]])
    g = lat.circulation(v)
    f = lat.forces(g, v)[0].sum(0)
    cl = 2 * (f[0] * np.sin(a) - f[2] * np.cos(a)) / (1.2 * c)
    assert cl / a == pytest.approx(4.27, rel=0.02)
    cdi = 2 * lat.induced_drag(g)[0] / (1.2 * c)
    assert cl**2 / (np.pi * 6 * cdi) == pytest.approx(0.99, abs=0.03)
    ref = np.array([-c / 4, 0, 0])
    v0 = np.array([[1.0, 0, 0]])
    om = np.array([[0, 2 * 0.01 / c, 0]])
    fq = lat.forces(lat.circulation(v0, om, None, ref), v0, om, ref)[0].sum(0)
    assert -2 * fq[2] / (1.2 * c) / 0.01 == pytest.approx(cl / a, rel=0.04)

    far, c = flat_wing(ar=60, span=12.0)  # nearly two-dimensional
    far.flaps = [Flap("f", np.array([-0.75 * c, -6.0, 0]), np.array([-0.75 * c, 6.0, 0]))]
    lat = Lattice([far], n_span=30, n_chord=16)
    lift = lambda **k: -2 * lat.forces(lat.circulation(v0, **k), v0)[0].sum(0)[2] / 12 / c
    slope = lambda x: -2 * lat.forces(lat.circulation(x), x)[0].sum(0)[2] / 12 / c / 0.02
    th = np.arccos(2 * 0.25 - 1)
    tau = 1 - (th - np.sin(th)) / np.pi
    ratio = lift(flaps=np.array([[0.02]])) / 0.02 / slope(np.array([[1.0, 0, 0.02]]))
    assert ratio == pytest.approx(tau, rel=0.03)


# --------------------------------------------------------------------------------- parts
def test_propellers_fit_their_measurements():
    c = parts.catalogue()
    assert len(c["propellers"]) >= 4 and "Selig" in c["citation"]
    for p in c["propellers"]:
        j = np.array(p["J"])
        for k, name in ((1, "CT"), (2, "CP")):
            fit = np.polyval(p[name][::-1], j[:, 0])
            assert np.sqrt(np.mean((fit - j[:, k]) ** 2)) < 0.05 * j[:, k].max(), p["name"]
    for kind in ("motors", "escs", "batteries", "servos", "other"):
        assert all((e["mass"] > 0 or e["kind"] == "chase") and e["source"] for e in c[kind])


def test_download_of_a_single_propeller(hangar):
    page = (
        '<h3><span>Test_Brand</span></h3><font color="#047"><b>Slow</b></font>'
        '<font color="#047"><b>9 x 4.5</b></font> <a href="data/tb_9x4.5_geom.txt">'
        '<a href="data/tb_9x4.5_static_0001rd.txt"> <a href="data/tb_9x4.5_0002rd_5003.txt">'
    )
    files = {
        "tb_9x4.5_static_0001rd.txt": "RPM CT CP\n2000 0.10 0.050\n5000 0.11 0.045\n",
        "tb_9x4.5_0002rd_5003.txt": "J CT CP eta\n0.2 0.09 0.043 0.4\n0.4 0.06 0.036 0.6\n"
        "0.6 0.02 0.022 0.5\n",
    }
    asked = []

    def fetch(url):
        asked.append(url)
        name = url.rsplit("/", 1)[1]
        return files.get(name, page if "volume-1" in url else "")

    index = parts.uiuc_index(fetch)
    assert index["tb_9x4.5"]["title"] == "Test Brand Slow 9x4.5"
    p = parts.uiuc_propeller("tb_9x4.5", fetch)
    assert p["diameter"] == pytest.approx(9 * 0.0254, abs=1e-5) and 0.09 < p["CT"][0] < 0.12
    n = len(asked)
    assert n == 4 + 2  # four pages, two files, nothing else
    assert parts.uiuc_propeller("tb_9x4.5", fetch) == p and len(asked) == n  # kept
    assert any(q["name"] == p["name"] for q in parts.catalogue()["propellers"])
    with pytest.raises(KeyError):
        parts.uiuc_propeller("../../etc/passwd", fetch)


def test_own_propeller(hangar):
    p = parts.own_propeller(
        "Mine", 0.25, 0.12, [[0, 0.1, 0.05], [0.3, 0.07, 0.045], [0.6, 0.01, 0.02]]
    )
    assert p["CT"][0] == pytest.approx(0.1, abs=1e-3)
    with pytest.raises(ValueError):
        parts.own_propeller("Mine", 0.25, 0.12, [[0, 0.1, 0.05]])


# --------------------------------------------------------------------------------- folder
def test_folder(hangar):
    s = models.quad()
    spec.save(s)
    own = lambda: sorted(set(spec.names()) - set(spec.shipped_names()))
    assert own() == ["quad"] and spec.load("quad") == s
    d = spec.duplicate("quad", "Test quad")
    assert d.name != "quad" and spec.load(d.name).parts == s.parts
    spec.delete(d.name)
    assert own() == ["quad"]
    for bad in ("../quad", "", "a/b", ".", "Quad"):
        with pytest.raises(KeyError):
            spec.folder(bad)
    with pytest.raises(ValueError):
        spec.Spec.model_validate({**s.model_dump(), "surprise": 1})


# ----------------------------------------------------------------------------- components
def test_propeller_beside_its_motor(hangar):
    s, mesh = models.wing()
    spec.save(s)
    mesh.save(spec.folder("wing") / "mesh.npz")
    m = s.of("motor")[0]
    far = 0.5 * m.size[0] + spec.PROP_GAP
    np.testing.assert_allclose(m.hub(), np.array(m.pos) - [far, 0, 0])
    m.propeller.side, m.propeller.offset, m.tilt = "front", 0.05, 90.0
    np.testing.assert_allclose(m.hub(), np.array(m.pos) - [0, 0, 0.05], atol=1e-9)
    v = build.visual(s, mesh, np.zeros(3))
    np.testing.assert_allclose(v["props"][0]["pos"], m.hub(), atol=1e-5)
    items = dict(build.mass_items(s, mesh))
    np.testing.assert_allclose(items[m.propeller.name].center, m.hub())


def test_older_files_keep_the_motor_and_move_the_propeller(hangar):
    s, mesh = models.wing()
    s.parts[2].propeller.side = "front"
    front = s.parts[2].model_copy(deep=True, update={"id": "nose", "pos": (0.0, 0.0, 0.07)})
    s.parts.append(front)
    folder = spec.folder("wing")
    spec.save(s)
    mesh.save(folder / "mesh.npz")
    old = json.loads((folder / "aircraft.json").read_text()) | {"format": 2}
    for p in old["parts"]:
        if p["propeller"]:
            del p["propeller"]["side"], p["propeller"]["offset"]
    (folder / "aircraft.json").write_text(json.dumps(old))
    new = spec.load("wing")
    rear, nose = new.of("motor")
    assert new.format == 6 and rear.propeller.side == "behind" and nose.propeller.side == "front"
    assert rear.pos == s.parts[2].pos


def test_what_counts():
    s, mesh = models.wing()
    even = lambda: estimate.symmetric(estimate.lifting_surfaces(s, mesh), s, mesh)
    for p in s.parts:
        p.airflow = False  # (by themselves: the next test)
    base, shape = build.total_mass(s, mesh).mass, estimate.fingerprint(s, mesh)
    rx, motor = s.parts[3], s.parts[2]
    rx.weighs = False
    motor.propeller.weighs = False
    s.bodies[0].weighs = False
    gone = rx.mass + motor.propeller.mass + s.bodies[0].mass
    assert build.total_mass(s, mesh).mass == pytest.approx(base - gone)
    assert estimate.fingerprint(s, mesh) == shape and even()

    rx.airflow = True  # in the middle: still symmetric
    assert estimate.fingerprint(s, mesh) != shape and even()
    whole = sum(len(mesh.triangles(i)) for i in range(len(mesh)))
    assert len(airflow.triangles(s, mesh)) == whole + 16
    drag = lambda: estimate.bodies_load(s, mesh, np.array([[1.0, 0, 0]]), np.zeros(3), 15.0)[0, 0]
    rx.size, more = (0.02, 0.1, 0.05), drag()
    assert drag() < more < 0
    rx.pos = (-0.16, 0.2, 0.09)
    assert not even()
    s.parts.append(rx.model_copy(update={"id": "rx2", "pos": (-0.16, -0.2, 0.09)}))
    assert even()

    pod = next(i for i, b in enumerate(s.bodies) if b.role == "fuselage")
    s.bodies[pod].airflow = False
    moving = s.surfaces[0].body
    s.bodies[moving].airflow = False  # has no effect: it moves as a control surface
    assert pod not in airflow.bodies(s) and moving in airflow.bodies(s)


def _part(s, id):
    return next(p for p in s.parts if p.id == id)


def _box(x, y, z, half):
    p = spec.Part(id="b", kind="ballast", name="b", pos=(x, y, z), size=[2 * h for h in half])
    return airflow.part_solid(p)


def test_inside_or_outside():
    """Against a box, a turned one, and one whose skin has a hole."""
    rng = np.random.default_rng(1)
    q = rng.uniform(-1.5, 1.5, (4000, 3))
    tri = _box(0, 0, 0, (1.0, 0.7, 0.4))
    want = (np.abs(q) < [1.0, 0.7, 0.4]).all(1)
    assert np.array_equal(airflow.inside(q, tri), want)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn[0] *= np.sign(np.linalg.det(turn))
    assert np.array_equal(airflow.inside(q @ turn.T, tri @ turn.T), want)
    # A hole only fools the rays that go through it.
    assert np.mean(airflow.inside(q @ turn.T, (tri @ turn.T)[1:]) != want) < 0.02


def test_what_sticks_out_counts_by_itself(hangar):
    s, mesh = models.wing()
    pod = next(i for i, b in enumerate(s.bodies) if b.role == "fuselage")
    v = mesh.body(pod)[0]
    low, high = v.min(0), v.max(0)
    mid = 0.5 * (low + high)
    s.parts = []

    def put(id, pos, size=(0.02, 0.02, 0.02), kind="servo", **kw):
        p = spec.Part(id=id, kind=kind, name=id, pos=tuple(pos), size=size, **kw)
        s.parts.append(p)
        return p

    put("in", mid)
    put("half", (mid[0], 0, low[2]))
    put("far", (mid[0], 0, low[2] - 0.2), airflow=False)
    put("forced", mid, airflow=True)
    put("glue", mid, kind="ballast", mass=0.02)
    known, here = airflow.shares(s, mesh), airflow.counted(s, mesh)
    assert known["in"] == 0 and known["far"] == 1
    assert 0.3 < known["half"] < 0.8
    assert set(here) == {"half", "forced"}
    why = {x["id"]: x["why"] for x in airflow.left_out(s, mesh)}
    assert why == {"in": "inside", "glue": "inside", "far": "switched off"}
    spec.save(s)
    mesh.save(spec.folder(s.name) / "mesh.npz")
    drawn = [tuple(p["pos"]) for p in build.visual(s, mesh, np.zeros(3))["parts"]]
    assert len(drawn) == 2 and tuple(mid) not in drawn  # nor is it drawn in flight
    s.parts.append(spec.Part(id="all", kind="ballast", name="all", size=(3, 3, 3), airflow=False))
    assert len(build.visual(s, mesh, np.zeros(3))["parts"]) == 2  # stands for the structure
    # A shape that isn't new isn't a change of the aircraft; one that sticks out is.
    now = estimate.fingerprint(s, mesh)
    _part(s, "in").pos = tuple(mid + [0.01, 0, 0])
    assert estimate.fingerprint(s, mesh) == now
    _part(s, "half").pos = (mid[0], 0, low[2] - 0.01)
    assert estimate.fingerprint(s, mesh) != now
    # Without a model there is nothing it could be in.
    assert airflow.shares(s, None)["in"] == 1


def test_twins_are_decided_alike():
    s, mesh = models.wing()
    wing = next(i for i, b in enumerate(s.bodies) if b.role == "wing")
    v = mesh.body(wing)[0]
    x = float(np.median(v[np.abs(v[:, 1]) < 0.4][:, 0]))
    found, split = set(), 0
    for z in np.linspace(v[:, 2].min() - 0.03, v[:, 2].max() + 0.03, 40):
        s.parts = [spec.Part(id=i, kind="servo", name=i, pos=(x, y, z), size=(0.02, 0.012, 0.02))
                   for i, y in (("l", -0.3), ("r", 0.302))]  # fmt: skip
        share, here = airflow.shares(s, mesh), airflow.counted(s, mesh)
        assert len(here) in (0, 2) and airflow.even(s, mesh)
        split += (share["l"] > airflow.SHARE) != (share["r"] > airflow.SHARE)
        found.add(len(here))
    assert 2 in found


def test_the_tunnel_view_is_what_the_mesher_gets(hangar):
    from aircraftsim.hangar.tunnel import sweep

    s, mesh = models.wing()
    spec.save(s)
    mesh.save(spec.folder(s.name) / "mesh.npz")
    raw = gzip.decompress(sweep.air(s.name, "medium"))
    n = int(np.frombuffer(raw[:4], "<u4")[0])
    head, data = json.loads(raw[4 : 4 + n]), raw[4 + n :]
    arrays = {
        k: np.frombuffer(data, "<f4", size, at) for k, (_, at, size) in head["arrays"].items()
    }
    want = sweep.triangles(s, spec.load_mesh(s.name))
    got = np.concatenate([arrays["skin"], arrays["parts"]]).reshape(-1, 3, 3)
    np.testing.assert_allclose(got, want, atol=1e-6)
    np.testing.assert_array_equal(sweep._body(s, spec.load_mesh(s.name)).tri, want)
    assert head["parts"] and {p["id"] for p in head["parts"]} <= {p.id for p in s.parts}


def test_format_5_becomes_6(hangar):
    s, mesh = models.wing()
    lead = spec.Part(id="lead1", kind="ballast", name="Lead", mass=0.05)
    rest = spec.Part(id="rest", kind="ballast", name="Structure and equipment", mass=0.1)
    s = s.model_copy(update={"parts": [*s.parts, lead, rest]})
    spec.save(s)
    mesh.save(spec.folder("wing") / "mesh.npz")
    before = build.total_mass(s, mesh)
    path = spec.folder("wing") / "aircraft.json"
    old = json.loads(path.read_text()) | {"format": 5}
    for p in old["parts"]:
        p["airflow"] = p["id"] == "lead1"
    path.write_text(json.dumps(old))
    new = spec.load("wing")
    assert _part(new, "lead1").airflow is True
    assert _part(new, "rest").airflow is False
    assert all(p.airflow is None for p in new.parts if p.id not in ("lead1", "rest"))
    after = build.total_mass(new, mesh)
    np.testing.assert_allclose(after.inertia, before.inertia)
    np.testing.assert_allclose(after.center, before.center)
    spec.save(new)
    assert json.loads((path.parent / "aircraft.format5.json").read_text())["format"] == 5


def test_given_values_dont_depend_on_components():
    """Tables from measurements or literature are for the whole aircraft."""
    s, mesh = models.wing()
    fan = spec.Part(id="x", kind="camera", name="x", pos=(-0.1, 0, -0.3))
    more = s.model_copy(update={"parts": [*s.parts, fan]})
    mine = {"source": "estimate", "fingerprint": estimate.fingerprint(s, mesh)}
    assert not estimate.outdated(mine, s, mesh) and estimate.outdated(mine, more, mesh)
    given = mine | {"basis": "published",
                    "fingerprint": estimate.fingerprint(s, mesh, parts=False)}  # fmt: skip
    assert not estimate.outdated(given, s, mesh) and not estimate.outdated(given, more, mesh)


@pytest.mark.parametrize("kind", ["motor", "battery"])
def test_a_component_is_a_closed_solid(kind):
    from aircraftsim.hangar.airflow import part_solid

    p = spec.Part(id="p", kind=kind, name="p", size=(0.04, 0.02, 0.02), pos=(1, 2, 3),
                  tilt=30, rot=(10, 20, 30))  # fmt: skip
    tri = part_solid(p)
    assert len(stl.split(tri)) == 1
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    want = 0.04 * (np.pi * 0.01**2 if kind == "motor" else 0.02**2)
    assert volume == pytest.approx(want, rel=0.01)
    np.testing.assert_allclose((tri.min((0, 1)) + tri.max((0, 1))) / 2, p.pos, atol=1e-6)


def test_own_ballast(hangar):
    e = parts.own_ballast("Glue: 5 g", 0.005)
    assert e["size"][0] ** 3 * parts.BALLAST_DENSITY == pytest.approx(0.005, rel=0.02)
    count = len(parts.catalogue()["other"])
    parts.own_ballast("Glue: 5 g", 0.005, keep=True)
    cat = parts.catalogue()
    assert len(cat["other"]) == count + 1 and len(cat["propellers"]) == 4
    with pytest.raises(ValueError):
        parts.own_ballast(" ", 0.005)
