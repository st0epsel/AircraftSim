"""Solid landscapes: contact on slopes in the core, the ground as data for the flight source, and
trees, houses, wires and boulders in the strike detection."""

import json
import math
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from aircraftsim.aircraft import lookup
from aircraftsim.app.live import LiveSession
from aircraftsim.fdm.ground import contact_wrench, make_contacts
from aircraftsim.fdm.terrain import Terrain, ground
from aircraftsim.sim import landscapes, maps, solid
from aircraftsim.sim.obstacles import Cone, Ellipsoid, Mesh, ObstacleDetector, Rod
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz import maps_api
from aircraftsim.viz.protocol import ControlFrame

SIZE, STEP = 200.0, 2.0
SLOPE = (0.25, -0.1)  # rise to the north and to the east
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])


# ------------------------------------------------------------------------- a small landscape
def hill(n, e):
    """Level in the middle, a slope in the north, a wall of 40 m in the south."""
    slope = np.maximum(n - 20, 0) * SLOPE[0] + np.where(n > 20, e * SLOPE[1], 0)
    return np.where(n < -60, 40.0, slope)


@pytest.fixture(scope="module")
def land(tmp_path_factory):
    there = tmp_path_factory.mktemp("maps") / "landscapes" / "hill"
    there.mkdir(parents=True)
    k = np.arange(round(SIZE / STEP) + 1) * STEP - SIZE / 2
    save = lambda name, a: np.asarray(a, "<f4").tofile(there / name)
    save("area.f32", hill(k[:, None], k[None]))
    f = np.arange(101) * 0.5
    save("tile.f32", hill(f[:, None], f[None]) + 0.5)  # half a metre higher, to tell it apart
    angle = np.arange(64) * 2 * np.pi / 64
    rings = 100 * np.exp(np.log(20) * np.arange(16) / 15)
    save("far.f32", 0.1 * rings[:, None] * np.cos(angle))  # rises to the north
    tree = [30, 0, 0, 20, 0, 0, 1, 0.3, 4, 1, 0]
    save("trees.f32", [tree, [-30, 0, 0, 20, 1, *tree[5:]]])
    wall = [[10, -10, 0], [10, -4, 0], [10, -4, 6]], [[10, -10, 0], [10, -4, 6], [10, -10, 6]]
    save("houses.f32", [[*p, 0, 0, 0, 0, 0] for t in wall for p in t])
    save("masts.f32", [[-40, -40, 0, 10, 0, math.pi / 2, 0, 0], [-10, -40, 0, 30, 1, 0, 0, 0]])
    save("cables.f32", [[-40, -40, 10, 20, -40, 10, 3, 0, 0]])
    save("rock.bin", [[-0.5, 0, -0.5], [0.5, 0.4, 0.5]])
    save("rock.f32", [[0, -20, 0, 2, 0, 0]])
    cols = "east north up height kind turn wide trunk crown tone warm".split()
    table = lambda name, n, c: {"file": name, "count": n, "columns": c.split()}
    info = {
        "format": landscapes.FORMAT,
        "size": SIZE,
        "area": {"step": STEP, "heights": "area.f32"},
        "tiles": {"size": 50.0, "step": 0.5, "list": [{"at": [2, 2], "heights": "tile.f32"}]},
        "horizon": {
            "spokes": 64, "rings": 16, "inner": 100.0, "outer": 2000.0, "heights": "far.f32",
        },
        "tree_kinds": [{"shape": "fir"}, {"shape": "broadleaf"}],
        "tables": {
            "trees": table("trees.f32", 2, " ".join(cols)),
            "masts": table("masts.f32", 2, "east north up height kind heading reach marked"),
            "cables": table(
                "cables.f32", 1, "east north up to_east to_north to_up sag kind marked"
            ),
            "rock": table("rock.f32", 1, "east north up size turn tilt"),
        },
        "meshes": {
            "houses": {
                "file": "houses.f32", "count": 6, "solid": True,
                "columns": "east north up u v material house paint".split(),
            }
        },
        "models": {"rock": {"file": "rock.bin", "vertices": 2, "indices": 0, "solid": True}},
    }  # fmt: skip
    (there / "landscape.json").write_text(json.dumps(info))
    return solid.Land(there)


@pytest.fixture
def world(land):
    """The maps folder with this landscape in it."""
    before = maps.root()
    maps.set_root(land.folder.parent.parent)
    yield land
    maps.set_root(before)


def strike(land, a, b, points=((0, 0, 0),)):
    d = ObstacleDetector((), np.array(points, float), (), land)
    d.reset(a)
    return [e["object"] for e in d.update(0.0, b, LEVEL)]


# ------------------------------------------------------------------------------ core
def plane(n=12, step=0.5):
    k = (jnp.arange(n) - n / 2) * step
    z = -(SLOPE[0] * k[:, None] + SLOPE[1] * k[None])
    return Terrain(z, jnp.array([k[0], k[0]]), jnp.asarray(step))


def test_ground_goes_through_its_points_without_kinks():
    rng = np.random.default_rng(0)
    t = Terrain(jnp.asarray(rng.normal(size=(8, 8))), jnp.array([-3.0, 5.0]), jnp.asarray(0.5))
    z, _ = ground(t, t.corner + 0.5 * jnp.array([3.0, 4.0]))
    assert float(z) == pytest.approx(float(t.z[3, 4]), abs=1e-5)
    at = t.corner + 0.5 * jnp.array([3.0, 3.3])  # on a line between two cells
    sides = [ground(t, at + jnp.array([d, 0.0]))[1] for d in (-1e-4, 1e-4)]
    assert np.allclose(*sides, atol=0.02)
    z, slope = ground(plane(), jnp.array([[0.3, -0.6], [1.0, 0.2]]))
    assert np.allclose(slope, [[-SLOPE[0], -SLOPE[1]]] * 2, atol=1e-5)
    assert float(ground(t, jnp.array([1e6, 1e6]))[0]) == pytest.approx(float(t.z[6, 6]), abs=1e-4)


def test_slope_of_the_ground_is_its_gradient(x64):
    rng = np.random.default_rng(1)
    t = Terrain(jnp.asarray(rng.normal(size=(8, 8))), jnp.zeros(2), jnp.asarray(0.5))
    at = jnp.array([1.63, 1.11])
    assert np.allclose(jax.grad(lambda p: ground(t, p)[0])(at), ground(t, at)[1])
    check_grads(lambda z, p: ground(Terrain(z, t.corner, t.step), p)[0], (t.z, at), 1, ["rev"])


def test_contact_pushes_at_right_angles_to_a_slope():
    c = make_contacts([[0.0, 0.0, 0.0]], 1.0, mu_lat=0.0, mu_roll=0.0)
    turn = jnp.array([1.0, 0.0, 0.0, 0.0])
    f, _, _, info = contact_wrench(
        c, jnp.array([0.0, 0.0, 0.02]), jnp.zeros(3), turn, jnp.zeros(3), 0.0, 0.0, plane()
    )
    normal = np.array([-SLOPE[0], -SLOPE[1], -1.0]) / math.sqrt(1 + SLOPE[0] ** 2 + SLOPE[1] ** 2)
    assert np.allclose(np.asarray(f) / np.linalg.norm(f), normal, atol=1e-3)
    assert float(info["depth"][0]) == pytest.approx(0.02 * -normal[2], rel=1e-3)
    # Along the slope nothing hits the ground, into it at the share of the speed across it.
    along = jnp.array([1.0, 0.0, -SLOPE[0]])
    for v, vn in ((along, 0.0), (jnp.array([5.0, 0.0, 0.0]), -5 * normal[0])):
        info = contact_wrench(c, jnp.zeros(3), v, turn, jnp.zeros(3), 0.0, 0.0, plane())[3]
        assert float(info["vn"][0]) == pytest.approx(vn, abs=1e-5)


# ------------------------------------------------------------------------- what is solid
def test_heights_of_area_tile_and_horizon(land):
    for n, e in ((-20.0, -31.0), (63.0, -48.5), (41.0, 77.0)):
        assert land.height(n, e) == pytest.approx(float(hill(n, e)), abs=1e-3)
    assert land.height(10.2, 10.7) == pytest.approx(0.5, abs=1e-3)  # the tile counts
    assert land.height(500.0, 0.0) == pytest.approx(50, rel=0.02)
    assert land.height(0.0, -500.0) == pytest.approx(0, abs=0.5)
    assert land.height(-9000.0, 0.0) == pytest.approx(-200, rel=0.02)  # no end of the world
    assert np.allclose(land.slope(60.0, -30.0), SLOPE, atol=1e-3)


@pytest.mark.parametrize(
    "a, b, hit",
    [
        ((-1, 30, -2), (1, 30, -2), "a tree"),  # its stem
        ((-9, 32.5, -4), (9, 32.5, -4), "a tree"),  # low boughs of the conifer
        ((-9, 32.5, -17), (9, 32.5, -17), None),  # beside its tip
        ((-9, -30, -17), (9, -30, -17), "a tree"),  # the round crown is wide up there
        ((-9, -27, -2), (9, -27, -2), None),  # under it
        ((-7, 9, -3), (-7, 11, -3), "a house"),
        ((-7, 9, -7), (-7, 11, -7), None),  # over it
        ((-41, -40, -3), (-39, -40, -3), "a power pole"),
        ((-40, -11, -2), (-40, -9, -2), "a pylon"),
        ((-21, 0, -0.5), (-19, 0, -0.5), "a boulder"),
        ((-60, 5, -30), (-58, 5, -30), None),
    ],
)
def test_strikes(land, a, b, hit):
    assert strike(land, np.array(a, float), np.array(b, float)) == ([hit] if hit else [])


def test_crowns_by_a_street_begin_higher(land, tmp_path):
    shutil.copytree(land.folder, tmp_path / "street")
    there = tmp_path / "street"
    info = json.loads((there / "landscape.json").read_text())
    np.array([[0, 0, 0, 6], [1, 0, 0, 6]], "<f4").tofile(there / "stems.f32")
    info["tables"]["stems"] = {
        "file": "stems.f32", "count": 2, "columns": ["tree", "east", "north", "rise"],
    }  # fmt: skip
    (there / "landscape.json").write_text(json.dumps(info))
    street = type(land)(there)
    hit = lambda land, e, up: strike(land, np.array([-9.0, e, -up]), np.array([9.0, e, -up]))
    for e, low in ((32.5, 4), (-28.0, 6.2)):  # the conifer, the broadleaf tree
        assert hit(land, e, low) == ["a tree"] and hit(street, e, low) == []
        assert hit(street, e, 10) == ["a tree"]


def test_a_wire_is_hit_by_a_wing_but_not_passed_through(land):
    """The cable sags 3 m in its middle; fast and slow, a wing always catches one of its wires."""
    wing = ((0, -0.7, 0), (0, 0.7, 0))
    mid = land._table("cables")
    assert mid["sag"][0] == 3
    found = [s for s in land.near(np.array([-60, -12, -40.0]), np.array([-20, -9, 0.0]))]
    wires = [s for s in found if isinstance(s, Rod)]
    lowest = max(float(max(s.a[2], s.b[2])) for s in wires)
    for step in (0.3, 2.0):
        d = ObstacleDetector((), np.array(wing), (), land)
        turned = np.array([math.cos(0.7), math.sin(0.7), 0, 0])  # banked: across the wire
        hits, n = [], -44.0
        d.reset((n, -4.0, lowest), turned)
        while n < -36:
            n += step
            hits += d.update(0.0, (n, -4.0, lowest), turned)
        assert hits and hits[0]["object"] == "a power line"


def test_shapes_say_when_they_are_hit():
    a, b = np.array([[-10.0, 0, 0]]), np.array([[10.0, 0, 0]])
    ball = Ellipsoid("", np.zeros(3), np.array([2.0, 5, 5]))
    assert ball.hits(a, b)[0] == pytest.approx(0.4) and ball.hits(a * 0, b)[0] == 0
    cone = Cone("", np.array([0.0, 0, -5]), 10.0, 4.0)  # 2 m wide at this height
    assert cone.hits(a, b)[0] == pytest.approx(0.4, abs=0.006)
    assert np.isinf(cone.hits(a - [0, 0, 6], b - [0, 0, 6])[0])
    rod = Rod("", np.array([0.0, -3, 0.1]), np.array([0.0, 3, 0.1]), 0.2)
    assert rod.hits(a, b)[0] == pytest.approx(0.5)
    assert np.isinf(rod.hits(a + [0, 4, 0], b + [0, 4, 0])[0])
    assert np.isfinite(rod.hits(np.zeros((1, 3)), np.zeros((1, 3)))[0])  # standing still
    face = Mesh("", np.array([[[5.0, -1, -1], [5, 1, -1], [5, 0, 2]]]))
    assert face.hits(a, b)[0] == pytest.approx(0.75) and np.isinf(face.hits(b, b + 1)[0])


def test_places_to_start(land):
    (n, e, d), way = land.start
    assert d == pytest.approx(-land.height(n, e)) and np.hypot(*land.slope(n, e)) < 0.13
    assert not land.near(np.array([n, e, d]) - [10, 10, 20], np.array([n, e, d]) + [10, 10, -0.5])
    assert math.cos(way) > -0.5  # not at the wall in the south
    at, _ = land.floor(0.0, 60.0, 0.0, 8.0)
    assert at[2] == pytest.approx(-land.height(*at[:2])) and at[0] < -2.9
    assert land.floor(60.0, 0.0, 0.0, 12.0) is None or land.height(60, 0) > 9


# ------------------------------------------------------------------------- in flight
@pytest.fixture(scope="module")
def quad():
    return FDMSource(lookup("quad_x250"))


REST = ControlFrame(sticks=[0, 0, 0, 0], mode=1)


def test_the_ground_never_compiles_again(quad, land):
    quad.stand_on(None)
    quad.reset("air")
    quad.step(REST, 1 / 60)
    compiled = quad._step._cache_size()
    quad.stand_on(land)
    for start in (((60.0, -30.0, 0.0), 0.3), ((0.0, 60.0, 0.0), 0.0)):
        quad.reset("floor", start)
        quad.step(REST, 1 / 60)
    assert quad._step._cache_size() == compiled


def test_stands_on_a_slope_and_leans_with_it(quad, land):
    quad.stand_on(land)
    f = quad.reset("floor", ((60.0, -30.0, 0.0), 0.5))
    z0 = f["pos"][2]
    for _ in range(60):
        f = quad.step(REST, 1 / 60)
        assert max(f["contact"]["impact_vn"]) < 0.3
    moved = np.hypot(f["pos"][0] - 60, f["pos"][1] + 30)
    assert moved < 0.15 and abs(f["pos"][2] - z0) < 0.05 and f["contact"]["on_ground"]
    assert f["height_agl"] == pytest.approx(-f["pos"][2] - land.height(*f["pos"][:2]), abs=0.01)
    from aircraftsim.sim.obstacles import body_to_ned

    up = -body_to_ned(f["quat"])[:, 2]
    normal = np.array([-SLOPE[0], -SLOPE[1], -1.0])
    assert up @ normal / np.linalg.norm(normal) > math.cos(math.radians(3))


def test_flying_far_keeps_the_ground_below(quad, land):
    """The piece of ground follows the aircraft; the heights don't change when it moves on."""
    quad.stand_on(land)
    for n in np.arange(-50.0, 90.0, 7.0):
        quad._follow((n, 5.0, 0.0))
        z, _ = ground(quad.terrain, jnp.array([n, 5.0]))
        if abs(n - 20) > 2 and abs(n) > 2 and abs(n - 50) > 2:  # kinks are rounded
            assert -float(z) == pytest.approx(land.height(n, 5.0), abs=0.02)


@pytest.fixture
def session(quad, world, tmp_path):
    (maps.root() / "hill.json").write_text(
        json.dumps({"format": 1, "title": "Hill", "landscape": "hill"})
    )
    s = LiveSession("quad_x250", log_dir=tmp_path, source_factory=lambda *_: quad, record=False)
    s.select("quad_x250")
    s.set_world("hill")
    yield s
    s.set_world("flat")
    assert quad.land is None


def fly(s, seconds, sticks=(0, 0, 0, 0)):
    for _ in range(round(seconds * 60)):
        s.control, s.control_time = ControlFrame(sticks=list(sticks), mode=1), s._clock()
        s.tick()
        if s.over:
            break
    return s.last_frame


def test_a_flight_into_the_wall_is_a_crash(session):
    """Level and fast into 40 m of rock: the ground stops it, and the numbers stay finite."""
    import equinox as eqx

    s = session
    assert s.world.land is not None and s.source.land is s.world.land
    s.reset("air")
    state = eqx.tree_at(
        lambda x: (x.rb.pos, x.rb.vel),
        s.source.state,
        (jnp.array([-56.0, 50.0, -12.0]), jnp.array([-20.0, 0.0, 0.0])),
    )
    s.source.state = state
    f = fly(s, 3.0, (0, 0, 0, 0.3))
    assert f["crash"] and f["crash"]["reason"] == "structure_strike", f["crash"]
    assert np.isfinite(f["pos"]).all() and -66 < f["pos"][0] < -50


def test_hints_for_gates_in_the_ground_and_trees_on_the_way(world):
    gates = [{"at": [-30, 30, 8], "heading": 0}, {"at": [40, 30, 20], "heading": 0},
             {"at": [80, 30, 10], "heading": 0}]  # fmt: skip
    text = {"format": 1, "title": "x", "landscape": "hill", "gate_size": [6, 4], "gates": gates}
    said = " ".join(h["text"] for h in maps_api.land_hints(maps.read(json.dumps(text), "x")))
    assert "gate 2 stands" in said and "from gate 0 to 1 the course line runs into a tree" in said
