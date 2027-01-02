"""Map files (sim/maps.py, viz/maps_api.py): the format and its rules, errors with their lines,
the versions that are kept, and the routes. See docs/concepts/maps.md."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aircraftsim.app.live import LiveSession
from aircraftsim.sim import landscapes, maps
from aircraftsim.sim.maps import MapError, Maps, read
from aircraftsim.sim.obstacles import Box
from aircraftsim.sim.race import course_line
from aircraftsim.viz import maps_api
from aircraftsim.viz.server import STATIC, create_app

GUIDE = (Path(__file__).parents[1] / "docs/making-maps.md").read_text(encoding="utf-8")
EXAMPLES = re.findall(r"^```json\n(.*?)^```", GUIDE, re.M | re.S)
HEAD = {"X-AircraftSim": "1"}
GATES = [
    {"at": [0, 0, 10], "heading": 0},
    {"at": [100, 0, 10], "heading": 0},
    {"at": [200, 100, 20], "heading": 90},
]
#: Fingerprints of the courses: finished runs and ghosts belong to them.
COURSES = {
    "gates": "a9cb94a2e8", "canyon": "a02a48eaae", "coast": "9e1711137e",
    "alpine": "0130dc0bb7", "city": "47d21d8193", "hall": "7db797b036",
    "airrace": "310bffbd26",
}  # fmt: skip


@pytest.fixture
def folder(tmp_path):
    before = maps.root()
    maps.set_root(tmp_path / "maps")
    yield tmp_path / "maps"
    maps.set_root(before)


def text(*objects, **more) -> str:
    """A map with one entry per line."""
    data = {"format": 1, "title": "Test", "gates": GATES, **more}
    rows = [f'"{k}": {json.dumps(v)}' for k, v in data.items() if v is not None]
    rows.append('"objects": [\n' + ",\n".join(json.dumps(o) for o in objects) + "\n]")
    return "{\n" + ",\n".join(rows) + "\n}\n"


def make(*objects, **more):
    return read(text(*objects, **more), "test").world


def problems(t: str) -> list[tuple[int, str]]:
    with pytest.raises(MapError) as e:
        read(t, "test")
    return [(p.line, p.text) for p in e.value.problems]


# --------------------------------------------------------------------------------- format
def test_shipped_courses_are_unchanged():
    assert {n: w.course for n, w in Maps().items() if w.course} == COURSES


def test_positions_and_directions():
    w = make(
        {"type": "box", "at": [10, 20], "size": [2, 4, 6], "heading": 90, "bottom": 1},
        {"type": "cylinder", "at": [5, 6], "radius": 2, "height": 8, "bottom": 3, "name": "x"},
        {"type": "flag", "at": [1, 2], "top": 7, "heading": 180},
    )
    a, b = w.obstacles
    assert a.center == (10, 20, -4) and a.yaw == pytest.approx(math.pi / 2) and a.name == "wall"
    assert b.base == (5, 6, -3) and (b.r, b.height, b.name) == (2, 8, "x")
    assert w.flags[0].top == (1, 2, -7) and w.flags[0].heading == pytest.approx(math.pi)
    g = w.gates
    assert [x.role for x in g] == ["start", "gate", "finish"] and g[2].name == "finish"
    assert g[2].center == (200, 100, -20) and g[2].heading == pytest.approx(math.pi / 2)
    assert (g[0].width, g[0].height) == (8, 5) and w.laps == 0
    loop = make(gates=[*GATES[:2], {**GATES[2], "size": [3, 2]}], laps=2)
    assert [x.role for x in loop.gates] == ["start", "gate", "gate"] and loop.gates[2].width == 3
    assert make(gates=None).course is None
    assert make(gates=None).view and w.view[0][2] < 0


def test_places_on_the_course():
    at = {"between": [0, 1], "share": 0.5, "right": 7, "ahead": 3}
    (b,) = make({"type": "box", "at": at, "size": [1, 1, 2]}).obstacles
    assert np.allclose(b.center, (53, 7, -1), atol=1e-6) and b.yaw == pytest.approx(0)
    at = {"between": [1, 2], "share": 0.4}
    gates = [GATES[0], {**GATES[1], "at": [120, 30, 10]}, GATES[2]]
    one, two = (
        make({"type": "box", "at": at, "size": [1, 1, 1], "heading": 10}, gates=g)
        for g in (GATES, gates)
    )
    assert one.obstacles != two.obstacles  # it moves with the gates
    line = course_line(two.gates[1:], 0.5)
    d = np.linalg.norm(line[:, :2] - two.obstacles[0].center[:2], axis=1)
    i = int(d.argmin())
    way = math.atan2(*(line[i + 1] - line[i])[1::-1])
    assert d[i] < 0.5 and two.obstacles[0].yaw == pytest.approx(way + math.radians(10), abs=0.02)


def test_walls_forest_and_blocks():
    walls = {"type": "walls", "distance": 15, "thickness": 6, "heights": [10, 20], "step": 10}
    w = make({**walls, "before": 0, "after": 0})
    line = course_line(w.gates, 1.0)
    room = [
        maps_api.distances(o, np.c_[line[:, :2], 0 * line[:, 2] - 1]).min() for o in w.obstacles
    ]
    assert len(room) > 40 and min(room) > 14 and max(room) < 19
    assert all(10 <= o.size[2] <= 20 and o.size[1] == 6 for o in w.obstacles)
    left = make({**walls, "sides": ["left"], "from": 0, "to": 1, "before": 0, "after": 0})
    assert len(left.obstacles) == 10 and all(o.center[1] < -15 for o in left.obstacles)
    assert make(walls).obstacles == make(walls).obstacles != make({**walls, "seed": 9}).obstacles

    forest = {"type": "forest", "distance": [10, 20], "heights": [5, 6], "stop_before": 100}
    trees = make({**forest, "density": 1, "spacing": 10}).obstacles
    assert trees and all(o.kind == "pine" and 5 <= o.height <= 6 for o in trees)
    assert not make({**forest, "density": 0}).obstacles
    assert len(make({**forest, "density": 1, "spacing": 10, "sides": ["right"]}).obstacles) == (
        len(trees) / 2
    )

    city = {"type": "blocks", "at": [0, 300], "rows": 2, "columns": 3}
    assert len(make({**city, "houses": 0}).obstacles) == 6
    houses = make({**city, "houses": 1}).obstacles
    assert len(houses) == 24 and {o.kind for o in houses} == {"house"}


def test_keep_clear_looks_at_the_whole_course():
    """A loop whose way back leads through the walls of the way out."""
    gates = [*GATES, {"at": [100, 40, 60], "heading": 270}, {"at": [0, 40, 10], "heading": 180}]
    walls = {"type": "walls", "distance": 25, "heights": [30, 30], "to": 1, "after": 0}
    whole, cleared = (make({**walls, "keep_clear": k}, gates=gates, laps=1) for k in (0, 12))
    line = course_line(whole.loop, 1.0)

    def room(o):  # to the side, where the shape is higher than 7 m below the line
        low = line[-line[:, 2] - o.size[2] < 7]
        return maps_api.distances(o, np.c_[low[:, :2], np.full(len(low), -1.0)]).min()

    assert min(map(room, whole.obstacles)) < 12 <= min(map(room, cleared.obstacles)) + 0.5
    assert 0 < len(cleared.obstacles) < len(whole.obstacles)


def test_building_turns_as_a_whole():
    one, two = (make({"type": "building", "at": [10, 5], "heading": a}).obstacles for a in (0, 90))
    assert len(one) == len(two) == 13
    for a, b in zip(one, two, strict=True):
        n, e = a.center[0] - 10, a.center[1] - 5
        assert np.allclose(b.center, (10 - e, 5 + n, a.center[2])) and a.size == b.size


def test_areas():
    areas = [
        {"ground": "sand", "outline": [[0, 0], [9, 0], [9, 9]]},
        {"ground": "water", "strip": {"left": 5, "right": 3, "before": 20}},
    ]
    sand, river = make(areas=areas).patches
    assert sand.outline == ((0, 0), (9, 0), (9, 9)) and river.ground == "water"
    assert river.outline[0] == (-20, -5) and river.outline[-1] == (-20, 3)


# --------------------------------------------------------------------------------- errors
BOX = {"type": "box", "at": [1, 2], "size": [1, 1, 1]}


@pytest.mark.parametrize(
    "old, new, line, says",
    [
        ('"title": "Test",', '"title": "Test"', 3, "a comma is missing after this"),
        ('"Test",', '"Test",,', 3, "not correct JSON"),
        ("]\n}\n", "],\n}\n", 8, "a comma too many"),
        ("]\n}\n", "]\n", 8, "ends too early"),
        ('"title"', '// remark\n"title"', 3, "no comments"),
        ('"format": 1', '"format": NaN', 2, "NaN"),
        ('"title": "Test"', '"title": "Test",\n"title": "x"', 4, "“title” is there twice"),
        ('"title"', '"titel"', 3, "did you mean “title”"),
        ('"format": 1,\n', "", 1, "“format” is missing"),
        ('"format": 1', '"format": 2', 2, "has to be one of 1"),
        ('[0, 0, 10]', '[0, 0]', 4, "gate 0"),
        ('[0, 0, 10]', '[0, 0, 1]', 4, "gate 0: the opening reaches below the ground"),
        ('[100, 0, 10]', '[0, 0, 10]', 4, "gate 1: is in the same place"),
        ('"size": [1, 1, 1]', '"size": [1, 1]', 7, "object 2, size: values are missing"),
        ('"size": [1, 1, 1]', '"size": [1, 1, -1]', 7, "greater than 0"),
        ('"size": [1, 1, 1]', '"size": [1, 1, "a"]', 7, "has to be a number"),
        ('"size": [1, 1, 1]', '"sise": [1, 1, 1]', 7, "did you mean “size”"),
        ('"size": [1, 1, 1]', '"size": [1, 1, 1], "look": "pine"', 7, "look: has to be one of"),
        ('"size": [1, 1, 1]', '"size": [1, 1, 1], "bottom": -2', 7, "bottom"),
        ('"type": "box"', '"type": "ball"', 7, "unknown type “ball”"),
        ('"type": "box", ', "", 7, "“type” is missing"),
        ('"at": [1, 2]', '"at": {"between": [0, 7]}', 7, "there is no gate 7; the last one is 2"),
        ('"at": [1, 2]', '"at": {"betwen": [0, 1]}', 7, "did you mean “between”"),
        ('"at": [1, 2]', '"at": {"between": [1, 1]}', 7, "two gates in different places"),
    ],
)  # fmt: skip
def test_errors_have_their_line(old, new, line, says):
    good = text({**BOX, "name": "first"}, {"type": "box", "at": [1, 2], "size": [1, 1, 1]})
    a, _, b = good.rpartition(old) if old in good.splitlines()[6] else good.partition(old)
    assert a or b
    found = problems(a + new + b)
    assert any(n == line and says in t for n, t in found), found


def test_more_that_is_not_valid():
    assert problems("") == [(1, "the file is empty")]
    assert "object in { }" in problems("[1]")[0][1]
    assert problems("[" * 100000)
    assert problems(text(gates=GATES[:1])) and problems(text(gates=GATES[:2], laps=1))
    assert "laps" in problems(text(gates=None, laps=1))[0][1]
    walls = {"type": "walls", "distance": 9, "heights": [1, 2]}
    assert "needs a course" in problems(text(walls, gates=None))[0][1]
    assert "before" in problems(text({**walls, "from": 2, "to": 1}))[0][1]
    assert "smaller" in problems(text({**walls, "heights": [2, 1]}))[0][1]
    assert "outline" in problems(text(areas=[{"ground": "sand"}]))[0][1]
    many = {"type": "blocks", "at": [0, 0], "rows": 50, "columns": 50, "houses": 1}
    assert "more than 3000" in problems(text(many))[0][1]
    # Several errors at once, in the order of the file.
    found = problems(text({**BOX, "size": [0, 1, 1]}, {**BOX, "x": 1}, title=""))
    assert [n for n, _ in found] == [3, 6, 7]


def test_schema_fits_the_check():
    """The shipped schema is the one of the program and allows and refuses the same fields."""
    assert (maps.SHIPPED / maps.SCHEMA).read_text() == maps.schema()
    s = json.loads(maps.schema())
    assert s["additionalProperties"] is False and {"format", "title"} == set(s["required"])
    assert set(s["$defs"]["BoxEntry"]["required"]) == {"type", "at", "size"}
    assert "from" in s["$defs"]["WallsEntry"]["properties"]
    for n in maps.ORDER:
        data = json.loads((maps.SHIPPED / f"{n}.json").read_text())
        assert data["$schema"] == "./map.schema.json" and set(data) <= set(s["properties"])


def test_examples_of_the_guide():
    whole, rules = EXAMPLES
    w = read(whole, "guide").world
    assert len(w.gates) == 4 and len(w.obstacles) == 3
    data = json.loads(whole)
    data["objects"] += json.loads(rules)
    assert len(read(json.dumps(data), "guide").world.obstacles) > 50


# ------------------------------------------------------------------------- files, versions
def test_versions_are_kept(folder):
    m = Maps()
    name = m.create("Über the Hill!")
    path = folder / f"{name}.json"
    assert name == "ber_the_hill" and m[name].title == "Über the Hill!"
    assert (folder / "map.schema.json").is_file() and m.create("Über the Hill!") == f"{name}_2"
    first = path.read_text()
    m.open(name)
    world = m[name]
    assert m[name] is world  # the same file, the same object
    second = first.replace('"radius": 2', '"radius": 3')
    path.write_text(second)
    assert m[name] is not world and m[name].obstacles[1].r == 3
    path.write_text(second[:-20])
    assert m.state(name).problems and m[name].obstacles[1].r == 3
    # A new start of the program with the broken file.
    again = Maps()
    assert again.state(name).problems and again[name].obstacles[1].r == 3
    assert not again.revert(name, "valid").problems and path.read_text() == second
    assert m.version(name, "replaced").read_text() == second[:-20]
    again.revert(name, "opened")
    assert path.read_text() == first and m[name].obstacles[1].r == 2
    copy = again.create("Copy", name)
    assert again[copy].obstacles == again[name].obstacles and again[copy].title == "Copy"
    again.remove(name)
    assert not path.exists() and name not in again
    assert again.version(name, "deleted").read_text() == first


def test_shipped_maps_get_a_file_of_yours(folder):
    m = Maps()
    assert not m.is_own("hall") and list(m) == list(maps.ORDER)
    m.open("hall")
    path = folder / "hall.json"
    assert m.is_own("hall") and not m.changed("hall")
    path.write_text(path.read_text().replace('"Warehouse"', '"My hall"'))
    assert m["hall"].title == "My hall" and m.changed("hall")
    path.write_text("{")  # never valid in this run, and no version kept: the shipped one flies
    m.version("hall").unlink()
    assert Maps()["hall"].title == "Warehouse"
    m.remove("hall")
    assert m["hall"].title == "Warehouse" and not m.is_own("hall")
    with pytest.raises(ValueError):
        m.remove("hall")


def test_a_file_that_was_never_valid(folder):
    folder.mkdir()
    (folder / "bad.json").write_text("{}")
    (folder / "Not a name.json").write_text("{}")
    m = Maps()
    assert "bad" in m.names() and "bad" not in list(m) and m.get("bad") is None
    assert m.state("bad").problems and "Not a name" not in m.names()
    with pytest.raises(ValueError):
        m.create("x", "bad")


def test_a_half_written_file_is_read_again(folder, monkeypatch):
    m = Maps()
    name = m.create("Slow")
    path = folder / f"{name}.json"
    m[name]
    whole = path.read_text().replace('"radius": 2', '"radius": 4')
    path.write_text(whole[:300])
    monkeypatch.setattr(maps.time, "sleep", lambda s: path.write_text(whole))
    assert not m.state(name).problems and m[name].obstacles[1].r == 4


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".versions", "A", "map.schema", "x" * 60])
def test_names_stay_in_the_folder(folder, name):
    with pytest.raises(KeyError):
        Maps().path(name)


# ---------------------------------------------------------------------------- hints, routes
def test_hints():
    assert not any(maps_api.hints(Maps().state(n).valid) for n in maps.ORDER)
    objects = [
        {**BOX, "at": {"between": [0, 1]}, "size": [2, 2, 30]},
        {**BOX, "at": [50, 6], "size": [2, 10, 30]},
        {**BOX, "at": [50, 9], "size": [2, 2, 30]},
        {**BOX, "at": [-10, 0], "size": [1, 1, 1], "name": "stone"},
    ]
    sharp = [*GATES[:2], {"at": [110, 15, 10], "heading": 90}]
    made = ["aerosonde", "nobody"]
    found = maps_api.hints(read(text(*objects, gates=sharp, made_for=made), "x"))
    said = {(h["line"], h["text"].split(":")[0]) for h in found}
    assert (7, "crosses the course line") in said and (8, "1.0 m from the course line") in said
    assert (10, "stone") in said and 9 not in {n for n, _ in said}
    texts = " ".join(h["text"] for h in found)
    assert "nobody" in texts and "bank for Aerosonde" in texts


def test_routes_and_flying(folder, tmp_path):
    session = LiveSession("quad_x250", world="hall", log_dir=tmp_path / "logs", record=False)
    session.select("quad_x250")
    client = TestClient(create_app(session, tmp_path / "logs"))
    try:
        listed = client.get("/api/maps").json()
        assert [x["name"] for x in listed["maps"]] == list(maps.ORDER) and listed["editable"]
        assert client.post("/api/maps/hall/open").status_code == 403  # another site
        page = client.post("/api/maps/hall/open", headers=HEAD).json()
        path = folder / "hall.json"
        assert page["path"] == str(path.absolute()) and page["valid"] and not page["opened"]
        assert len(page["lines"]["obstacles"]) == len(page["world"]["obstacles"])
        seen = page["revision"]
        assert "world" not in client.get(f"/api/maps/hall?seen={seen}").json()
        shelf = page["lines"]["obstacles"][-1]
        assert '"pillar"' in path.read_text().splitlines()[shelf - 1]

        before, world = path.read_text(), session.world
        path.write_text(before.replace('"radius": 0.25', '"radius": 0.4'))
        now = client.get(f"/api/maps/hall?seen={seen}").json()
        assert now["world"]["obstacles"][-1]["r"] == 0.4 and now["opened"]
        assert session.world is world  # nothing changes around a flying aircraft
        session._pending.clear()
        session.reset()
        assert session.world.obstacles[-1].r == 0.4
        hello = [x for x in session._pending if x["type"] == "hello"]
        assert hello and hello[0]["world"]["revision"] == now["revision"]
        assert session.world.course == world.course  # earlier times still count

        path.write_text("{")
        broken = client.get("/api/maps/hall").json()
        assert not broken["valid"] and broken["problems"][0]["line"] == 1
        assert broken["world"]["obstacles"][-1]["r"] == 0.4
        session.reset()
        assert session.world.obstacles[-1].r == 0.4
        r = client.post("/api/maps/hall/revert", headers=HEAD, json={"to": "opened"}).json()
        assert r["valid"] and path.read_text() == before

        made = client.post("/api/maps", headers=HEAD, json={"title": "Mine"}).json()["name"]
        session.handle({"type": "world", "name": made})
        assert session.world.name == made and session.world.title == "Mine"
        assert client.delete(f"/api/maps/{made}", headers=HEAD).json()["ok"]
        session.reset()  # it still flies until another one is chosen
        assert session.world.name == made
        assert client.get(f"/api/maps/{made}").status_code == 404
        assert client.delete("/api/maps/flat", headers=HEAD).status_code == 422
        bad = client.post("/api/maps/hall/revert", headers=HEAD, json={"to": "x"})
        assert bad.status_code == 422
    finally:
        session.close()
    view = TestClient(create_app(None, tmp_path / "logs"))
    assert view.post("/api/maps/hall/open", headers=HEAD).status_code == 403
    assert not view.get("/api/maps").json()["editable"]


def test_obstacle_distances():
    b = Box("b", (0, 0, -5), (4, 2, 10), math.pi / 2)
    p = np.array([[0, 5, -5], [3, 0, -5], [0, 0, -5], [0, 0, -14]], float)
    assert np.allclose(maps_api.distances(b, p), [3, 2, 0, 4])


# ------------------------------------------------------------------------------ landscapes
def _landscape(folder, number):
    there = folder / "landscapes" / "valley"
    there.mkdir(parents=True)
    (there / "landscape.json").write_text(json.dumps({"format": number}))


def test_a_landscape_takes_the_place_of_ground_and_trees():
    w = maps.read(text(landscape="valley"), "x").world
    assert w.landscape == "valley" and not w.runway and not w.trees
    assert w.as_dict()["landscape"] == "valley"
    with pytest.raises(maps.MapError):
        maps.read(text(landscape="../valley"), "x")


def test_landscapes_that_can_not_be_used(folder):
    assert "no landscape" in landscapes.problem("valley")
    _landscape(folder, 1)
    assert "make it again" in landscapes.problem("valley")
    (folder / "landscapes/valley/landscape.json").write_text("{")
    assert "can't be read" in landscapes.problem("valley")
    (folder / "landscapes/valley/landscape.json").write_text(
        json.dumps({"format": landscapes.FORMAT})
    )
    assert landscapes.problem("valley") is None


def test_the_viewer_reads_the_same_format():
    script = (STATIC / "js/landscape/index.js").read_text()
    assert f"export const FORMAT = {landscapes.FORMAT}," in script


def test_files_of_a_landscape_are_served(folder):
    _landscape(folder, landscapes.FORMAT)
    with TestClient(create_app()) as client:
        got = client.get("/landscapes/valley/landscape.json")
        assert got.json() == {"format": landscapes.FORMAT}
        again = client.get(
            "/landscapes/valley/landscape.json", headers={"If-None-Match": got.headers["etag"]}
        )
        assert again.status_code == 304
        for bad in ("valley/none", "none/landscape.json", "..%2Fmaps/flat.json", "valley/..%2Fx"):
            assert client.get(f"/landscapes/{bad}").status_code == 404
