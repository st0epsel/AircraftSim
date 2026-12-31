"""Maps in real terrain: reading a landscape, what can be hit in it, and the flight there. With a
tiny landscape made here, so that nothing has to be downloaded."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from aircraftsim.sim import landscape, maps
from aircraftsim.sim.obstacles import ObstacleDetector

LEVEL = (1.0, 0.0, 0.0, 0.0)
MAP = {
    "format": 1, "title": "Hill", "landscape": "hill", "laps": 1, "gate_size": [9, 6],
    "gates": [{"at": [-60, 0, 0], "heading": 0}, {"at": [60, 60, 40], "heading": 90},
              {"at": [0, 80, 40], "heading": 225}],
}  # fmt: skip


@pytest.fixture
def hill(tmp_path, monkeypatch):
    """200 m square that rises by 0.2 to the north from -40 to 0, one fine tile that is 1 m
    higher, a tree 20 m high at N -40 / E 30 and a wall of a house at N 50, E -60 to -40."""
    folder = tmp_path / "landscapes" / "hill"
    folder.mkdir(parents=True)
    raw = lambda name, a: (folder / name).write_bytes(np.asarray(a, "<f4").tobytes())
    slope = lambda n: 0.2 * n - 20
    raw("area.f32", np.repeat(slope(np.arange(-100, 101, 2.0))[:, None], 101, 1))
    raw("tile.f32", np.repeat(slope(np.arange(0, 50.5, 0.5))[:, None], 101, 1) + 1)
    raw("trees.f32", [[30, -40, slope(-40), 20, 0, 0, 1, 0.3, 4, 1, 0]])
    foot, a, b = slope(50), (-60, 50), (-40, 50)
    wall = [(*a, foot), (*b, foot), (*b, foot + 8), (*a, foot), (*b, foot + 8), (*a, foot + 8)]
    raw("houses.f32", [[*p, 0, 1, 0, 0, 0, 0] for p in wall])
    corners = "east north up nx ny nz u v material".split()
    (folder / "landscape.json").write_text(json.dumps({
        "format": 2, "revision": "abc", "size": 200.0,
        "area": {"step": 2.0, "heights": "area.f32"},
        "tiles": {"size": 50.0, "step": 0.5, "list": [{"at": [2, 2], "heights": "tile.f32"}]},
        "tables": {"trees": {"file": "trees.f32"}},
        "meshes": {"houses": {"file": "houses.f32", "columns": corners, "solid": True}},
    }))  # fmt: skip
    monkeypatch.setattr(landscape, "ROOT", folder.parent)
    return landscape.load("hill")


def _hit(land, a, b, points=None):
    d = ObstacleDetector(land.solids, points)
    d.reset(a, LEVEL)
    return [e["object"] for e in d.update(0.0, b, LEVEL)]


def test_ground_with_lift_and_tile(hill):
    assert hill.lift == 50  # the deepest point is 10 m above the flat ground of the physics
    assert np.allclose(hill.ground([-100, 0, 25, 25], [0, -50, -20, 20]), [10, 30, 35, 36])
    assert np.allclose(hill.ground(-500, 0), 10)


def test_what_can_be_hit(hill):
    at = lambda n, e, up: (n, e, -up - hill.lift)
    assert _hit(hill, at(-60, 0, -31), at(-60, 0, -33)) == ["ground"]
    assert _hit(hill, at(-60, 0, -20), at(-60, 0, -31)) == []
    # Trunk (0.3 m) below the crown, 60 % of the crown (2.4 m) above, nothing over the top.
    for east, up, hits in [(30, -26, 1), (31, -26, 0), (32, -18, 1), (33, -18, 0), (30, -7, 0)]:
        assert _hit(hill, at(-45, east, up), at(-35, east, up)) == ["tree"] * hits, (east, up)
    for east, up, hits in [(-50, -5, 1), (-50, -1, 0), (-38, -5, 0), (-59, -9, 1)]:
        assert _hit(hill, at(49, east, up), at(51, east, up)) == ["house"] * hits, (east, up)
    wing = [[0, 3, 0], [0, -3, 0]]
    assert _hit(hill, at(49, -37.5, -5), at(51, -37.5, -5), wing) == ["house"]


def test_map_in_a_landscape(hill):
    w = maps.read(json.dumps(MAP), "x").world
    assert w.gates[0].center == (-60, 0, -50) and w.course and not w.runway and not w.trees
    assert w.as_dict()["landscape"] == {"name": "hill", "revision": "abc", "lift": 50.0}
    assert math.isclose(-w.pilot_pos[2], hill.ground(*w.pilot_pos[:2])[0] + 1.7)
    assert len(w.shapes()) == 12  # the frames; the landscape comes on top


@pytest.mark.parametrize("change, text", [
    ({"landscape": "moon"}, "there is no landscape “moon”"),
    ({"landscape": "../hill"}, "there is no landscape"),
    ({"landscape": None}, "gate 0: the opening reaches below the ground"),
    ({"objects": [{"type": "box", "at": [0, 0], "size": [1, 1, 1]}]}, "not possible"),
    ({"landscape": None, "pilot": [0, 0, -1]}, "pilot: is below the ground"),
])  # fmt: skip
def test_errors(hill, change, text):
    data = json.loads(json.dumps(MAP | change))
    if change.get("landscape", 1) is None:
        data["gates"][0]["at"][2] = -5
    else:
        data["gates"][0]["at"][2] = 0
    with pytest.raises(maps.MapError) as e:
        maps.read(json.dumps(data), "x")
    assert any(text in p.text for p in e.value.problems), e.value.problems


def test_flight(hill, tmp_path):
    """Starts in the gate only, heights count from the terrain, and the ground ends the flight."""
    from aircraftsim.app.live import LiveSession

    maps.WORLDS["hill"] = maps.read(json.dumps(MAP), "hill").world
    try:
        s = LiveSession("quad_x250", world="hill", record=False, log_dir=tmp_path)
        s.select("quad_x250")
        assert s.spawns() == ["gate"] and s.spawn == "gate"
        assert s.last_frame["height_agl"] == pytest.approx(32, abs=0.1)
        fixed = s.source.body_points, s.source.point_names
        s.obstacle_detector = ObstacleDetector(s.world.solids(), *fixed)  # without the gates
        for _ in range(400):  # motors off
            s.handle({"type": "controls", "sticks": [0, 0, 0, 0], "aux": [0, 0, 0]})
            s.tick()
            if s.detector.crash:
                break
        assert s.detector.crash["object"] == "ground"
        assert abs(s.last_frame["height_agl"]) < 1.5
    finally:
        del maps.WORLDS["hill"]


def test_renderer_is_the_one_of_the_map_loader():
    """``js/landscape`` is a copy; changes belong into the map loader."""
    here = Path(__file__).parents[1]
    source = here.parent / "swissloader" / "viewer" / "landscape"
    if not source.is_dir():
        pytest.skip("the map loader isn't next to this folder")
    copy = here / "src/aircraftsim/viz/static/js/landscape"
    names = {p.name for p in source.glob("*.js")}
    assert names == {p.name for p in copy.glob("*.js")}
    assert all((source / n).read_bytes() == (copy / n).read_bytes() for n in names)
