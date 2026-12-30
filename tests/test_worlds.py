"""Worlds and strike detection (sim/worlds.py, sim/obstacles.py): shape tests, the airframe
against thin obstacles, gate frames, and the live session. See docs/concepts/worlds.md."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from aircraftsim.aircraft import lookup
from aircraftsim.app.live import LiveSession
from aircraftsim.hangar.spec import shipped_names
from aircraftsim.sim.crash import CrashDetector
from aircraftsim.sim.gates import Gate, GateDetector
from aircraftsim.sim.maps import WORLDS
from aircraftsim.sim.obstacles import Box, Cylinder, ObstacleDetector
from aircraftsim.sim.race import course_line, curvature
from aircraftsim.viz.protocol import ControlFrame, VehicleInfo
from aircraftsim.viz.recorder import load_log, read_meta

POLE = next(o for o in WORLDS["flat"].obstacles if o.name == "flagpole")
LEVEL = (1.0, 0.0, 0.0, 0.0)
WING = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0]])
WING_NAMES = ("left wing tip", "right wing tip", "nose")


def hit(shape, p0, p1) -> float:
    return float(shape.hits(np.array([p0], float), np.array([p1], float))[0])


# ------------------------------------------------------------------ shapes
def test_box_segments():
    b = Box("b", (10.0, 0.0, -5.0), (2.0, 4.0, 6.0))
    assert np.isclose(hit(b, (0, 0, -5), (20, 0, -5)), 0.45)  # enters at N 9
    assert np.isclose(hit(b, (-1000, 1.9, -5), (1020, 1.9, -5)), 1009 / 2020)  # no tunnelling
    assert hit(b, (0, 2.1, -5), (20, 2.1, -5)) == math.inf  # beside it
    assert hit(b, (0, 0, -8.1), (20, 0, -8.1)) == math.inf  # above it
    assert hit(b, (0, 0, -5), (8.9, 0, -5)) == math.inf  # stops short
    assert hit(b, (10, 0, -5), (10, 0, -5)) == 0.0  # at rest inside
    assert hit(b, (0, 0, -5), (0, 0, -5)) == math.inf  # at rest outside


def test_rotated_box():
    b = Box("b", (0.0, 0.0, 0.0), (10.0, 0.2, 2.0), yaw=math.pi / 4)  # long axis north-east
    assert hit(b, (3, 3, 0), (3, 3, 0)) == 0.0
    assert hit(b, (3, -3, 0), (3, -3, 0)) == math.inf
    assert np.isclose(hit(b, (3, -3, 0), (-3, 3, 0)), 0.5 - 0.1 / math.hypot(6, 6))


def test_cylinder_segments():
    c = Cylinder("c", (0.0, 0.0, 0.0), r=0.5, height=8.0)
    assert np.isclose(hit(c, (-10, 0, -4), (10, 0, -4)), 9.5 / 20)
    assert hit(c, (-10, 0.51, -4), (10, 0.51, -4)) == math.inf
    assert hit(c, (-10, 0, -8.1), (10, 0, -8.1)) == math.inf  # over the top
    assert np.isclose(hit(c, (0.2, 0, -10), (0.2, 0, -6)), 0.5)  # straight down onto it
    assert hit(c, (0.6, 0, -10), (0.6, 0, -6)) == math.inf
    assert hit(c, (0, 0, -4), (0, 0, -4)) == 0.0


# ---------------------------------------------------------------- detector
def test_pole_between_fuselage_and_wing_tip():
    """No contact point touches the pole, but the wing does."""
    d = ObstacleDetector([POLE], WING, WING_NAMES)
    n, e, _ = POLE.base
    d.reset((n - 0.7, e - 0.5, -4), LEVEL)
    (ev,) = d.update(0.1, (n + 0.7, e - 0.5, -4), LEVEL)
    assert ev["reason"] == "obstacle_strike" and ev["object"] == "flagpole"
    assert "right wing tip side" in ev["point"]
    d.reset((n - 0.7, e - 1.2, -4), LEVEL)  # passes 1.2 m to the left: the tip clears it
    assert d.update(0.1, (n + 0.7, e - 1.2, -4), LEVEL) == []


def test_attitude_matters_and_reset_forgets():
    wall = Box("wall", (0.0, 2.0, -5.0), (10.0, 0.2, 10.0))
    d = ObstacleDetector([wall], 1.95 * WING, WING_NAMES)
    d.reset((0, 0, -5), LEVEL)
    (ev,) = d.update(0.1, (0.1, 0, -5), LEVEL)
    assert ev["msg"] == "CRASH: right wing tip hit wall"
    knife = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)  # 90 deg of bank: the wing is vertical
    d.reset((0, 0, -5), knife)
    assert d.update(0.2, (0.1, 0, -5), knife) == []
    d.reset()  # no pose: the first update only sets the reference
    assert d.update(0.3, (0, 1.9, -5), LEVEL) == []


def test_gate_frame_is_a_strike_and_the_opening_is_not():
    g = Gate("gate 1", (50.0, 0.0, -30.0), 0.0, 8.0, 5.0)
    d = ObstacleDetector(g.bar_boxes(), WING, WING_NAMES)
    gates = GateDetector([g])
    for east, passes, strikes in [(0, 1, 0), (2.9, 1, 0), (3.5, 1, 1), (4.3, 0, 1), (6, 0, 0)]:
        gates.reset((45, east, -30))
        d.reset((45, east, -30), LEVEL)
        assert len(gates.update(1.0, (55, east, -30))) == passes, east
        evs = d.update(1.0, (55, east, -30), LEVEL)
        assert len(evs) == strikes, east
        assert all(ev["object"] == "gate 1 frame" for ev in evs)


@pytest.mark.parametrize("heading", [0.0, 0.7, math.pi / 2, math.pi])
def test_frame_boxes_surround_the_opening(heading):
    g = Gate("g", (5.0, -3.0, -20.0), heading, 8.0, 5.0)
    d = ObstacleDetector(g.bar_boxes())
    n = np.array([math.cos(heading), math.sin(heading), 0.0])
    u = np.array([-math.sin(heading), math.cos(heading), 0.0])
    t = g.thickness
    # (offset to the right, offset down) of a straight pass: blocked by the frame?
    for r, z, blocked in [
        (0, 0, False),
        (3.99, 2.49, False),
        (4.0 + t / 2, 0, True),
        (-4.0 - t / 2, 0, True),
        (0, 2.5 + t / 2, True),
        (3.9, -2.5 - t / 2, True),
        (4.01 + t, 0, False),
        (0, 2.51 + t, False),
    ]:
        p = np.asarray(g.center) + r * u + [0, 0, z]
        d.reset(p - 5 * n)
        assert bool(d.update(0.0, p + 5 * n, LEVEL)) == blocked, (r, z)
        assert (g.crossing(p - 5 * n, p + 5 * n) is not None) == (abs(r) < 4 and abs(z) < 2.5)


def test_crash_detector_latches_a_strike():
    c = CrashDetector(None)
    first = {"kind": "crash", "t": 1.0, "reason": "obstacle_strike", "msg": "CRASH: a hit b"}
    assert c.report([]) == [] and c.crash is None
    assert c.report([first]) == [first]
    assert c.crash["msg"] == "CRASH: a hit b" and "kind" not in c.crash
    assert c.report([{**first, "t": 2.0}]) == [] and c.crash["t"] == 1.0
    c.reset()
    assert c.crash is None


# ------------------------------------------------------------------ worlds
def test_worlds_are_well_formed():
    names = {"flat", "gates", "canyon", "coast", "alpine", "city", "hall", "airrace"}
    assert set(WORLDS) == names
    flat, gates = WORLDS["flat"], WORLDS["gates"]
    assert not flat.gates and flat.course is None and flat.start is None
    assert flat.obstacles == gates.obstacles and flat.flags == gates.flags
    assert all((g.width, g.height) == (8.0, 5.0) for g in gates.gates)
    for w in WORLDS.values():
        json.dumps(w.as_dict())
        assert len(w.shapes()) == len(w.obstacles) + 4 * len(w.gates)
        assert w is flat or w.course and w.suits
        assert set(w.suits) <= {*shipped_names(), "jsbsim_c172p"}
        for o in w.obstacles:  # everything stands on or above the ground
            half = 0.5 * (o.size[2] if isinstance(o, Box) else o.height)
            assert o.middle[2] + half <= 1e-9


@pytest.mark.parametrize("name", ["canyon", "coast", "alpine"])
def test_as_hard_as_the_canyon(name):
    """The limits of the canyon hold for the maps made after it: bends, climbs, size of the gates,
    and room beside the line. Single obstacles may stand closer, as the canyon's needles do."""
    w = WORLDS[name]
    line = course_line(w.loop, step=1.0)
    d = np.diff(line, axis=0)
    climb = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    assert 1 / np.abs(curvature(line))[3:-3].max() > 109
    length = np.linalg.norm(d, axis=1).sum()
    assert np.abs(climb).max() < 9
    assert 3000 < length < 3300 if w.laps else 1000 < length < 1400  # a loop goes there and back
    assert all((g.width, g.height) == (9.0, 6.0) for g in w.gates)
    assert line[:, 2].max() < -8.5  # never lower than that

    def close(room):
        """Names of what comes nearer than ``room`` to the line, at its height."""
        a = np.arange(0, 2 * np.pi, np.pi / 12)
        ring = room * np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        out = {}
        for p in line[::2]:
            for o in w.obstacles:
                if (
                    np.linalg.norm(np.subtract(o.middle[:2], p[:2])) < 90
                    and np.isfinite(o.hits(np.repeat(p[None], len(ring), 0), p + ring)).any()
                ):
                    out.setdefault(o.name, set()).add(o)
        return out

    assert not close(5.5)
    walls = {"rock wall", "cliff", "mountain", "pine", "ship", "lighthouse"}
    near = close(18.0)
    assert not walls & set(near), near.keys()
    assert sum(map(len, near.values())) <= 8


def test_building_openings_are_passable():
    shapes = WORLDS["flat"].obstacles
    small = 0.15 * WING
    for p0, p1, free in [
        ((61.35, 25, -1.0), (61.35, 32, -1.0), True),  # in through the door
        ((58.6, 25, -1.5), (58.6, 32, -1.5), True),  # in through the west window
        ((50, 32, -1.5), (60, 32, -1.5), True),  # in through the south window
        ((61.35, 25, -2.3), (61.35, 32, -2.3), False),  # above the door
        ((60.0, 25, -1.0), (60.0, 32, -1.0), False),  # between window and door
        ((60, 32, -1.0), (60, 40, -1.0), False),  # the east wall is solid
        ((60, 32, -1.0), (60, 32, -6.0), False),  # and so is the roof
    ]:
        d = ObstacleDetector(shapes, small, WING_NAMES)
        d.reset(p0, LEVEL)
        assert (not d.update(0.0, p1, LEVEL)) == free, (p0, p1)


@pytest.mark.parametrize("world", ["flat", "gates", "airrace"])
def test_spawns_are_clear_of_obstacles(world):
    """On the open maps every aircraft can start anywhere: the first 40 m of its take-off run or
    climb out are free."""
    for e in map(lookup, shipped_names()):
        span = e.visual.get("span", 0.5)
        half = 0.5 * span * np.array([[0, -1, 0], [0, 1, 0]])
        heights = {"air": e.spawn_altitude, "launch": e.launch_height}
        for spawn in e.spawns:
            h = heights.get(spawn, 0.1)
            d = ObstacleDetector(WORLDS[world].shapes(), half)
            d.reset((-5, 0, -h), LEVEL)
            assert d.update(0.0, (40, 0, -h), LEVEL) == [], (e.name, spawn)


@pytest.mark.parametrize("world", sorted(n for n, w in WORLDS.items() if w.course))
def test_the_way_from_the_start_gate_is_clear(world):
    """Everybody who fits through the start gate gets through it and along the first 40 m of the
    course, wings level."""
    w = WORLDS[world]
    line = course_line(w.loop, step=1.0)[:41]
    ways = np.diff(line, axis=0)
    yaws = np.arctan2(ways[:, 1], ways[:, 0])
    assert np.allclose(line[0], w.start[0], atol=1e-6)
    flown = 0
    for e in map(lookup, shipped_names()):
        span = e.visual.get("span") or 3 * e.visual["arm"]
        if w.gates[0].width <= 1.2 * span:
            continue
        d = ObstacleDetector(w.shapes(), 0.5 * span * np.array([[0, -1, 0], [0, 1, 0]]))
        turned = [(np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)) for y in yaws]
        d.reset(line[0], turned[0])
        for i, (p, q) in enumerate(zip(line[1:], turned, strict=True)):
            assert d.update(float(i), p, q) == [], (e.name, i)
        flown += 1
    assert flown >= len([s for s in w.suits if s in shipped_names()]) > 0


# ------------------------------------------------------------ live session
class WallSource:
    """Point mass flying east at 20 m/s x throttle, 1 m up, towards the building's wall."""

    info = VehicleInfo(name="fake", kind="fixed_wing", title="Fake", visual={"type": "fixed_wing"})
    body_points, point_names = 0.2 * WING, WING_NAMES

    def __init__(self, *_):
        self.t, self.e = 0.0, 0.0

    def warmup(self):
        pass

    def reset(self, spawn="air", start=None):
        self.t, self.e = 0.0, 27.0
        return self._frame()

    def step(self, control: ControlFrame, dt):
        self.t += dt
        self.e += 20.0 * control.sticks[3] * dt
        return self._frame()

    def _frame(self):
        return {"t": self.t, "pos": [60.0, self.e, -1.0], "quat": list(LEVEL), "altitude": 1.0}


def test_session_reports_a_strike_and_switches_worlds(tmp_path):
    s = LiveSession("fake", "air", frame_hz=50, log_dir=tmp_path, source_factory=WallSource)
    s.select("fake")
    hello = s.hello()
    assert [w["name"] for w in hello["worlds"]] == list(WORLDS)
    assert hello["world"]["name"] == "flat" and hello["world"]["gates"] == []
    assert all(v["description"] and v["stats"]["mass"] > 0 for v in hello["vehicles"])

    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    msgs = [m for _ in range(20) for m in s.tick()]
    crashes = [m for m in msgs if m["type"] == "event" and m.get("kind") == "crash"]
    frames = [m for m in msgs if m["type"] == "frame"]
    assert len(crashes) == 1 and "building wall" in crashes[0]["msg"]
    assert frames[0]["crash"] is None and frames[-1]["crash"]["reason"] == "obstacle_strike"
    assert frames[-1]["pos"][1] > 34  # display only: it carries on through the wall

    s.handle({"type": "world", "name": "gates"})
    msgs = s.tick()
    hello = next(m for m in msgs if m["type"] == "hello")
    assert hello["world"]["name"] == "gates" and len(hello["world"]["gates"]) == 6
    assert next(m for m in msgs if m["type"] == "frame")["crash"] is None
    assert read_meta(s.recorder.path)["world"].keys() == {"name", "title", "version"}
    header = load_log(s.recorder.path)["meta"]  # while it is still being written
    assert header["world"]["name"] == "gates" and len(header["world"]["gates"]) == 6
    s.handle({"type": "world", "name": "nowhere"})
    assert s.world.name == "gates"
    s.close()


def test_release_holds_at_once(tmp_path):
    s = LiveSession("fake", "air", frame_hz=50, log_dir=tmp_path, source_factory=WallSource)
    s.select("fake")
    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    assert s.tick()[-1]["t"] > 0
    s.handle({"type": "release"})
    s.handle({"type": "reset"})
    for _ in range(3):
        f = s.tick()[-1]
        assert f["hold"] and f["t"] == 0.0
    s.close()
