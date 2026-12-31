"""Races (sim/race.py), stored runs (viz/runs.py) and the live session's race wiring.
See docs/concepts/races.md."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aircraftsim.aircraft import lookup
from aircraftsim.app.live import LiveSession
from aircraftsim.sim.gates import Gate, GateDetector
from aircraftsim.sim.maps import WORLDS
from aircraftsim.sim.obstacles import ObstacleDetector
from aircraftsim.sim.race import (
    RaceDetector,
    course_id,
    course_line,
    flown,
    guide_run,
    is_course,
    quat_from_euler,
)
from aircraftsim.sim.worlds import World, make_course
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame, VehicleInfo
from aircraftsim.viz.recorder import Recorder, load_log, write_batch
from aircraftsim.viz.runs import RunStore
from aircraftsim.viz.server import create_app

# Four gates in a row to the north, 10 m apart, 10 m up.
ROW = make_course([(10.0 * i, 0, 10, 0) for i in range(4)], 4.0, 4.0)
COURSES = [w for w in WORLDS.values() if w.course]


def fly(points, standing=True, best=None, strike_at=None, gates=ROW, dt=0.1, laps=0):
    """Move through points, one per frame; returns the race and its events."""
    det, race = GateDetector(gates), RaceDetector(gates, standing, best, laps)
    det.reset(points[0])
    events = []
    for k, p in enumerate(points[1:], start=1):
        if k == strike_at:
            race.strike("CRASH: nose hit pole")
        events += race.update(det.update(k * dt, p))
    return race, events


def north(*stops, east=0.0):
    return [(float(n), east, -10.0) for n in stops]


# ------------------------------------------------------------------- rules
def test_course_needs_start_and_finish():
    assert is_course(ROW) and not is_course(ROW[:3]) and not is_course(ROW[1:])
    assert not is_course(()) and not is_course((Gate("g", (0, 0, -9), 0, 1, 1),))
    assert [g.name for g in ROW] == ["start", "gate 1", "gate 2", "finish"]
    with pytest.raises(ValueError):
        RaceDetector(ROW[1:], standing=True)


def test_course_id_follows_the_geometry():
    moved = make_course([(10.0 * i, 0.5 * (i == 2), 10, 0) for i in range(4)], 4.0, 4.0)
    assert course_id(ROW) == course_id(make_course([(10 * i, 0, 10, 0) for i in range(4)], 4, 4))
    assert course_id(ROW) != course_id(moved)
    ids = [w.course for w in COURSES]
    assert len(set(ids)) == len(ids)


def test_clean_run_with_interpolated_times():
    race, events = fly(north(0, 4, 8, 12, 16, 20.5, 28, 32))  # 0.1 s per point
    # gate 1 (N 10) half way between frames 2 and 3, gate 2 at 4/4.5, finish at 2/4
    times = [0.25, 0.4 + 0.1 * 4 / 4.5, 0.65]
    assert [s["gate"] for s in race.splits] == ["gate 1", "gate 2", "finish"]
    assert np.allclose([s["time"] for s in race.splits], times)
    assert race.result["ok"] and race.result["new_best"] and not race.result["practice"]
    assert np.isclose(race.result["time"], 0.65) and race.result["problems"] == []
    assert len(events) == 3 and all(e["ok"] for e in events)
    st = race.state(9.9)
    assert (
        st["clock"] == race.result["time"] and st["next"] is None and st["passed"] == [0, 1, 2, 3]
    )
    json.dumps(st)


def test_missed_gate_fails():
    path = north(0, 5, 15) + north(16, 25, east=9.0) + north(26, 35)
    race, events = fly(path)
    assert race.result["problems"] == ["gate 2 missed"] and not race.result["ok"]
    assert not race.result["new_best"] and events[-1]["ok"] is False
    assert race.state(1.0)["passed"] == [0, 1]


def test_order_matters_and_an_early_gate_can_be_repeated():
    around = [(5, 9, -10), (16, 9, -10)]  # past gate 1
    back = [(26, 9, -10), (5, 9, -10)]
    early = north(0, 5) + around + north(16, 26)
    race, events = fly(early + north(35))
    assert race.result["problems"] == ["gate 1 missed", "gate 2 flown through too early"]
    assert "gate 1 comes first" in events[0]["msg"] and not events[0]["ok"]
    race, _ = fly(early + back + north(5, 15, 25, 35))
    assert race.result["ok"] and len(race.splits) == 3


# A square of 40 m: the start in the west side, then north, east and south side.
SQUARE = make_course(
    [(0, 0, 10, 0), (20, 20, 10, 90), (0, 40, 10, 180), (-20, 20, 10, 270)], 6, 6, closed=True
)


def square(*sides):
    """Points before and after the gates of the given sides, on the way round."""
    corners = {0: [(-9, 0), (9, 0)], 1: [(20, 9), (20, 31)], 2: [(9, 40), (-9, 40)],
               3: [(-20, 31), (-20, 9)]}  # fmt: skip
    return [(float(n), float(e), -10.0) for s in sides for n, e in corners[s]]


START = [(0.0, 0.0, -10.0), (9.0, 0.0, -10.0)]


def test_two_laps():
    assert is_course(SQUARE, 2) and not is_course(SQUARE) and not is_course(ROW, 2)
    assert course_id(SQUARE, 2) != course_id(SQUARE, 3)
    order = [g.name for g in flown(SQUARE, 2)]
    lap = ["gate 1", "gate 2", "gate 3", "start"]
    assert order == ["start", *lap, *lap]

    path = START + square(1, 2, 3, 0, 1, 2, 3, 0)
    race, events = fly(path, gates=SQUARE, laps=2)
    assert race.result["ok"] and race.result["problems"] == []
    assert [s["lap"] for s in race.splits] == [1] * 4 + [2] * 4
    assert [race.splits[i]["gate"] for i in (3, 7)] == ["end of lap 1", "finish"]
    st = race.state(9.0)
    assert (st["next"], st["passed"], st["lap"], st["gate"]) == (None, [0, 1, 2, 3], 2, None)

    race, _ = fly(START + square(1, 2, 3), gates=SQUARE, laps=2)
    st = race.state(9.0)  # the start gate is next, and red
    assert (st["next"], st["passed"], st["lap"], st["gate"]) == (0, [1, 2, 3], 1, 3)
    race, _ = fly(START + square(1, 2, 3, 0, 1), gates=SQUARE, laps=2)
    st = race.state(9.0)  # the gates are red again
    assert (st["next"], st["passed"], st["lap"], st["gate"]) == (2, [0, 1], 2, 1)
    json.dumps(st)


def test_a_gate_missed_in_the_first_lap_spoils_the_run():
    path = START + square(1) + [(20.0, 60.0, -10.0), (-20.0, 60.0, -10.0)]
    race, events = fly(path + square(3, 0), gates=SQUARE, laps=2)
    assert race.result is None and not race.state(1.0)["valid"]
    assert race.order[race.next] == 1 and events[-1]["ok"] is False
    race, _ = fly(path + square(3, 0, 1, 2, 3, 0), gates=SQUARE, laps=2)
    assert race.result["problems"] == [
        "lap 1: gate 2 missed",
        "lap 1: gate 3 flown through too early",
    ]
    assert race.splits[-1]["gate"] == "finish"


def test_flying_start_with_laps_and_a_second_try():
    race, _ = fly(square(0) + [(9.0, 9.0, -10.0), (-9.0, 9.0, -10.0)] + square(0, 1, 2),
                  gates=SQUARE, standing=False, laps=2)  # fmt: skip
    assert race.t0 is not None and race.next == 3 and race.state(1.0)["valid"]


def test_wrong_way_does_not_count():
    turn = [(15, 9, -10), (15, 0, -10), (5, 0, -10), (5, 9, -10), (15, 9, -10)]  # gate 1 backwards
    race, events = fly(north(0, 5) + [(5, 9, -10), *turn] + north(15, 25, 35))
    assert events[0]["msg"] == "gate 1: wrong way" and events[0]["direction"] == -1
    assert race.result["problems"][0] == "gate 1 missed"


@pytest.mark.parametrize("strike_at, ok", [(None, True), (1, False), (3, False), (5, True)])
def test_strike_spoils_the_run_until_the_finish(strike_at, ok):
    race, _ = fly(north(0, 5, 15, 25, 35, 45), strike_at=strike_at)
    assert race.result["ok"] is ok
    assert race.result["problems"] == ([] if ok else ["nose hit pole"])


def test_flying_start_is_practice():
    race, events = fly(north(-15, -5, 5, 15, 25, 35), standing=False)
    assert events[0]["msg"] == "clock started" and np.isclose(race.t0, 0.15)
    assert race.result["ok"] and race.result["practice"] and not race.result["new_best"]
    assert np.isclose(race.result["time"], 0.3)
    race, events = fly(north(5, 15, 25, 35), standing=False)  # never through the start gate
    assert race.t0 is None and race.result is None and events == []
    assert race.state(3.0)["clock"] is None and race.state(3.0)["passed"] == []


def test_start_from_the_floor():
    """The clock runs from the beginning, and the start gate has to be flown through first."""
    race = RaceDetector(ROW, standing=True, floor=True)
    assert race.running and race.state(0.0)["next"] == 0 and race.state(0.0)["passed"] == []

    def run(points, **kw):
        det, race = GateDetector(kw.get("gates", ROW)), RaceDetector(
            kw.get("gates", ROW), True, kw.get("best"), kw.get("laps", 0), floor=True)  # fmt: skip
        det.reset(points[0])
        events = []
        for k, p in enumerate(points[1:], start=1):
            events += race.update(det.update(0.1 * k, p))
        return race, events

    race, events = run(north(-15, -5, 5, 15, 25, 35))
    assert [e["msg"].split("  ")[0] for e in events] == ["start gate", "gate 1", "gate 2", "finish"]
    assert race.result["ok"] and not race.result["practice"] and race.result["new_best"]
    assert np.isclose(race.result["time"], 0.45) and len(race.splits) == 3

    race, events = run([(-15, 9, -10), (5, 9, -10)] + north(5, 15, 25, 35))  # past the start gate
    assert "too early: start comes first" in events[0]["msg"]
    assert not race.result["ok"] and race.result["problems"][0] == "start missed"
    # Back to it, and the gate that was flown through before it counts the second time.
    around = [(-5, 9, -10)]
    path = [(5, 9, -10)] + north(5, 15) + [(15, 9, -10)] + around + north(-5, 5, 15, 25, 35)
    assert run(path)[0].result["ok"]

    race, _ = run([(-9.0, 0.0, -10.0)] + square(0, 1, 2, 3, 0, 1, 2, 3, 0), gates=SQUARE, laps=2)
    assert race.result["ok"] and len(race.splits) == 8


def test_deltas_and_new_best():
    path = north(0, 5, 15, 25, 35)
    times = [s["time"] for s in fly(path)[0].splits]
    for shift, new in [(+0.1, True), (-0.1, False)]:
        best = {"time": times[-1] + shift, "splits": [{"time": t + shift} for t in times]}
        race, events = fly(path, best=best)
        assert np.allclose([s["delta"] for s in race.splits], -shift)
        assert race.result["new_best"] is new and race.result["best"] == best["time"]
        assert f"({-shift:+.2f})" in events[0]["msg"]


# ----------------------------------------------------------------- courses
def test_quat_from_euler_matches_axis_turns():
    h = math.sqrt(0.5)
    q = quat_from_euler(*np.array([[math.pi / 2, 0, 0], [0, math.pi / 2, 0], [0, 0, math.pi / 2]]))
    assert np.allclose(q, [[h, h, 0, 0], [h, 0, h, 0], [h, 0, 0, h]])


@pytest.mark.parametrize("world", COURSES, ids=lambda w: w.name)
def test_course_line_crosses_every_gate_squarely(world):
    line = course_line(world.loop, step=0.5)
    for g in world.gates:
        d = np.linalg.norm(line - g.center, axis=1)
        i = int(np.argmin(d))
        assert d[i] < 1e-6
        if world.laps and i in (0, len(line) - 1):  # the line closes here
            a, b = line[-2], line[1]
        else:
            a, b = line[max(i - 1, 0)], line[min(i + 1, len(line) - 1)]
        turn = math.atan2(b[1] - a[1], b[0] - a[0]) - g.heading
        assert abs(math.remainder(turn, 2 * math.pi)) < 0.1


def test_line_climbs_through_tilted_gates():
    """Three gates on a slope: upright they make three plateaus, tilted a straight climb. Only
    tilted gates change the fingerprint of a course."""
    up = make_course([(100.0 * i, 0, 10 + 20 * i, 0) for i in range(3)], 4.0, 4.0)
    tilted = tuple(dataclasses.replace(g, tilt=math.atan(0.2)) for g in up)
    slope = lambda gates: -np.diff(course_line(gates)[:, 2]) / np.diff(course_line(gates)[:, 0])
    assert slope(up).min() < 0.01 and slope(up).max() > 0.29
    assert np.allclose(slope(tilted), 0.2)
    assert course_id(tilted) != course_id(up)
    upright = tuple(dataclasses.replace(g, tilt=0.0) for g in tilted)
    assert course_id(upright) == course_id(up)


@pytest.mark.parametrize("world", COURSES, ids=lambda w: w.name)
def test_every_course_is_clear_for_its_aircraft(world):
    """The computed line of every suited aircraft is a successful run without a strike."""
    for name in world.suits:
        e = lookup(name.removeprefix("jsbsim_"))
        run = guide_run(world.gates, e.kind, e.cruise_speed, rate_hz=60.0, laps=world.laps)
        span = e.visual.get("span") or 3 * e.visual["arm"]
        assert world.gates[0].width > 1.2 * span, name
        half = 0.5 * span * np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0]])
        obst, det = ObstacleDetector(world.shapes(), half), GateDetector(world.gates)
        race = RaceDetector(world.gates, standing=True, laps=world.laps)
        obst.reset(run["pos"][0], run["quat"][0])
        det.reset(run["pos"][0])
        for t, p, q in zip(run["t"][1:], run["pos"][1:], run["quat"][1:], strict=True):
            assert obst.update(t, p, q) == [], (name, t)
            race.update(det.update(t, p))
        if race.result is None:  # the line ends in the finish gate: one step further
            step = np.subtract(run["pos"][-1], run["pos"][-2])
            race.update(det.update(run["t"][-1] + 0.02, np.add(run["pos"][-1], step)))
        assert race.result["ok"], (name, race.result)
        assert np.isclose(race.result["time"], run["time"], atol=0.05)
        assert np.allclose(np.linalg.norm(run["quat"], axis=1), 1.0)


def _inside(p, outline):
    """Is a point (north, east) inside a polygon?"""
    within = False
    for (a, b), (x, y) in zip(outline, (*outline[1:], outline[0]), strict=True):
        if (b > p[1]) != (y > p[1]) and p[0] < (x - a) * (p[1] - b) / (y - b) + a:
            within = not within
    return within


@pytest.mark.parametrize("world", COURSES, ids=lambda w: w.name)
def test_floor_start_is_dry_and_the_way_to_the_gate_is_free(world):
    pos, heading = world.floor_start
    ground = world.ground
    for patch in world.patches:  # the last one is on top
        ground = patch.ground if _inside(pos, patch.outline) else ground
    assert ground != "water" and pos[2] == 0.0
    back = math.dist(pos[:2], world.gates[0].center[:2])
    assert back == pytest.approx(max(3.0, -world.gates[0].center[2]))
    run = guide_run(world.gates, "multirotor", 12.0, 60.0, world.laps, floor=pos)
    assert run["pos"][0] == [*pos] and run["t"][0] == 0.0 and min(np.diff(run["t"])) > 0
    half = 0.2 * np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]])
    obst, det = ObstacleDetector(world.shapes(), half), GateDetector(world.gates)
    race = RaceDetector(world.gates, True, laps=world.laps, floor=True)
    obst.reset(run["pos"][0], run["quat"][0])
    det.reset(run["pos"][0])
    for t, p, q in zip(run["t"][1:], run["pos"][1:], run["quat"][1:], strict=True):
        assert obst.update(t, p, q) == [], t
        race.update(det.update(t, p))
    assert race.next >= len(world.gates) - 1 and race.state(0)["valid"]
    # The clock of the computed line and its splits include the climb.
    plain = guide_run(world.gates, "multirotor", 12.0, 60.0, world.laps)
    climb = math.dist(pos, world.gates[0].center) / run["speed"]
    assert run["time"] - plain["time"] == pytest.approx(climb)


# ------------------------------------------------------------------- store
def save(store, time, world="gates", vehicle="flying_wing", course=None, **more):
    meta = {"world": world, "course": course or WORLDS[world].course, "vehicle": vehicle,
            "title": vehicle, "visual": {}, "time": time, "splits": [], **more}  # fmt: skip
    samples = [(0.1 * i, (i, 0, -9), (1, 0, 0, 0)) for i in range(5)]
    return f"run/{store.save(meta, samples).name}"


def test_store_sorts_filters_and_survives_bad_files(tmp_path):
    st = RunStore(tmp_path)
    assert st.runs("gates") == [] and st.best("gates", "flying_wing") is None
    slow, fast = save(st, 70.0), save(st, 60.0)
    other = save(st, 50.0, vehicle="aerosonde")
    save(st, 40.0, course="old")  # flown on a course that has since been changed
    save(st, 30.0, world="canyon")
    (st.dir / "gates-broken.json").write_text('{"meta": {"wor')
    assert len({slow, fast, other}) == 3  # same second, different files
    assert [r["id"] for r in st.runs("gates")] == [other, fast, slow]
    assert st.best("gates", "flying_wing")["id"] == fast
    assert st.runs("flat") == [] and st.runs("nowhere") == []
    run = st.load(fast, "gates", "flying_wing")
    assert run["time"] == 60.0 and len(run["t"]) == len(run["pos"]) == len(run["quat"]) == 5


def test_personal_bests_per_start_position(tmp_path):
    st = RunStore(tmp_path)
    old = save(st, 60.0, vehicle="quad_x250")  # from before there was a start on the floor
    gate = save(st, 55.0, vehicle="quad_x250", start="gate")
    assert st.best("gates", "quad_x250", "floor") is None
    floor = save(st, 65.0, vehicle="quad_x250", start="floor")
    assert st.best("gates", "quad_x250")["id"] == gate
    assert st.best("gates", "quad_x250", "floor")["id"] == floor
    assert next(r for r in st.runs("gates") if r["id"] == old)["start"] == "gate"
    up = st.load("guide", "gates", "quad_x250", "floor")
    assert up["pos"][0] == [20.0, 0.0, 0.0]
    assert st.trajectories("gates", "quad_x250", "floor")[0]["time"] == up["time"]


def test_guide_and_bad_ids(tmp_path):
    st = RunStore(tmp_path)
    (tmp_path / "secret.json").write_text("{}")
    save(st, 60.0)
    first = st.trajectories("gates", "flying_wing")[0]
    assert first["kind"] == "guide" and 60 < first["time"] < 80
    assert st.trajectories("flat", "flying_wing") == []
    assert st.trajectories("airrace", "jsbsim_c172p")[0]["kind"] == "guide"
    guide = st.load("guide", "gates", "quad_x250")
    assert guide["visual"]["kind"] == "multirotor" and guide["pos"][0] == [60.0, 0.0, -40.0]
    outside = ("run/../secret.json", "run/../../secret.json", str(tmp_path / "secret.json"))
    for bad in (
        *outside,
        "run/",
        "run/none.json",
        "flight/none.jsonl",
        "x/y",
        "",
        "flight/secret.json",
    ):
        assert st.load(bad, "gates", "flying_wing") is None, bad
    assert st.load("guide", "flat", "flying_wing") is None
    assert st.load("guide", "gates", "nothing") is None


def log_flight(folder, meta, last=None, frames=3):
    """A flight log whose last frame carries ``last``."""
    rec = Recorder(folder, meta)
    for i in range(frames):
        frame = {"t": float(i), "pos": [i, 0, -9], "quat": [1, 0, 0, 0], "crash": None}
        rec.add({**frame, **(last or {} if i == frames - 1 else {})})
    rec.close()
    return rec.path


def test_recordings_know_world_aircraft_and_outcome(tmp_path):
    def race(ok, time):
        return {"race": {"result": {"ok": ok, "time": time}}}

    wing = {"vehicle": "flying_wing", "info": {"title": "Wing"}, "world": {"name": "gates"}}
    crash = {"crash": {"msg": "CRASH"}}
    done = log_flight(tmp_path, wing, race(True, 61.5)).name
    hit = log_flight(tmp_path, wing, {**crash, **race(False, 70.0)}).name
    missed = log_flight(tmp_path, wing, race(False, 70.0)).name
    after = log_flight(tmp_path, wing, {**crash, **race(True, 62.5)}).name  # crash after the finish
    old = log_flight(tmp_path, {"vehicle": "c172p"}).name  # from before there were worlds
    gone = log_flight(tmp_path, {"vehicle": "x", "world": {"name": "moon", "title": "Moon"}}).name
    log_flight(tmp_path, wing, frames=0)  # never started
    cut = log_flight(tmp_path, wing)
    with cut.open("a") as fh:
        fh.write('{"t": 9.0, "pos": [1')  # session killed mid-write
    write_batch(tmp_path / "eval.npz", [0, 1], np.zeros((2, 2, 3)), meta={"world": "canyon"})
    (tmp_path / "broken.npz").write_text("no zip")
    st = RunStore(tmp_path)
    save(st, 61.5)  # the race run of the first flight: listed once
    alone = save(st, 58.0)  # flown with recording switched off

    rows = {r["name"]: r for r in st.recordings()}
    assert {n: r["result"] for n, r in rows.items() if "result" in r} == {
        done: "finished", hit: "crashed", missed: "failed", after: "finished", old: "", gone: "",
        cut.name: "", alone: "finished",
    }  # fmt: skip
    assert rows[done]["time"] == 61.5 and rows[missed]["time"] is None
    assert (rows[done]["world_title"], rows[done]["title"]) == (WORLDS["gates"].title, "Wing")
    assert rows[cut.name]["duration"] == 2.0
    assert (rows[old]["world"], rows[old]["title"]) == ("flat", "c172p")
    assert (rows[gone]["world"], rows[gone]["world_title"]) == ("moon", "Moon")
    assert rows["eval.npz"]["world"] == "canyon" and rows["broken.npz"]["world"] == "flat"

    assert len(st.recording("eval.npz")["episodes"]) == 2
    run = st.recording(alone)
    assert run["meta"]["vehicle"] == "flying_wing" and len(run["episodes"][0]["t"]) == 5
    for bad in ("../x.jsonl", "run/../x", "run/none.json", "none.jsonl", "runs", ""):
        assert st.recording(bad) is None, bad


# ------------------------------------------------------------ live session
class RowSource:
    """Point mass flying north at 20 m/s x throttle and east at 20 m/s x roll."""

    info = VehicleInfo(name="fake", kind="fixed_wing", title="Fake", spawns=["air"],
                       visual={"type": "fixed_wing", "span": 1.0})  # fmt: skip
    body_points, point_names = np.array([[0.5, 0, 0], [0, 0.5, 0]]), ("nose", "right wing tip")

    def __init__(self, *_):
        self.t, self.pos, self.spawn = 0.0, [0.0, 0.0, -10.0], "air"

    def warmup(self):
        pass

    def reset(self, spawn="air", start=None):
        self.spawn, self.t = spawn, 0.0
        self.pos = list(start[0]) if spawn == "gate" else [-15.0, 0.0, -10.0]
        return self._frame()

    def step(self, control: ControlFrame, dt):
        self.t += dt
        self.pos[0] += 20.0 * control.sticks[3] * dt
        self.pos[1] += 20.0 * control.sticks[0] * dt
        return self._frame()

    def _frame(self):
        return {"t": self.t, "pos": list(self.pos), "quat": [1.0, 0, 0, 0], "altitude": 10.0}


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setitem(WORLDS, "row", World("row", "Row", "", gates=ROW))
    s = LiveSession("fake", frame_hz=50, log_dir=tmp_path, source_factory=RowSource, world="row",
                    record=False)  # fmt: skip
    s.select("fake")
    s.tick()
    yield s
    s.close()


def drive(s, seconds, thr=1.0, roll=0.0):
    msgs = []
    for _ in range(round(seconds * 50)):
        s.handle({"type": "controls", "sticks": [roll, 0, 0, thr]})
        msgs += s.tick()
    return [m for m in msgs if m["type"] == "event"], [m for m in msgs if m["type"] == "frame"][-1]


def test_session_times_and_stores_a_run(session):
    s = session
    assert s.spawn == "gate" and s.hello()["info"]["spawns"] == ["gate", "air"]
    assert s.last_frame["pos"] == [0.0, 0.0, -10.0] and s.last_frame["race"]["clock"] == 0.0
    events, f = drive(s, 1.0)
    assert [e["kind"] for e in events] == ["gate"] and f["race"]["next"] == 2
    events, f = drive(s, 1.0)
    assert f["race"]["result"]["ok"] and f["race"]["result"]["new_best"]
    assert math.isclose(f["race"]["result"]["time"], 1.5, abs_tol=0.01)
    ident = next(e["run"] for e in events if e["kind"] == "run")
    run = s.runs.load(ident, "row", "fake")
    assert run["t"][0] == 0.0 and math.isclose(run["t"][-1], 1.5, abs_tol=0.021)
    assert run["pos"][0] == [0, 0, -10] and run["pos"][-1][0] >= 30
    assert max(np.diff(run["t"])) < 0.05 and [x["gate"] for x in run["splits"]][-1] == "finish"

    s.handle({"type": "reset"})  # a slower second run is stored too, but is no new best
    _, f = drive(s, 2.0, thr=0.8)
    assert f["race"]["result"]["ok"] and not f["race"]["result"]["new_best"]
    assert f["race"]["splits"][0]["delta"] > 0
    assert [round(r["time"], 1) for r in s.runs.runs("row")] == [1.5, 1.9]


def test_session_floor_start(session, monkeypatch):
    """The default of multirotors: on the floor, with a clock and a ranking of its own."""
    s = session
    assert "floor" not in s.spawns()
    quad = RowSource()
    quad.info = RowSource.info.model_copy(update={"hovers": True, "glides": False})

    def reset(spawn="air", start=None):
        quad.spawn, quad.t = spawn, 0.0
        quad.pos = [start[0][0], 0.0, -10.0] if start else [-15.0, 0.0, -10.0]
        return quad._frame()

    monkeypatch.setattr(quad, "reset", reset)
    s._sources["quad"] = quad
    s.select("quad", "gate")  # the start of the plane before is not taken over
    assert s.spawns() == ["floor", "gate", "air"] and s.spawn == "floor"
    assert s.last_frame["pos"][0] == -10.0 and s.last_frame["race"]["clock"] == 0.0
    events, f = drive(s, 2.2)
    assert f["race"]["result"]["ok"] and f["race"]["result"]["new_best"]
    assert math.isclose(f["race"]["result"]["time"], 2.0, abs_tol=0.01)
    assert s.runs.best("row", "quad", "floor") and s.runs.best("row", "quad") is None
    s.reset("gate")
    assert s.spawn == "gate" and s.race.next == 1 and s.race.best is None
    s.select("fake", "floor")
    assert s.spawn == "gate"


def test_session_strike_and_practice_are_not_stored(session):
    s = session
    events, f = drive(s, 0.09, roll=1.0)  # 1.6 m to the right: the wing tip hits the frame
    events, f = drive(s, 1.91)
    assert any(e["kind"] == "crash" for e in events)
    assert not f["race"]["valid"] and not f["race"]["result"]["ok"]
    assert "frame" in f["race"]["result"]["problems"][0]
    s.handle({"type": "reset", "spawn": "air"})
    assert s.spawn == "air" and s.last_frame["race"]["clock"] is None
    _, f = drive(s, 3.0)
    assert f["race"]["result"]["ok"] and f["race"]["result"]["practice"]
    assert s.runs.runs("row") == []


def test_a_flight_ends_after_the_finish(session, tmp_path):
    """After a successful run crashes are ignored, after a failed one they are not."""
    s = session
    hit = [{"kind": "crash", "t": 0.0, "msg": "CRASH: nose hit a tree"}]
    s.handle({"type": "record", "value": True})
    path = s.recorder.path
    drive(s, 2.0)
    s.obstacle_detector.update = lambda *_: hit
    events, f = drive(s, 3.0)
    assert not events and f["crash"] is None and f["race"]["result"]["ok"] and not f["end"]["over"]
    _, f = drive(s, 4.0)
    assert f["end"]["over"] and f["t"] == pytest.approx(6.5, abs=0.05) and s.recorder is None
    ep = load_log(path)["episodes"][0]
    assert "crash" not in ep and ep["t"][-1] == pytest.approx(f["t"], abs=0.01)
    entry = next(e for e in s.runs.recordings() if e["name"] == path.name)
    assert entry["result"] == "finished"

    s.handle({"type": "reset"})
    path = s.recorder.path
    drive(s, 0.8)
    drive(s, 0.5, roll=1.0)  # past gate 2
    s.last_frame["pos"][1] = s.source.pos[1] = 0.0
    s.gate_detector.reset(s.source.pos)
    s.obstacle_detector.reset(s.source.pos, [1.0, 0, 0, 0])
    _, f = drive(s, 0.5)
    assert f["race"]["result"]["problems"] == ["gate 2 missed"] and f["crash"] is None
    s.obstacle_detector.update = lambda *_: hit
    events, f = drive(s, 6.0)
    assert [e["kind"] for e in events if "kind" in e] == ["crash"] and f["end"]["over"]
    assert load_log(path)["episodes"][0]["crash"]["msg"] == "CRASH: nose hit a tree"


def test_a_race_is_recorded_from_the_start_gate(session, tmp_path):
    s = session
    s.handle({"type": "record", "value": True})
    assert s.recorder is not None  # it stands in the start gate
    s.handle({"type": "reset", "spawn": "air"})
    assert s.recorder is None
    drive(s, 0.6)  # 12 of the 15 m to the gate
    assert s.recorder is None
    drive(s, 2.4)
    path = s.recorder.path
    s.handle({"type": "reset", "spawn": "air"})
    ep = load_log(path)["episodes"][0]
    assert (
        ep["pos"][0][0] < 0.5
        and 0 <= ep["t"][0] < 0.03
        and math.isclose(ep["t"][-1], 2.25, abs_tol=0.04)
    )
    entry = next(e for e in s.runs.recordings() if e["name"] == path.name)
    assert math.isclose(entry["duration"], 2.25, abs_tol=0.04) and entry["crash"] == ""


def test_start_gate_only_where_it_fits(session, monkeypatch):
    s = session
    monkeypatch.setitem(RowSource.info.visual, "span", 3.5)  # the opening is 4 m wide
    assert s.spawns() == ["air"]
    s.handle({"type": "reset", "spawn": "gate"})
    assert s.spawn == "air"
    s.select("fake", "air")
    monkeypatch.setitem(RowSource.info.visual, "span", 1.0)
    s.handle({"type": "world", "name": "flat"})
    assert s.spawn == "air" and s.race is None and "race" not in s.last_frame
    s.handle({"type": "world", "name": "row"})
    assert s.spawn == "gate"


def test_trajectory_api(tmp_path):
    ident = save(RunStore(tmp_path), 61.0)
    q = {"world": "gates", "vehicle": "flying_wing"}
    with TestClient(create_app(None, tmp_path)) as c:
        rows = c.get("/api/trajectories", params=q).json()
        assert [r["kind"] for r in rows] == ["guide", "run"] and rows[1]["id"] == ident
        assert c.get("/api/trajectory", params={**q, "id": ident}).json()["time"] == 61.0
        assert c.get("/api/trajectory", params={**q, "id": "run/../x"}).status_code == 404
        assert [r["name"] for r in c.get("/api/logs").json()] == [ident]
        assert c.get(f"/api/logs/{ident}").json()["episodes"][0]["pos"][1] == [1, 0, -9]


# --------------------------------------------------------- real aircraft
def test_flying_wing_starts_trimmed_in_the_start_gate(tmp_path):
    """Hands off, stabilised, the wing leaves the canyon's start gate level and on course."""
    s = LiveSession("flying_wing", log_dir=tmp_path, record=False, world="canyon")
    s.select("flying_wing")
    (n, e, d), heading = WORLDS["canyon"].start
    assert np.allclose(s.last_frame["pos"], (n, e, d)) and heading == 0.0
    w = World("turned", "", "", gates=make_course([(5, 6, 30, 90), (5, 90, 30, 90)], 9, 6))
    s.world = w
    f = s.reset("gate")
    v = np.array(f["vel_ned"])
    assert np.allclose(f["pos"], (5, 6, -30)) and v[1] > 10 and abs(v[0]) < 0.1  # flies east
    s.handle({"type": "controls", "sticks": [0, 0, 0, 0.5], "mode": 1})
    for _ in range(60):
        s.control_time = s._clock()
        f = s.tick()[-1]
    assert f["race"]["clock"] == pytest.approx(1.0, abs=1e-3) and f["crash"] is None
    assert abs(f["pos"][0] - 5) < 0.5 and f["pos"][1] > 15 and abs(f["pos"][2] + 30) < 2


def test_quad_rests_on_the_floor_behind_the_gate():
    src = FDMSource(lookup("quad_x250"))
    world = WORLDS["canyon"]
    f = src.reset("floor", world.floor_start)
    assert src.spawn == "floor" and f["pos"][:2] == [-18.0, 0.0] and f["contact"]["on_ground"]
    assert abs(f["pos"][2]) < 0.1 and np.linalg.norm(f["vel_ned"]) < 1e-3
    turned = src.reset("floor", ((5.0, 7.0, 0.0), math.pi / 2))
    assert turned["pos"][:2] == [5.0, 7.0] and np.isclose(turned["euler"][2], math.pi / 2)
