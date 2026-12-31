"""Fly-through gates (sim/gates.py): segment-plane crossing, the detector's events and flag,
the live session's hello / frame / event wiring, and a trimmed flight through a gate ahead
of the spawn. See docs/concepts/gates.md."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY
from aircraftsim.app.live import LiveSession
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.sim.gates import Gate, GateDetector, gate_ahead
from aircraftsim.sim.maps import WORLDS
from aircraftsim.sim.worlds import World
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame, VehicleInfo

G = gate_ahead(100.0, 20.0, 8.0, 4.0)  # centre (100, 0, -20), passed heading north


@pytest.mark.parametrize(
    "p0, p1, expect",
    [
        ((90, 0, -20), (110, 0, -20), (0.5, 1)),  # straight through the middle
        ((99, 3.9, -21.9), (101, 3.9, -21.9), (0.5, 1)),  # just inside a corner
        ((110, 0, -20), (90, 0, -20), (0.5, -1)),  # wrong way
        ((90, 4.1, -20), (110, 4.1, -20), None),  # beside the frame
        ((90, 0, -22.1), (110, 0, -22.1), None),  # above it (z up is negative)
        ((90, 0, -20), (99, 0, -20), None),  # stops short of the plane
        ((-1000, 0, -20), (1000, 0, -20), (0.55, 1)),  # very fast: no tunnelling
        ((95, -20, -20), (105, 20, -20), (0.5, 1)),  # steep crossing angle, centre
    ],
)
def test_crossing_geometry(p0, p1, expect):
    c = G.crossing(p0, p1)
    if expect is None:
        assert c is None
    else:
        assert c is not None and c[1] == expect[1] and abs(c[0] - expect[0]) < 1e-9


def test_crossing_of_a_rotated_gate():
    g = Gate("east", (0.0, 50.0, -10.0), math.pi / 2, 6.0, 3.0)  # passed heading east
    assert g.crossing((0, 40, -10), (0, 60, -10))[1] == 1
    assert g.crossing((2.9, 40, -10), (2.9, 60, -10)) is not None  # lateral = -north here
    assert g.crossing((3.1, 40, -10), (3.1, 60, -10)) is None
    assert g.crossing((-10, 50.0 - 1e-3, -10), (10, 50.0 - 1e-3, -10)) is None  # in-plane


def test_tilted_gate():
    """Flown through northwards in a climb of 30 degrees: it leans back, its frame with it."""
    t = math.radians(30)
    g = Gate("climb", (0.0, 0.0, -50.0), 0.0, 6.0, 4.0, bar=0.4, tilt=t)
    way, up = np.array([math.cos(t), 0, -math.sin(t)]), np.array([-math.sin(t), 0, -math.cos(t)])
    assert np.allclose(g.axes.T @ g.axes, np.eye(3)) and np.allclose(g.axes[:, 0], way)
    at = lambda u, s: np.array(g.center) + u * up + s * way
    assert g.crossing(at(1.9, -5), at(1.9, 5)) == (pytest.approx(0.5), 1)
    assert g.crossing(at(1.9, 5), at(1.9, -5))[1] == -1
    assert g.crossing(at(2.1, -5), at(2.1, 5)) is None
    hits = lambda u: [
        bool(np.isfinite(b.hits(at(u, -5)[None], at(u, 5)[None]))[0]) for b in g.bar_boxes()
    ]
    assert hits(2.2) == [True, False, False, False] and not any(hits(1.9)) and not any(hits(2.5))
    assert g.bar_boxes()[0].as_dict()["pitch"] == t and "pitch" not in G.bar_boxes()[0].as_dict()


def test_detector_events_count_and_flag():
    d = GateDetector([G, gate_ahead(200.0, 20.0, 8.0, 4.0, name="gate 2")])
    d.reset((0, 0, -20))
    assert d.flag() == {"passed": 0, "last": None}
    assert d.update(1.0, (99, 0, -20)) == []
    (ev,) = d.update(1.1, (101, 0, -20))
    assert ev["kind"] == "gate" and ev["gate"] == "gate 1" and ev["direction"] == 1
    assert ev["count"] == 1 and ev["msg"] == "gate 1 passed" and ev["t"] == 1.1
    # back through it the wrong way: an event, but it does not count
    (ev,) = d.update(1.2, (99, 0, -20))
    assert ev["direction"] == -1 and ev["msg"].endswith("(wrong way)") and ev["count"] == 1
    assert d.flag()["passed"] == 1 and d.flag()["last"]["direction"] == -1
    # one long segment through both gates: two events in flight order
    evs = d.update(2.0, (250, 0, -20))
    assert [e["gate"] for e in evs] == ["gate 1", "gate 2"] and evs[0]["count"] == 2
    assert d.flag()["passed"] == 3
    d.reset((0, 0, -20))
    assert d.flag()["passed"] == 0
    # after a reset without a position the first update only sets the reference
    d.reset()
    assert (
        d.update(3.0, (150, 0, -20)) == [] and d.update(3.1, (210, 0, -20))[0]["gate"] == "gate 2"
    )


def test_gate_dict_has_the_visual_frame_size():
    d = G.as_dict()
    assert d["center"] == (100.0, 0.0, -20.0) and d["width"] == 8.0
    assert abs(d["bar"] - 0.32) < 1e-12  # 8 % of the smaller side


# ------------------------------------------------------------------ live session
class GateSource:
    """Point mass flying north at 20 m/s x throttle, 10 m up, one gate 5 m ahead."""

    info = VehicleInfo(name="fake", kind="fixed_wing", title="Fake", visual={"type": "fixed_wing"})

    def __init__(self, *_):
        self.t, self.n = 0.0, 0.0

    def warmup(self):
        pass

    def reset(self, spawn="air"):
        self.t, self.n = 0.0, 0.0
        return self._frame()

    def step(self, control: ControlFrame, dt):
        self.t += dt
        self.n += 20.0 * control.sticks[3] * dt
        return self._frame()

    def _frame(self):
        return {"t": self.t, "pos": [self.n, 0.0, -10.0], "quat": [1.0, 0, 0, 0], "altitude": 10.0}


def test_session_reports_gates(tmp_path, monkeypatch):
    course = World("test", "Test", "", gates=(gate_ahead(5.0, 10.0, 3.0, 2.0),))
    monkeypatch.setitem(WORLDS, "test", course)
    s = LiveSession(
        "fake", "air", frame_hz=50, log_dir=tmp_path, source_factory=GateSource, world="test"
    )
    s.select("fake")
    hello = s.hello()
    gates = hello["world"]["gates"]
    assert [g["name"] for g in gates] == ["gate 1"] and gates[0]["bar"] > 0
    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    events, frames = [], []
    for _ in range(30):  # 0.6 s at 20 m/s: through the gate at 5 m
        msgs = s.tick()
        events += [m for m in msgs if m["type"] == "event" and m.get("kind") == "gate"]
        frames += [m for m in msgs if m["type"] == "frame"]
    assert len(events) == 1 and events[0]["msg"] == "gate 1 passed"
    assert events[0]["gate"] == "gate 1" and events[0]["direction"] == 1
    assert frames[0]["gates"]["passed"] == 0 and frames[-1]["gates"]["passed"] == 1
    s.handle({"type": "reset", "spawn": "air"})
    msgs = s.tick()
    assert [m for m in msgs if m["type"] == "frame"][0]["gates"]["passed"] == 0
    s.close()


def test_trimmed_aerosonde_flies_through_a_gate():
    """From the air spawn, hands off at the trim throttle, the Aerosonde passes a gate ahead."""
    e = REGISTRY["aerosonde"]
    src = FDMSource(e, frame_hz=30.0)
    thr = float(trim_fixed_wing(src.vehicle, e.cruise_speed, e.spawn_altitude, src.env).act_cmd[4])
    g = gate_ahead(300.0, e.spawn_altitude, 16.0, 10.0)
    det = GateDetector([g])
    det.reset(src.reset("air")["pos"])
    events = []
    for _ in range(int(1.3 * g.center[0] / e.cruise_speed * 30)):
        fr = src.step(ControlFrame(sticks=[0, 0, 0, thr]), 1 / 30)
        events += det.update(fr["t"], fr["pos"])
    assert [ev["direction"] for ev in events] == [1], events
    assert np.isclose(events[0]["t"], g.center[0] / e.cruise_speed, rtol=0.1)
