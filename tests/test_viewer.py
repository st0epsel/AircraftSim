"""Viewer side: frame conventions, log round-trips, live-session safety logic and the
WebSocket/HTTP API (with a fake source, so no JAX compile is needed)."""

from __future__ import annotations

import json
import re
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aircraftsim.app.live import FAILSAFE_TIMEOUT, HOLD_TIMEOUT, LiveSession
from aircraftsim.frames import (
    C_NED_TO_THREE,
    ned_to_three,
    quat_ned_to_three,
    quat_to_dcm_np,
    quat_xyzw_to_dcm,
    three_to_ned,
)
from aircraftsim.viz.protocol import ControlFrame, VehicleInfo
from aircraftsim.viz.recorder import (
    Recorder,
    list_logs,
    load_log,
    read_flight,
    read_meta,
    tidy,
    write_batch,
)
from aircraftsim.viz.runs import RunStore, _log_end
from aircraftsim.viz.server import create_app


def quat_from_euler(phi, theta, psi):
    cr, sr = np.cos(phi / 2), np.sin(phi / 2)
    cp, sp = np.cos(theta / 2), np.sin(theta / 2)
    cy, sy = np.cos(psi / 2), np.sin(psi / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


# ------------------------------------------------------------------ frames
def test_ned_to_three_axes():
    np.testing.assert_allclose(ned_to_three([1, 0, 0]), [0, 0, -1])  # north -> -z
    np.testing.assert_allclose(ned_to_three([0, 1, 0]), [1, 0, 0])  # east -> +x
    np.testing.assert_allclose(ned_to_three([0, 0, 1]), [0, -1, 0])  # down -> -y
    p = np.random.default_rng(0).normal(size=(5, 3))
    np.testing.assert_allclose(three_to_ned(ned_to_three(p)), p)
    assert np.isclose(np.linalg.det(C_NED_TO_THREE), 1.0)  # proper rotation (right-handed)


@pytest.mark.parametrize(
    "euler, nose_three",
    [
        ((0, 0, 0), [0, 0, -1]),  # heading north
        ((0, 0, np.pi / 2), [1, 0, 0]),  # heading east
        ((0, np.pi / 6, 0), [0, 0.5, -np.sqrt(3) / 2]),  # 30 deg nose up
    ],
)
def test_known_attitudes(euler, nose_three):
    q3 = quat_ned_to_three(quat_from_euler(*euler))
    # The mesh is built in FRD and mapped by C into its model frame; the nose is FRD +x.
    nose = quat_xyzw_to_dcm(q3) @ C_NED_TO_THREE @ np.array([1.0, 0, 0])
    np.testing.assert_allclose(nose, nose_three, atol=1e-12)


def test_quaternion_mapping_is_conjugation():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        r3 = quat_xyzw_to_dcm(quat_ned_to_three(q))
        np.testing.assert_allclose(
            r3, C_NED_TO_THREE @ quat_to_dcm_np(q) @ C_NED_TO_THREE.T, atol=1e-12
        )


# ---------------------------------------------------------------- recorder
def _frame(t, n=0.0):
    return {
        "t": t,
        "pos": [n, 0.0, -10.0],
        "quat": [1.0, 0, 0, 0],
        "airspeed": 20.0,
        "altitude": 10.0,
    }


def test_recorder_roundtrip_and_decimation(tmp_path):
    rec = Recorder(tmp_path, {"vehicle": "test"}, rate_hz=10.0)
    for k in range(100):  # 100 frames at 100 Hz -> 10 Hz in the log
        rec.add(_frame(k * 0.01, n=k * 0.2))
    rec.close()
    assert rec.n_frames == 10
    log = load_log(rec.path)
    assert log["meta"]["vehicle"] == "test"
    ep = log["episodes"][0]
    assert len(ep["t"]) == 10
    np.testing.assert_allclose(ep["t"][:3], [0.0, 0.1, 0.2])
    np.testing.assert_allclose(ep["pos"][1], [2.0, 0.0, -10.0])


def test_recorder_tolerates_truncated_line(tmp_path):
    rec = Recorder(tmp_path, {"vehicle": "test"})
    for k in range(5):
        rec.add(_frame(k / 30), force=True)
    rec.close()
    plain = tmp_path / "flight-test-old.jsonl"  # as they were before they were compressed
    plain.write_bytes(read_flight(rec.path) + b'{"t": 0.2, "pos": [1, 2')  # killed mid-write
    assert len(load_log(plain)["episodes"][0]["t"]) == 5


def test_a_killed_flight_can_be_read_up_to_its_last_second(tmp_path):
    rec = Recorder(tmp_path, {"vehicle": "test"})
    for k in range(100):
        rec.add(_frame(k / 30), force=True)
    cut = tmp_path / "flight-cut.jsonl.gz"
    cut.write_bytes(rec.path.read_bytes())  # never closed
    assert len(load_log(cut)["episodes"][0]["t"]) == 90
    assert _log_end(cut, 0)["duration"] == pytest.approx(89 / 30, abs=1e-4)
    rec.close()
    whole = rec.path.read_bytes()
    cut.write_bytes(whole[: len(whole) * 2 // 3])  # in the middle of a block
    assert 0 < len(load_log(cut)["episodes"][0]["t"]) < 100


def test_recorded_numbers_are_exact(tmp_path):
    x = np.random.default_rng(0).normal(scale=300, size=(50, 3)).astype(np.float32)
    rec = Recorder(tmp_path, {"vehicle": "test"})
    for k, pos in enumerate(x):
        rec.add({**_frame(k / 30), "pos": pos.tolist()}, force=True)
    rec.close()
    pos = load_log(rec.path)["episodes"][0]["pos"]
    assert np.array_equal(np.array(pos, np.float32), x)


def test_maps_and_aircraft_are_kept_once(tmp_path):
    """Each version once, by its whole content; old files with all of it inside still load."""
    world = {"name": "hill", "title": "Hill", "gates": [], "trees": True, "obstacles": [1]}
    info = {"name": "test", "title": "Test", "visual": {"span": 1.5}}

    def flight(world):
        rec = Recorder(tmp_path, {"vehicle": "test", "world": world, "info": info})
        rec.add(_frame(0.123456789))
        rec.close()
        return rec.path

    a, b, c = flight(world), flight(dict(world)), flight(world | {"trees": False})
    maps, aircraft = (sorted((tmp_path / d).iterdir()) for d in ("maps", "aircraft"))
    assert len(maps) == 2 and len(aircraft) == 1  # scenery counts, too
    assert read_meta(a)["world"] == read_meta(b)["world"] != read_meta(c)["world"]
    assert load_log(a)["meta"]["world"].items() >= world.items()
    assert load_log(c)["meta"]["world"]["trees"] is False
    assert load_log(a)["meta"]["info"]["visual"] == {"span": 1.5}
    assert RunStore(tmp_path).recordings()[0]["title"] == "Test"
    # A file of format 1 has everything inside.
    old = tmp_path / "flight-old.jsonl"
    meta = {"vehicle": "test", "world": world, "info": info, "format": 1}
    old.write_text(json.dumps({"meta": meta}) + "\n" + json.dumps(_frame(1.0)) + "\n")
    assert load_log(old)["meta"] == meta
    assert {e["name"] for e in RunStore(tmp_path).recordings()} == {
        p.name for p in (a, b, c, old)
    }  # fmt: skip
    # What no flight needs goes, but not what was used a moment ago.
    c.unlink()
    (tmp_path / "maps" / "mine.json.gz").write_bytes(b"not ours")
    assert tidy(tmp_path) == 0
    assert tidy(tmp_path, age=0) == 1
    assert load_log(a)["meta"]["world"]["trees"] is True
    unreadable = tmp_path / "flight-bad.jsonl.gz"
    unreadable.write_bytes(b"?")
    a.unlink(), b.unlink()
    assert tidy(tmp_path, age=0) == 0  # it can't be known what that one needs
    unreadable.unlink()
    assert tidy(tmp_path, age=0) == 2 and (tmp_path / "maps" / "mine.json.gz").exists()


def test_a_flight_without_its_folders_still_shows_its_track(tmp_path):
    meta = {"vehicle": "test", "world": {"name": "hill", "title": "Hill", "gates": []}}
    rec = Recorder(tmp_path, meta)
    rec.add(_frame(0.5))
    rec.close()
    for p in (tmp_path / "maps").iterdir():
        p.unlink()
    log = load_log(rec.path)
    assert log["meta"]["world"]["title"] == "Hill" and len(log["episodes"][0]["t"]) == 1


def test_batch_npz_roundtrip(tmp_path):
    t = np.linspace(0, 1, 50)
    pos = np.random.default_rng(2).normal(size=(3, 50, 3))
    path = tmp_path / "eval.npz"
    write_batch(path, t, pos, meta={"policy": "pid"})
    log = load_log(path, max_points=25)
    assert log["meta"]["policy"] == "pid"
    assert len(log["episodes"]) == 3
    assert len(log["episodes"][0]["t"]) == 25
    assert [e["name"] for e in list_logs(tmp_path)] == ["eval.npz"]


# ------------------------------------------------------------ live session
class FakeSource:
    """Point mass that moves north at a speed proportional to the throttle."""

    info = VehicleInfo(name="fake", kind="fixed_wing", title="Fake", visual={"type": "fixed_wing"})

    def __init__(self, *_):
        self.t, self.n, self.last_control = 0.0, 0.0, None

    def warmup(self):
        pass

    def reset(self, spawn="air"):
        self.spawn = spawn
        self.t, self.n = 0.0, 0.0
        return self._frame({})

    def step(self, control: ControlFrame, dt):
        self.last_control = control
        self.t += dt
        self.n += 20.0 * control.sticks[3] * dt
        return self._frame(control.model_dump())

    def _frame(self, controls):
        return {**_frame(self.t, self.n), "controls": controls}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _session(tmp_path, clock=None):
    s = LiveSession(
        "fake",
        "air",
        frame_hz=50,
        log_dir=tmp_path,
        source_factory=FakeSource,
        clock=clock or Clock(),
    )
    s.select("fake")
    return s


def _frames(msgs):
    return [m for m in msgs if m["type"] == "frame"]


def test_session_holds_until_controls_then_failsafe(tmp_path):
    clock = Clock()
    s = _session(tmp_path, clock)
    src = s.source
    # No controller yet: frozen in place, nothing recorded.
    for _ in range(5):
        (f,) = _frames(s.tick())
    assert f["hold"] and f["t"] == 0.0 and s.recorder.n_frames == 0

    s.handle({"type": "controls", "sticks": [0.3, -0.2, 0.1, 0.8], "mode": 0, "aux": [0, 0, 1, 0]})
    (f,) = _frames(s.tick())
    assert not f["hold"] and not f["failsafe"] and f["t"] > 0
    assert src.last_control.sticks == [0.3, -0.2, 0.1, 0.8]

    # Short dropout: RC failsafe -> neutral sticks, wings-level mode, throttle cut, still flying.
    clock.now += 0.5 * (FAILSAFE_TIMEOUT + HOLD_TIMEOUT)
    t_before = f["t"]
    (f,) = _frames(s.tick())
    assert f["failsafe"] and not f["hold"] and f["t"] > t_before
    assert src.last_control.sticks == [0.0, 0.0, 0.0, 0.0] and src.last_control.mode == 1
    assert src.last_control.aux[2] == 1  # arm state kept

    # Long silence: frozen again.
    clock.now += HOLD_TIMEOUT
    t_frozen = _frames(s.tick())[0]["t"]
    assert _frames(s.tick())[0]["t"] == t_frozen and _frames(s.tick())[0]["hold"]

    # Controls come back: resumes.
    s.handle({"type": "controls", "sticks": [0, 0, 0, 0.5]})
    assert _frames(s.tick())[0]["t"] > t_frozen


def test_session_reset_pause_and_recording(tmp_path):
    clock = Clock()
    s = _session(tmp_path, clock)
    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    for _ in range(20):
        s.tick()
    first_log = s.recorder.path
    s.handle({"type": "reset", "spawn": "runway"})
    msgs = s.tick()
    events = [m["msg"] for m in msgs if m["type"] == "event"]
    assert any(e.startswith("saved") for e in events) and "reset fake (runway)" in events
    assert _frames(msgs)[0]["t"] < 0.05 and s.spawn == "runway"
    assert first_log.exists() and load_log(first_log)["episodes"][0]["t"]

    s.handle({"type": "pause", "value": True})
    t0 = _frames(s.tick())[0]["t"]
    assert _frames(s.tick())[0]["t"] == t0 and _frames(s.tick())[0]["paused"]
    s.handle({"type": "pause", "value": False})
    assert _frames(s.tick())[0]["t"] > t0

    # Turning recording off closes the log; near-empty logs are discarded.
    s.handle({"type": "record", "value": False})
    assert s.recorder is None
    s.close()


# ------------------------------------------------------------- cards of the aircraft
def test_cards_are_kept_until_an_aircraft_changes(tmp_path, monkeypatch):
    from aircraftsim.aircraft import cards
    from aircraftsim.hangar import spec

    made = []

    def describe(e):
        made.append(e.name)
        return {"name": e.name}

    monkeypatch.setattr(spec, "names", lambda: ["a", "b", "c"])
    monkeypatch.setattr(spec, "folder", lambda n: tmp_path / n)
    version = {"a": 1, "b": 1, "c": 1}
    monkeypatch.setattr(spec, "version", lambda n: (version[n],))

    def lookup(name):
        if name == "c":
            made.append("c")
            raise ValueError("unfinished")
        return type("E", (), {"name": name})

    monkeypatch.setattr(cards, "lookup", lookup)
    file = tmp_path / "cards.json"
    try:
        cards.keep(file)
        assert cards.all_of(describe) == [{"name": "a"}, {"name": "b"}]
        cards.keep(file)  # the next start of the program
        assert len(cards.all_of(describe)) == 2 and made == ["a", "b", "c"]
        version["b"] = 2
        cards.all_of(describe)
        assert made == ["a", "b", "c", "b"]
        file.write_text("damaged")
        cards.keep(file)
        assert len(cards.all_of(describe)) == 2 and len(made) == 7
    finally:
        cards.keep(None)


# --------------------------------------------------------- loading an aircraft
class SlowSource(FakeSource):
    """Compiles in two steps, each as long as the test wants."""

    gates: dict = {}

    def __init__(self, name, *_):
        super().__init__()
        self.info = FakeSource.info.model_copy(update={"name": name})
        self.name, self.steps = name, 0
        if name == "broken":
            raise ValueError("no wing")

    def reset(self, spawn="air", start=None):
        return super().reset(spawn)

    def warmup_steps(self):
        gate = self.gates.setdefault(self.name, threading.Event())
        for _ in range(2):
            yield lambda: gate.wait(5)
            self.steps += 1


def _until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.005)


def test_loading_blocks_nothing_and_the_last_choice_wins(tmp_path):
    SlowSource.gates = {"first": threading.Event()}
    SlowSource.gates["first"].set()
    s = LiveSession("first", "air", log_dir=tmp_path, source_factory=SlowSource, clock=Clock())
    assert s.hello()["info"] is None and s.tick() == []  # the page is there before any aircraft
    s.handle({"type": "reset"})
    s.choose("first")
    _until(lambda: s.last_frame)
    s.tick()

    s.handle({"type": "vehicle", "name": "slow", "spawn": "air"})
    assert s.loading == "slow" and s.vehicle_name == "first"
    assert s.tick()[0] == {"type": "loading", "name": "slow"}
    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    assert _frames(s.tick())[0]["t"] > 0  # the one before still flies
    s.handle({"type": "world", "name": "gates"})  # and the map can be changed
    hello = [m for m in s.tick() if m["type"] == "hello"][-1]  # "first" sent one, too
    assert hello["world"]["name"] == "gates" and hello["loading"] == "slow"
    assert hello["current"] == "first"

    s.handle({"type": "vehicle", "name": "quick"})
    SlowSource.gates.setdefault("quick", threading.Event()).set()
    _until(lambda: s.vehicle_name == "quick")
    assert s.loading is None
    SlowSource.gates["slow"].set()  # too late: given up before its second step
    _until(lambda: not any(t.name == "load slow" for t in threading.enumerate()))
    assert s.vehicle_name == "quick" and "slow" not in s._sources

    s.handle({"type": "vehicle", "name": "broken"})
    msgs = []
    _until(lambda: msgs.extend(s.tick()) or any(m.get("failed") for m in msgs))
    hello = next(m for m in msgs if m.get("failed"))
    assert (hello["failed"], hello["reason"], hello["current"]) == ("broken", "no wing", "quick")
    s.close()


def test_a_flight_ends_three_seconds_after_a_crash(tmp_path):
    clock = Clock()
    s = _session(tmp_path, clock)
    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    for _ in range(10):
        s.tick()
    log = s.recorder.path
    hit = {"kind": "crash", "t": 0.22, "msg": "CRASH: nose hit a tree"}
    s.obstacle_detector.update = lambda *_: [hit]
    f = _frames(s.tick())[0]
    assert f["end"] == {"left": 3.0, "over": False} and s.recorder is not None
    dt, last = 1 / s.frame_hz, f
    for _ in range(round(3 * s.frame_hz) + 3):
        clock.now += dt
        s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
        last = _frames(s.tick())[0]
    assert last["end"] == {"left": 0.0, "over": True} and s.recorder is None
    assert last["t"] == pytest.approx(f["t"] + 3, abs=1e-3) and not last["hold"]
    clock.now += 10  # nobody sends controls: it just stands still
    still = _frames(s.tick())[0]
    assert still["t"] == last["t"] and not still["hold"] and not still["failsafe"]
    s.handle({"type": "record", "value": False})
    s.handle({"type": "record", "value": True})
    assert s.recorder is None  # nothing new before the next reset
    ep = load_log(log)["episodes"][0]
    assert ep["crash"]["t"] == pytest.approx(f["t"], abs=1e-3)
    assert ep["t"][-1] == pytest.approx(last["t"], abs=1e-3)
    assert ep["crash"]["msg"] == "CRASH: nose hit a tree" and ep["crash"]["pos"] == pytest.approx(
        f["pos"]
    )
    (entry,) = RunStore(tmp_path).recordings()
    assert (entry["result"], entry["crash"]) == ("crashed", "nose hit a tree")
    s.handle({"type": "reset"})
    assert s.recorder is not None and s.last_frame["end"] is None
    s.handle({"type": "controls", "sticks": [0, 0, 0, 1.0]})
    assert _frames(s.tick())[0]["t"] > 0
    s.close()


# ----------------------------------------------------------------- server
def test_websocket_and_log_api(tmp_path):
    session = LiveSession("fake", "air", frame_hz=60, log_dir=tmp_path, source_factory=FakeSource)
    session.select("fake")
    app = create_app(session, log_dir=tmp_path)
    with TestClient(app) as client:
        html = client.get("/").text  # every file under a version, so no old copy fits
        urls = re.findall(r"/static/[^\"]+", html)
        assert urls and all(re.match(r"/static/v[0-9a-f]{10}/", u) for u in urls)
        assert all(client.get(u).status_code == 200 for u in urls)
        assert client.get("/static/v0123456789/../server.py").status_code == 404
        script = client.get("/static/js/app.js")  # never served stale after an update
        assert script.status_code == 200 and script.headers["cache-control"] == "no-cache"
        assert client.get("/static/vendor/three/three.module.js").status_code == 200
        assert client.get("/api/status").json()["live"] is True

        with client.websocket_connect("/ws/live") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello" and hello["current"] == "fake"
            frame = next(m for m in iter(ws.receive_json, None) if m["type"] == "frame")
            assert frame["hold"]

            for k in range(30):  # ~0.5 s of stick input at 60 Hz
                ws.send_text(json.dumps({"type": "controls", "sticks": [0, 0, 0, 1.0], "seq": k}))
                m = ws.receive_json()
            for _ in range(10):
                ws.send_text(json.dumps({"type": "controls", "sticks": [0, 0, 0, 1.0]}))
                m = ws.receive_json()
                if m["type"] == "frame" and not m["hold"]:
                    break
            assert m["type"] == "frame" and not m["hold"] and m["pos"][0] > 0
            ws.send_text("not json")  # ignored, connection stays up
            ws.send_text(json.dumps({"type": "reset", "spawn": "runway"}))
            for _ in range(200):
                m = ws.receive_json()
                if m["type"] == "event" and m["msg"].startswith("saved"):
                    break
            saved = m["log_name"]

        logs = client.get("/api/logs").json()
        assert saved in [e["name"] for e in logs]
        data = client.get(f"/api/logs/{saved}").json()
        assert data["meta"]["vehicle"] == "fake" and data["episodes"][0]["t"]
        assert client.get("/api/logs/..%2F..%2Fpyproject.toml").status_code == 404
        assert client.get("/api/logs/missing.jsonl").status_code == 404


def test_view_only_server(tmp_path):
    with TestClient(create_app(None, log_dir=tmp_path)) as client:
        assert client.get("/api/status").json()["live"] is False
        with client.websocket_connect("/ws/live") as ws:
            hello = ws.receive_json()
            assert hello["info"] is None and len(hello["worlds"]) > 1  # maps for the Analyze page


def test_quit_asks_when_something_is_computed(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from aircraftsim.hangar.jobs import Jobs
    from aircraftsim.viz.server import create_app

    app, head, stopped = create_app(None, tmp_path), {"X-AircraftSim": "1"}, []
    client = TestClient(app)
    assert client.post("/api/quit", headers=head).status_code == 409  # not started by the CLI
    app.state.stop = lambda: stopped.append(1)
    assert client.post("/api/quit").status_code == 403  # another site
    monkeypatch.setattr(Jobs, "running", lambda self: ["mini"])
    r = client.post("/api/quit", headers=head).json()
    assert r == {"closing": False, "running": ["mini"]} and not stopped
    assert client.post("/api/quit?sure=true", headers=head).json()["closing"] and stopped
