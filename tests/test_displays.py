"""Displays of block diagrams: the board in flight, what is recorded, what is saved
(docs/concepts/block-diagrams.md, "Displays")."""

import gzip
import json

import numpy as np
import pytest

from aircraftsim.aircraft import lookup
from aircraftsim.app.live import LiveSession
from aircraftsim.control import diagram, program
from aircraftsim.hangar import setups, spec
from aircraftsim.hangar.build import same_aircraft
from aircraftsim.hangar.spec import Board, Setup
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame
from aircraftsim.viz.recorder import Recorder, load_log, load_signals, read_flight
from aircraftsim.viz.runs import _log_end


@pytest.fixture(autouse=True)
def folders(tmp_path):
    before = spec.root(), program.root()
    spec.set_root(tmp_path / "hangar")
    program.set_root(tmp_path / "controllers")
    yield tmp_path
    spec.set_root(before[0])
    program.set_root(before[1])


def show(ident, at, title="", **sets):
    return {"id": ident, "type": "display", "title": title, "at": [900, at], "set": sets,
            "values": {}}  # fmt: skip


def with_displays(d, *shown):
    """shown: (display, block, output) on a diagram."""
    d = json.loads(json.dumps(d))
    for block, *line in shown:
        d["blocks"].append(block)
        if line:
            d["lines"].append([*line, block["id"], "x"])
    return d


def quad(**sets):
    d = diagram.read("example/quad_rates")
    rate = next(b["id"] for b in d["blocks"] if b["type"] == "imu")
    volts = {"id": "volt", "type": "battery", "at": [0, 900], "set": {}, "values": {}}
    d["blocks"].append(volts)
    return with_displays(
        d,
        (show("d_rates", 300, "Rates", unit="rad/s", decimals=3, names="p, q, r", **sets), rate,
         "gyro"),
        (show("d_volt", 100, "Battery", rate=1000), "volt", "voltage"),
        (show("d_open", 500),),
    )  # fmt: skip


def source(ident, name="quad_x250"):
    src = FDMSource(lookup(name))
    src.reset(spawn="air")
    src.set_book(setups.Book([Setup(id="s0", title="x", diagram=ident)], "s0"))
    return src


def test_what_the_board_gets():
    d = diagram.checked(quad(rate=60))
    diagram.write("own/q", d)
    src = source("own/q")
    code = src.code
    assert [x["block"] for x in code.displays] == ["d_volt", "d_rates", "d_open"]  # as drawn
    volt, rates, open_ = code.displays
    assert (rates["title"], rates["unit"], rates["decimals"], rates["n"]) == (
        "Rates", "rad/s", 3, 3)  # fmt: skip
    assert rates["names"] == ["p", "q", "r"] and rates["rate"] == 60
    assert volt["n"] == 1 and volt["rate"] == d["rate"] and volt["decimals"] == 2  # at most
    assert open_["n"] == 0
    f = src.step(ControlFrame(sticks=[0.3, 0, 0, 0.5]), 1 / 60)
    s = f["code"]["show"]
    assert f["code"]["state"] == "on" and len(s["d_rates"]) == 3 and s["d_open"] is None
    assert 10 < s["d_volt"][0] < 18
    # Every physics step of the frame, the last one as in the frame.
    t, (x, v) = src.signals([rates, volt])
    assert len(t) == src.n_sub and x.shape == (src.n_sub, 3) and v.shape == (src.n_sub, 1)
    np.testing.assert_allclose(x[-1], s["d_rates"], rtol=1e-4)
    np.testing.assert_allclose(np.diff(t), src.dt, rtol=1e-3)
    assert len({tuple(r) for r in x}) > 1
    code.fail("test")  # the built-in controller flies
    f = src.step(ControlFrame(sticks=[0, 0, 0, 0.5]), 1 / 60)
    assert f["code"]["show"] == {"d_volt": None, "d_rates": None, "d_open": None}
    assert src.signals([rates]) is None
    src.close()


def test_settings_never_compile_again():
    a, b = quad(), quad(rate=200)
    b["blocks"][-3]["set"]["decimals"] = 0
    b["blocks"][-2]["title"] = "Volts"
    a, b = diagram.checked(a), diagram.checked(b)
    assert diagram.form(a) == diagram.form(b)
    diagram.write("own/q", a)
    src = source("own/q")
    src.step(ControlFrame(sticks=[0, 0, 0, 0.5]), 1 / 60)
    plan, size = src.code.jax.plan, src._closed._cached._cache_size()
    diagram.write("own/q", b)
    src.set_book(src.book)
    src.step(ControlFrame(sticks=[0, 0, 0, 0.5]), 1 / 60)
    assert src.code.on and src.code.jax.plan is plan
    assert src._closed._cached._cache_size() == size
    assert src.code.displays[1]["decimals"] == 0 and src.code.displays[1]["rate"] == 200
    src.close()


def test_displays_beside_programs_outside(folders):
    """With a program of its own in the diagram the frame is computed in pieces."""
    d = diagram.ready("ready/code", "example/hold_height.py")
    port = next(x for x in d["lines"] if x[3] == "velocity.ned")[1]
    d = with_displays(d, (show("d", 0, rate=480), "aircraft", port))
    diagram.write("own/q", diagram.checked(d))
    src = source("own/q")
    assert src.code.error is None, src.code.error
    for _ in range(3):
        f = src.step(ControlFrame(sticks=[0.3, 0, 0, 0.5]), 1 / 60)
    assert src.code.error is None
    t, (x,) = src.signals(src.code.displays)
    assert x.shape == (src.n_sub, 3) and len(t) == src.n_sub
    np.testing.assert_allclose(x[-1], f["code"]["show"]["d"], rtol=1e-4)
    src.close()


def test_limits():
    d = diagram.read("example/quad_rates")
    gyro = next(b["id"] for b in d["blocks"] if b["type"] == "imu")
    many = with_displays(d, *[(show(f"d{i}", i), gyro, "gyro") for i in range(22)])
    built = diagram.build(diagram.checked(many), diagram.Aircraft(
        ["motor_1", "motor_2", "motor_3", "motor_4"], 480.0))  # fmt: skip
    assert "66 values, at most 64" in built.problems[0]["text"]


@pytest.mark.parametrize("rate", [1, 30, 60, 240])
def test_the_log_has_the_rate_that_was_asked_for(tmp_path, rate):
    rec = Recorder(tmp_path, {"vehicle": "x", "t0": 1.0})
    d = {"block": "g", "title": "G", "unit": "m", "names": ["a", "b"], "rate": rate, "n": 2}
    frames, dt = 180, 1 / 480
    for k in range(frames):
        t = 1.0 + (8 * k + np.arange(8)) * dt
        rec.signals([d] if k < 120 else [], t, [np.stack([np.sin(t), t], 1)])
        rec.add({"t": 1.0 + (k + 1) / 60, "pos": [0, 0, 0], "crash": None})
    rec.close()
    s = load_signals(rec.path)["g"]
    assert len(s["t"]) == 2 * rate and s["x"].shape == (2 * rate, 2)  # switched off after 2 s
    np.testing.assert_allclose(s["t"], np.arange(2 * rate) / rate, atol=dt)
    np.testing.assert_allclose(s["x"][:, 1], s["t"] + 1, atol=1e-4)
    assert (s["title"], s["unit"], s["names"], s["rate"]) == ("G", "m", ["a", "b"], rate)
    # Everything else reads the file as before.
    assert len(load_log(rec.path)["episodes"][0]["t"]) >= 80
    assert _log_end(rec.path, 0)["duration"] == pytest.approx(4.0, abs=0.05)


def test_a_display_that_changes_its_size(tmp_path):
    rec = Recorder(tmp_path, {"vehicle": "x"})
    d = {"block": "g", "title": "G", "unit": "", "names": [], "rate": 60, "n": 1}
    for k in range(20):
        n = 1 if k < 10 else 3
        rec.signals([d | {"n": n}], [k / 60], [np.ones((1, n))])
    rec.close()
    s = load_signals(rec.path)
    assert s["g"]["x"].shape == (10, 1) and s["g#2"]["x"].shape == (10, 3)
    # The end is found behind any amount of such lines, and there is none without frames.
    more = b'{"t":5.0,"pos":[0,0,0]}\n' + b'{"signal":"g","t":[],"x":[]}\n' * 9000
    rec.path.write_bytes(gzip.compress(read_flight(rec.path) + more))
    assert _log_end(rec.path, 1)["duration"] == 5.0


def test_a_flight_records_what_has_a_curve(folders):
    """Through the live session: saved per aircraft and setup, and it flies on."""
    name = spec.duplicate("quad_x250", "Mine", set()).name
    diagram.write("own/q", diagram.checked(quad(rate=240)))
    book = setups.of(name)
    book.setups = [Setup(id="a", title="A", diagram="own/q"),
                   Setup(id="b", title="B", diagram="own/q")]  # fmt: skip
    setups.save(name, setups.Book(book.setups, "a"))
    session = LiveSession(name, spawn="air", log_dir=folders / "logs", clock=lambda: 0.0)
    session.select(name, "air")
    try:
        hello = session.hello()
        assert [d["block"] for d in hello["displays"]] == ["d_volt", "d_rates", "d_open"]
        assert "at" not in hello["displays"][0] and hello["board"] == {"order": [], "plots": []}
        session.handle({"type": "controls", "sticks": [0, 0, 0, 0.5], "code": True})
        ticks = lambda n: [session.tick() for _ in range(n)]
        ticks(30)
        same, size = same_aircraft(name), session.source._closed._cached._cache_size()
        book = setups.of(name)
        book.setups[0].board = Board(order=["d_rates", "d_volt"], plots=["d_rates", "gone"])
        setups.save(name, book)
        session.refresh_setups(name)
        session.handle({"type": "controls", "sticks": [0, 0, 0, 0.5], "code": True})
        ticks(60)
        t = session.last_frame["t"]
        assert t == pytest.approx(1.5, abs=0.02)  # no new start
        assert same_aircraft(name) == same
        assert session.source._closed._cached._cache_size() == size
        assert session.hello()["board"]["plots"] == ["d_rates", "gone"]
        path = session.recorder.path
        session.handle({"type": "record", "value": False})
        ticks(5)  # nothing to write to: it must not fail
        s = load_signals(path)
        assert list(s) == ["d_rates"] and len(s["d_rates"]["t"]) == pytest.approx(240, abs=3)
        assert s["d_rates"]["t"][0] == pytest.approx(0.5, abs=0.02)
        session.fly_setup("b")  # the same diagram, arranged differently
        assert session.setups_now()["board"] == {"order": [], "plots": []}
        assert setups.of(name).setups[0].board.order == ["d_rates", "d_volt"]
    finally:
        session.close()
