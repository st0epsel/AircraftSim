"""Flight code: channels, the three command levels, Python and C++ programs, limits, the live
session. See docs/concepts/signal-channels.md."""

from __future__ import annotations

import json
import math
import re
import shutil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fastapi.testclient import TestClient
from jax.test_util import check_grads

from aircraftsim.aircraft import REGISTRY, lookup, quad_x250
from aircraftsim.app.live import LiveSession
from aircraftsim.control import program
from aircraftsim.control.channels import FIELDS, N_FRAME, N_IN, N_OUT, SLICES, unpack
from aircraftsim.control.export import network_header
from aircraftsim.control.loop import (
    JaxController,
    Sensed,
    commanded_step,
    observe,
    padded,
    rollout,
)
from aircraftsim.control.program import EXAMPLES, CodeError, Process
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import step
from aircraftsim.hangar import setups
from aircraftsim.sim.maps import WORLDS
from aircraftsim.sim.surroundings import Surroundings
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame
from aircraftsim.viz.server import create_app

needs_cpp = pytest.mark.skipif(not shutil.which("g++"), reason="no C++ compiler")
ENV = Environment.make()
KEY = jax.random.PRNGKey(0)
DT = 1 / 480


@pytest.fixture(autouse=True)
def folder(tmp_path):
    before = program.root()
    program.set_root(tmp_path / "controllers")
    (tmp_path / "controllers").mkdir()
    yield tmp_path / "controllers"
    program.set_root(before)


@pytest.fixture(scope="module")
def quad():
    return FDMSource(lookup("quad_x250_acro"))


def write(folder, name, text):
    (folder / name).write_text(text)
    return f"own/{name}"


def vector(**values):
    v = np.zeros(N_IN, np.float32)
    for key, value in values.items():
        channel, field = key.split("_", 1)
        v[SLICES[channel][field]] = value
    return v


# ------------------------------------------------------------------------------ channels
def test_layout_and_what_the_channels_say():
    assert sum(sum(f.values()) for f in FIELDS.values()) == N_IN
    v = quad_x250.build()
    s = v.hover_state(12.0, heading=0.5)
    cmd = Command.make(roll=0.1, pitch=0.2, yaw=0.3, throttle=0.4, mode=1.0, brake=0.5, flaps=0.6)
    frame = jnp.arange(N_FRAME, dtype=jnp.float32)
    x = unpack(observe(s, Sensed.at_rest(s, ENV), cmd, ENV, 0.01, frame))
    said = [round(float(a), 3) for a in jnp.concatenate([jnp.atleast_1d(a) for a in x.rc])]
    assert said == [0.1, 0.2, 0.3, 0.4, 1.0, 1.0, 0.6, 0.5, 0.0, *[0.0] * 6]
    assert np.allclose(x.imu.accel, [0, 0, -9.80665]) and float(x.time.dt) == pytest.approx(0.01)
    assert np.allclose(x.attitude.euler, [0, 0, 0.5], atol=1e-6)
    assert np.allclose([*x.position.ned, x.position.height], [0, 0, -12, 12])
    assert float(x.course.active) == 0.0 and float(x.obstacles.direction[2]) == N_FRAME - 1


def test_accelerometer_in_free_fall_and_under_thrust():
    v = quad_x250.build()
    s = v.hover_state(50.0)
    off, full = padded(jnp.zeros(4)), padded(jnp.ones(4))
    for u, expected in ((off, 0.0), (full, -3.5 * 9.80665)):
        s1 = s
        for _ in range(150):  # until the motors have followed
            s1, felt, _ = commanded_step(v, ENV, s1, Command.make(), u, "actuators", KEY, DT)
        drag = 0.5 * 1.22 * 0.025 * float(s1.rb.vel[2]) ** 2 / 0.6
        drag *= -np.sign(float(s1.rb.vel[2]))
        assert float(felt.accel[2]) == pytest.approx(expected + drag, abs=0.25)


# -------------------------------------------------------------------------------- levels
def test_sticks_level_is_the_built_in_controller():
    v = quad_x250.build()
    s = v.hover_state(10.0)
    cmd = Command.make(roll=0.3, throttle=0.4, mode=1.0)
    u = padded(jnp.array([0.3, 0.0, 0.0, 0.4, 1.0]))
    a, _ = step(v, ENV, s, cmd, KEY, DT)
    b, _, _ = commanded_step(v, ENV, s, Command.make(), u, "sticks", KEY, DT)
    assert all(
        np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_torque_signs_and_size_on_the_quad(axis):
    """Like ArduPilot's mixer: roll moves the thrusts by half of the largest one."""
    v = quad_x250.build()
    u = jnp.zeros(N_OUT).at[axis].set(0.4).at[3].set(0.5)
    w = v.from_torque(u, Command.make())
    share = np.asarray(w / v.w_max) ** 2
    assert share.mean() == pytest.approx(0.5, abs=1e-3)
    assert np.allclose(np.abs(share - 0.5), 0.2, atol=2e-3)
    wrench = np.asarray(v.allocation() @ (v.k_thrust * w**2))
    assert wrench[1 + axis] > 0 and np.allclose(np.delete(wrench[1:], axis), 0, atol=1e-3)


def test_torque_stays_within_the_range_of_the_rotors():
    v = quad_x250.build()
    for thr in (0.05, 0.95):
        u = jnp.zeros(N_OUT).at[0].set(0.6).at[3].set(thr)
        share = np.asarray(v.from_torque(u, Command.make()) / v.w_max) ** 2
        assert share.min() >= 0.03 and share.max() <= 1.001
        assert share.max() - share.min() == pytest.approx(0.6, abs=0.03)  # the torque is kept
    assert np.all(np.asarray(v.from_torque(u, Command.make(arm=0.0))) == 0)


def test_levels_on_an_aeroplane():
    v = REGISTRY["aerosonde"].build()  # the model in Python; ``Airframe``: test_airframe.py
    cmd = Command.make(trim=(0.0, 0.1, 0.0))
    u = jnp.zeros(N_OUT).at[:4].set(jnp.array([0.3, 0.2, -0.1, 0.6]))
    sticks = Command(sticks=u[:4], mode=jnp.zeros(()), trim=cmd.trim, aux=cmd.aux)
    s = v.make_state(quad_x250.build().hover_state(100.0).rb)
    manual = v.controller(s, sticks, DT)[0]
    assert np.allclose(v.from_torque(u, cmd), manual, atol=2e-3)  # as the sticks in manual mode
    n = v.act_min.shape[0]
    ends = np.asarray(v.from_actuators(jnp.ones(N_OUT), cmd))
    assert np.allclose(ends[:n], v.act_max, atol=0.02) and ends[n] == pytest.approx(1, abs=0.01)
    ends = np.asarray(v.from_actuators(-jnp.ones(N_OUT), cmd))
    assert np.allclose(ends[:n], v.act_min, atol=0.02) and ends[n] == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("level", ["torque", "actuators"])
def test_gradients_and_vmap(level, x64):
    v = quad_x250.build()
    s = v.hover_state(10.0)
    u0 = jnp.array([0.05, -0.1, 0.1, 0.4]) if level == "torque" else jnp.full(4, 0.55)

    def end(u):
        s1 = s
        for _ in range(3):
            s1, felt, _ = commanded_step(v, ENV, s1, Command.make(), padded(u), level, KEY, 0.005)
        return jnp.sum(s1.rb.omega**2) + s1.rb.vel[2] + jnp.sum(felt.accel**2)

    check_grads(end, (u0,), order=1, modes=["rev"], eps=1e-5, rtol=1e-4)
    many = jax.vmap(end)(jnp.stack([u0, 2 * u0, 0 * u0, -u0]))
    assert many.shape == (4,) and np.isfinite(many).all()
    grads = jax.vmap(jax.grad(end))(jnp.stack([0 * u0, u0 + 5, u0 - 5]))  # far out of range
    assert np.isfinite(grads).all()


# ------------------------------------------------------------------------- the JAX kind
class Damp(JaxController):
    gain: jax.Array
    level = "torque"
    rate = 160.0
    debug = ("p",)

    def init(self):
        return jnp.zeros(())

    def __call__(self, memory, inputs, dt):
        p, q, r = inputs.imu.gyro
        u = jnp.stack([-self.gain * p, -self.gain * q, -self.gain * r, inputs.rc.throttle])
        return memory + 1, u, (p,)


def test_rollout_holds_between_updates_and_has_gradients(x64):
    v = quad_x250.build()
    s = v.hover_state(10.0)
    s = eqx.tree_at(lambda s: s.rb.omega, s, jnp.array([1.0, 0.0, 0.0]))
    cmd = Command.make(throttle=0.285)

    def spin(gain):
        (end, calls), (x, u) = rollout(v, ENV, s, Damp(gain), cmd, KEY, DT, 48)
        return jnp.sum(end.rb.omega[:2] ** 2), (calls, x, u)

    left, (calls, x, u) = spin(jnp.asarray(0.05))
    assert float(calls) == 16 and x.shape == (48, N_IN)  # 160 Hz: every third step
    held = np.asarray(u[:, 0]).reshape(16, 3)
    assert np.array_equal(held[:, 0], held[:, 2]) and len(np.unique(held[:, 0])) == 16
    assert float(left) < 0.5
    check_grads(lambda g: spin(g)[0], (jnp.asarray(0.05),), order=1, modes=["rev"], rtol=1e-3)
    assert float(jax.grad(lambda g: spin(g)[0])(jnp.asarray(0.05))) < 0  # more damping, less spin


def test_the_same_jax_controller_live_and_in_training(folder, quad):
    ident = write(folder, "damp.py", '''
import jax.numpy as jnp
from aircraftsim.control.loop import JaxController

class Damp(JaxController):
    level = "torque"
    rate = 480.0
    debug = ("p",)
    def __call__(self, memory, inputs, dt):
        g = inputs.imu.gyro
        roll = 0.02 * inputs.rc.roll - 0.05 * g[0]
        u = jnp.stack([roll, -0.05 * g[1], -0.05 * g[2], inputs.rc.throttle])
        return memory, u, (g[0],)

controller = Damp()
''')  # fmt: skip
    assert program.kind_of(folder / "damp.py") == "jax"
    quad.set_code(ident)
    quad.reset("air")
    start = quad.state
    for _ in range(6):
        f = quad.step(ControlFrame(sticks=[0.5, 0, 0, 0.3]), 1 / 60)
    assert f["code"]["state"] == "on" and f["code"]["debug"]["p"] > 0
    c = program.load_jax(folder / "damp.py")
    cmd = Command.make(roll=0.5, throttle=0.3)
    (end, _), _ = rollout(quad.vehicle, quad.env, start, c, cmd, KEY, quad.dt, 48)
    assert np.allclose(end.rb.pos, f["pos"], atol=1e-4)
    assert np.allclose(end.rb.omega, f["omega"], atol=1e-3)
    quad.set_code(None)


# ------------------------------------------------------------------------------ programs
def run(path, vectors, hz=480.0):
    p = Process(path)
    try:
        p.reset(hz)
        return p, np.array([np.concatenate(p.step(v, 1.0)) for v in vectors])
    finally:
        p.close()


@needs_cpp
def test_the_cpp_example_is_the_python_example():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, N_IN)).astype("f4") * 0.5
    x[:, SLICES["time"]["dt"]], x[:, SLICES["rc"]["throttle"]] = 1 / 480, 0.4
    a, b = (run(EXAMPLES / f"quad_rate.{e}", x) for e in ("py", "cpp"))
    assert np.allclose(a[1], b[1], atol=1e-5) and np.abs(a[1]).max() > 0.1
    assert a[0].debug == b[0].debug == ["roll_error"]
    assert [q["name"] for q in a[0].params] == [q["name"] for q in b[0].params]
    assert b[0].notes == ""  # no warnings


@needs_cpp
def test_every_channel_has_the_same_place_in_cpp(folder):
    """Sent as its own number, every field must come back as that number."""
    fields = [(c, f, n) for c, fs in FIELDS.items() for f, n in fs.items()]
    names = [f"in.{c}.{f}" + (f"[{i}]" if n > 1 else "") for c, f, n in fields for i in range(n)]
    body = "\n".join(f"all[{i}] = {name};" for i, name in enumerate(names))
    text = """#include "flight_code.h"
using namespace flight_code;
class Echo : public Controller {
    int k = 0;
    void reset(const Input &) override { k = 0; }
    void update(const Input &in, Output &out) override {
        float all[COUNT];
        FIELDS
        for (int i = 0; i < 16; i++) { out.actuator(i, k + i < COUNT ? all[k + i] : 0.0f); }
        k += 16;
    }
};
FLIGHT_CODE(Echo, ACTUATORS, 100)
"""
    write(folder, "echo.cpp", text.replace("COUNT", str(N_IN)).replace("FIELDS", body))
    v = np.arange(1, N_IN + 1, dtype=np.float32)
    _, out = run(folder / "echo.cpp", [v] * math.ceil(N_IN / 16))
    assert np.array_equal(out[:, :16].ravel()[:N_IN], v)


def test_rates_parameters_and_reset(folder):
    write(folder, "two.py", '''
from aircraftsim.control import Pub, Sub, node, param
gain = param("gain", 2.0, 0, 10)
n = {"slow": 0, "fast": 0}

@node(rate=100)
def slow(time=Sub("/time"), out=Pub("/debug/slow")):
    n["slow"] += 1
    out.send(n["slow"] + time.dt)

@node(rate=240)
def fast(rc=Sub("/rc"), cmd=Pub("/cmd/sticks"), out=Pub("/debug/fast")):
    n["fast"] += 1
    out.send(n["fast"])
    cmd.send(roll=gain.value * rc.roll)
''')  # fmt: skip
    p = Process(folder / "two.py", {"gain": 3.0, "gone": 1.0})
    try:
        p.reset(480.0)
        assert p.stride(480.0) == 1  # every 5th and every 2nd step
        out = [p.step(vector(rc_roll=0.1), 1.0) for _ in range(20)]
        assert out[-1][1] == pytest.approx([4 + 5 / 480, 10])
        assert out[0][0][0] == pytest.approx(0.3) and out[0][0][3] == 0.0
        assert p.set("gain", 50.0) == 10.0  # within its limits
        p.step(vector(rc_roll=0.1), 1.0)
        assert p.step(vector(rc_roll=0.7), 1.0)[0][0] == pytest.approx(1.0)  # not its turn: held
        p.reset(480.0)  # loaded again, with the changed value
        u, debug = p.step(vector(rc_roll=0.1), 1.0)
        assert debug[1] == 1 and u[0] == pytest.approx(1.0)
    finally:
        p.close()


GOOD = """from aircraftsim.control import Pub, Sub, node
@node(rate=60)
def f(rc=Sub("/rc"), cmd=Pub("/cmd/sticks")):
    %s
"""


@pytest.mark.parametrize("text, message", [
    ("x = (", "SyntaxError"),
    ("import no_such_module", "line 1: ModuleNotFoundError"),
    ("x = 1", "no function with @node"),
    (GOOD.replace("/rc", "/rcc") % "pass", "there is no channel '/rcc'"),
    (GOOD.replace("/cmd/sticks", "/cmd/stick") % "pass", "nothing listens to '/cmd/stick'"),
    (GOOD.replace("/cmd/sticks", "/debug/x") % "pass", "exactly one node"),
    ("exit()", "SystemExit"),
])  # fmt: skip
def test_files_that_cannot_fly_say_why(folder, text, message):
    write(folder, "bad.py", text)
    with pytest.raises(CodeError, match=re.escape(message)):
        Process(folder / "bad.py")


@pytest.mark.parametrize("line, message", [
    ("1 / 0", "line 5: ZeroDivisionError"),
    ("cmd.send(roll=float('nan'))", "/cmd/sticks: roll is nan"),
    ("cmd.send(rol=1)", "has no value 'rol'"),
    ("sum(0 for _ in iter(int, 1))", "no answer within 250 ms"),
    ("import os; os._exit(3)", "exit code 3"),
])  # fmt: skip
def test_errors_in_flight_give_the_controls_back(folder, quad, line, message):
    ident = write(
        folder, "bad.py", GOOD % f"cmd.send(rc.roll, 0, 0, 0.3, 0)\n    if rc.roll > 0: {line}"
    )
    quad.set_code(ident)
    quad.reset("air")
    fine = quad.step(ControlFrame(sticks=[0, 0, 0, 0.3]), 1 / 60)
    assert fine["code"]["state"] == "on"
    f = quad.step(ControlFrame(sticks=[0.2, 0, 0, 0.3]), 1 / 60)
    assert f["code"]["state"] == "failed" and message in f["code"]["msg"]
    f = [quad.step(ControlFrame(sticks=[0.2, 0, 0, 0.3]), 1 / 60) for _ in range(10)][-1]
    assert f["omega"][0] > 0.4 and np.isfinite(f["pos"]).all()  # the pilot flies
    quad.reset("air")  # with a reset it gets another try
    assert quad.step(ControlFrame(), 1 / 60)["code"]["state"] == "on"
    quad.set_code(None)


@needs_cpp
def test_cpp_errors(folder, quad):
    ident = write(folder, "wild.cpp", '''#include "flight_code.h"
using namespace flight_code;
class Wild : public Controller {
    void reset(const Input &) override {}
    void update(const Input &in, Output &out) override {
        volatile int *nowhere = nullptr;
        if (in.rc.roll > 0.0f) { *nowhere = 1; }
        out.torque(0.0f, 0.0f, 0.0f, in.rc.throttle);
    }
};
FLIGHT_CODE(Wild, TORQUE, 400)
''')  # fmt: skip
    quad.set_code(ident)
    quad.reset("air")
    assert quad.step(ControlFrame(sticks=[0, 0, 0, 0.3]), 1 / 60)["code"]["state"] == "on"
    f = quad.step(ControlFrame(sticks=[0.2, 0, 0, 0.3]), 1 / 60)
    assert "the program ended" in f["code"]["msg"] and np.isfinite(f["pos"]).all()
    text = (folder / "wild.cpp").read_text()
    write(folder, "wild.cpp", text.replace("in.rc.roll", "in.rc.rol"))
    quad.reset("air")  # the changed file is compiled again
    assert "doesn't compile" in quad.code.error and "wild.cpp:7" in quad.code.error
    write(folder, "wild.cpp", text.split("FLIGHT_CODE(")[0])
    quad.reset("air")
    assert "FLIGHT_CODE(YourClass" in quad.code.error
    quad.set_code(None)


def test_too_slow_on_average(folder, quad):
    ident = write(folder, "slow.py", GOOD.replace("60", "480") % "x = sum(range(150000))")
    quad.set_code(ident)
    quad.reset("air")
    for _ in range(70):
        f = quad.step(ControlFrame(), 1 / 60)
    assert f["code"]["state"] == "failed" and "too slow" in f["code"]["msg"]
    quad.set_code(None)


def test_takeover_and_repeatable_flights(quad):
    quad.set_code("example/quad_rate.py")

    def fly(code):
        quad.reset("air")
        f = [quad.step(ControlFrame(sticks=[0.1, 0, 0, 0.3], code=c), 1 / 60) for c in code]
        return f

    a, b = fly([True] * 20), fly([True] * 20)
    assert a[-1]["pos"] == b[-1]["pos"] and a[-1]["omega"] == b[-1]["omega"]
    c = fly([True] * 10 + [False] * 10 + [True] * 5)
    assert [x["code"]["state"] for x in (c[9], c[10], c[24])] == ["on", "off", "on"]
    # The code asks for 40 deg/s, the built-in controller for 20 deg/s and a little.
    assert a[-1]["omega"][0] == pytest.approx(math.radians(40), abs=0.05)
    assert c[19]["omega"][0] < 0.6 * a[-1]["omega"][0]
    quad.set_code(None)


# ------------------------------------------------------------------------------ examples
@needs_cpp
def test_angle_example_holds_and_follows(quad):
    quad.set_code("example/quad_angle.cpp")
    quad.reset("air")
    for _ in range(90):
        f = quad.step(ControlFrame(sticks=[0.4, -0.3, 0.2, 0.3]), 1 / 60)
    assert f["code"]["state"] == "on"
    assert np.degrees(f["euler"][:2]) == pytest.approx([18, -13.5], abs=1.5)
    for _ in range(90):
        f = quad.step(ControlFrame(sticks=[0, 0, 0, 0.3]), 1 / 60)
    assert np.degrees(f["euler"][:2]) == pytest.approx([0, 0], abs=1.0)
    quad.set_code(None)


def test_height_example(quad):
    quad.set_code("example/hold_height.py")
    quad.reset("air")
    for _ in range(300):
        f = quad.step(ControlFrame(sticks=[0, 0, 0, 0.5]), 1 / 60)
    assert f["height_agl"] == pytest.approx(10, abs=0.3) and abs(f["vel_ned"][2]) < 0.1
    for _ in range(120):
        f = quad.step(ControlFrame(sticks=[0, 0, 0, 1.0]), 1 / 60)
    assert f["vel_ned"][2] == pytest.approx(-3, abs=0.4)
    quad.set_code(None)


@needs_cpp
@pytest.mark.parametrize("name, cruise", [("aerosonde", 25.0), ("ultra_stick", 0.0)])
def test_wing_example_holds_the_angles(name, cruise):
    src = FDMSource(lookup(name))
    src.set_code("example/wing_hold.cpp", {"cruise": cruise or src.entry.cruise_speed})
    src.reset("air")
    for _ in range(360):
        f = src.step(ControlFrame(sticks=[0.5, 0.2, 0, 0.6]), 1 / 60)
    assert f["code"]["state"] == "on", f["code"]
    assert np.degrees(f["euler"][:2]) == pytest.approx([25, 4], abs=4)
    src.set_code(None)


def test_network_flies_live_and_in_cpp(quad):
    """Trained by tools/train_quad_net.py; the exported C++ file is the same controller."""
    quad.set_code("example/quad_net.py")
    quad.reset("air")
    seen = []
    for k in range(480):  # to the front, then stop
        f = quad.step(ControlFrame(sticks=[0, -0.5 if k < 120 else 0, 0, 0.5]), 1 / 60)
        seen.append(f["pos"])
    assert f["code"]["state"] == "on", f["code"]
    assert f["code"]["debug"]["position_error"] < 0.35
    assert f["pos"][0] == pytest.approx(6.0, abs=0.6) and abs(f["pos"][1]) < 0.4
    assert f["pos"][2] == pytest.approx(-10, abs=0.5)
    if shutil.which("g++"):
        quad.set_code("example/quad_net.cpp")
        quad.reset("air")
        for k in range(480):
            g = quad.step(ControlFrame(sticks=[0, -0.5 if k < 120 else 0, 0, 0.5]), 1 / 60)
        assert g["code"]["state"] == "on" and np.allclose(f["pos"], g["pos"], atol=0.02)
    quad.set_code(None)


def test_export_refuses_broken_weights():
    m = eqx.nn.Linear(2, 3, key=KEY)
    text = network_header([m], "tiny", last="linear")
    assert "N_IN = 2, N_OUT = 3" in text and "tanhf" not in text
    with pytest.raises(ValueError):
        network_header([eqx.tree_at(lambda m: m.bias, m, m.bias * jnp.nan)], "tiny")


# -------------------------------------------------------------------- files, world, live
def test_files_choice_and_copies(folder):
    write(folder, "mine.py", '"""Mine. More text."""\n')
    (folder / "notes.txt").write_text("x")
    found = {f["id"]: f for f in program.files()}
    assert found["own/mine.py"]["text"] == "Mine." and "own/notes.txt" not in found
    assert found["example/quad_rate.cpp"]["kind"] == "cpp"
    assert found["example/quad_net.py"]["kind"] == "jax"
    for bad in ("own/../x.py", "own/none.py", "x/mine.py", "own/", "", "own/settings.json"):
        with pytest.raises(KeyError):
            program.path_of(bad)
    assert program.copy("example/quad_rate.cpp") == "own/quad_rate.cpp"
    assert program.copy("example/quad_rate.cpp") == "own/quad_rate_2.cpp"
    program.copy("example/quad_net.cpp")
    assert (folder / "quad_net.h").is_file()
    # What the first version kept there is still read, once, for the setups.
    old = {"aerosonde": {"file": "own/mine.py", "params": {"own/mine.py": {"kp": 0.3}}}}
    (folder / "settings.json").write_text(json.dumps(old))
    book = setups.of("aerosonde")
    assert book.first.controller == "own/mine.py" and book.first.values == {"kp": 0.3}
    assert [s.kind for s in book.setups] == ["stabilised", "direct", "code"]
    (folder / "settings.json").write_text("{broken")
    assert setups.of("aerosonde").first.kind == "stabilised"


def test_surroundings_against_a_fine_search():
    world = WORLDS["city"]
    s = Surroundings(world)
    rng = np.random.default_rng(1)
    for _ in range(5):
        p = np.array([rng.uniform(-20, 200), rng.uniform(-60, 60), -rng.uniform(2, 60)])
        distance, direction = s.nearest(p)
        if distance == 0:  # inside a building
            assert any(np.isfinite(b.hits(p[None], p[None])).any() for b in world.shapes())
            continue
        assert np.linalg.norm(direction) == pytest.approx(1.0)
        # A step of that length touches, and a slightly shorter one doesn't, whatever the way.
        ways = rng.normal(size=(4000, 3))
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        starts = np.repeat(p[None], len(ways), axis=0)
        ends = starts + 0.999 * distance * ways
        assert not any(np.isfinite(b.hits(starts, ends)).any() for b in world.shapes())
        q = p[None]
        ahead = [b.hits(q, q + 1.001 * distance * direction).min() for b in world.shapes()]
        assert np.isfinite(min(ahead))
    x = unpack(np.concatenate([np.zeros(N_IN - N_FRAME), s.vector((0, 0, -20), place=1)]))
    assert np.allclose(x.course.gate, world.gates[1].center) and x.course.direction[0] > 0.9
    assert np.allclose(x.course.point, (0, 0, -20), atol=0.5) and x.obstacles.active == 1
    empty = Surroundings(WORLDS["flat"]).vector((0, 0, -20))
    assert empty[0] == 0


def test_live_session_and_routes(folder, tmp_path):
    write(folder, "zero.py", GOOD % "cmd.send(0, 0, 0, 0.3, 0)")
    s = LiveSession("quad_x250", log_dir=tmp_path / "logs", world="hall", record=False)
    s.select("quad_x250")
    client, hd = TestClient(create_app(s, tmp_path / "logs")), {"X-AircraftSim": "1"}
    at = "/api/setups/quad_x250"
    send = lambda how, path, body=None: getattr(client, how)(path, json=body or {}, headers=hd)
    stick = {"type": "controls", "sticks": [0, 0, 0, 0.3]}
    try:
        assert s.source.code is None and [x["id"] for x in s.hello()["setups"]] == ["stabilised"]
        new = {"title": "Zero", "kind": "code", "controller": "own/zero.py"}
        assert client.post(at, json=new).status_code == 403  # another site
        page = send("post", at, new).json()
        assert page["new"] == "zero" and page["setups"][1]["about"]["level"] == "sticks"
        assert page["flies"] == "stabilised"  # it was only added
        s.handle({"type": "setup", "id": "zero"})
        assert s.hello()["setup"] == "zero"
        s.handle(stick)
        assert s.tick()[-1]["code"]["state"] == "on"
        s.handle(stick | {"code": False})
        assert s.tick()[-1]["code"]["state"] == "off"
        s.handle(stick)
        s.control_time -= 0.5  # the transmitter is silent: the failsafe flies, not the code
        assert s.tick()[-1]["code"]["state"] == "off"
        assert s.source.surroundings[0] == 1  # there is a course

        page = send("put", f"{at}/zero", {"controller": "example/quad_rate.py"}).json()
        assert page["setups"][1]["about"]["error"] is None and s.source.code.level == "torque"
        kp = lambda p: next(c["now"] for c in p["setups"][1]["constants"] if c["name"] == "kp")
        first = kp(page)
        page = send("post", f"{at}/zero/value", {"name": "kp", "value": 0.2}).json()
        assert kp(page) == 0.2 and s.source.code.about()["params"][0]["value"] is not None
        assert kp(send("post", f"{at}/zero/value", {"name": "kp", "value": None}).json()) == first
        bad = send("post", f"{at}/zero/value", {"name": "nothing", "value": 1})
        assert bad.status_code == 422
        assert send("put", f"{at}/zero", {"controller": "own/../../x.py"}).status_code == 404
        copied = send("post", "/api/code/copy", {"id": "example/quad_rate.py"}).json()
        assert copied == {"id": "own/quad_rate.py"}
        assert send("post", f"{at}/zero/default").json()["default"] == "zero"
        page = client.delete(f"{at}/zero", headers=hd).json()
        assert page["default"] == "stabilised" and s.source.code is None
        assert client.delete(f"{at}/stabilised", headers=hd).status_code == 422  # the last one
        json.dumps(s.hello())
    finally:
        s.close()
