"""Block diagrams: blocks, sensors, functions of the user, order and sizes, flying, the mark
"differentiable", files and routes (docs/concepts/block-diagrams.md)."""

import copy
import json
import math
import shutil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fastapi.testclient import TestClient

from aircraftsim.aircraft import lookup
from aircraftsim.app.live import LiveSession
from aircraftsim.control import blocks, diagram, functions, program, sensors
from aircraftsim.control.channels import EARTH_FIELD, FIELDS, N_IN, SLICES, unpack
from aircraftsim.control.diagram import Aircraft, build
from aircraftsim.control.loop import rollout
from aircraftsim.fdm.rotations import euler_from_quat
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.hangar import setups
from aircraftsim.hangar.spec import Setup
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.diagrams_api import look
from aircraftsim.viz.protocol import ControlFrame
from aircraftsim.viz.server import create_app

needs_cpp = pytest.mark.skipif(not shutil.which("g++"), reason="no C++ compiler")
QUAD = Aircraft(["motor_1", "motor_2", "motor_3", "motor_4"], 480.0)
ENV = Environment.make()


@pytest.fixture(autouse=True)
def folder(tmp_path):
    before = program.root()
    program.set_root(tmp_path / "controllers")
    (tmp_path / "controllers" / "blocks").mkdir(parents=True)
    yield tmp_path / "controllers"
    program.set_root(before)


def doc(blocks_, lines, **more):
    """blocks_: "id type" -> set and values."""
    out = []
    for name, x in blocks_.items():
        ident, kind = name.split()
        known = blocks.KINDS[kind].values if kind in blocks.KINDS else {}
        values = {k: v for k, v in x.items() if k in known or k in x.get("_values", ())}
        sets = {k: v for k, v in x.items() if k not in values and k != "_values"}
        out.append({"id": ident, "type": kind, "at": [0, 0], "set": sets, "values": values})
    return {"format": 2, "blocks": out, "lines": [x.split() for x in lines], **more}


def one(kind, inputs, **settings):
    """The output of one block for a list of inputs {port: [..]} over time."""
    ports = list(inputs[0])
    d = doc({**{f"in{i} rc": {} for i in range(1)}, f"b {kind}": settings,
             "out out_torque": {}}, [])  # fmt: skip
    built = build(d, QUAD)
    assert not built.problems, built.problems
    node, c = built.nodes["b"], built.diagram
    f = lambda x: jnp.atleast_1d(jnp.asarray(x, jnp.float32))
    size = max(f(inputs[0][p]).shape[0] for p in ports)
    ctx = c._context(unpack(jnp.zeros(N_IN)), 1 / 480, None)
    v = c.values.get("b", {})

    def step(memory, x):
        if node.first:
            y = node.first(v, memory, ctx)
            return node.then(v, x, memory, ctx), y
        y, memory = node.run(v, x, memory, ctx)
        return memory, y

    given = [
        {p: f(x.get(p, d)) for p, _, d in node.ins if not isinstance(d, str) or p in x}
        for x in inputs
    ]
    memory = node.memory({"x": size}, ctx) if node.memory else ()
    _, y = jax.lax.scan(step, memory, jax.tree.map(lambda *a: jnp.stack(a), *given))
    return np.concatenate([np.asarray(a) for a in y.values()], axis=1)


# --------------------------------------------------------------------------------- blocks
def test_math_blocks():
    assert one("gain", [{"x": [1, 2, 3]}], gain=2)[0].tolist() == [2, 4, 6]
    assert one("sum", [{"a": 1, "b": [1, 2], "c": 5}], signs="+-+")[0].tolist() == [5, 4]
    assert one("product", [{"a": 2, "b": 3, "c": 4}], count=3)[0].tolist() == [24]
    assert one("divide", [{"a": 6, "b": 3}])[0].tolist() == [2]
    assert np.isfinite(one("divide", [{"a": 1, "b": 0}])).all()
    assert one("limit", [{"x": [-3, 0.5, 9]}], low=-1, high=2)[0].tolist() == [-1, 0.5, 2]
    assert one("compare", [{"a": [1, 3], "b": 2}], test="<")[0].tolist() == [1, 0]
    assert one("switch", [{"on": 1, "control": 0.6, "off": 2}])[0].tolist() == [1]
    assert one("lookup", [{"x": [-1, 0.5, 9]}], x="0, 1, 2", y="0, 10, 0")[0].tolist() == [0, 5, 0]
    assert one("function", [{"x": 3.5}], name="wrap")[0] == pytest.approx(3.5 - 2 * math.pi)
    assert one("join", [{"1": 1, "2": [2, 3]}], count=2)[0].tolist() == [1, 2, 3]
    assert one("split", [{"x": [4, 5]}], count=2)[0].tolist() == [4, 5]
    half = [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]  # heading east
    there = one("turn", [{"vector": [1, 0, 0], "quat": half}], to="world")[0]
    assert there == pytest.approx([0, 1, 0], abs=1e-6)
    assert one("turn", [{"vector": there, "quat": half}], to="body")[0] == pytest.approx(
        [1, 0, 0], abs=1e-6
    )


def test_blocks_over_time():
    dt, n = 1 / 480, 480
    y = one("integrator", [{"x": 1.0}] * n, start=0.5, high=1.2)
    assert y[0] == 0.5 and y[240] == pytest.approx(1.0, abs=1e-3) and y[-1] == pytest.approx(1.2)
    assert one("integrator", [{"x": 1.0, "reset": 1}] * 3, start=0.25)[-1] == 0.25
    y = one("lowpass", [{"x": 0.0}, *[{"x": 1.0}] * n], tau=0.1)[:, 0]
    assert y[48] == pytest.approx(1 - math.exp(-1), abs=1e-3)
    assert one("lowpass", [{"x": 7.0}], tau=0.1)[0] == 7  # starts at the signal
    y = one("derivative", [{"x": 3.0 * k * dt} for k in range(n)], tau=0.01)[:, 0]
    assert y[0] == 0 and y[-1] == pytest.approx(3, rel=1e-3)
    x = [{"x": float(k)} for k in range(100)]
    assert one("delay", x)[:, 0].tolist() == [0, *range(99)]  # at least one update
    y = one("delay", x, time=10 / 480)[:, 0]
    assert y[50] == pytest.approx(40, abs=1e-3) and y[5] == 0
    error = [{"target": 1.0, "value": 0.5}] * n
    y = one("pid", error, kp=2, ki=1, i_limit=0.3, limit=5)[:, 0]
    assert y[0] == pytest.approx(1 + 0.5 * dt) and y[-1] == pytest.approx(1.3)
    jump = one("pid", [{"target": 0.0}, {"target": 9.0}], kp=0, kd=1, limit=99)
    assert not jump.any()  # D doesn't see the target


# ------------------------------------------------------------------------ order and sizes
def problems(d, craft=QUAD):
    built = build(d, craft)
    built.close()
    return {p["block"]: p["text"] for p in built.problems}


def test_problems_are_reported_at_the_block():
    out = {"out out_torque": {}}
    loop = {"a gain": {}, "b sum": {}, "c gain": {}, **out}
    lines = ["a out b a", "b out a x", "b out c x", "c out out roll"]
    found = problems(doc(loop, lines))
    assert found.keys() == {"a", "b"} and "loop" in found["a"]
    for closes in ("delay", "integrator"):
        fixed = {f"a {closes}": {}, "b sum": {}, "c gain": {}, **out}
        assert not problems(doc(fixed, lines))
    sizes = {"i imu": {}, "q attitude": {}, "s sum": {}, **out}
    assert "different sizes" in problems(doc(sizes, ["i gyro s a", "q quat s b"]))["s"]
    assert "takes 1 value" in problems(doc(sizes, ["i gyro out roll"]))["out"]
    assert "one block of the group Outputs" in problems(doc({"g gain": {}}, []))[""]
    two = problems(doc({**out, "o2 out_sticks": {}}, []))
    assert two.keys() == {"out", "o2"}
    assert (
        "motor_9" in problems(doc({"g gain": {}, "o out_actuators": {}}, ["g out o motor_9"]))["o"]
    )
    assert "two lines" in problems(doc({"g gain": {}, **out}, ["g out out roll"] * 2))["out"]
    assert "no block" in problems(doc({"g nonsense": {}, **out}, []))["g"]
    assert "from 1 to 16" in problems(doc({"g split": {"count": 99}, **out}, []))["g"]
    scopes = {"i imu": {}, **{f"s{k} scope": {} for k in range(6)}, **out}
    many = problems(doc(scopes, [f"i gyro s{k} x" for k in range(6)]))
    assert "18 values" in many[""]


def test_lines_can_be_led_around_something():
    """The points are kept, belong to one line each, and never compile again."""
    plain = diagram.checked(doc({"i imu": {}, "g gain": {}, "out out_torque": {}}, ["i gyro g x"]))
    assert "routes" not in plain  # files without are as they were
    route = ["g", "x", [[10, 20.04], [30, 40]]]
    led = diagram.checked({**plain, "routes": [route]})
    assert led["routes"] == [["g", "x", [[10.0, 20.0], [30.0, 40.0]]]]
    assert diagram.checked(led) == led and diagram.form(led) == diagram.form(plain)
    assert "routes" not in diagram.checked({**plain, "routes": [["g", "x", []]]})
    for bad in (["g", "y", [[1, 2]]], ["g", "x"], ["g", "x", [[1, 2]] * 13], ["g", "x", [[1]]],
                ["g", "x", [[1, np.inf]]], ["g", "x", [["a", 2]]], ["g", "x", "a"], 7):  # fmt: skip
        with pytest.raises(ValueError):
            diagram.checked({**plain, "routes": [bad]})
    with pytest.raises(ValueError):
        diagram.checked({**plain, "routes": [route, route]})


def test_wrong_files_are_refused():
    good = doc({"out out_torque": {}}, [])
    for bad in ({**good, "format": 3}, {**good, "rate": 0}, {**good, "seed": -1}, [], {},
                {**good, "blocks": good["blocks"] * 2}, {**good, "lines": [["a"]]},
                {**good, "blocks": [{**good["blocks"][0], "values": {"x": np.nan}}]}):  # fmt: skip
        with pytest.raises(ValueError):
            diagram.checked(bad)
    for ident in ("own/../x", "own/A", "other/x", "own/x.json", "/etc/passwd"):
        with pytest.raises(KeyError):
            diagram.path_of(ident)


# -------------------------------------------------------------------------------- sensors
def readings(name, truth, n, dt=1 / 480, seed=0, **changed):
    v = {k: jnp.float32(changed.get(k, x[2])) for k, x in sensors.values(name).items()}
    m = sensors.memory(name, jax.random.PRNGKey(seed), dt)

    def step(m, k):
        y, m = sensors.noisy(name, v, truth(k * dt), m, dt)
        return m, y

    return np.asarray(jax.lax.scan(step, m, jnp.arange(n))[1])


def test_noise_has_the_size_it_says():
    y = readings("imu", lambda t: jnp.zeros(6), 20000, gyro_noise=0.2, gyro_bias=0.0)
    assert y[:, :3].std() == pytest.approx(0.2, rel=0.03) and abs(y[:, :3].mean()) < 0.01
    v = {k: jnp.float32(x[2]) for k, x in sensors.values("magnetometer").items()}
    v["field_noise"] = jnp.float32(0.0)
    first = lambda key: sensors.noisy(
        "magnetometer", v, jnp.zeros(3), sensors.memory("magnetometer", key, 1 / 480), 1 / 480
    )[0]
    offsets = jax.vmap(first)(jax.random.split(jax.random.PRNGKey(0), 300))
    assert np.std(offsets) == pytest.approx(1.0, rel=0.1)  # another bias in every flight
    a, b = (readings("gps", lambda t: jnp.zeros(7), 500, seed=3) for _ in range(2))
    assert np.array_equal(a, b)  # the same seed, the same flight


def test_delay_and_rate():
    quiet = {"position_noise": 0, "position_bias": 0, "velocity_noise": 0}
    ramp = lambda t: jnp.full(7, t)
    y = readings("gps", ramp, 960, **quiet)
    assert y[:, 6].sum() == 10 and len(np.unique(y[:, 0])) <= 10  # 5 Hz over 2 s
    new = np.flatnonzero(y[:, 6])
    assert np.allclose(np.diff(new), 96)
    assert np.allclose(y[new[2:], 0], new[2:] / 480 - 0.2, atol=1e-3)  # 0.2 s late
    y = readings("imu", lambda t: jnp.full(6, t), 100, gyro_noise=0, gyro_bias=0, delay=0.01)
    assert np.allclose(y[20:, 0], np.arange(20, 100) / 480 - 0.01, atol=1e-4)  # between updates


def test_noisy_attitude_is_still_an_attitude():
    q = jnp.array([0.8, 0.1, -0.2, 0.3])
    q = q / jnp.linalg.norm(q)
    from aircraftsim.fdm.rotations import euler_from_quat

    y = readings("attitude", lambda t: jnp.concatenate([q, euler_from_quat(q)]), 4000,
                 angle_noise=0.02, angle_bias=0.0)  # fmt: skip
    assert np.allclose(np.linalg.norm(y[:, :4], axis=1), 1, atol=1e-5)
    assert np.allclose(jax.vmap(euler_from_quat)(y[:, :4]), y[:, 4:], atol=1e-5)
    turned = 2 * np.arccos(np.clip(np.abs(y[:, :4] @ np.asarray(q)), 0, 1))
    assert np.sqrt((turned**2).mean() / 3) == pytest.approx(0.02, rel=0.05)


def test_every_sensor_has_a_model():
    assert set(sensors.MODELS) == set(diagram.SENSORS)
    for name, (parts, *_) in sensors.MODELS.items():
        assert {f for p in parts.values() for f in p[2]} <= FIELDS[name].keys()


# ------------------------------------------------------------------------- user functions
def test_python_functions(folder):
    (folder / "blocks" / "mine.py").write_text(
        "import math\nlast = 0.0\n"
        "def smooth(x, y: 3, dt, gain: (0, 5) = 2.0):\n    '''Text.'''\n"
        "    return {'a': x * gain, 'b': y + dt}\n"
        "def decide(x):\n    return 1.0 if x > 0 else 0.0\n"
        "def keeps(x):\n    global last\n    old, last = last, x\n    return old\n"
        "def _hidden(x):\n    return x\n"
        "def add(x, memory=0.0):\n    return memory, memory + x\n"
    )
    path = functions.path_of("mine.py")
    about = functions.about(path)
    assert about.keys() == {"smooth", "decide", "keeps", "add"}
    s = about["smooth"]
    assert s["ins"] == [["x", 0], ["y", 3]] and s["dt"] and s["text"] == "Text."
    assert s["constants"] == [{"name": "gain", "value": 2.0, "low": 0.0, "high": 5.0}]
    t = functions.tried(path, "smooth", [1, 3])
    assert t == {"outs": [["a", 1], ["b", 3]], "jax": True, "reason": ""}
    assert "line 7" in functions.tried(path, "decide", [1])["reason"]
    assert not functions.tried(path, "keeps", [1])["jax"]
    assert functions.tried(path, "add", [1])["jax"]


def test_wrong_functions_say_what_is_wrong(folder):
    b = folder / "blocks"
    for name, text, says in (
        ("a.py", "def f(x:\n", "SyntaxError"),
        ("b.py", "def f(*x): return 1\n", "every argument needs a name"),
        ("c.py", "def f(x, memory): return x\n", "start value"),
        ("d.cpp", "void f(float x) { }\n", "has no output"),
        ("e.cpp", "float f(int x) { return 1; }\n", "int x"),
        ("f.py", "raise SystemExit\n", "SystemExit"),
    ):
        (b / name).write_text(text)
        with pytest.raises(program.CodeError, match=says):
            functions.about(b / name)
    assert {f["file"] for f in functions.listing() if f["error"]} == {
        "a.py", "b.py", "c.py", "d.cpp", "e.cpp", "f.py"}  # fmt: skip
    (b / "g.py").write_text("def f(x, memory=0.0): return x\n")
    with pytest.raises(program.CodeError, match="output, memory"):
        functions.tried(b / "g.py", "f", [1])


#: A sensor without faults.
QUIET = {"_values": tuple(sensors.values("gps")), **dict.fromkeys(sensors.values("gps"), 0.0)}


def through_filter(file, **more):
    return doc(
        {"gps gps": QUIET, "f own": {"file": file, "name": "my_filter", **more},
         "s split": {}, "out out_torque": {}},
        ["gps ned f position", "gps fresh f fresh",
         f"f {'out' if file.endswith('cpp') else 'position'} s x", "s 1 out roll"],
    )  # fmt: skip


@needs_cpp
def test_templates_give_the_same_in_all_languages():
    files = [functions.new(x) for x in ("jax", "python", "cpp")]
    assert files == ["my_filter.py", "my_filter_2.py", "my_filter.cpp"]
    x = np.zeros((6, N_IN), np.float32)
    x[:, SLICES["position"]["ned"]] = np.random.default_rng(0).normal(size=(6, 3))
    x[::2, SLICES["gps"]["fresh"]] = 1
    results = []
    for f in files:
        built = build(through_filter(f), QUAD, {"f.trust": 0.5})
        assert not built.problems
        d, u = built.diagram, []
        assert d.outside == (f != "my_filter.py")
        memory, step = d.init(), eqx.filter_jit(d.fly)
        for v in x:
            memory, command, _ = step(memory, unpack(jnp.asarray(v)), 1 / 480, None)
            u.append(np.asarray(command))
        results.append(np.array(u))
        built.close()
    assert np.ptp(results[0][:, 0]) > 0.1
    assert np.allclose(results[0], results[1], atol=1e-6)
    assert np.allclose(results[0], results[2], atol=1e-6)


# --------------------------------------------------------------------------------- flying
def fly(src, setup, n=90, stick=0.4):
    src.fly_setup(setup)
    src.reset(spawn="air")
    out = []
    for i in range(n):
        sticks = [stick if 10 < i < 30 else 0, 0.3 if 40 < i < 60 else 0, 0.1, 0.5]
        c = ControlFrame(sticks=sticks, mode=1.0, aux=[0, 0, 1.0, 0], code=True)
        f = src.step(c, 1 / 60)
        out.append([*f["pos"], *f["quat"]])
    return np.array(out)


def true_only(d):
    """All sensors without faults."""
    d = copy.deepcopy(d)
    for b in d["blocks"]:
        if b["type"] in diagram.SENSORS:
            b["values"] = dict.fromkeys(sensors.values(b["type"]), 0.0)
    return d


def source(name, *chosen):
    src = FDMSource(lookup(name))
    src.reset(spawn="air")
    book = [Setup(id=f"s{i}", title="x", diagram=d, controller=c, values=dict(v))
            for i, (d, c, v) in enumerate(chosen)]  # fmt: skip
    src.set_book(setups.Book(book, "s0"))
    return src


def test_ready_made_diagrams_fly_like_the_setups_they_show():
    diagram.write("own/stab", diagram.ready("ready/stabilised"))
    diagram.write("own/direct", diagram.ready("ready/direct"))
    src = source("aerosonde", ("ready/stabilised", "", {}), ("own/stab", "", {}),
                 ("ready/direct", "", {}), ("own/direct", "", {}))  # fmt: skip
    for a, b in (("s0", "s1"), ("s2", "s3")):
        x, y = fly(src, a), fly(src, b)
        assert np.allclose(x[:, :3], y[:, :3], atol=0.03) and np.allclose(x, y, atol=0.03)
        assert src.code.error is None
    src.close()


def test_sensors_measure_the_true_state_of_the_aircraft():
    """Without faults every sensor gives what its channel gives, with a line or without."""
    q = np.array([0.8, 0.2, -0.4, 0.4])
    q = jnp.asarray(q / np.linalg.norm(q), jnp.float32)
    x = np.random.default_rng(0).normal(size=N_IN).astype(np.float32)
    x[SLICES["attitude"]["quat"]], x[SLICES["attitude"]["euler"]] = q, euler_from_quat(q)
    field = blocks.quat_to_dcm(q).T @ jnp.asarray(EARTH_FIELD)
    x[SLICES["magnetometer"]["field"]] = field
    for of in ("ned", "velocity"):
        x[SLICES["gps"][of]] = x[SLICES["position" if of == "ned" else "velocity"]["ned"]]
    x[SLICES["gps"]["fresh"]] = 1.0
    for kind, needs in diagram.SENSORS.items():
        quiet = dict.fromkeys(sensors.values(kind), 0.0)
        for lines in ([], [f"a {k} s {k}" for k in needs]):
            d = doc({"a aircraft": {}, f"s {kind}": {"_values": tuple(quiet), **quiet},
                     "out out_torque": {}}, lines)  # fmt: skip
            built = build(d, QUAD)
            assert not built.problems, built.problems
            c = built.diagram
            _, _, seen = c.fly(c.init(), unpack(jnp.asarray(x)), 1 / 480, None)
            at = dict(zip(c.debug, np.asarray(seen), strict=False))
            for field_, n in FIELDS[kind].items():
                got = [at[f"s.{field_}.{i}"] for i in range(n)]
                assert np.allclose(got, x[SLICES[kind][field_]], atol=1e-4), (kind, field_)
    assert not built.nodes["a"].real and built.nodes["s"].real


def test_files_from_before_the_aircraft_block():
    old = {**doc({"r rc": {"reading": "true"}, "i imu": {"reading": "noisy", "gyro_noise": 0.5,
                  "_values": ("gyro_noise",)}, "p position": {"reading": "true"},
                  "g gps": {"reading": "true"}, "s split": {}, "out out_torque": {}},
                 ["i gyro s x", "s 1 out roll", "p height out pitch", "g fresh out yaw"]),
           "format": 1}  # fmt: skip
    new = diagram.checked(old)
    types = {b["id"]: b["type"] for b in new["blocks"]}
    assert new["format"] == 2 and "p" not in types and types["aircraft"] == "aircraft"
    assert ["aircraft", "height", "out", "pitch"] in new["lines"]
    assert ["aircraft", "rates", "i", "rates"] in new["lines"]
    values = {b["id"]: b["values"] for b in new["blocks"]}
    assert values["i"] == {"gyro_noise": 0.5} and set(values["g"].values()) == {0.0}
    assert all("reading" not in b["set"] for b in new["blocks"])
    assert diagram.checked(new) == new and not build(new, QUAD).problems


def test_quad_diagrams_against_the_code_they_repeat():
    diagram.write("own/quad", true_only(diagram.read("example/quad_rates")))
    diagram.write("own/file", diagram.ready("ready/code", "example/quad_rate.py"))
    src = source("quad_x250", ("ready/code", "example/quad_rate.py", {}), ("own/quad", "", {}),
                 ("own/file", "", {}), ("example/quad_rates", "", {}))  # fmt: skip
    code, drawn, block, noisy = (fly(src, f"s{i}", 60) for i in range(4))
    assert src.code.error is None
    assert np.allclose(code, drawn, atol=0.01)
    assert np.allclose(code, block, atol=1e-4)
    assert not np.allclose(drawn, noisy, atol=1e-4) and np.allclose(drawn, noisy, atol=0.5)
    assert np.array_equal(noisy, fly(src, "s3", 60))  # the same seed, the same flight
    assert src.code.flag()["debug"].keys() == {"error 1", "error 2"}
    wires = src.code.wires()
    assert len(wires["imu"]["gyro"]) == 3 and "torque" not in wires
    src.close()


def test_constants_change_without_compiling():
    src = source("aerosonde", ("example/wing_leveller", "", {"max_bank.gain": 0.2}))
    code = src.code
    assert float(code.jax.values["max_bank"]["gain"]) == pytest.approx(0.2)
    before, gentle = src._closed._cached._cache_size(), fly(src, "s0", 40)
    plan = code.jax.plan
    code.set("max_bank.gain", 1.0)
    quick = fly(src, "s0", 40)
    assert abs(quick[:, 3:]).max() > abs(gentle[:, 3:]).max() or not np.allclose(quick, gentle)
    # In the file, for everyone: it flies on without a new start.
    d = diagram.read("example/wing_leveller")
    diagram.write("own/x", d)
    src.set_book(setups.Book([Setup(id="a", title="a", diagram="own/x")], "a"))
    plan = src.code.jax.plan
    src.code.on = True
    d["blocks"][4]["values"]["gain"] = 0.5
    diagram.write("own/x", d)
    src.set_book(src.book)
    assert src.code.jax.plan is plan and src.code.on
    assert float(src.code.jax.values["max_bank"]["gain"]) == 0.5
    d["lines"] = d["lines"][:-1]
    diagram.write("own/x", d)
    src.set_book(src.book)
    assert src.code.jax.plan is not plan  # other lines: compiled again
    assert before <= src._closed._cached._cache_size()
    src.close()


def test_failures_give_the_controls_back(folder):
    (folder / "blocks" / "bad.py").write_text(
        "n = [0]\ndef f(x):\n    n[0] += 1\n"
        "    return float('nan') if n[0] > 300 else float(x) * 0\n"
    )
    d = doc({"r rc": {}, "f own": {"file": "bad.py", "name": "f"},
             "o out_torque": {}}, ["r roll f x", "f out o roll",
             "r throttle o throttle"])  # fmt: skip
    diagram.write("own/bad", d)
    diagram.write("own/broken", doc({"g gain": {}}, []))
    src = source("quad_x250", ("own/bad", "", {}), ("own/broken", "", {}), ("own/gone", "", {}))
    track = fly(src, "s0", 90)
    assert "f (bad.py)" in src.code.error and "isn't a number" in src.code.error
    assert np.isfinite(track).all()  # the built-in controller flew on
    assert np.isfinite(fly(src, "s1", 5)).all() and "Outputs" in src.code.error
    assert np.isfinite(fly(src, "s2", 5)).all() and "gone" in src.code.error
    src.close()


# ------------------------------------------------------------------------- differentiable
def test_training_through_a_noisy_diagram():
    e = lookup("aerosonde")
    v = e.build()
    c = diagram.controller("example/wing_leveller", v, 240.0)
    src = FDMSource(e)
    src.reset(spawn="air")

    def cost(gain, key):
        d = eqx.tree_at(lambda d: d.values["bank"]["kp"], c, gain)
        cmd = Command.make(throttle=0.5, mode=1.0, arm=1.0, roll=0.3)
        (state, _), _ = rollout(v, ENV, src.state, d, cmd, key, 1 / 240, 120)
        return jnp.sum(state.rb.omega**2) + (state.rb.quat[1] - 0.1) ** 2

    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    g = jax.jit(jax.vmap(jax.grad(cost), (None, 0)))(jnp.float32(0.8), keys)
    assert np.isfinite(g).all() and np.abs(g).min() > 0


def test_the_mark(folder):
    (folder / "blocks" / "m.py").write_text(
        "import jax.numpy as jnp\n"
        "def length(v: 3): return jnp.sqrt(jnp.sum(v * v))\n"
        "def steps(x): return jnp.round(x)\n"
        "def branch(x): return 1.0 if x > 0 else 0.0\n"
    )
    e = lookup("quad_x250")
    craft = Aircraft([o["name"] for o in e.extra["outputs"]], e.physics_hz)

    def mark(d):
        built = build(d, craft, run=False)
        assert not built.problems, built.problems
        return look(e, built)

    def using(name, port):
        return doc({"a aircraft": {}, "s split": {},
                    "f own": {"file": "m.py", "name": name}, "o out_torque": {}},
                   ["a rates s x", f"{'a rates' if port == 'v' else 's 1'} f {port}",
                    "f out o roll", "s 2 o pitch"])  # fmt: skip

    assert mark(diagram.read("example/quad_rates")) == {"yes": True, "reasons": [], "notes": []}
    assert mark(diagram.ready("ready/stabilised"))["yes"]
    m = mark(using("length", "v"))
    assert not m["yes"] and m["reasons"][0]["block"] == "f" and "at 0" in m["reasons"][0]["text"]
    m = mark(using("steps", "x"))
    assert m["yes"] and "0 everywhere" in m["notes"][0]["text"]
    m = mark(using("branch", "x"))
    assert not m["yes"] and "m.py, branch: line 4" in m["reasons"][0]["text"]
    m = mark(diagram.ready("ready/code", "example/hold_height.py"))
    assert not m["yes"] and "outside JAX" in m["reasons"][0]["text"]


# -------------------------------------------------------------------------- files, routes
def test_old_setups_become_diagrams():
    for kind in ("stabilised", "direct", "code"):
        s = Setup.model_validate({"id": "a", "title": "a", "kind": kind, "controller": "own/x.py"})
        assert s.diagram == f"ready/{kind}" and s.kind == kind
        assert Setup.model_validate(json.loads(s.model_dump_json())) == s
        assert "kind" not in s.model_dump()
    with pytest.raises(ValueError):
        Setup(id="a", title="a", diagram="own/../../x")


def test_routes():
    head = {"X-AircraftSim": "1"}
    session = LiveSession("aerosonde", spawn="air")
    client = TestClient(create_app(session))
    try:
        all_ = client.get("/api/diagrams").json()
        types = {b["type"] for b in all_["blocks"]}
        assert set(blocks.KINDS) | (set(FIELDS)) | set(diagram.OUTPUTS) <= types
        assert {"id": "example/quad_rates", "title": "Quad, rates (Acro)", "own": False} in all_[
            "diagrams"
        ]
        path = "/api/diagrams/aerosonde/stabilised"
        page = client.get(path).json()
        assert page["ready"] and not page["problems"] and page["outputs"]
        assert page["ports"]["controller"]["outs"] == [["all", len(page["outputs"])]]
        d = page["diagram"]
        assert client.put(path, json={"diagram": d}).status_code == 403  # another site
        d["blocks"].append({"id": "wrong", "type": "gain", "at": [0, 0]})
        d["lines"].append(["wrong", "out", "wrong", "x"])
        r = client.post(path + "/check", json={"diagram": d}, headers=head).json()
        assert r["problems"][0]["block"] == "wrong"
        d["blocks"].pop(), d["lines"].pop()
        saved = client.put(path, json={"diagram": d}, headers=head).json()
        assert saved["ident"] == "own/aerosonde_stabilised" and not saved["ready"]
        assert saved["error"] is None and diagram.read(saved["ident"])["title"] == "Stabilised"
        session.tick()
        setup = client.get("/api/setups/aerosonde").json()
        s = next(s for s in setup["setups"] if s["id"] == "stabilised")
        assert s["kind"] == "diagram" and {"kp_roll"} <= {c["name"] for c in s["constants"]}
        assert client.post(path + "/gradients", json={}, headers=head).json()["yes"]
        session.hold = False
        for _ in range(3):
            session.tick()
        live = client.get(path + "/live").json()
        assert live["error"] is None and (not live["on"] or live["wires"]["remote"]["roll"])
        made = client.post("/api/blocks", json={"language": "jax"}, headers=head).json()
        assert made["file"] == "my_filter.py"
        assert client.get("/api/diagrams/aerosonde/none").status_code == 404
    finally:
        session.close()
