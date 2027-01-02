"""Block diagrams: from a file to a controller in JAX. Concept: docs/concepts/block-diagrams.md.

``build`` checks a diagram for an aircraft and makes a ``Diagram`` out of it, a ``JaxController``
that runs inside the simulation step. Blocks that JAX can't follow run in programs of their own
and are asked from inside the step (``Outside``)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..fdm.models.airframe import FUNCTIONS, Airframe, all_aux
from ..fdm.rotations import euler_from_quat
from ..fdm.types import Command
from . import blocks, functions, program, sensors
from .blocks import ANY, BlockError, common
from .channels import EARTH_FIELD, FIELDS, LEVELS, N_DEBUG, N_IN, N_OUT, SLICES, Inputs, unpack
from .loop import JaxController
from .node import divisor
from .program import EXAMPLES, CodeError

FORMAT = 2  # 1: a sensor block also gave the true reading; such files are translated
MAX_BLOCKS = 300
MAX_HANDLES = 12  # per line
MAX_SHOWN = 64  # values on the board in flight, over all displays
IDENT = r"(own|example)/([a-z0-9][a-z0-9_-]{0,47})"
READY = ("ready/stabilised", "ready/direct", "ready/code")

#: What a stick function of the built-in controller is called among the channels.
STICKS = {"roll": "rc.roll", "pitch": "rc.pitch", "yaw": "rc.yaw", "throttle": "rc.throttle",
          "flaps": "rc.flaps", "transition": "rc.transition"}  # fmt: skip
#: What the block “Aircraft” gives: its true state. output: (channel, field)
AIRCRAFT = {
    "quat": ("attitude", "quat"), "angles": ("attitude", "euler"), "ned": ("position", "ned"),
    "height": ("position", "height"), "velocity": ("velocity", "ned"), "rates": ("imu", "gyro"),
    "accel": ("imu", "accel"), "airspeed": ("airspeed", "speed"),
    **{k: ("battery", k) for k in ("charge", "voltage", "current")},
}  # fmt: skip
#: The sensor blocks and which part of the true state each one measures.
SENSORS = {
    "imu": ("rates", "accel"), "magnetometer": ("quat",), "gps": ("ned", "velocity"),
    "attitude": ("quat",), "position": ("ned", "height"), "velocity": ("velocity",),
    "airspeed": ("airspeed",), "battery": ("charge", "voltage", "current"),
}  # fmt: skip
TITLES = {
    "aircraft": (
        "Aircraft",
        "Its true state: attitude (quaternion; roll, pitch, yaw), place, "
        "height, velocity, body rates, specific force, airspeed, battery. Sensor blocks "
        "measure it.",
    ),
    "rc": ("Remote", "Sticks and switches of the transmitter."),
    "imu": ("IMU", "Gyro: body rates. Accelerometer: specific force."),
    "magnetometer": ("Magnetometer", "The Earth's magnetic field in body axes."),
    "gps": ("GPS", "Place and velocity, seldom and late; fresh is 1 for a new measurement."),
    "attitude": ("Attitude", "As an estimator gives it: quaternion, and roll, pitch, yaw."),
    "position": ("Position", "North, east, down, and the height above the ground."),
    "velocity": ("Velocity", "North, east, down."),
    "airspeed": ("Airspeed", "Speed through the air."),
    "battery": ("Battery", "Charge 0 to 1, voltage, current."),
    "course": ("Course", "Next gate and course line, in worlds with a course."),
    "obstacles": ("Obstacles", "The nearest obstacle, in worlds with some."),
    "time": ("Time", "Since the start, and since the last update."),
}
OUTPUTS = {
    "out_actuators": ("Motors and surfaces", "Every output of the aircraft. Surfaces −1 to 1, "
                      "motors and tilt servos 0 to 1. A single one takes its place in “all”."),
    "out_torque": ("Torque", "Roll, pitch, yaw −1 to 1 and throttle 0 to 1, for the mixer."),
    "out_sticks": ("Sticks", "In place of the pilot's sticks; the built-in controller flies. "
                   "What has no line is the pilot's."),
}  # fmt: skip


# --------------------------------------------------------------------------------- files
def folder(where: str = "own") -> Path:
    return program.root() / "diagrams" if where == "own" else EXAMPLES / "diagrams"


def path_of(ident: str) -> Path:
    m = re.fullmatch(IDENT, ident)
    if not m:
        raise KeyError(ident)
    return folder(m[1]) / f"{m[2]}.json"


def names() -> list[dict]:
    """The diagrams that can be chosen."""
    out = []
    for where in ("own", "example"):
        for p in sorted(folder(where).glob("*.json")):
            ident = f"{where}/{p.stem}"
            if re.fullmatch(IDENT, ident):
                try:
                    title = str(read(ident).get("title") or p.stem)
                except CodeError:
                    title = f"{p.stem} (damaged)"
                out.append({"id": ident, "title": title, "own": where == "own"})
    return out


def read(ident: str) -> dict:
    path = path_of(ident)
    try:
        return checked(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        raise CodeError("the file of the diagram is gone") from None
    except (OSError, ValueError) as e:
        raise CodeError(f"the diagram can't be read: {e}") from None


def write(ident: str, doc: dict):
    if not ident.startswith("own/"):
        raise ValueError("examples can't be changed")
    path = path_of(ident)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(checked(doc), indent=1, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def free(title: str) -> str:
    """An ident for a new diagram."""
    base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "diagram"
    name, k = base, 2
    while path_of(f"own/{name}").exists():
        name, k = f"{base}_{k}", k + 1
    return f"own/{name}"


def checked(doc) -> dict:
    """The form of a file (not whether it makes sense). ``ValueError`` if it is wrong."""
    if isinstance(doc, dict) and doc.get("format") == 1:
        doc = _with_aircraft(doc)
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ValueError(f"not a diagram of format {FORMAT}")
    number = lambda x: isinstance(x, int | float) and not isinstance(x, bool) and np.isfinite(x)
    rate, seed = doc.get("rate", 480), doc.get("seed", 0)
    if not number(rate) or not 1 <= rate <= 10000:
        raise ValueError("rate has to be from 1 to 10000 Hz")
    if not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise ValueError("seed has to be a whole number from 0")
    found, taken = [], set()
    if len(doc.get("blocks", ())) > MAX_BLOCKS:
        raise ValueError(f"at most {MAX_BLOCKS} blocks")
    for b in doc.get("blocks", ()):
        ident = str(b.get("id", ""))
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", ident) or ident in taken:
            raise ValueError(f"block id {ident!r}: small letters, numbers and _, each only once")
        taken.add(ident)
        at = b.get("at", [0, 0])
        if len(at) != 2 or not all(map(number, at)):
            raise ValueError(f"{ident}: at needs two numbers")
        sets, values = b.get("set", {}), b.get("values", {})
        if not all(isinstance(v, str | int | float) for v in sets.values()):
            raise ValueError(f"{ident}: damaged settings")
        if not all(map(number, values.values())):
            raise ValueError(f"{ident}: constants have to be finite numbers")
        found.append({"id": ident, "type": str(b.get("type", "")),
                      "title": str(b.get("title", ""))[:60],
                      "at": [round(float(x), 1) for x in at],
                      "set": dict(sets),
                      "values": {k: float(v) for k, v in values.items()}})  # fmt: skip
    lines = [[str(x) for x in line] for line in doc.get("lines", ())]
    if any(len(x) != 4 for x in lines):
        raise ValueError("a line has four entries: block, output, block, input")
    out = {"format": FORMAT, "title": str(doc.get("title", ""))[:60], "rate": float(rate),
           "seed": seed, "blocks": found, "lines": lines}  # fmt: skip
    if routes := _routes(doc.get("routes", ()), {(x[2], x[3]) for x in lines}):
        out["routes"] = routes
    return out


def _with_aircraft(doc: dict) -> dict:
    """A file of format 1: true readings now come from the aircraft, noisy ones from a sensor that
    measures it."""
    blocks_, lines = [dict(b) for b in doc.get("blocks", ())], [list(x) for x in doc["lines"]]
    sensed = [b for b in blocks_ if b.get("type") in SENSORS]
    names, k = {b.get("id") for b in blocks_}, "aircraft"
    while k in names:
        k += "_"
    gives = {v: o for o, v in AIRCRAFT.items()}
    gives |= {("gps", "ned"): "ned", ("gps", "velocity"): "velocity"}
    for b in blocks_:
        kind, b["set"] = b.get("type"), dict(b.get("set", {}))
        noisy = b["set"].pop("reading", "true") == "noisy"
        if kind in FIELDS and kind not in SENSORS:
            b["values"] = {}
        if kind not in SENSORS:
            continue
        used = [x for x in lines if x[0] == b["id"]]
        if not noisy and all((kind, x[1]) in gives for x in used):
            b["type"] = None
            for x in used:
                x[0], x[1] = k, gives[kind, x[1]]
            continue
        if not noisy:  # nothing true gives this: a sensor without faults
            b["values"] = dict.fromkeys(sensors.values(kind), 0.0)
        lines += [[k, o, b["id"], o] for o in SENSORS[kind]]
    if sensed:
        x = min(b.get("at", [0, 0])[0] for b in blocks_) - 220
        y = min(b.get("at", [0, 0])[1] for b in sensed)
        blocks_.append({"id": k, "type": "aircraft", "at": [x, y]})
    kept = [b for b in blocks_ if b.get("type") is not None]
    return {**doc, "format": FORMAT, "blocks": kept, "lines": lines}


def _routes(raw, inputs: set) -> list:
    """The points that lines are led through: ``[block, input, [[x, y], ...]]``. Only the canvas
    uses them."""
    out, number = [], lambda x: isinstance(x, int | float) and not isinstance(x, bool)
    for r in raw:
        if not isinstance(r, list | tuple) or len(r) != 3 or not isinstance(r[2], list | tuple):
            raise ValueError("a route has three entries: block, input, points")
        to, points = (str(r[0]), str(r[1])), r[2]
        if to not in inputs or to in {(x[0], x[1]) for x in out}:
            raise ValueError(f"route to {'.'.join(to)}: there has to be one line, and one route")
        if len(points) > MAX_HANDLES:
            raise ValueError(f"route to {'.'.join(to)}: at most {MAX_HANDLES} points")
        for p in points:
            if not isinstance(p, list | tuple) or len(p) != 2:
                raise ValueError(f"route to {'.'.join(to)}: a point needs two numbers")
            if not all(number(x) and np.isfinite(x) for x in p):
                raise ValueError(f"route to {'.'.join(to)}: a point needs two finite numbers")
        if points:
            out.append([*to, [[round(float(x), 1) for x in p] for p in points]])
    return out


def form(doc: dict) -> str:
    """Everything that needs compiling when it changes: not the constants, places and titles, nor
    how a display writes its numbers."""
    kept = [{"id": b["id"], "type": b["type"], "set": {} if b["type"] == "display" else b["set"]}
            for b in doc["blocks"]]  # fmt: skip
    return json.dumps([doc["rate"], kept, sorted(doc["lines"])], sort_keys=True)


# ------------------------------------------------------------------------------- outside
class Outside:
    """A program beside the simulation, asked from inside the compiled step."""

    def __init__(self, title: str, run, size: int, limit: list):
        self.title, self.run, self.size, self.limit = title, run, size, limit
        self.error, self.busy = None, 0.0

    def __call__(self, x, k):
        t0 = time.perf_counter()
        y = np.full(self.size, np.nan, np.float32)
        if self.error is None:
            try:
                out = np.asarray(self.run(np.array(x, np.float32), int(k), self.limit[0]))
                if out.shape != y.shape:
                    raise CodeError(f"it gave {out.size} values instead of {self.size}")
                if not np.isfinite(out).all():
                    raise CodeError("it gave a value that isn't a number")
                y = out.astype(np.float32)
            except Exception as e:  # noqa: BLE001 - must not reach JAX, which would only say less
                self.error = f"{self.title}: {e}"
        self.busy += time.perf_counter() - t0
        return y, np.int32(k + 1)

    def ask(self, x, k):
        """In JAX. ``k`` counts the calls: each waits for the one before."""
        shaped = jax.ShapeDtypeStruct
        like = (shaped((self.size,), jnp.float32), shaped((), jnp.int32))
        y, k = jax.experimental.io_callback(self, like, x.astype(jnp.float32), k)
        return y.astype(x.dtype), k


# --------------------------------------------------------------------------------- nodes
@dataclass
class Node:
    """A block that is ready to run."""

    id: str
    type: str
    title: str
    ins: list = field(default_factory=list)  # [name, size, value without a line]
    outs: list = field(default_factory=list)  # names
    values: dict = field(default_factory=dict)  # name -> (title, unit, default, low, high)
    size: Callable | None = None  # (sizes of the inputs, last chance) -> sizes of the outputs
    run: Callable | None = None  # (values, inputs, memory, context) -> outputs, memory
    first: Callable | None = None
    then: Callable | None = None
    memory: Callable | None = None  # (sizes, context) -> memory
    # Outside of JAX: what is asked, what the answer means, the program, size of the question
    ask: Callable | None = None  # (values, inputs, context) -> signal
    got: Callable | None = None  # signal -> outputs
    program: Callable | None = None
    asks: int = 0
    reason: str = ""  # why it isn't differentiable
    suspect: bool = False  # written by the user: its gradients are tested
    real: bool = True  # exists on a real aircraft, too
    where: str = ""  # "jax", "python", "cpp": where a function runs
    note: str = ""


@dataclass
class Context:
    inputs: Inputs
    dt: object
    plant: tuple | None
    parts: dict
    steps: float = 0.0  # time between updates, as a plain number
    key: object = None


@dataclass
class Aircraft:
    """What a diagram has to know about the aircraft."""

    outputs: list[str]
    hz: float = 480.0


class Maker:
    """Makes nodes. Keeps the programs it starts, to be closed later."""

    def __init__(self, aircraft: Aircraft, hz: float, run: bool):
        self.aircraft, self.hz, self.start = aircraft, hz, run
        self.programs: list = []
        self.outsides: list[Outside] = []
        self.processes: dict[str, program.Process] = {}
        self.parts: dict[str, JaxController] = {}
        self.limit = [program.START_LIMIT]
        self.notes: list[str] = []

    def close(self):
        for p in self.programs:
            p.close()
        self.programs = []

    def outside(self, title, run, size) -> Outside:
        o = Outside(title, run, size, self.limit)
        self.outsides.append(o)
        return o

    def make(self, b: dict) -> Node:
        kind = b["type"]
        node = Node(b["id"], kind, b["title"])
        if kind in SENSORS:
            self._sensor(node)
        elif kind == "aircraft" or kind in FIELDS:
            self._true(node)
        elif kind in blocks.KINDS:
            self._ready(node, b)
        elif kind == "own":
            self._function(node, b)
        elif kind == "file":
            self._file(node, b)
        elif kind == "controller":
            self._controller(node)
        elif kind == "table":
            self._table(node)
        elif kind == "scope":
            node.ins, node.title = [["x", ANY, 0.0]], node.title or "Scope"
            node.size, node.run = (lambda n, last: {}), (lambda v, x, m, c: ({}, m))
        elif kind == "display":  # read from the line that leads to it, see ``Built.displays``
            node.ins, node.title = [["x", ANY, 0.0]], node.title or "Display"
            node.size, node.run = (lambda n, last: {}), (lambda v, x, m, c: ({}, m))
        elif kind in OUTPUTS:
            self._output(node, kind)
        else:
            raise BlockError(f"there is no block “{kind}”")
        node.title = node.title or b["id"]
        return node

    def _ready(self, node, b):
        k = blocks.KINDS[node.type]
        s = {n: d for n, (_, d, _) in k.sets.items()} | b["set"]
        ins, outs = k.ports(s) if k.ports else (None, None)
        node.ins = [list(p) for p in (ins or k.ins)]
        names = [n for n, _ in (outs or k.outs)]
        node.outs, node.values, node.title = names, k.values, node.title or k.title
        fixed = dict(outs or k.outs)

        def size(n, last):
            if k.size:
                return dict(zip(names, k.size(s, n), strict=True))
            if all(fixed.values()):
                return fixed
            return dict.fromkeys(names, common(n.values()))

        node.size = size
        if k.memory:
            node.memory = lambda n, c: k.memory(
                common(n.values()) or 1, c.steps, c.dt.dtype, c.parts[node.id])  # fmt: skip
        if k.first:
            node.first = lambda v, m, c: dict(zip(names, k.first(v, s, m, c.dt), strict=True))
            node.then = lambda v, x, m, c: k.then(v, s, x, m, c.dt)
        else:

            def run(v, x, m, c):
                out, m = k.run(v, s, x, m, c.dt)
                return dict(zip(names, out, strict=True)), m

            node.run = run

    def _true(self, node):
        """What the simulator knows exactly."""
        name = node.type
        if name == "aircraft":
            where = AIRCRAFT
        else:
            where = {f: (name, f) for f in FIELDS[name]}
        node.outs, node.title = list(where), node.title or TITLES[name][0]
        node.real = name in ("rc", "time")
        sizes = {o: FIELDS[c][f] for o, (c, f) in where.items()}
        node.size = lambda n, last: sizes
        node.run = lambda v, x, m, c: (
            {o: jnp.atleast_1d(getattr(getattr(c.inputs, ch), f)) for o, (ch, f) in where.items()},
            m,
        )

    def _sensor(self, node):
        name, own = node.type, FIELDS[node.type]
        node.outs, node.title = list(own), node.title or TITLES[name][0]
        node.ins = [[k, FIELDS[AIRCRAFT[k][0]][AIRCRAFT[k][1]], ".".join(AIRCRAFT[k])]
                    for k in SENSORS[name]]  # fmt: skip
        node.size = lambda n, last: own
        node.values = sensors.values(name)
        node.memory = lambda n, c: sensors.memory(name, c.key, c.steps, c.dt.dtype)
        ends = np.cumsum([0, *own.values()])

        def measured(x, dtype):
            """The signal without faults, all fields in one list."""
            x = [jnp.broadcast_to(x[k], (n,)) for k, n, _ in node.ins]
            if name == "magnetometer":
                return blocks.quat_to_dcm(x[0]).T @ jnp.asarray(EARTH_FIELD, dtype)
            if name == "attitude":
                return jnp.concatenate([x[0], euler_from_quat(x[0])])
            if name == "gps":
                x.append(jnp.ones(1, dtype))
            return jnp.concatenate(x)

        def run(v, x, m, c):
            s, m = sensors.noisy(name, v, measured(x, c.dt.dtype), m, c.dt)
            return {f: s[ends[i] : ends[i + 1]] for i, f in enumerate(own)}, m

        node.run = run

    def _function(self, node, b):
        file, name = str(b["set"].get("file", "")), str(b["set"].get("name", ""))
        try:
            path = functions.path_of(file)
            known = functions.about(path)
        except CodeError as e:
            raise BlockError(str(e)) from None
        if name not in known:
            raise BlockError(f"there is no function {name} in {file}")
        about = known[name]
        node.title = node.title or name
        node.ins = [[n, size, 0.0] for n, size in about["ins"]]
        node.values = {c["name"]: (c["name"], "", c["value"], c["low"], c["high"])
                       for c in about["constants"]}  # fmt: skip
        found: dict = {}

        def size(n, last):
            """Tries the function as soon as all sizes are known."""
            wanted = [s or n[p] for p, s in about["ins"]]
            if None in wanted and about["outs"] is None:
                return dict.fromkeys(node.outs)
            wanted = [s or 1 for s in wanted]
            if found.get("sizes") != wanted:
                try:
                    trial = functions.tried(path, name, wanted)
                except CodeError as e:
                    raise BlockError(str(e)) from None
                found.clear()
                found.update(trial, sizes=wanted)
                node.outs = [o for o, _ in trial["outs"]]
                node.where = ("jax" if trial["jax"] else path.suffix[1:]).replace("py", "python")
                node.reason = "" if trial["jax"] else f"{file}, {name}: {trial['reason']}"
                node.suspect = trial["jax"]
            return dict(found["outs"])

        node.size = size
        if about["outs"] is not None:
            node.outs = [o for o, _ in about["outs"]]
        elif not any(s == 0 for _, s in about["ins"]) or not about["ins"]:
            size({p: s for p, s in about["ins"]}, True)
        else:  # to know the names of its outputs before it has any line
            try:
                size({p: s or 1 for p, s in about["ins"]}, True)
            except BlockError:
                node.outs = ["out"]
        state: dict = {}

        def loaded():
            if "call" not in state:
                fn = getattr(functions.load(path), name)
                state["fn"], state["call"] = fn, functions.in_jax(fn, about)
            return state

        def asked() -> Outside:
            if "outside" not in state:
                total = sum(n for _, n in found["outs"])
                if self.start:
                    p = functions.FunctionProgram(path, about)
                    self.programs.append(p)
                    p.prepare(found["sizes"])
                    if p.notes:
                        self.notes.append(p.notes)

                    def run(x, k, limit):
                        return p.step([float(min(k, 1)), *x], limit)
                else:
                    run = lambda x, k, limit: np.zeros(total)
                state["outside"] = self.outside(f"{node.title} ({file})", run, total)
            return state["outside"]

        def memory(n, c):
            if found["jax"]:
                return functions.jax_memory(loaded()["fn"], about, c.dt.dtype)
            asked()
            return jnp.zeros((), jnp.int32)

        def run(v, x, m, c):
            xs = [jnp.broadcast_to(x[p], (s,)) for (p, _), s in
                  zip(about["ins"], found["sizes"], strict=True)]  # fmt: skip
            constants = [v[k["name"]] for k in about["constants"]]
            if found["jax"]:
                try:
                    return loaded()["call"](xs, constants, m, c.dt)
                except CodeError:
                    raise
                except Exception as e:
                    text = str(e).splitlines()[0][:300]
                    raise BlockError(f"{type(e).__name__}: {text}") from e
            y, m = asked().ask(ask(v, x, c), m)
            return got(y), m

        def ask(v, x, c):
            xs = [jnp.broadcast_to(x[p], (s,)) for (p, _), s in
                  zip(about["ins"], found["sizes"], strict=True)]  # fmt: skip
            node.asks = 1 + len(about["constants"]) + sum(found["sizes"])
            return jnp.concatenate([jnp.stack([c.dt, *(v[k["name"]] for k in about["constants"])]),
                                    *xs])  # fmt: skip

        def got(y):
            ends = np.cumsum([0, *(s for _, s in found["outs"])])
            return {o: y[ends[i] : ends[i + 1]] for i, (o, _) in enumerate(found["outs"])}

        node.ask, node.got, node.program = ask, got, asked
        node.memory, node.run = memory, run

    def _file(self, node, b):
        ident = str(b["set"].get("file", ""))
        try:
            about = code_about(ident)
        except KeyError:
            raise BlockError(f"there is no file {ident}") from None
        except CodeError as e:
            raise BlockError(str(e)) from None
        node.title = node.title or ident.partition("/")[2]
        level, debug = about["level"], [f"/{d}" for d in about["debug"]]
        fields = [(c, f) for c in about["channels"] if c != "time" for f in FIELDS[c]]
        node.ins = [[f"{c}.{f}", FIELDS[c][f], f"{c}.{f}"] for c, f in fields]
        node.values = {p["name"]: (p["name"], "", p["value"], p["low"], p["high"])
                       for p in about["params"]}  # fmt: skip
        heads = {"all": len(self.aircraft.outputs)} if level == "actuators" else (
            dict.fromkeys(LEVELS[level], 1))  # fmt: skip
        n_cmd = sum(heads.values())
        node.outs = [*heads, *debug]
        node.size = lambda n, last: heads | dict.fromkeys(debug, 1)
        node.where = about["kind"]
        every = divisor(max(about["rates"]), self.hz)

        def vector(x, c, dt):
            parts = {ch: list(getattr(c.inputs, ch)) for ch in FIELDS}
            for ch, f in fields:
                i, n = list(FIELDS[ch]).index(f), FIELDS[ch][f]
                new = jnp.broadcast_to(x[f"{ch}.{f}"], (n,))
                parts[ch][i] = new[0] if n == 1 else new
            parts["time"][1] = dt
            return jnp.concatenate([jnp.atleast_1d(v) for fs in parts.values() for v in fs])

        def named(u, more):
            out = {"all": u[:n_cmd]} if level == "actuators" else {
                k: u[i : i + 1] for i, k in enumerate(heads)}  # fmt: skip
            return out | {d: more[i : i + 1] for i, d in enumerate(debug)}

        if about["kind"] == "jax":
            c0 = self.parts[node.id] = program.load_jax(program.path_of(ident))
            node.suspect = True
            node.memory = lambda n, c: (
                c0.init(), jnp.zeros(N_OUT, c.dt.dtype), jnp.zeros(len(debug), c.dt.dtype),
                jnp.zeros((), jnp.int32))  # fmt: skip

            def run(v, x, m, c):
                *old, k = m
                due, own = k % every == 0, c.parts["", node.id]
                new, u, *more = own(old[0], unpack(vector(x, c, every * c.dt)), every * c.dt)
                u = jnp.ravel(jnp.asarray(u, c.dt.dtype))
                u = jnp.concatenate([u, jnp.zeros(N_OUT - len(u), u.dtype)])
                d = jnp.stack([jnp.asarray(z, c.dt.dtype) for z in more[0]]) if debug else old[2]
                old = jax.tree.map(lambda a, b: jnp.where(due, a, b), (new, u, d), tuple(old))
                return named(old[1], old[2]), (*old, k + 1)

            node.run = run
            return
        what = "C++ runs" if about["kind"] == "cpp" else "Python scripts run"
        node.reason = f"{ident.partition('/')[2]}: {what} outside JAX"
        state: dict = {}

        def asked() -> Outside:
            if "outside" not in state:
                size = n_cmd + len(debug)
                if self.start:
                    p = program.Process(program.path_of(ident))
                    self.programs.append(p)
                    self.processes[node.id] = p
                    if p.notes:
                        self.notes.append(p.notes)
                    stride, last = p.stride(self.hz), np.zeros(size)

                    def run(x, k, limit):
                        if k == 0:
                            p.reset(self.hz)
                        if k % stride == 0:
                            x[SLICES["time"]["dt"]] = stride / self.hz
                            u, d = p.step(x, limit)
                            last[:] = np.concatenate([u[:n_cmd], d])
                        return last.copy()
                else:
                    run = lambda x, k, limit: np.zeros(size)
                state["outside"] = self.outside(node.title, run, size)
            return state["outside"]

        def memory(n, c):
            asked()
            return jnp.zeros((), jnp.int32)

        def run(v, x, m, c):
            y, m = asked().ask(vector(x, c, c.dt), m)
            return named(y, y[n_cmd:]), m

        node.ask, node.asks = (lambda v, x, c: vector(x, c, c.dt)), N_IN
        node.got, node.program = (lambda y: named(y, y[n_cmd:])), asked
        node.memory, node.run = memory, run

    # ---------------------------------------------------- the aircraft's own controller
    def _all(self, node, title):
        n = len(self.aircraft.outputs)
        node.outs, node.title = ["all"], node.title or title
        node.size = lambda sizes, last: {"all": n}

    @staticmethod
    def _plant(c) -> tuple:
        if c.plant is None or not isinstance(c.plant[0], Airframe):
            raise BlockError("it needs an aircraft of the editor")
        return c.plant

    @staticmethod
    def _command(x, cmd) -> Command:
        one = lambda k: x[k][0]
        aux = all_aux(cmd.aux).at[1].set(one("flaps")).at[3].set(one("transition"))
        for i in range(1, 7):
            if f"aux{i}" in x:
                aux = aux.at[3 + i].set(one(f"aux{i}"))
        sticks = jnp.stack([one(k) for k in ("roll", "pitch", "yaw", "throttle")])
        return Command(sticks=sticks, mode=one("mode") if "mode" in x else cmd.mode,
                       trim=cmd.trim, aux=aux)  # fmt: skip

    def _controller(self, node):
        self._all(node, "Built-in controller")
        node.ins = [[k, 1, STICKS[k]] for k in ("roll", "pitch", "yaw", "throttle")]
        node.ins += [["mode", 1, "rc.mode"], ["flaps", 1, STICKS["flaps"]],
                     ["transition", 1, STICKS["transition"]], ["gyro", 3, "imu.gyro"],
                     ["quat", 4, "attitude.quat"], ["velocity", 3, "velocity.ned"]]  # fmt: skip
        node.memory = lambda n, c: (
            jnp.zeros(Airframe.n_ctrl, c.dt.dtype),
            jnp.ones((), c.dt.dtype),
        )

        def run(v, x, m, c):
            vehicle, env, state, cmd = self._plant(c)
            rb, quat = state.rb, x["quat"]
            r = blocks.quat_to_dcm(quat)
            rb = eqx.tree_at(lambda b: (b.omega, b.quat, b.vel), rb,
                             (x["gyro"], quat, r.T @ x["velocity"]))  # fmt: skip
            fresh = vehicle.make_state(rb).ctrl
            s = eqx.tree_at(lambda s: (s.rb, s.ctrl), state,
                            (rb, jnp.where(m[1] > 0, fresh, m[0])))  # fmt: skip
            act, ctrl, _ = vehicle.control(s, self._command(x, cmd), c.dt, env)
            return {"all": vehicle.as_shares(act)}, (ctrl, jnp.zeros_like(m[1]))

        node.run = run

    def _table(self, node):
        self._all(node, "Sticks to outputs")
        aux = {f"aux{i}": "rc.aux" for i in range(1, 7)}
        node.ins = [[k, 1, STICKS.get(k) or aux[k]] for k in FUNCTIONS]

        def run(v, x, m, c):
            vehicle, _, _, cmd = self._plant(c)
            cmd = self._command(x, cmd)
            act = vehicle.by_table(vehicle.functions(cmd), jnp.clip(cmd.aux[2], 0.0, 1.0))
            return {"all": vehicle.as_shares(act)}, m

        node.run = run

    def _output(self, node, kind):
        level = kind.removeprefix("out_")
        node.title = node.title or OUTPUTS[kind][0]
        if level == "actuators":
            names = self.aircraft.outputs
            node.ins = [["all", len(names), 0.0], *([n, 1, None] for n in names)]
            if len(names) > N_OUT:
                raise BlockError(f"at most {N_OUT} outputs, this aircraft has {len(names)}")
        else:
            node.ins = [[k, 1, f"rc.{k}" if level == "sticks" else 0.0] for k in LEVELS[level]]
        node.size = lambda n, last: {}

        def run(v, x, m, c):
            if level != "actuators":
                return {"": jnp.concatenate([x[k] for k in LEVELS[level]])}, m
            u = jnp.broadcast_to(x["all"], (len(names),))
            for i, n in enumerate(names):
                if n in x:
                    u = u.at[i].set(x[n][0])
            return {"": u}, m

        node.run = run


_about: dict[tuple, dict] = {}


def code_about(ident: str) -> dict:
    """What a file with flight code reads and writes. Starts it once."""
    path = program.path_of(ident)
    key = (ident, str(path), path.stat().st_mtime_ns)
    if key not in _about:
        kind = program.kind_of(path)
        text = path.read_text(encoding="utf-8")
        used = [c for c in FIELDS if re.search(rf"\.{c}\b", text)] or list(FIELDS)
        if kind == "jax":
            c = program.load_jax(path)
            found = {"level": c.level, "rates": [c.rate], "debug": list(c.debug), "params": []}
        else:
            p = program.Process(path)
            try:
                found = {"level": p.level, "rates": p.rates, "debug": p.debug,
                         "params": p.params}  # fmt: skip
                used = p.channels if p.channels is not None else used
            finally:
                p.close()
        _about[key] = {"kind": kind, "channels": [c for c in FIELDS if c in used], **found}
    return _about[key]


# ------------------------------------------------------------------------ the controller
class Plan:
    """The wiring: everything about a diagram that isn't a number."""

    def __init__(self, nodes, order, lines, sizes, sink, seed, hz):
        self.nodes: dict[str, Node] = nodes
        self.order, self.lines, self.sizes = order, lines, sizes
        self.sink, self.seed, self.hz = sink, seed, hz
        #: every output of every block, as (block, output, size)
        self.wires = [(b, o, sizes[b, o]) for b in order for o in nodes[b].outs]
        self.scopes = [b for b in order if nodes[b].type == "scope"]
        self._cut()

    def _cut(self):
        """Into stages, between which programs outside of JAX are asked."""
        ready: dict[str, int] = {}  # block -> stage from which its outputs are known
        self.at: list[list[str]] = [[]]
        self.asked: list[list[str]] = []
        for b in self.order:
            node = self.nodes[b]
            before = [] if node.first else [
                ready[self.lines[b, k][0]]
                for k, *_ in node.ins if (b, k) in self.lines]  # fmt: skip
            s = max(before, default=0)
            if node.reason:
                while len(self.asked) <= s:
                    self.asked.append([])
                    self.at.append([])
                self.asked[s].append(b)
                ready[b] = s + 1
            elif b != self.sink:
                self.at[s].append(b)
                ready[b] = s
        self.at[-1].append(self.sink)  # the command comes last
        self.stages = len(self.asked)

    def inputs(self, node: Node, out: dict, c: Context) -> dict:
        x = {}
        for name, _, default in node.ins:
            source = self.lines.get((node.id, name))
            if source is not None:
                x[name] = out[source]
            elif isinstance(default, str):
                channel, _, f = default.partition(".")
                x[name] = jnp.atleast_1d(getattr(getattr(c.inputs, channel), f))
                if f == "aux":
                    x[name] = x[name][int(name[3:]) - 1 :][:1]
            elif default is not None:
                x[name] = jnp.full((1,), default, c.dt.dtype)
        return x


class Diagram(JaxController):
    values: dict  # block -> constant -> number
    parts: dict  # block -> JAX controller from a file
    plan: Plan = eqx.field(static=True)
    level: str = eqx.field(static=True)
    rate: float = eqx.field(static=True)
    debug: tuple = eqx.field(static=True)  # names of all values on lines and scopes
    outside: bool = eqx.field(static=True)

    def _context(self, inputs, dt, plant) -> Context:
        dt = jnp.asarray(dt, inputs.time.t.dtype)
        parts = dict(self.values) | {("", k): v for k, v in self.parts.items()}
        return Context(inputs, dt, plant, parts, 1.0 / self.plan.hz)

    def init(self):
        p = self.plan
        zero = unpack(jnp.zeros(N_IN))
        c, out = self._context(zero, 1.0 / p.hz, None), {}
        for i, b in enumerate(p.order):
            node = p.nodes[b]
            if node.memory:
                c.key = jax.random.fold_in(jax.random.PRNGKey(p.seed), i)
                n = {k: p.sizes.get(p.lines.get((b, k)), 1) for k, *_ in node.ins}
                out[b] = node.memory(n, c)
        return out

    def __call__(self, memory, inputs, dt):
        return self.fly(memory, inputs, dt, None)

    def fly(self, memory, inputs, dt, plant):
        p, out, mem, u = self.plan, {}, dict(memory), None
        c = self._context(inputs, dt, plant)
        for b in p.order:
            u = self._block(b, c, out, mem, u)
        self._end(c, out, mem)
        return mem, u, self._seen(c, out)

    def stage(self, i, memory, inputs, dt, plant, signals, answer):
        """The part between two questions to programs outside of JAX. ``signals`` keeps what is on
        the lines. Returns memory, command (at the end), signals and the next question."""
        p, mem, u, at = self.plan, dict(memory), None, 0
        c, out = self._context(inputs, dt, plant), {}
        for b, o, n in p.wires:
            out[b, o] = signals[at : at + n]
            at += n
        at = 0
        for b in p.asked[i - 1] if i else ():
            n = sum(p.sizes[b, o] for o in p.nodes[b].outs)
            found = p.nodes[b].got(jnp.asarray(answer[at : at + n], signals.dtype))
            out |= {(b, o): found[o] for o in p.nodes[b].outs}
            at += n
        for b in p.at[i]:
            u = self._block(b, c, out, mem, u)
        ask = jnp.zeros(0)
        if i == p.stages:
            self._end(c, out, mem)
        else:
            ask = jnp.concatenate([
                p.nodes[b].ask(self.values.get(b, {}), p.inputs(p.nodes[b], out, c), c)
                for b in p.asked[i]])  # fmt: skip
        return mem, u, self._seen(c, out), ask

    def _block(self, b, c, out, mem, u):
        p, node, v = self.plan, self.plan.nodes[b], self.values.get(b, {})
        if node.first:
            found = node.first(v, mem[b], c)
        else:
            found, new = node.run(v, p.inputs(node, out, c), mem.get(b, ()), c)
            if node.memory:
                mem[b] = new
            if b == p.sink:
                return found[""]
        for name in node.outs:
            out[b, name] = jnp.broadcast_to(found[name], (p.sizes[b, name],))
        return u

    def _end(self, c, out, mem):
        """Blocks that answer from their memory read their inputs last."""
        p = self.plan
        for b in p.order:
            node = p.nodes[b]
            if node.then:
                new = node.then(self.values.get(b, {}), p.inputs(node, out, c), mem[b], c)
                mem[b] = jax.tree.map(lambda a, o: jnp.broadcast_to(a, o.shape), new, mem[b])

    def _seen(self, c, out):
        p = self.plan
        seen = [out[b, o] for b, o, _ in p.wires]
        seen += [p.inputs(p.nodes[b], out, c)["x"] for b in p.scopes]
        return jnp.concatenate(seen) if seen else jnp.zeros(0)


#: Settings of a display: title, start, choices, lowest, highest
DISPLAY = {
    "unit": ["Unit", "", None],
    "decimals": ["Decimals", 2, None, 0, 6],
    "names": ["Names of the values", "", None],
    "rate": ["Values per second in the log", 30, None, 1, 10000],
}


def _between(x, low, high, usual):
    try:
        return min(max(float(x), low), high)
    except ValueError:
        return usual


# --------------------------------------------------------------------------------- build
@dataclass
class Built:
    """What came out of a diagram, also if it can't fly."""

    problems: list[dict] = field(default_factory=list)  # {block, text}
    nodes: dict[str, Node] = field(default_factory=dict)
    sizes: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    diagram: Diagram | None = None
    maker: Maker | None = None
    level: str = ""

    def constants(self) -> list[dict]:
        """All of them, as the Constants panel shows them. ``value`` is for everyone."""
        return [
            {"name": f"{n.id}.{k}", "title": title, "group": n.title, "unit": unit,
             "value": float(self.diagram.values[n.id][k]), "low": low, "high": high}
            for n in self.nodes.values() if self.diagram and n.id in self.diagram.values
            for k, (title, unit, _, low, high) in n.values.items()
        ]  # fmt: skip

    def put(self, name: str, value: float):
        """One constant. Nothing has to be compiled for it."""
        block, _, k = name.partition(".")
        _, _, _, low, high = self.nodes[block].values[k]
        old = self.diagram.values
        new = {**old[block], k: jnp.asarray(min(max(value, low), high), jnp.float32)}
        self.diagram = eqx.tree_at(lambda d: d.values, self.diagram, {**old, block: new})

    def renumber(self, doc: dict, own: dict):
        """The constants of a changed file, and those of this aircraft."""
        for b in doc["blocks"]:
            node = self.nodes[b["id"]]
            for k, v in node.values.items():
                self.put(f"{b['id']}.{k}", own.get(f"{b['id']}.{k}", b["values"].get(k, v[2])))

    def displays(self, doc: dict) -> list[dict]:
        """What the board shows in flight, from top to bottom as drawn. ``at``, ``n``: where its
        values are among ``Diagram.debug``; n = 0: no line leads to it."""
        if self.diagram is None:
            return []
        start, at = {}, 0
        for b, o, n in self.diagram.plan.wires:
            start[b, o] = at, n
            at += n
        out = []
        blocks = [b for b in doc["blocks"] if b["type"] == "display"]
        for b in sorted(blocks, key=lambda b: (b["at"][1], b["at"][0])):
            s = {k: x[1] for k, x in DISPLAY.items()} | b["set"]
            first, n = start.get(self.lines.get((b["id"], "x")), (0, 0))
            out.append({
                "block": b["id"], "title": b["title"] or b["id"], "unit": str(s["unit"])[:20],
                "decimals": int(_between(s["decimals"], 0, 6, 2)),
                "names": [x.strip()[:20] for x in str(s["names"]).split(",") if x.strip()][:n],
                "rate": float(_between(s["rate"], 1, self.diagram.rate, 30)), "at": first, "n": n,
            })  # fmt: skip
        return out

    def ports(self) -> dict:
        """For the canvas: names and sizes of all ports, 0: open."""
        out = {}
        for n in self.nodes.values():
            size = lambda name, n=n: self.sizes.get((n.id, name)) or 0
            out[n.id] = {
                "ins": [[k, s, "" if d is None else str(d)] for k, s, d in n.ins],
                "outs": [[k, size(k)] for k in n.outs], "title": n.title, "real": n.real,
                "where": n.where, "reason": n.reason, "loop": n.first is not None,
                "values": {k: list(v) for k, v in n.values.items()},
            }  # fmt: skip
        return out

    def reasons(self) -> list[dict]:
        """Why it isn't differentiable, without having looked at gradients."""
        return [{"block": n.id, "text": n.reason} for n in self.nodes.values() if n.reason]

    def close(self):
        if self.maker is not None:
            self.maker.close()


def build(doc: dict, aircraft: Aircraft, values: dict | None = None, run: bool = True) -> Built:
    """``values``: constants of this aircraft, "<block>.<name>" -> number. ``run``: start the
    programs of blocks outside of JAX; without it they answer 0."""
    doc = checked(doc)
    every = divisor(doc["rate"], aircraft.hz)
    hz = aircraft.hz / every
    out = Built(maker=Maker(aircraft, hz, run))
    bad = lambda block, text: out.problems.append({"block": block, "text": text})
    broken = set()
    for b in doc["blocks"]:
        try:
            out.nodes[b["id"]] = out.maker.make(b)
        except BlockError as e:
            broken.add(b["id"])
            bad(b["id"], str(e))
    nodes = out.nodes
    for a, o, b, i in doc["lines"]:
        if {a, b} & broken:
            continue
        if a not in nodes or b not in nodes:
            bad(b if b in nodes else a if a in nodes else "", "a line leads to nowhere")
        elif o not in nodes[a].outs:
            bad(a, f"it has no output “{o}”")
        elif i not in [p[0] for p in nodes[b].ins]:
            whose = "this aircraft has" if nodes[b].type == "out_actuators" else "it has"
            what = "output" if nodes[b].type == "out_actuators" else "input"
            bad(b, f"{whose} no {what} “{i}”")
        elif (b, i) in out.lines:
            bad(b, f"two lines lead to “{i}”")
        else:
            out.lines[b, i] = (a, o)
    sinks = [n.id for n in nodes.values() if n.type in OUTPUTS]
    if len(sinks) != 1:
        text = "only one block may give the command: motors and surfaces, torque or sticks"
        if not sinks:
            text = "a diagram needs one block of the group Outputs"
        for b in sinks or [""]:
            bad(b, text)
    order = _order(out, bad)
    _sizes(out, bad, broken)
    seen = sum(out.sizes.get(out.lines.get((n.id, "x")), 1) or 1
               for n in nodes.values() if n.type == "scope")  # fmt: skip
    if seen > N_DEBUG:
        bad("", f"the scopes show {seen} values, at most {N_DEBUG} are possible")
    lit = [out.lines.get((n.id, "x")) for n in nodes.values() if n.type == "display"]
    shown = sum(out.sizes.get(x) or 1 for x in lit if x)
    if shown > MAX_SHOWN:
        bad("", f"the displays show {shown} values, at most {MAX_SHOWN} are possible")
    if out.problems:
        out.close()
        return out
    own, numbers = values or {}, {}
    for b in doc["blocks"]:
        n = nodes[b["id"]]
        if n.values:
            f = lambda k, v, n=n, b=b: min(max(
                own.get(f"{n.id}.{k}", b["values"].get(k, v[2])), v[3]), v[4])  # fmt: skip
            numbers[n.id] = {k: jnp.asarray(f(k, v), jnp.float32) for k, v in n.values.items()}
    plan = Plan(nodes, order, out.lines, out.sizes, sinks[0], doc["seed"], hz)
    names = [f"{b}.{o}.{i}" for b, o, n in plan.wires for i in range(n)]
    for b in plan.scopes:
        n = out.sizes.get(out.lines.get((b, "x")), 1)
        title = nodes[b].title if nodes[b].title != "Scope" else b
        names += [f"scope:{title}" + (f" {i + 1}" if n > 1 else "") for i in range(n)]
    out.level = nodes[sinks[0]].type.removeprefix("out_")
    out.diagram = Diagram(
        values=numbers, parts=out.maker.parts, plan=plan, level=out.level, rate=hz,
        debug=tuple(names), outside=any(n.reason for n in nodes.values()),
    )  # fmt: skip
    try:
        out.diagram.init()  # starts the programs
    except (BlockError, CodeError) as e:
        bad(getattr(e, "block", ""), str(e))
        out.diagram = None
        out.close()
    return out


def _order(out: Built, bad) -> list[str]:
    """Every block after those it gets signals from; the ones with an answer from memory first."""
    nodes = out.nodes
    needs = {b: {a for (to, _), (a, _) in out.lines.items() if to == b} for b in nodes}
    for b, n in nodes.items():
        if n.first:
            needs[b] = set()
    order, left = [], dict(needs)
    while ready := [b for b, n in left.items() if not n & left.keys()]:
        order += ready
        for b in ready:
            del left[b]
    while ends := [b for b in left if not any(b in n for n in left.values())]:
        for b in ends:  # only behind the loop
            del left[b]
    for b in left:
        bad(b, "it is part of a loop without a delay or integrator, so nothing can come first")
    return order


def _sizes(out: Built, bad, broken):
    """Sizes of all signals, from block to block until nothing changes any more."""
    given, failed = {}, set()
    for last in (False, True):
        for _ in range(len(out.nodes) + 1):
            before = dict(given)
            for b, node in out.nodes.items():
                if b in failed:
                    continue
                n = {k: given.get(out.lines[b, k]) if (b, k) in out.lines else 1
                     for k, *_ in node.ins}  # fmt: skip
                if last:
                    n = {k: s or 1 for k, s in n.items()}
                try:
                    given |= {(b, k): s for k, s in node.size(n, last).items() if s is not None}
                except BlockError as e:
                    failed.add(b)
                    bad(b, str(e))
            if given == before:
                break
    out.sizes = given
    for b, node in out.nodes.items():
        for k, size, _ in node.ins:
            n = given.get(out.lines.get((b, k)))
            if size and n is not None and n not in (1, size):
                bad(b, f"“{k}” takes {size} value{'s' * (size > 1)}, the line brings {n}")


# ---------------------------------------------------------------------------- ready-made
def _doc(title, blocks, lines, rate=480.0) -> dict:
    found = [{"id": i, "type": t, "title": "", "at": at, "set": s, "values": {}}
             for i, t, at, s in blocks]  # fmt: skip
    return checked({"format": FORMAT, "title": title, "rate": rate, "seed": 0, "blocks": found,
                    "lines": lines})  # fmt: skip


def ready(ident: str, file: str = "") -> dict:
    """The ready-made diagrams."""
    if ident == "ready/direct":
        on = ("roll", "pitch", "yaw", "throttle", "flaps", "transition")
        return _doc("Direct", [("remote", "rc", [40, 80], {}), ("table", "table", [340, 80], {}),
                               ("outputs", "out_actuators", [640, 80], {})],
                    [*(["remote", k, "table", k] for k in on),
                     ["table", "all", "outputs", "all"]])  # fmt: skip
    if ident == "ready/stabilised":
        on = ("roll", "pitch", "yaw", "throttle", "mode", "flaps", "transition")
        return _doc(
            "Stabilised",
            [("remote", "rc", [40, 80], {}), ("aircraft", "aircraft", [40, 400], {}),
             ("controller", "controller", [360, 160], {}),
             ("outputs", "out_actuators", [680, 160], {})],
            [*(["remote", k, "controller", k] for k in on),
             ["aircraft", "rates", "controller", "gyro"],
             ["aircraft", "quat", "controller", "quat"],
             ["aircraft", "velocity", "controller", "velocity"],
             ["controller", "all", "outputs", "all"]],
        )  # fmt: skip
    if ident != "ready/code":
        raise KeyError(ident)
    about = code_about(file)
    channels = [c for c in about["channels"] if c != "time"]
    y, places = 40, []
    for c in channels:
        if c not in SENSORS or c in ("gps", "magnetometer"):  # the aircraft doesn't give these
            places.append((c if c != "rc" else "remote", c, [40, y], {}))
            y += 70 + 20 * len(FIELDS[c])
    gives = {v: o for o, v in AIRCRAFT.items()}
    lines = [[p[0], f, "code", f"{p[1]}.{f}"] for p in places for f in FIELDS[p[1]]]
    true = [(c, f) for c in channels for f in FIELDS[c] if (c, f) in gives]
    lines += [["aircraft", gives[v], "code", ".".join(v)] for v in true]
    if true:
        places.append(("aircraft", "aircraft", [40, y], {}))
    level = about["level"]
    ports = ("all",) if level == "actuators" else LEVELS[level]
    return _doc(
        file.partition("/")[2],
        [*places, ("code", "file", [360, 80], {"file": file}),
         ("outputs", f"out_{level}", [680, 80], {})],
        [*lines,
         *(["code", k, "outputs", k] for k in ports)],
    )  # fmt: skip


def uses(ident: str, kind: str) -> bool:
    """Whether a diagram has a block of this type."""
    try:
        return any(b["type"] == kind for b in read(ident)["blocks"])
    except (CodeError, KeyError):
        return False


def catalogue() -> dict:
    """All blocks for the canvas."""
    out = []
    for name, (title, text) in TITLES.items():
        noisy = name in SENSORS
        out.append({"type": name, "title": title, "group": "Sensors" if noisy else "Inputs",
                    "text": text, "sets": {},
                    "values": {k: list(v) for k, v in sensors.values(name).items()}
                    if noisy else {}})  # fmt: skip
    for name, k in blocks.KINDS.items():
        out.append({"type": name, "title": k.title, "group": k.group, "text": k.text,
                    "sets": {s: [t, d, list(c) if c else None] for s, (t, d, c) in k.sets.items()},
                    "values": {v: list(x) for v, x in k.values.items()}})  # fmt: skip
    out.append({"type": "controller", "title": "Built-in controller", "group": "Controllers",
                "text": "Acro and Angle for hovering, bank and pitch hold for wing flight, with "
                "the values of this control setup.", "sets": {}, "values": {}})  # fmt: skip
    out.append(
        {
            "type": "table",
            "title": "Sticks to outputs",
            "group": "Controllers",
            "text": "The table of this control setup.",
            "sets": {},
            "values": {},
        }
    )
    out.append({"type": "scope", "title": "Scope", "group": "Outputs", "sets": {}, "values": {},
                "text": "Shows a signal as curves in flight and records it."})  # fmt: skip
    out.append({"type": "display", "title": "Display", "group": "Outputs", "sets": DISPLAY,
                "values": {}, "text": "Shows its numbers on the board at the left in flight. "
                "Their curves can be switched on there; they are then recorded, too."})  # fmt: skip
    for name, (title, text) in OUTPUTS.items():
        out.append({"type": name, "title": title, "group": "Outputs", "text": text, "sets": {},
                    "values": {}})  # fmt: skip
    return {"blocks": out, "functions": functions.listing(),
            "folder": str(functions.folder().resolve())}  # fmt: skip


# ----------------------------------------------------------------------- differentiable?
def differentiable(built: Built, plant, look) -> dict:
    """{yes, reasons: [{block, text}], notes: [...]}: gradients of the outputs by inputs and
    constants at several points. ``plant``: (vehicle, env, state, command) of a flight;
    ``look(state, command)`` gives the channels."""
    reasons, notes = built.reasons(), []
    if built.diagram is None or reasons:
        return {"yes": False, "reasons": reasons, "notes": notes}
    d, dt = built.diagram, 1.0 / built.diagram.plan.hz
    vehicle, env, state, cmd = plant
    where = d.plan.nodes
    zero, memory = unpack(look(state, cmd)), d.init()

    def alone(b, x, v, key):
        """Two updates of one block."""
        node, c, m = where[b], d._context(zero, dt, plant), memory.get(b, ())
        c.parts["", b] = d.parts.get(b)
        total = 0.0
        for k in range(2):
            out, m = node.run(v, jax.tree.map(lambda a, k=k: a * (1 + 0.1 * k), x), m, c)
            for y in out.values():
                key, sub = jax.random.split(key)
                total = total + jnp.sum(y * (0.5 + jax.random.uniform(sub, y.shape)))
        return total

    size = lambda b, k, s: s or d.plan.sizes.get(d.plan.lines.get((b, k)), 1)
    for b, node in where.items():
        if not node.suspect:
            continue
        shape = {k: size(b, k, s) for k, s, _ in node.ins}
        grad, flat = jax.jit(jax.grad(alone, argnums=(1, 2)), static_argnums=0), True
        for i in range(4):
            key = jax.random.PRNGKey(i)
            x = {k: jax.random.normal(jax.random.fold_in(key, j), (n,)) * (0.0 if i == 0 else 1.0)
                 for j, (k, n) in enumerate(shape.items())}  # fmt: skip
            try:
                g = jax.tree.leaves(grad(b, x, d.values.get(b, {}), key))
            except Exception as e:  # noqa: BLE001 - whatever it does when it is traced
                text = str(e).splitlines()[0][:200] if str(e) else ""
                reasons.append({"block": b, "text": f"{node.title}: {type(e).__name__}: {text}"})
                break
            if not all(np.isfinite(np.asarray(a)).all() for a in g):
                at = "with all inputs at 0" if i == 0 else "at ordinary inputs"
                reasons.append({"block": b, "text": f"{node.title}: its gradient isn't a number "
                                f"{at} (a square root or a length at 0?)"})  # fmt: skip
                break
            flat = flat and not any(np.any(np.asarray(a)) for a in g)
        else:
            if flat and shape:
                notes.append({"block": b, "text": f"{node.title}: its gradient is 0 everywhere, "
                              "so training can't learn through it"})  # fmt: skip
    if reasons:
        return {"yes": False, "reasons": reasons, "notes": notes}

    def whole(numbers, state, cmd):
        c, m, total = eqx.tree_at(lambda c: (c.values, c.parts), d, numbers), memory, 0.0
        for _ in range(2):
            m, u, _ = c.fly(m, unpack(look(state, cmd)), dt, (vehicle, env, state, cmd))
            total = total + jnp.sum(u * (1.0 + jnp.arange(u.shape[0])))
        return total

    grad = eqx.filter_jit(eqx.filter_grad(lambda a: whole(*a)))
    for i in range(3):
        key = jax.random.PRNGKey(10 + i)
        rb = state.rb
        move = lambda a, k, key=key, i=i: a + i * 0.3 * jax.random.normal(
            jax.random.fold_in(key, k), a.shape, a.dtype)  # fmt: skip
        q = move(rb.quat, 0)
        new = (q / jnp.sqrt(jnp.sum(q * q)), move(rb.vel, 1), move(rb.omega, 2))
        moved = eqx.tree_at(lambda s: (s.rb.quat, s.rb.vel, s.rb.omega), state, new)
        sticks = cmd.sticks.at[3].set(0.4 + 0.1 * i)
        now = Command(sticks=sticks, mode=cmd.mode, trim=cmd.trim, aux=cmd.aux)
        try:
            g = jax.tree.leaves(grad(((d.values, d.parts), moved, now)))
        except Exception as e:  # noqa: BLE001
            text = str(e).splitlines()[0][:200] if str(e) else ""
            return {"yes": False, "notes": notes,
                    "reasons": [{"block": "", "text": f"{type(e).__name__}: {text}"}]}  # fmt: skip
        if not all(np.isfinite(np.asarray(a)).all() for a in g if a is not None):
            why = {"block": "", "text": "a gradient of the whole isn't a number"}
            return {"yes": False, "reasons": [why], "notes": notes}
    return {"yes": True, "reasons": [], "notes": notes}


def controller(ident: str, vehicle, hz: float = 480.0, names: list[str] | None = None) -> Diagram:
    """A diagram as a ``JaxController``, for example for ``loop.rollout`` and for training."""
    outputs = names or [f"output_{i + 1}" for i in range(vehicle.n_act)]
    built = build(read(ident), Aircraft(outputs, hz))
    if built.diagram is None:
        raise CodeError("; ".join(f"{p['block']}: {p['text']}" for p in built.problems))
    return built.diagram
