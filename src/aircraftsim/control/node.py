"""Flight code in Python: functions with ``@node(rate=...)`` that read channels and publish
commands. The file runs in a process of its own (``main``) and talks to the simulation over its
standard input and output (see ``program.py``).

Example::

    from aircraftsim.control import Pub, Sub, node, param

    kp = param("kp", 0.02, 0, 1)

    @node(rate=480)
    def damp(rc=Sub("/rc"), imu=Sub("/imu"), cmd=Pub("/cmd/torque")):
        cmd.send(roll=-kp.value * imu.gyro[0], pitch=0, yaw=0, throttle=rc.throttle)
"""

from __future__ import annotations

import inspect
import json
import math
import os
import struct
import sys
import traceback

import numpy as np

from .channels import FIELDS, LEVELS, N_DEBUG, N_IN, N_OUT, SLICES, TYPES

STEP, RESET, PARAM = 1, 2, 3  # kinds of messages; every message has HEAD, then its data
HEAD = struct.Struct("<ii")  # kind, number of floats that follow
OK, ERROR = 0, 1  # answers: OK with N_OUT + N_DEBUG floats, ERROR with bytes of text


class Sub:
    """A channel to read, as the default value of a node's argument."""

    def __init__(self, topic: str):
        self.name = topic.strip("/")
        if self.name not in FIELDS:
            known = ", ".join(f"/{c}" for c in FIELDS)
            raise ValueError(f"there is no channel {topic!r}. Channels: {known}")


class Pub:
    """A command (``/cmd/sticks``, ``/cmd/torque``, ``/cmd/actuators``) or a value of your own to
    watch (``/debug/<name>``)."""

    def __init__(self, topic: str):
        self.topic = topic
        kind, _, self.name = topic.strip("/").partition("/")
        self.debug = kind == "debug" and bool(self.name)
        if not self.debug and (kind != "cmd" or self.name not in LEVELS):
            known = ", ".join(f"/cmd/{x}" for x in LEVELS)
            raise ValueError(f"nothing listens to {topic!r}. Use {known} or /debug/<name>")
        self.values = [0.0] * N_OUT

    def send(self, *values, **named):
        """The values in order, or by name: ``send(roll=0.1, throttle=0.4)``. A name that is left
        out keeps the value from before."""
        if len(values) == 1 and np.ndim(values[0]):
            values = tuple(values[0])
        names = LEVELS.get(self.name, ()) if not self.debug else ()
        limit = 1 if self.debug else len(names) or N_OUT
        if len(values) > limit:
            raise ValueError(f"{self.topic} takes at most {limit} values, not {len(values)}")
        for i, v in enumerate(values):
            self.values[i] = float(v)
        for k, v in named.items():
            if k not in names:
                raise ValueError(f"{self.topic} has no value {k!r}. Values: {', '.join(names)}")
            self.values[names.index(k)] = float(v)


class Param:
    def __init__(self, name, value, low, high):
        self.name, self.default, self.low, self.high = name, float(value), float(low), float(high)
        self.value = self.default


class _Script:
    """What a file has defined."""

    def __init__(self):
        self.nodes: list[tuple] = []  # function, rate, subscriptions, publishers
        self.params: dict[str, Param] = {}


_script = _Script()


def node(rate: float):
    """Call this function ``rate`` times per second of simulated time."""
    if not (isinstance(rate, int | float) and rate > 0):
        raise ValueError("rate must be a positive number [Hz]: @node(rate=100)")

    def add(fn):
        subs, pubs = {}, {}
        for name, p in inspect.signature(fn).parameters.items():
            if isinstance(p.default, Sub):
                subs[name] = p.default.name
            elif isinstance(p.default, Pub):
                pubs[name] = p.default
            else:
                raise ValueError(f'{fn.__name__}: argument {name} needs =Sub("/…") or =Pub("/…")')
        _script.nodes.append((fn, float(rate), subs, pubs))
        return fn

    return add


def param(name: str, value: float, low: float = -1e6, high: float = 1e6) -> Param:
    """A number that can be changed in the viewer while the aircraft flies: ``p.value``."""
    if name in _script.params:
        raise ValueError(f"there are two parameters {name!r}")
    p = _script.params[name] = Param(name, value, low, high)
    return p


def divisor(rate: float, physics_hz: float) -> int:
    """Physics steps between two updates: the nearest whole number."""
    return max(1, round(physics_hz / rate))


class Host:
    """Runs a script: loads it, and calls its nodes when it is their turn."""

    def __init__(self, path: str):
        self.path = path
        with open(path, encoding="utf-8") as fh:
            self.code = compile(fh.read(), path, "exec")
        self.changed: dict[str, float] = {}
        self.hz = 480.0
        self.load()

    def load(self):
        global _script
        _script = _Script()
        exec(self.code, {"__name__": "flight_code", "__file__": self.path})
        self.script, self.k = _script, 0
        nodes = self.script.nodes
        if not nodes:
            raise ValueError("no function with @node(rate=...) in this file")
        pubs = [p for *_, out in nodes for p in out.values()]
        self.cmd = [p for p in pubs if not p.debug]
        self.debug = [p for p in pubs if p.debug]
        if len(self.cmd) != 1:
            raise ValueError(f"exactly one node must publish one /cmd channel, not {len(self.cmd)}")
        if len({p.name for p in self.debug}) != len(self.debug) or len(self.debug) > N_DEBUG:
            raise ValueError(f"at most {N_DEBUG} /debug channels, each published once")
        for k, v in self.changed.items():
            if k in self.script.params:
                self.script.params[k].value = v

    def about(self) -> dict:
        return {
            "level": self.cmd[0].name,
            "rates": [rate for _, rate, *_ in self.script.nodes],
            "debug": [p.name for p in self.debug],
            "channels": sorted({c for *_, subs, _ in self.script.nodes for c in subs.values()}),
            "params": [
                {"name": p.name, "value": p.default, "low": p.low, "high": p.high}
                for p in self.script.params.values()
            ],
        }

    def reset(self, physics_hz: float):
        self.hz = physics_hz
        self.load()
        self.every = [divisor(rate, physics_hz) for _, rate, *_ in self.script.nodes]
        self.stride = math.gcd(*self.every)

    def step(self, v: np.ndarray) -> list[float]:
        for (fn, _, subs, pubs), every in zip(self.script.nodes, self.every, strict=True):
            if self.k % every == 0:
                args = {arg: self._read(name, v, every) for arg, name in subs.items()}
                fn(**args, **pubs)
        self.k += self.stride
        debug = [p.values[0] for p in self.debug]
        return [*self.cmd[0].values, *debug, *[0.0] * (N_DEBUG - len(debug))]

    def _read(self, name: str, v: np.ndarray, every: int):
        get = lambda s: float(v[s.start]) if s.stop - s.start == 1 else v[s].astype(float)
        out = TYPES[name](*(get(s) for s in SLICES[name].values()))
        return out._replace(dt=every / self.hz) if name == "time" else out

    def set(self, index: int, value: float):
        p = list(self.script.params.values())[index]
        p.value = self.changed[p.name] = min(max(value, p.low), p.high)


def _reason(path: str) -> str:
    """The error with its line in the user's file, without the lines of this one."""
    kind, e, tb = sys.exc_info()
    lines = [f for f in traceback.extract_tb(tb) if f.filename == path]
    text = "".join(traceback.format_exception_only(kind, e)).strip()
    return f"line {lines[-1].lineno}: {text}" if lines else text


def main(path: str):
    # What the script prints goes to the log; the real output belongs to the simulation.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout.reconfigure(line_buffering=True)
    read = sys.stdin.buffer

    def fail():
        text = _reason(path).encode()[:4000]
        out.write(HEAD.pack(ERROR, len(text)) + text)
        out.flush()

    try:
        host = Host(path)
        about = json.dumps(host.about()).encode()
    except BaseException:  # noqa: BLE001 - whatever the file does, also exit()
        fail()
        return
    out.write(HEAD.pack(OK, len(about)) + about)
    out.flush()
    while len(head := read.read(HEAD.size)) == HEAD.size:
        kind, n = HEAD.unpack(head)
        data = np.frombuffer(read.read(4 * n), dtype="<f4")
        try:
            if kind == STEP:
                assert n == N_IN
                answer = host.step(data)
            else:
                host.reset(float(data[0])) if kind == RESET else host.set(int(data[0]), data[1])
                answer = []
            body = np.asarray(answer, dtype="<f4").tobytes()
            out.write(HEAD.pack(OK, len(body)) + body)
            out.flush()
        except BaseException:  # noqa: BLE001
            fail()
