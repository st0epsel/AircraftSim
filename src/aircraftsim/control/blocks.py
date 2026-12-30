"""The ready-made blocks of a diagram. Concept: docs/concepts/block-diagrams.md, section 3.

A signal is a one-dimensional array. A block is a pure function of its constants, inputs and
memory; its size is fixed, so that each can be written in C++ one day."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import jax.numpy as jnp

from ..fdm.rotations import quat_to_dcm
from ..fdm.smooth import safe_sqrt
from .sensors import read_back

ANY = 0  # size of a port: that of what is connected
BIG = 1e6
MAX_PORTS = 16


class BlockError(ValueError):
    """Something is wrong with one block. The text is for its author."""


@dataclass(frozen=True)
class Kind:
    title: str
    group: str
    text: str
    ins: tuple = ()  # (name, size, value without a line)
    outs: tuple = (("out", ANY),)
    #: constants: name -> (title, unit, default, lowest, highest)
    values: dict = field(default_factory=dict)
    #: what changes its form: name -> (title, default, choices or None)
    sets: dict = field(default_factory=dict)
    run: Callable | None = None  # (values, sets, inputs, memory, dt) -> outputs, memory
    memory: Callable | None = None  # (size, dt, dtype, values) -> memory
    # Answers from its memory, so it may close a loop: the outputs first, the inputs at the end.
    first: Callable | None = None  # (values, sets, memory, dt) -> outputs
    then: Callable | None = None  # (values, sets, inputs, memory, dt) -> memory
    ports: Callable | None = None  # sets -> ins, outs
    size: Callable | None = None  # (sets, sizes of the inputs) -> sizes of the outputs


def common(sizes) -> int | None:
    """The size of an element by element operation, None: not known yet."""
    known = {n for n in sizes if n is not None}
    big = known - {1}
    if len(big) > 1:
        raise BlockError(f"its inputs have different sizes: {', '.join(map(str, sorted(big)))}")
    if big:
        return big.pop()
    return None if None in sizes else 1


def _count(s, name="count", least=1) -> int:
    try:
        n = int(s[name])
    except (TypeError, ValueError):
        n = 0
    if not least <= n <= MAX_PORTS:
        raise BlockError(f"{name} has to be a number from {least} to {MAX_PORTS}")
    return n


def _numbers(s, name) -> list[float]:
    x = s[name]
    try:
        out = [float(v) for v in (x.replace(";", ",").split(",") if isinstance(x, str) else x)]
    except (TypeError, ValueError):
        raise BlockError(f"{name}: numbers with commas between them") from None
    if not all(map(math.isfinite, out)):
        raise BlockError(f"{name}: only finite numbers")
    return out


def _choice(s, name, choices) -> str:
    if s[name] not in choices:
        raise BlockError(f"{name}: one of {', '.join(choices)}")
    return s[name]


# ---------------------------------------------------------------------------------- math
def _signs(s) -> str:
    signs = str(s["signs"]).replace(" ", "")
    if not signs or set(signs) - {"+", "-"} or len(signs) > MAX_PORTS:
        raise BlockError("signs: a + or - for every input, for example +-")
    return signs


def _letters(n):
    return "abcdefghijklmnop"[:n]


def _sum(v, s, x, m, dt):
    total = 0.0
    for sign, a in zip(_signs(s), x.values(), strict=True):
        total = total + a if sign == "+" else total - a
    return (total,), m


def _product(v, s, x, m, dt):
    out = 1.0
    for a in x.values():
        out = out * a
    return (out,), m


def _divide(v, s, x, m, dt):
    b = x["b"]
    b = jnp.where(jnp.abs(b) < 1e-6, jnp.where(b < 0, -1e-6, 1e-6), b)
    return (x["a"] / b,), m


FUNCTIONS = {
    "sin": jnp.sin, "cos": jnp.cos, "tan": jnp.tan, "abs": jnp.abs, "square": jnp.square,
    "sqrt": lambda x: safe_sqrt(jnp.maximum(x, 0.0)),
    "exp": lambda x: jnp.exp(jnp.minimum(x, 50.0)), "tanh": jnp.tanh,
    "asin": lambda x: jnp.arcsin(jnp.clip(x, -0.999999, 0.999999)),
    "wrap": lambda x: jnp.arctan2(jnp.sin(x), jnp.cos(x)),
    "to degrees": lambda x: x * (180 / math.pi), "to radians": lambda x: x * (math.pi / 180),
    "sign": jnp.sign, "round": jnp.round,
}  # fmt: skip
COMPARE = {">": jnp.greater, "≥": jnp.greater_equal, "<": jnp.less, "≤": jnp.less_equal}


def _compare(v, s, x, m, dt):
    test = COMPARE[_choice(s, "test", COMPARE)]
    return (test(x["a"], x["b"]).astype(x["a"].dtype),), m


def _lookup(v, s, x, m, dt):
    a, b = _table(s)
    f = lambda z: jnp.asarray(z, x["x"].dtype)
    return (jnp.interp(x["x"], f(a), f(b)),), m


def _table(s):
    a, b = _numbers(s, "x"), _numbers(s, "y")
    if len(a) != len(b) or len(a) < 2:
        raise BlockError("x and y need the same number of values, at least two")
    if any(q <= p for p, q in zip(a, a[1:], strict=False)):
        raise BlockError("x has to rise from value to value")
    return a, b


def _turn(v, s, x, m, dt):
    r = quat_to_dcm(x["quat"])
    return ((r if s["to"] == "world" else r.T) @ x["vector"],), m


# ---------------------------------------------------------------------------------- time
def _limits(v, x):
    return jnp.clip(x, v["low"], jnp.maximum(v["low"], v["high"]))


def _integrator_then(v, s, x, m, dt):
    new = _limits(v, m + x["x"] * dt)
    return jnp.where(x["reset"] > 0.5, v["start"], new)


def _share(dt, tau):
    return 1.0 - jnp.exp(-dt / jnp.maximum(tau, 1e-6))


def _smooth(m, x, share):
    """Low-pass with memory (value, 1 before the first update)."""
    y = jnp.where(m[1] > 0, x, m[0] + (x - m[0]) * share)
    return y, (y, jnp.zeros_like(m[1]))


def _start(n, dt, dtype, v):
    return jnp.zeros(n, dtype), jnp.ones((), dtype)


def _lowpass(v, s, x, m, dt):
    y, m = _smooth(m, x["x"], _share(dt, v["tau"]))
    return (y,), m


def _derivative(v, s, x, m, dt):
    before = jnp.where(m[1] > 0, x["x"], m[0])
    y, m = _smooth(m, x["x"], _share(dt, v["tau"]))
    return ((y - before) / dt,), m


def _pid(v, s, x, m, dt):
    slow, i = m
    e = x["target"] - x["value"]
    before = jnp.where(slow[1] > 0, x["value"], slow[0])
    y, slow = _smooth(slow, x["value"] + 0.0 * e, _share(dt, v["tau"]))
    i = jnp.clip(i + v["ki"] * e * dt, -v["i_limit"], v["i_limit"])
    i = jnp.where(x["reset"] > 0.5, 0.0, i)
    u = v["kp"] * e + i - v["kd"] * (y - before) / dt
    return (jnp.clip(u, -v["limit"], v["limit"]),), (slow, i)


def _delay_first(v, s, m, dt):
    past, k = m
    age = jnp.clip(v["time"] / dt, 1.0, past.shape[0] - 2.0)
    return (read_back(past, k, age - 1.0),)


def _delay_then(v, s, x, m, dt):
    past, k = m
    return past.at[(k + 1) % past.shape[0]].set(x["x"]), k + 1


# ------------------------------------------------------------------------------ the list
X = (("x", ANY, 0.0),)
RESET = ("reset", 1, 0.0)
_limit = lambda name, unit="", default=1.0, low=0.0: (name, unit, default, low, BIG)

KINDS: dict[str, Kind] = {
    "constant": Kind(
        "Constant", "Constants", "One number. It can be changed in flight.",
        values={"value": ("Value", "", 0.0, -BIG, BIG)},
        run=lambda v, s, x, m, dt: ((v["value"][None],), m), size=lambda s, n: (1,),
    ),
    "gain": Kind(
        "Gain", "Math", "The signal times a number.", X,
        values={"gain": ("Gain", "", 1.0, -BIG, BIG)},
        run=lambda v, s, x, m, dt: ((v["gain"] * x["x"],), m),
    ),
    "sum": Kind(
        "Sum", "Math", "Adds and subtracts signals.", sets={"signs": ("Signs", "+-", None)},
        ports=lambda s: (tuple((c, ANY, 0.0) for c in _letters(len(_signs(s)))), None), run=_sum,
    ),
    "product": Kind(
        "Product", "Math", "Multiplies signals.", sets={"count": ("Inputs", 2, None)},
        ports=lambda s: (tuple((c, ANY, 1.0) for c in _letters(_count(s))), None), run=_product,
    ),
    "divide": Kind(
        "Divide", "Math", "a divided by b. b never gets closer to 0 than 0.000001.",
        (("a", ANY, 0.0), ("b", ANY, 1.0)), run=_divide,
    ),
    "function": Kind(
        "Function", "Math", "A function of every element. Wrap: an angle within ±π.", X,
        sets={"name": ("Function", "sin", tuple(FUNCTIONS))},
        run=lambda v, s, x, m, dt: ((FUNCTIONS[_choice(s, "name", FUNCTIONS)](x["x"]),), m),
    ),
    "limit": Kind(
        "Limit", "Math", "Keeps the signal between two values.", X,
        values={"low": _limit("Lowest", default=-1.0, low=-BIG),
                "high": _limit("Highest", low=-BIG)},
        run=lambda v, s, x, m, dt: ((_limits(v, x["x"]),), m),
    ),
    "compare": Kind(
        "Compare", "Math", "1 if it is true, otherwise 0.", (("a", ANY, 0.0), ("b", ANY, 0.0)),
        sets={"test": ("Test", ">", tuple(COMPARE))}, run=_compare,
    ),
    "switch": Kind(
        "Switch", "Math", "“on” while the control signal is above the threshold, else “off”.",
        (("on", ANY, 0.0), ("control", ANY, 0.0), ("off", ANY, 0.0)),
        values={"threshold": ("Threshold", "", 0.5, -BIG, BIG)},
        run=lambda v, s, x, m, dt: (
            (jnp.where(x["control"] > v["threshold"], x["on"], x["off"]),), m),
    ),
    "lookup": Kind(
        "Lookup table", "Math", "y over x, straight between the points, constant beyond them.", X,
        sets={"x": ("x values", "0, 1", None), "y": ("y values", "0, 1", None)}, run=_lookup,
        ports=lambda s: _table(s) and (None, None),
    ),
    "turn": Kind(
        "Turn", "Math", "A vector from body axes to north, east, down, or back.",
        (("vector", 3, 0.0), ("quat", 4, "attitude.quat")), (("out", 3),),
        sets={"to": ("Into", "world", ("world", "body"))}, run=_turn,
    ),
    "integrator": Kind(
        "Integrator", "Time", "Adds up the signal over time. It may close a loop.", (*X, RESET),
        values={"start": ("Start value", "", 0.0, -BIG, BIG),
                "low": _limit("Lowest", default=-1.0, low=-BIG),
                "high": _limit("Highest", low=-BIG)},
        memory=lambda n, dt, dtype, v: jnp.zeros(n, dtype) + v["start"],
        first=lambda v, s, m, dt: (m,), then=_integrator_then,
    ),
    "derivative": Kind(
        "Derivative", "Time", "How fast the low-passed signal changes.", X,
        values={"tau": ("Time constant", "s", 0.005, 0.0, 100.0)}, memory=_start, run=_derivative,
    ),
    "lowpass": Kind(
        "Low-pass", "Time", "Smooths the signal, and makes it later.", X,
        values={"tau": ("Time constant", "s", 0.01, 0.0, 100.0)}, memory=_start, run=_lowpass,
    ),
    "delay": Kind(
        "Delay", "Time", "The signal as it was: at least one update ago. It may close a loop.", X,
        values={"time": ("Time", "s", 0.0, 0.0, 1.0)},
        memory=lambda n, dt, dtype, v: (
            jnp.zeros((math.ceil(1.0 / dt) + 2, n), dtype), jnp.zeros((), jnp.int32)),
        first=_delay_first, then=_delay_then,
    ),
    "pid": Kind(
        "PID", "Time", "Brings the value to its target. D acts on the value only.",
        (("target", ANY, 0.0), ("value", ANY, 0.0), RESET),
        values={"kp": _limit("P"), "ki": _limit("I", "1/s", 0.0), "kd": _limit("D", "s", 0.0),
                "tau": ("Low-pass of D", "s", 0.0027, 0.0, 10.0),
                "i_limit": _limit("Limit of the I part"), "limit": _limit("Limit of the output")},
        memory=lambda n, dt, dtype, v: (_start(n, dt, dtype, v), jnp.zeros(n, dtype)), run=_pid,
    ),
    "join": Kind(
        "Join", "Signals", "Several signals one after the other as one.",
        sets={"count": ("Inputs", 3, None)},
        ports=lambda s: (tuple((str(i + 1), ANY, 0.0) for i in range(_count(s))), None),
        run=lambda v, s, x, m, dt: ((jnp.concatenate(list(x.values())),), m),
        size=lambda s, n: (None if None in n.values() else sum(n.values()),),
    ),
    "split": Kind(
        "Split", "Signals", "The single elements of a signal.", X,
        sets={"count": ("Outputs", 3, None)},
        ports=lambda s: ((("x", _count(s), 0.0),),
                         tuple((str(i + 1), 1) for i in range(_count(s)))),
        run=lambda v, s, x, m, dt: (tuple(x["x"][i : i + 1] for i in range(_count(s))), m),
        size=lambda s, n: (1,) * _count(s),
    ),
}  # fmt: skip
