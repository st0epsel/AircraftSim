"""Control setups of an aircraft: who turns the sticks into outputs, with which values
(docs/concepts/control-setups.md). An aircraft of the user's own keeps them in its
``aircraft.json``; the ones that come with the program in ``hangar/setups/<name>.json``."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ..control import diagram, program
from ..fdm.models.airframe import FUNCTIONS, Airframe, Law
from ..fdm.models.multirotor import Multirotor
from . import controllers, hover
from . import spec as store
from .spec import Setup, Spec, slug

RAD = np.pi / 180
LOCK = controllers.LOCK

#: Names offered for the free functions of the transmitter.
AUX_NAMES = ("Gear", "Lights", "Camera tilt", "Camera pan", "Air brake", "Drop", "Parachute",
             "Winch", "Smoke", "Horn")  # fmt: skip

# name: (title, unit, default, lowest, highest)
WING = {
    "bank_max": ("Bank at full stick", "°", 50.0, 1, 85),
    "pitch_max": ("Pitch angle at full stick", "°", 25.0, 1, 60),
    "pitch_offset": ("Pitch angle, stick centred", "°", 2.0, -20, 20),
    "kp_roll": ("Roll: per bank error", "rad/rad", 0.8, 0, 20),
    "kd_roll": ("Roll: damping", "s", 0.08, 0, 5),
    "kp_pitch": ("Pitch: per angle error", "rad/rad", 1.2, 0, 20),
    "ki_pitch": ("Pitch: integrator", "1/s", 0.5, 0, 20),
    "kd_pitch": ("Pitch: damping", "s", 0.12, 0, 5),
    "k_yaw_damp": ("Yaw: damping", "s", 0.0, 0, 5),
}
_GAIN = {"bank_max": "phi_max", "pitch_max": "theta_max", "pitch_offset": "theta_offset",
         "kp_roll": "kp_phi", "kd_roll": "kd_p", "kp_pitch": "kp_theta", "ki_pitch": "ki_theta",
         "kd_pitch": "kd_q", "k_yaw_damp": "k_yaw_damp"}  # fmt: skip
_TRIPLES = {
    "p": ("P", "1/s", 0, 2000),
    "i": ("I", "1/s²", 0, 20000),
    "d": ("D", "", 0, 20),
    "rate_center": ("Rate per stick at the centre", "°/s", 1, 3000),
    "rate_max": ("Rate at full stick", "°/s", 1, 3000),
}
_SINGLES = {
    "level": ("Angle: strength", "1/s", 0, 100),
    "tilt": ("Angle: tilt at full stick", "°", 1, 85),
    "d_tau": ("Low-pass of D", "s", 0.001, 0.1),
}
AXES = ("roll", "pitch", "yaw")
SPEEDS = {
    "v1": ("Wing starts to take over at", "m/s"),
    "v2": ("Wing carries alone from", "m/s"),
}

#: What an aircraft publishes: channel -> (unit and range, meaning).
CHANNELS = {
    "time": ("s", "t since the start, dt since the last update"),
    "rc": ("−1..1, 0..1", "sticks and switches of the transmitter"),
    "imu": ("rad/s, m/s²", "gyro, accel: body rates and specific force"),
    "attitude": ("rad", "quat, euler: body to north, east, down"),
    "position": ("m", "ned, height above the ground"),
    "velocity": ("m/s", "ned"),
    "airspeed": ("m/s", "speed through the air"),
    "battery": ("0..1, V, A", "charge, voltage, current"),
    "course": ("m, rad", "next gate and course line, in worlds with a course"),
    "obstacles": ("m", "nearest obstacle, in worlds with some"),
}


# -------------------------------------------------------------------------------- outputs
def outputs(spec: Spec) -> list[dict]:
    """Everything a controller can move, in the order of the actuators. ``id`` belongs to the
    part, ``name`` is for reading."""
    out, taken = [], set()

    def add(id, title, name, kind, unit, low, high):
        base, k = name, 2
        while name in taken:
            name, k = f"{base}_{k}", k + 1
        taken.add(name)
        out.append({"id": id, "title": title, "name": name, "kind": kind, "unit": unit,
                    "low": low, "high": high})  # fmt: skip

    for s in spec.surfaces:
        add(s.id, s.name, slug(s.name), "surface", "°", -s.up, s.down)
    for m in hover.servos(spec):
        name = slug(m.name)
        add(m.id, m.name, name if "tilt" in name else f"tilt_{name}", "tilt", "°", m.low, m.high)
    for i, p in enumerate(hover.thrusters(spec), 1):
        add(p.id, p.name, f"motor_{i}", "motor", "", 0.0, 1.0)
    return out


def plain_outputs(v) -> list[dict]:
    """Of the aircraft that are written in Python."""
    if isinstance(v, Multirotor):
        where = ("front right", "rear right", "rear left", "front left")
        return [
            {"id": f"motor_{i + 1}", "title": f"Motor {i + 1}, {where[i]}",
             "name": f"motor_{i + 1}", "kind": "motor", "unit": "", "low": 0.0, "high": 1.0}
            for i in range(v.n_act)
        ]  # fmt: skip
    lo, hi = np.degrees(np.asarray(v.act_min)), np.degrees(np.asarray(v.act_max))
    names = ("Aileron", "Elevator", "Rudder", "Flaps")
    if len(lo) != 4:
        names = ("Elevon left", "Elevon right") if len(lo) == 2 else map(str, range(len(lo)))
    out = [
        {"id": slug(n), "title": n, "name": slug(n), "kind": "surface", "unit": "°",
         "low": round(float(a), 1), "high": round(float(b), 1)}
        for n, a, b in zip(names, lo, hi, strict=True)
    ]  # fmt: skip
    return [*out, {"id": "throttle", "title": "Throttle", "name": "throttle", "kind": "motor",
                   "unit": "", "low": 0.0, "high": 1.0}]  # fmt: skip


# -------------------------------------------------------------------------------- storage
@dataclass
class Book:
    """The setups of an aircraft."""

    setups: list[Setup]
    default: str

    def get(self, ident: str | None) -> Setup:
        return next((s for s in self.setups if s.id == ident), None) or self.first

    @property
    def first(self) -> Setup:
        return next((s for s in self.setups if s.id == self.default), self.setups[0])

    def behind(self, setup: Setup) -> Setup:
        """Whose values the built-in controller has in this setup: its own, or those of the first
        stabilised one, for it flies when own code doesn't."""
        if setup.kind == "stabilised" or has_controller(setup):
            return setup
        found = (s for s in self.setups if s.kind == "stabilised")
        return next(found, Setup(id="none", title="Stabilised"))


def has_controller(setup: Setup) -> bool:
    """A diagram with the built-in controller as a block: it flies with the setup's values."""
    return setup.kind == "diagram" and diagram.uses(setup.diagram, "controller")


def usual(hovers: bool, direct: bool = True, design: str = "", both: bool = False) -> list[Setup]:
    """What an aircraft starts with. ``both``: it hovers and glides. In Acro such an aircraft loops
    in a fast climb, when the air pushes on its tail from above, so it starts in Angle."""
    out = [Setup(id="stabilised", title="Stabilised", kind="stabilised", controller=design,
                 mode="angle" if both else None)]  # fmt: skip
    if direct and not hovers:
        out.append(Setup(id="direct", title="Direct", kind="direct"))
    return out


def converted(name: str, quad: bool, design: str, gains: dict) -> tuple[list[dict], str]:
    """The setups for what format 3 kept: gains and design in ``aircraft.json``, own code in
    ``controllers/settings.json``."""
    found = usual(quad, design=design if quad and design != controllers.DEFAULT else "")
    if not quad:
        found[0].values = {k: v for k, v in gains.items() if v != WING[k][2]}
    default = found[0].id
    old = program.old_choice(name)
    files = dict.fromkeys(([old["file"]] if old.get("file") else []) + [*old.get("params", {})])
    for f in files:
        if not f or f == "null":
            continue
        s = Setup(id=free_id(found, slug(f.partition("/")[2])), title=f.partition("/")[2][:60],
                  kind="code", controller=f, values=old.get("params", {}).get(f, {}))  # fmt: skip
        found.append(s)
        if f == old.get("file"):
            default = s.id
    if len(found) == len(usual(quad)) and not found[0].values and not found[0].controller:
        return [], ""  # nothing but the usual ones
    return [s.model_dump() for s in found], default


def free_id(setups: list[Setup], base: str) -> str:
    taken, name, k = {s.id for s in setups}, base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    return name


def old_file(aircraft: str) -> Path:
    """Where the setups of an aircraft that comes with the program were kept, when it could not be
    changed itself. Still read until there is a version of it in the hangar (``spec.take``)."""
    if not store.valid_name(aircraft):
        raise KeyError(aircraft)
    return store.root() / "setups" / f"{aircraft}.json"


def of_spec(spec: Spec) -> Book:
    found = list(spec.setups) or usual(spec.hovers, both=spec.hovers and spec.glides)
    return Book(found, spec.setup or found[0].id)


def of(aircraft: str) -> Book:
    book = of_spec(store.load(aircraft))
    if not store.original(aircraft):
        return book
    # An original: what was set for it before it could be changed itself.
    try:
        raw = json.loads(old_file(aircraft).read_text(encoding="utf-8"))
        found = [Setup.model_validate(s) for s in raw["setups"]]
        if found:
            return Book(_with_values(found, book), str(raw.get("default", "")))
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"the control setups of {aircraft} can't be read: {e}") from e
    if design := controllers.assigned(aircraft):
        book.setups[0] = book.setups[0].model_copy(update={"controller": design})
    old, default = converted(aircraft, False, "", {})
    more = [Setup.model_validate(s) for s in old if s["diagram"] == "ready/code"]
    return Book([*book.setups, *more], default if more else book.default)


def _with_values(found: list[Setup], book: Book) -> list[Setup]:
    """With the aircraft's own values, which such a file didn't name."""
    own = {s.id: s for s in book.setups}
    same = lambda s, o: o and o.kind == s.kind and o.controller == s.controller
    return [s.model_copy(update={"values": own[s.id].values | s.values})
            if same(s, own.get(s.id)) else s for s in found]  # fmt: skip


def taken_along(old: str, spec: Spec) -> Spec:
    """A new version or copy of an aircraft with the control setups as they are now."""
    if not store.original(old):
        return spec
    try:
        book = of(old)
    except (ValueError, KeyError):
        return spec
    if book == of_spec(spec):
        return spec
    return spec.model_copy(update={"setups": book.setups, "setup": book.first.id})


def save(aircraft: str, book: Book):
    """Keep the setups of an aircraft. Checks that they belong together."""
    if not book.setups:
        raise ValueError("an aircraft needs at least one control setup")
    if len({s.id for s in book.setups}) != len(book.setups):
        raise ValueError("two control setups have the same id")
    spec = store.load(aircraft)
    new = {**spec.model_dump(), "setups": [s.model_dump() for s in book.setups],
           "setup": book.first.id}  # fmt: skip
    store.save(Spec.model_validate(new))


# --------------------------------------------------------------------------------- values
def design(setup: Setup) -> controllers.Design:
    """The hover controller with this aircraft's values."""
    base = controllers.base(setup.controller if setup.kind != "code" else "")
    raw, v = base.model_dump(), setup.values
    for k in _TRIPLES:
        own = {a: v[f"{k}_{a}"] for a in AXES if f"{k}_{a}" in v}
        if not own:
            continue
        now = list(raw[k])
        for j, a in enumerate(AXES):
            now[j] = own.get(a, own.get("roll", now[j]) if raw["linked"] and j == 1 else now[j])
        raw[k] = now
    for k in ("p", "i", "d", "rate_center", "rate_max"):
        if raw[k][0] != raw[k][1]:
            raw["linked"] = False
    raw |= {k: v[k] for k in _SINGLES if k in v}
    if "linked" in v:
        raw["linked"] = bool(v["linked"])
    if setup.mode is not None:
        raw["mode"] = setup.mode
    return controllers.Design.model_validate(raw)


def values_of(d: controllers.Design, base: str) -> dict[str, float]:
    """What of a design differs from the one it started from."""
    old, out = controllers.base(base), {}
    for k in _TRIPLES:
        for a, x, y in zip(AXES, getattr(d, k), getattr(old, k), strict=True):
            if x != y:
                out[f"{k}_{a}"] = float(x)
    for k in _SINGLES:
        if getattr(d, k) != getattr(old, k):
            out[k] = float(getattr(d, k))
    if d.linked != old.linked:
        out["linked"] = float(d.linked)
    return out


def hover_names() -> set[str]:
    """The constants that belong to a design."""
    return {f"{k}_{a}" for k in _TRIPLES for a in AXES} | {*_SINGLES, "linked"}


def params(setup: Setup, vehicle) -> list[dict]:
    """The constants of the built-in controller for this aircraft: name, title, group, unit,
    ``value`` as the controller has it, ``now``, limits."""
    out = []

    def add(name, title, group, unit, value, low, high, now=None):
        out.append({"name": name, "title": title, "group": group, "unit": unit,
                    "value": float(value), "now": float(value if now is None else now),
                    "low": float(low), "high": float(high)})  # fmt: skip

    hovers, glides = abilities(vehicle)
    v = setup.values
    if hovers:
        base = controllers.base(setup.controller if setup.kind != "code" else "")
        now = design(setup)
        for k, (title, unit, low, high) in _TRIPLES.items():
            for j, a in enumerate(AXES):
                add(f"{k}_{a}", f"{title}, {a}", "Hover", unit, getattr(base, k)[j], low, high,
                    getattr(now, k)[j])  # fmt: skip
        for k, (title, unit, low, high) in _SINGLES.items():
            add(k, title, "Hover", unit, getattr(base, k), low, high, getattr(now, k))
    if glides:
        for k, (title, unit, value, low, high) in WING.items():
            if not isinstance(vehicle, Airframe):  # its own values, written in Python
                value = float(getattr(vehicle.gains, _GAIN[k])) / (RAD if unit == "°" else 1)
                value = round(value, 4)
            add(k, title, "Wing flight", unit, value, low, high, v.get(k))
    if hovers and glides:
        for j, (k, (title, unit)) in enumerate(SPEEDS.items()):
            value = round(float(vehicle.law.speeds[j]), 1)
            add(k, title, "Transition", unit, value, 1, 150, v.get(k))
    return out


def abilities(vehicle) -> tuple[bool, bool]:
    if isinstance(vehicle, Airframe):
        return vehicle.hovers, vehicle.glides
    return (True, False) if isinstance(vehicle, Multirotor) else (False, True)


def changed(setup: Setup, name: str, value: float | None, known: list[dict]) -> Setup:
    """The setup with one value set, None: as the controller has it."""
    p = next((p for p in known if p["name"] == name), None)
    if p is None:
        raise ValueError(f"there is no constant {name}")
    values = {k: x for k, x in setup.values.items() if k != name}
    if value is not None:
        values[name] = min(max(float(value), p["low"]), p["high"])
    out = setup.model_copy(update={"values": values})
    if setup.kind != "code":
        design(out)  # do they fit together?
    return out


# ----------------------------------------------------------------------------- as numbers
def lock(book: Book, setup: Setup, hovers: bool) -> float | None:
    """The flight mode it is fixed to, None: the pilot's switch decides."""
    if setup.kind == "direct":
        return 0.0
    setup = book.behind(setup)
    return LOCK[design(setup).mode if hovers else setup.mode or "switch"]


def gains(book: Book, setup: Setup, vehicle):
    """Of a vehicle written in Python."""
    setup = book.behind(setup)
    if isinstance(vehicle, Multirotor):
        return controllers.gains(design(setup), vehicle.gains)
    return _wing(setup, vehicle.gains, {})


def _wing(setup: Setup, own, base: dict):
    f = lambda x: jnp.asarray(x, own.kp_phi.dtype)
    v = base | {k: x for k, x in setup.values.items() if k in WING}
    new = {_GAIN[k]: f(x * RAD if WING[k][1] == "°" else x) for k, x in v.items()}
    return dataclasses.replace(own, **new)


def law(book: Book, setup: Setup, vehicle: Airframe, names: list[dict]) -> Law:
    """The setup as the numbers the controller works with. ``vehicle.law`` holds what follows from
    the aircraft, ``names`` its outputs."""
    own = vehicle.law
    f = lambda x: jnp.asarray(x, own.mix.dtype)
    mix = np.array(own.mix)
    for i, o in enumerate(names):
        for k, x in setup.table.get(o["id"], {}).items():
            if k in FUNCTIONS:
                mix[i, FUNCTIONS.index(k)] = x * (1.0 if o["kind"] == "motor" else RAD)
    flies = book.behind(setup)
    v1, v2 = (flies.values.get(k, float(own.speeds[j])) for j, k in enumerate(SPEEDS))
    fixed = lock(book, setup, vehicle.hovers)
    return Law(
        direct=f(float(setup.kind == "direct")),
        lock=f(-1.0 if fixed is None else fixed),
        mix=f(mix),
        zero=own.zero,
        hover=controllers.gains(design(flies), own.hover),
        wing=_wing(flies, own.wing, {k: x[2] for k, x in WING.items()}),
        speeds=f([v1, max(v2, v1 + 0.5)]),
    )


def table(vehicle: Airframe, names: list[dict]) -> dict:
    """The table as the aircraft's parts give it: output id -> function -> value."""
    mix = np.asarray(vehicle.law.mix, float)
    return {
        o["id"]: {
            k: round(float(x / (1.0 if o["kind"] == "motor" else RAD)), 3)
            for k, x in zip(FUNCTIONS, mix[i], strict=True) if abs(x) > 1e-9
        }
        for i, o in enumerate(names)
    }  # fmt: skip


def channel_names(setup: Setup) -> dict[str, str]:
    """Names of the free functions of the transmitter."""
    return {f"aux{i}": setup.names.get(f"aux{i}", "") for i in range(1, 7)}
