"""Flight-controller designs for quads: the values of the controller in
``fdm/models/multirotor.py`` as files, ``hangar/controllers/<name>.json``.

The gains command angular accelerations, so a design fits any quad: inertia and largest thrust
come from the aircraft. The three designs of the built-in quads are templates and can't be
changed. ``_assigned.json`` keeps which design a built-in quad flies with; own quads have that in
their ``aircraft.json``. Concept: docs/concepts/rotors-and-propellers.md, section 6."""

from __future__ import annotations

import dataclasses
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import jax.numpy as jnp
import numpy as np
from pydantic import Field, model_validator

from ..aircraft import quad_x250
from ..fdm.models.multirotor import MultirotorGains
from . import spec as store

DEFAULT = "quad_x250"
LOCK = {"switch": None, "acro": 0.0, "angle": 1.0}
P = Annotated[float, Field(ge=0, le=2000)]
I = Annotated[float, Field(ge=0, le=20000)]  # noqa: E741
D = Annotated[float, Field(ge=0, le=20)]
Rate = Annotated[float, Field(ge=1, le=3000)]


class Design(store.Model):
    """Triples are roll, pitch, yaw."""

    format: int = 1
    name: str
    title: str = Field(min_length=1, max_length=80)
    description: str = Field("", max_length=500)
    mode: Literal["switch", "acro", "angle"] = "switch"
    linked: bool = True  # pitch has the values of roll
    p: tuple[P, P, P]  # [1/s]
    i: tuple[I, I, I]  # [1/s^2]
    d: tuple[D, D, D] = (0.0, 0.0, 0.0)  # [-]
    d_tau: float = Field(0.004, ge=0.001, le=0.1)  # [s] low-pass of D
    level: float = Field(ge=0, le=100)  # [1/s] Angle mode: rate per tilt error
    tilt: float = Field(ge=1, le=85)  # [deg] Angle mode: at full stick
    rate_center: tuple[Rate, Rate, Rate]  # [deg/s] per full stick, around the centre
    rate_max: tuple[Rate, Rate, Rate]  # [deg/s] at full stick

    @model_validator(mode="after")
    def _consistent(self):
        if self.linked:
            for k in ("p", "i", "d", "rate_center", "rate_max"):
                roll, _, yaw = getattr(self, k)
                setattr(self, k, (roll, roll, yaw))
        if any(c > m for c, m in zip(self.rate_center, self.rate_max, strict=True)):
            raise ValueError("the rate at full stick can't be lower than around the centre")
        return self


def _template(name: str, title: str, mode: str, text: str) -> Design:
    g = quad_x250.build().gains
    deg = lambda x: tuple(round(float(v), 3) for v in np.degrees(np.asarray(x)).ravel())
    num = lambda x: tuple(round(float(v), 6) for v in np.asarray(x))
    return Design(
        name=name, title=title, description=text, mode=mode, p=num(g.kp), i=num(g.ki),
        d=num(g.kd), d_tau=round(float(g.d_tau), 6), level=round(float(g.k_tilt), 6),
        tilt=deg(g.tilt_max)[0], rate_center=deg(g.rate_center), rate_max=deg(g.rate_max),
    )  # fmt: skip


@lru_cache(maxsize=1)
def templates() -> dict[str, Design]:
    text = "The values of the built-in 250-class quad."
    return {
        "quad_x250": _template("quad_x250", "Built-in, Acro and Angle", "switch", text),
        "quad_x250_acro": _template("quad_x250_acro", "Built-in, Acro only", "acro", text),
        "quad_x250_angle": _template("quad_x250_angle", "Built-in, Angle only", "angle", text),
    }


# --------------------------------------------------------------------------------- files
def _folder() -> Path:
    return store.root() / "controllers"


def _path(name: str) -> Path:
    if not store.valid_name(name):
        raise KeyError(name)
    return _folder() / f"{name}.json"


def names() -> list[str]:
    """Own designs."""
    found = _folder().glob("*.json") if _folder().is_dir() else ()
    return sorted(p.stem for p in found if store.valid_name(p.stem) and p.stem not in templates())


def load(name: str) -> Design:
    if name in templates():
        return templates()[name]
    path = _path(name)
    if not path.is_file():
        raise KeyError(name)
    d = Design.model_validate_json(path.read_text(encoding="utf-8"))
    return d.model_copy(update={"name": name})


def save(d: Design):
    if d.name in templates():
        raise ValueError("a built-in design can't be changed: make a copy")
    store.write_text(_path(d.name), d.model_dump_json(indent=1))


def create(title: str, source: Design | str = DEFAULT) -> Design:
    """A new design with the values of another one."""
    source = load(source) if isinstance(source, str) else source
    base, k = store.slug(title), 2
    name = base
    while name in templates() or _path(name).exists():
        name, k = f"{base}_{k}", k + 1
    text = "" if source.name in templates() else source.description
    title = title[:80]
    taken = {load(n).title for n in [*templates(), *names()] if exists(n)}
    plain, k = re.sub(r" \d+$", "", title), 2
    while title in taken:
        title, k = f"{plain[:76]} {k}", k + 1
    d = source.model_copy(update={"name": name, "title": title, "description": text})
    save(d)
    return d


def delete(name: str):
    if name in templates():
        raise ValueError("a built-in design can't be deleted")
    if users := used_by(name):
        who = ", ".join(users.values())
        raise ValueError(f"still used by {who}: choose another one there first")
    path = _path(name)
    if not path.is_file():
        raise KeyError(name)
    path.unlink()


# ------------------------------------------------------------------- which quad uses which
def _assigned() -> dict[str, str]:
    try:
        out = json.loads((_folder() / "_assigned.json").read_text(encoding="utf-8"))
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError):
        return {}


def quads() -> dict[str, str]:
    """Name and title of every quad, built-in and own."""
    from ..aircraft import REGISTRY

    out = {e.name: e.title for e in REGISTRY.values() if e.kind == "multirotor"}
    for name in store.names():
        try:
            spec = store.load(name)
        except (ValueError, OSError):
            continue
        if spec.kind == "multirotor":
            out[name] = spec.title
    return out


def chosen(aircraft: str) -> str:
    """Name of the design a quad flies with."""
    from ..aircraft import REGISTRY

    if aircraft not in REGISTRY:
        return store.load(aircraft).controller
    own = _assigned().get(aircraft)
    return own or (aircraft if aircraft in templates() else DEFAULT)


def choose(aircraft: str, name: str):
    from ..aircraft import REGISTRY

    load(name)  # must exist
    if aircraft not in quads():
        raise KeyError(aircraft)
    if aircraft not in REGISTRY:
        store.save(store.load(aircraft).model_copy(update={"controller": name}))
        return
    table = _assigned() | {aircraft: name}
    if name == aircraft:  # back to its own
        del table[aircraft]
    store.write_text(_folder() / "_assigned.json", json.dumps(table, indent=1))


def used_by(name: str) -> dict[str, str]:
    out = {}
    for quad, title in quads().items():
        if chosen(quad) == name:
            out[quad] = title
    return out


def exists(name: str) -> bool:
    try:
        load(name)
        return True
    except (KeyError, ValueError, OSError):
        return False


def design_of(aircraft: str) -> Design:
    """The design a quad flies with; the default one if its file is missing or damaged."""
    name = chosen(aircraft)
    return load(name if exists(name) else DEFAULT)


# --------------------------------------------------------------------------------- gains
def gains(d: Design, own: MultirotorGains) -> MultirotorGains:
    """The design's values; what the controller knows about the quad stays as in ``own``."""
    f = lambda x: jnp.asarray(x, dtype=own.kp.dtype)
    rad = np.pi / 180
    return dataclasses.replace(
        own, kp=f(d.p), ki=f(d.i), kd=f(d.d), d_tau=f(d.d_tau), k_tilt=f(d.level),
        tilt_max=f(d.tilt * rad), rate_center=f(np.multiply(d.rate_center, rad)),
        rate_max=f(np.multiply(d.rate_max, rad)),
    )  # fmt: skip


def gains_for(name: str, inertia: np.ndarray, thrust_max: float):
    """Gains of a design for a given quad, and the mode it is locked to (None: switchable)."""
    d = load(name if exists(name) else DEFAULT)
    f = lambda x: jnp.asarray(x, dtype=jnp.result_type(float))
    own = dataclasses.replace(
        quad_x250.build().gains, inertia_est=f(inertia), thrust_max_est=f(thrust_max)
    )
    return gains(d, own), LOCK[d.mode]
