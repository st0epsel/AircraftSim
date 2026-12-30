"""Routes of the map editor. The file is edited in an editor of the user's choice; the page asks
five times a second for its state. Concept: docs/concepts/maps.md.

GET    /api/maps                  all maps: name, title, own, shipped, changed, problems
POST   /api/maps                  {title, like?}: a new one, or a copy
POST   /api/maps/{name}/open      begin to edit: a shipped map gets a file in maps/
GET    /api/maps/{name}?seen=     path, problems and hints; the world if it isn't ``seen``
POST   /api/maps/{name}/revert    {to: "valid" | "opened"}
DELETE /api/maps/{name}           take the user's file away
"""

from __future__ import annotations

import functools
import math
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Request

from ..aircraft import lookup
from ..sim import maps
from ..sim.maps import WORLDS, Loaded
from ..sim.obstacles import Box
from ..sim.race import G0, course_line, curvature

MIN_ROOM = 3.0  # [m] between the course line and an obstacle; less where gates are small
MAX_BANK = 60.0  # [deg] in a bend at cruise speed
Json = Annotated[dict, Body(default_factory=dict)]


def distances(shape, points: np.ndarray) -> np.ndarray:
    """From points (n, 3) to the surface of a box or cylinder, 0 inside."""
    d = points - shape.middle
    if isinstance(shape, Box):
        c, s = math.cos(shape.yaw), math.sin(shape.yaw)
        local = np.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], d[:, 2]], 1)
        return np.linalg.norm(np.maximum(np.abs(local) - np.array(shape.size) / 2, 0), axis=1)
    out = np.maximum(np.hypot(d[:, 0], d[:, 1]) - shape.r, 0)
    return np.hypot(out, np.maximum(np.abs(d[:, 2]) - shape.height / 2, 0))


@functools.lru_cache(maxsize=8)
def hints(loaded: Loaded) -> list[dict]:
    """What is allowed, but probably not meant."""
    w, out = loaded.world, []
    say = lambda line, text: out.append({"line": line, "text": text})
    craft = {}
    for name in w.suits:
        try:
            craft[name] = lookup(name)
        except (KeyError, ValueError, OSError):
            if name != "jsbsim_c172p":
                say(loaded.made_for, f"made_for: there is no aircraft “{name}”")
    if w.course is None:
        return out
    line = course_line(w.loop, 1.0)
    line = line[:: max(1, len(line) // 4000)]
    floor = np.array(w.floor_start[0]) + [0.0, 0.0, -0.3]
    near: dict[int, float] = {}
    for o, at in zip(w.obstacles, loaded.objects, strict=True):
        near[at] = min(near.get(at, math.inf), float(distances(o, line).min()))
        if distances(o, floor[None])[0] < 1.0:
            say(at, f"{o.name}: stands on the place where quads start, behind the start gate")
    enough = min(MIN_ROOM, w.gates[0].width / 2)
    for at, room in near.items():
        if room < enough:
            text = "crosses the course line" if room == 0 else f"{room:.1f} m from the course line"
            say(at, f"{text}: hard to avoid")
    for e in craft.values():
        span = e.visual.get("span") or 3 * e.visual.get("arm", 0.0)
        if w.gates[0].width <= 1.2 * span:
            say(loaded.gates[0], f"{e.title} doesn't fit through the start gate")
    # The tightest bend between two gates, for the fastest aeroplane.
    wings = [e for e in craft.values() if not e.hovers]
    if wings:
        fast = max(wings, key=lambda e: e.cruise_speed)
        order = [*range(len(w.gates)), *([0] if w.laps else [])]
        for a, b in zip(order[:-1], order[1:], strict=True):
            piece = course_line((w.gates[a], w.gates[b]), 1.0)
            k = float(np.abs(curvature(piece))[2:-2].max(initial=0.0))
            bank = math.degrees(math.atan(fast.cruise_speed**2 * k / G0))
            if bank > MAX_BANK:
                text = f"the bend from gate {a} to {b} has a radius of {1 / k:.0f} m"
                say(loaded.gates[b], f"{text}: {bank:.0f}° of bank for {fast.title}")
    return sorted(out, key=lambda h: h["line"])


def maps_router(session=None) -> APIRouter:
    api = APIRouter(prefix="/api")

    def may_write(request: Request):
        if session is None:
            raise HTTPException(403, "view only: start 'aircraftsim fly' to edit maps")
        if request.headers.get("x-aircraftsim") is None:
            raise HTTPException(403, "missing header X-AircraftSim")

    def guarded(fn):
        @functools.wraps(fn)
        def run(*args, **kw):
            try:
                return fn(*args, **kw)
            except KeyError as e:
                raise HTTPException(404, f"no map {e}") from None
            except (ValueError, OSError) as e:
                raise HTTPException(422, str(e)) from None

        return run

    def page(name: str, seen: str = "") -> dict:
        st = WORLDS.state(name)
        out = {
            "name": name, "path": str(st.path.absolute()), "own": WORLDS.is_own(name),
            "shipped": name in maps.ORDER, "changed": WORLDS.changed(name),
            "valid": not st.problems, "problems": [p.as_dict() for p in st.problems],
            "hints": [], "revision": None, "opened": False,
        }  # fmt: skip
        if st.valid is None:
            return out
        w = st.valid.world
        out |= {"title": w.title, "revision": w.revision, "hints": hints(st.valid)}
        # Both are only of use if they would change something.
        opened = maps.WORLDS.version(name, "opened")
        out["opened"] = out["own"] and opened.is_file() and maps._read(opened) != st.text
        if seen != w.revision:
            out["world"] = w.as_dict()
            out["lines"] = {"obstacles": st.valid.objects, "gates": st.valid.gates}
        return out

    @api.get("/maps")
    @guarded
    def everything():
        out = []
        for name in WORLDS.names():
            try:
                st = WORLDS.state(name)
            except (KeyError, OSError):  # only in memory, or deleted this moment
                continue
            out.append({"name": name, "title": st.valid.world.title if st.valid else name,
                        "own": WORLDS.is_own(name), "shipped": name in maps.ORDER,
                        "changed": WORLDS.changed(name), "flies": st.valid is not None,
                        "problems": [p.as_dict() for p in st.problems]})  # fmt: skip
        return {"maps": out, "editable": session is not None}

    @api.post("/maps")
    @guarded
    def create(request: Request, data: Json):
        may_write(request)
        return {"name": WORLDS.create(str(data.get("title") or ""), data.get("like"))}

    @api.post("/maps/{name}/open")
    @guarded
    def begin(name: str, request: Request):
        may_write(request)
        WORLDS.open(name)
        return page(name)

    @api.get("/maps/{name}")
    @guarded
    def show(name: str, seen: str = ""):
        return page(name, seen)

    @api.post("/maps/{name}/revert")
    @guarded
    def revert(name: str, request: Request, data: Json):
        may_write(request)
        if data.get("to") not in ("valid", "opened"):
            raise ValueError("to: valid or opened")
        WORLDS.revert(name, data["to"])
        return page(name)

    @api.delete("/maps/{name}")
    @guarded
    def remove(name: str, request: Request):
        may_write(request)
        WORLDS.remove(name)
        return {"ok": True}

    return api
