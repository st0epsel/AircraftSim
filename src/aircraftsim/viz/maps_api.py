"""Routes of the map editor. Gates are moved on the page, everything else is edited in the file
with an editor of the user's choice; the page asks five times a second for its state. Concept:
docs/concepts/maps.md.

GET    /api/maps                  all maps: name, title, own, shipped, changed, problems
POST   /api/maps                  {title, like?}: a new one, or a copy
                                  {title, place, size}: with the preview of a place in Switzerland
POST   /api/maps/{name}/open      begin to edit: a shipped map gets a file in maps/
GET    /api/maps/{name}?seen=     path, problems and hints; the world if it isn't ``seen``
POST   /api/maps/{name}/revert    {to: "valid" | "opened"}
PUT    /api/maps/{name}/gates     {gates, laps, seen}: writes them into the file
POST   /api/maps/{name}/build     make its landscape, in the background; DELETE: stop that
GET    /api/maps/{name}/picture   for the start window, 404 if the map is newer; PUT: a new one
DELETE /api/maps/{name}?landscape=1   take the user's file away, and its landscape
"""

from __future__ import annotations

import functools
import json
import math
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Request, Response

from ..aircraft import lookup
from ..sim import landscapes, maps
from ..sim.maps import WORLDS, Loaded
from ..sim.obstacles import Box, ObstacleDetector
from ..sim.race import G0, course_line, curvature
from . import swiss

MIN_ROOM = 3.0  # [m] between the course line and an obstacle; less where gates are small
MAX_PICTURE = 2_000_000  # bytes
DEEP = 0.5  # [m] a gate may stand in the ground: the editor's simple view is that much coarser
MAX_BANK = 60.0  # [deg] in a bend at cruise speed
Json = Annotated[dict, Body(default_factory=dict)]


def distances(shape, points: np.ndarray) -> np.ndarray:
    """From points (n, 3) to the surface of a box or cylinder, 0 inside."""
    d = points - shape.middle
    if isinstance(shape, Box):
        local = d @ shape.axes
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
            say(loaded.made_for, f"made_for: there is no aircraft “{name}”")
    if w.course is None:
        return out
    line = course_line(w.loop, 1.0)
    line = line[:: max(1, len(line) // 4000)]
    floor = np.array((w.floor_start or w.start)[0]) + [0.0, 0.0, -0.3]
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


def land_hints(loaded: Loaded) -> list[dict]:
    """Not cached: the landscape can be made while the page is open."""
    name = loaded.world.landscape
    text = landscapes.problem(name) if name else None
    line = loaded.text[: max(loaded.text.find('"landscape"'), 0)].count("\n") + 1
    if text:
        return [{"line": line, "text": text}]
    if not name:
        return []
    out = [*solid_hints(loaded, loaded.world.land)]
    if landscapes.about(name).get("preview"):
        out.append({"line": line, "text": "the landscape is only a preview so far: build it"})
    return out


@functools.lru_cache(maxsize=8)
def solid_hints(loaded: Loaded, land) -> tuple[dict, ...]:
    """Gates in the ground, and what the course line runs into."""
    w, out = loaded.world, []
    say = lambda i, text: out.append({"line": loaded.gates[i], "text": text})
    for i, g in enumerate(w.gates):
        aside = np.array([-math.sin(g.heading), math.cos(g.heading), 0.0])
        low = np.asarray(g.center) + 0.5 * g.height * g.under
        across = np.linspace(-0.5, 0.5, 9)[:, None] * g.width * aside + low
        deep = float((land.heights(across[:, 0], across[:, 1]) + across[:, 2]).max())
        if deep > DEEP:
            say(i, f"gate {i} stands {deep:.1f} m deep in the ground")
            continue
        corners = [low + k * g.width * aside - h * g.height * g.under
                   for k, h in ((-0.5, 0), (0.5, 0), (-0.5, 1), (0.5, 1))]  # fmt: skip
        hit = ObstacleDetector(land=land)
        for a, b in ((0, 3), (1, 2), (0, 1), (2, 3), (0, 2), (1, 3)):
            hit.reset(corners[a])
            if found := hit.update(0.0, corners[b], (1, 0, 0, 0)):
                say(i, f"gate {i} stands in {found[0]['object']}")
                break
    order = [*range(len(w.gates)), *([0] if w.laps else [])]
    for a, b in zip(order[:-1], order[1:], strict=True):
        line = course_line((w.gates[a], w.gates[b]), 1.0)
        if (-line[:, 2] < land.heights(line[:, 0], line[:, 1])).any():
            say(b, f"from gate {a} to {b} the course line runs through the ground")
            continue
        hit = ObstacleDetector(land=land)
        hit.reset(line[0])
        found = next((h for p in line[1:] for h in hit.update(0.0, p, (1, 0, 0, 0))), None)
        if found:
            say(b, f"from gate {a} to {b} the course line runs into {found['object']}")
    return tuple(out)


def maps_router(session=None) -> APIRouter:
    api = APIRouter(prefix="/api")
    api.builder = builder = swiss.Builder()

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
            "hints": [], "revision": None, "opened": False, "job": builder.state(name),
        }  # fmt: skip
        if st.valid is None:
            return out
        w = st.valid.world
        said = land_hints(st.valid) + hints(st.valid)
        out |= {"title": w.title, "revision": w.revision, "hints": said}
        # Both are only of use if they would change something.
        opened = maps.WORLDS.version(name, "opened")
        out["opened"] = out["own"] and opened.is_file() and maps._read(opened) != st.text
        out["picture"] = WORLDS.pictured(name) is not None
        if seen != w.revision:
            out["world"] = w.as_dict()
            out["lines"] = {"obstacles": st.valid.objects, "gates": st.valid.gates}
            # The entries of the file, as the page sends them back.
            raw = json.loads(st.valid.text.removeprefix("\ufeff"))
            out["gates"], out["laps"] = raw.get("gates", []), w.laps
            out["gate_size"] = raw.get("gate_size", [8, 5])
            if w.landscape and not landscapes.problem(w.landscape):
                about = landscapes.about(w.landscape)
                keys = ("size", "place", "preview")
                out["landscape"] = {k: about.get(k) for k in keys} | {"name": w.landscape}
                out["landscape"]["shared"] = len(WORLDS.users(w.landscape)) > 1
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
                        "building": bool((builder.state(name) or {}).get("running")),
                        "problems": [p.as_dict() for p in st.problems]})  # fmt: skip
        return {"maps": out, "editable": session is not None, "swiss": swiss.missing()}

    @api.post("/maps")
    @guarded
    def create(request: Request, data: Json):
        may_write(request)
        title = str(data.get("title") or "")
        if data.get("place"):
            return {"name": builder.create(title, str(data["place"]), float(data.get("size", 0)))}
        return {"name": WORLDS.create(title, data.get("like"))}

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

    @api.put("/maps/{name}/gates")
    @guarded
    def gates(name: str, request: Request, data: Json):
        may_write(request)
        known = WORLDS.state(name).valid
        new = {"gates": data.get("gates")}
        if known and "laps" in data and data["laps"] != known.world.laps:
            new["laps"] = data["laps"]
        WORLDS.change(name, new, data.get("seen"))
        return page(name)

    @api.post("/maps/{name}/build")
    @guarded
    def build(name: str, request: Request):
        may_write(request)
        builder.build(name)
        return page(name)

    @api.delete("/maps/{name}/build")
    @guarded
    def stop(name: str, request: Request):
        may_write(request)
        builder.cancel(name)
        return page(name)

    @api.get("/maps/{name}/picture")
    @guarded
    def picture(name: str):
        if (path := WORLDS.pictured(name)) is None:
            raise HTTPException(404, "no picture of this version yet")
        return Response(path.read_bytes(), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})  # fmt: skip

    @api.put("/maps/{name}/picture")
    async def pictured(name: str, request: Request, revision: str = ""):
        may_write(request)
        data = await request.body()
        try:
            st = WORLDS.state(name)
        except KeyError:
            raise HTTPException(404, f"no map {name}") from None
        if not data.startswith(b"\xff\xd8\xff") or len(data) > MAX_PICTURE:
            raise HTTPException(422, "a JPEG of at most 2 MB is expected")
        if st.valid is None or st.valid.world.revision != revision:
            raise HTTPException(409, "the map has changed in the meantime")
        path = WORLDS.picture(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".jpg.part")
        part.write_bytes(data)
        part.replace(path)
        return {"ok": True}

    @api.delete("/maps/{name}")
    @guarded
    def remove(name: str, request: Request, landscape: bool = False):
        may_write(request)
        builder.cancel(name)
        WORLDS.remove(name, landscape)
        return {"ok": True}

    return api
