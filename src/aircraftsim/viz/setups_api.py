"""Server routes for the control setups of an aircraft (docs/concepts/control-setups.md) and the
flight code in ``controllers/``. Code is chosen from files that are already on this computer;
nothing is taken over the network. Changes reach an aircraft in flight at once.

GET    /api/setups/{aircraft}               everything the page shows
POST   /api/setups/{aircraft}               new one {title, diagram, controller} or a copy {from}
PUT    /api/setups/{aircraft}/{id}          {title, diagram, controller, mode, table, channels,
                                            names}
DELETE /api/setups/{aircraft}/{id}
POST   /api/setups/{aircraft}/{id}/default  flies when the aircraft is loaded
POST   /api/setups/{aircraft}/{id}/value    one constant {name, value}; null: the controller's own
PUT    /api/setups/{aircraft}/{id}/design   all hover values at once {design}
POST   /api/setups/{aircraft}/{id}/reload   load its code again
GET    /api/code                            files that can be chosen
POST   /api/code/copy                       {id}: copy into the user's folder
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Request

from ..aircraft import lookup
from ..control import diagram, program
from ..control.flying import FlightCode
from ..control.program import CodeError
from ..fdm.models.airframe import FUNCTIONS
from ..hangar import controllers, setups
from ..hangar import spec as store
from ..hangar.spec import Setup
from .hangar_api import guarded, readable

Json = Annotated[dict, Body()]
EDITABLE = ("title", "controller", "mode", "table", "channels", "names", "diagram", "board")


def _model(aircraft: str):
    """Vehicle without a setup and its outputs, or why there is none (yet)."""
    try:
        e = lookup(aircraft)
        v = e.extra.get("base") or e.build()
        return v, e.extra.get("outputs") or setups.plain_outputs(v), ""
    except (ValueError, OSError) as err:
        return None, setups.outputs(store.load(aircraft)), readable(err)


def _with_table(s: Setup) -> str:
    """Which rows of the setup's table count: "all", or the "surfaces" for the built-in
    controller, or none."""
    if s.kind == "direct" or s.kind == "diagram" and diagram.uses(s.diagram, "table"):
        return "all"
    return "surfaces" if s.kind == "stabilised" or setups.has_controller(s) else ""


def _drawn(aircraft: str, s: Setup) -> dict:
    """The same as ``FlightCode.about`` for a diagram that isn't loaded; starts no program."""
    out = {"id": f"diagram/{s.diagram}", "kind": "diagram", "level": "", "rates": [],
           "wanted": [], "params": [], "notes": "", "error": None, "log": "",
           "problems": []}  # fmt: skip
    try:
        doc = diagram.read(s.diagram)
        e = lookup(aircraft)
        names = e.extra.get("outputs") or setups.plain_outputs(e.build())
        craft = diagram.Aircraft([o["name"] for o in names], e.physics_hz)
        built = diagram.build(doc, craft, run=False)
        built.close()
    except (CodeError, ValueError, OSError, KeyError) as err:
        return out | {"error": str(err)}
    if built.diagram is None:
        return out | {"error": built.problems[0]["text"], "problems": built.problems}
    return out | {"level": built.level, "rates": [built.diagram.rate], "wanted": [doc["rate"]],
                  "params": built.constants()}  # fmt: skip


def _files() -> dict:
    return {"folder": str(program.root().resolve()), "files": program.files(),
            "diagrams": diagram.names()}  # fmt: skip


def setups_router(session=None) -> APIRouter:
    api = APIRouter(prefix="/api")
    tried: dict[tuple, dict] = {}  # what a file declares, for aircraft that aren't loaded

    def may_write(request: Request):
        if session is None:
            raise HTTPException(403, "view only: start 'aircraftsim fly' to change control setups")
        if request.headers.get("x-aircraftsim") is None:
            raise HTTPException(403, "missing header X-AircraftSim")

    def about(aircraft: str, s: Setup) -> dict | None:
        """What the file of a setup says about itself."""
        code = session.code_of(aircraft, s.id) if session is not None else None
        if code is not None and code.ident == (s.controller if s.kind == "code" else s.diagram):
            return code.about()
        if s.kind == "diagram":
            return _drawn(aircraft, s) if session is not None else None
        try:
            stamp = program.path_of(s.controller).stat().st_mtime_ns
        except (KeyError, OSError):
            return {"id": s.controller, "error": "the file is gone", "params": [], "log": ""}
        key = (s.controller, stamp)
        if key not in tried:
            if session is None:  # view only: nothing is started
                return None
            code = FlightCode(s.controller, {}, 480.0)
            tried[key] = code.about()
            code.close()
        found = tried[key]
        now = lambda p: s.values.get(p["name"], p["value"])
        return found | {"params": [{**p, "now": now(p)} for p in found["params"]]}

    def constants(aircraft: str, s: Setup, vehicle, info: dict | None) -> list[dict]:
        built_in = s.kind == "stabilised" or setups.has_controller(s)
        found = setups.params(s, vehicle) if built_in and vehicle is not None else []
        if s.kind == "diagram":
            return [{**p, "now": s.values.get(p["name"], p["value"])}
                    for p in (info or {}).get("params", [])] + found  # fmt: skip
        if s.kind == "code":
            return [
                {"name": p["name"], "title": p["name"], "group": "", "unit": "",
                 **{k: p[k] for k in ("value", "low", "high")},
                 "now": s.values.get(p["name"], p["value"])}
                for p in (info or {}).get("params", [])
            ]  # fmt: skip
        return found

    def page(aircraft: str) -> dict:
        book = setups.of(aircraft)
        vehicle, outputs, problem = _model(aircraft)
        hovers, glides = setups.abilities(vehicle) if vehicle is not None else (False, False)
        shown = []
        for s in book.setups:
            info = about(aircraft, s) if s.kind in ("code", "diagram") else None
            shown.append(s.model_dump() | {
                "kind": s.kind, "table_used": _with_table(s),
                "constants": constants(aircraft, s, vehicle, info), "about": info,
                "design": setups.design(s).model_dump() if s.kind == "stabilised" and hovers
                else None,
            })  # fmt: skip
        return {
            "aircraft": aircraft, "editable": session is not None, "problem": problem,
            "hovers": hovers, "glides": glides, "default": book.first.id, "setups": shown,
            "outputs": outputs, "functions": list(FUNCTIONS),
            "table": setups.table(vehicle, outputs) if vehicle is not None else {},
            "channels": [{"name": k, "unit": u, "text": t}
                         for k, (u, t) in setups.CHANNELS.items()],
            "aux_names": list(setups.AUX_NAMES),
            "designs": [{"name": n, "title": controllers.load(n).title}
                        for n in [*controllers.templates(), *controllers.names()]
                        if controllers.exists(n)],
            "flies": session.source.setup if session is not None and session.source is not None
            and session.vehicle_name == aircraft and hasattr(session.source, "setup") else None,
            **_files(),
        }  # fmt: skip

    def keep(aircraft: str, book: setups.Book) -> dict:
        setups.save(aircraft, book)
        session.refresh_setups(aircraft)
        return page(aircraft)

    def find(aircraft: str, ident: str) -> tuple[setups.Book, int]:
        if aircraft.startswith("jsbsim"):
            raise ValueError("JSBSim's aircraft has no control setups")
        book = setups.of(aircraft)
        for i, s in enumerate(book.setups):
            if s.id == ident:
                return book, i
        raise KeyError(ident)

    def fits(s: Setup, aircraft: str):
        if s.kind == "diagram":
            diagram.read(s.diagram)
        if s.kind == "code":
            program.path_of(s.controller)
        elif s.controller and not controllers.exists(s.controller):
            raise KeyError(s.controller)
        if s.kind != "code":
            setups.design(s)

    @api.get("/setups/{aircraft}")
    @guarded
    def show(aircraft: str):
        return page(aircraft)

    @api.post("/setups/{aircraft}")
    @guarded
    def new(aircraft: str, request: Request, data: Json):
        may_write(request)
        book = setups.of(aircraft)
        if data.get("from"):
            _, i = find(aircraft, str(data["from"]))
            old = book.setups[i]
        else:
            wanted = str(data.get("diagram") or f"ready/{data.get('kind', 'stabilised')}")
            file = str(data.get("controller", ""))
            if wanted == "new":
                wanted = diagram.free(f"{aircraft}_{data.get('title', 'diagram')}")
                diagram.write(wanted, diagram.ready("ready/stabilised"))
            old = Setup(id="new", title="New", diagram=wanted, controller=file)
        title = (str(data.get("title", "")).strip() or f"{old.title} (copy)")[:60]
        ident = setups.free_id(book.setups, store.slug(title))
        s = Setup.model_validate(old.model_dump() | {"title": title, "id": ident})
        fits(s, aircraft)
        book.setups.append(s)
        return keep(aircraft, book) | {"new": s.id}

    @api.put("/setups/{aircraft}/{ident}")
    @guarded
    def change(aircraft: str, ident: str, request: Request, data: Json):
        may_write(request)
        book, i = find(aircraft, ident)
        old = book.setups[i]
        s = Setup.model_validate(old.model_dump() | {k: data[k] for k in EDITABLE if k in data})
        fits(s, aircraft)
        book.setups[i] = s
        return keep(aircraft, book)

    @api.delete("/setups/{aircraft}/{ident}")
    @guarded
    def remove(aircraft: str, ident: str, request: Request):
        may_write(request)
        book, i = find(aircraft, ident)
        if len(book.setups) == 1:
            raise ValueError("an aircraft needs at least one control setup")
        del book.setups[i]
        return keep(aircraft, book)

    @api.post("/setups/{aircraft}/{ident}/default")
    @guarded
    def default(aircraft: str, ident: str, request: Request):
        may_write(request)
        book, i = find(aircraft, ident)
        book.default = book.setups[i].id
        return keep(aircraft, book)

    @api.post("/setups/{aircraft}/{ident}/value")
    @guarded
    def value(aircraft: str, ident: str, request: Request, data: Json):
        may_write(request)
        book, i = find(aircraft, ident)
        s, new = book.setups[i], data.get("value")
        vehicle, _, problem = _model(aircraft)
        if vehicle is None and s.kind != "code":
            raise ValueError(problem)
        known = constants(
            aircraft, s, vehicle, about(aircraft, s) if s.kind in ("code", "diagram") else None
        )
        number = None if new is None else float(new)
        book.setups[i] = setups.changed(s, str(data.get("name", "")), number, known)
        return keep(aircraft, book)

    @api.put("/setups/{aircraft}/{ident}/design")
    @guarded
    def design(aircraft: str, ident: str, request: Request, data: Json):
        may_write(request)
        book, i = find(aircraft, ident)
        s = book.setups[i]
        if s.kind != "stabilised":
            raise ValueError("only a stabilised setup has these values")
        d = controllers.Design.model_validate(data.get("design"))
        hover = setups.hover_names()
        values = {k: x for k, x in s.values.items() if k not in hover}
        values |= setups.values_of(d, s.controller)
        mode = None if d.mode == controllers.base(s.controller).mode else d.mode
        book.setups[i] = s.model_copy(update={"values": values, "mode": mode})
        return keep(aircraft, book)

    @api.post("/setups/{aircraft}/{ident}/reload")
    @guarded
    def reload(aircraft: str, ident: str, request: Request):
        may_write(request)
        find(aircraft, ident)
        tried.clear()
        session.reload_code(aircraft, ident)
        return page(aircraft)

    @api.get("/code")
    @guarded
    def files():
        return _files()

    @api.post("/code/copy")
    @guarded
    def copy(request: Request, data: Json):
        may_write(request)
        return {"id": program.copy(str(data.get("id", "")))}

    return api
