"""Server routes for the canvas of block diagrams (docs/concepts/block-diagrams.md). Diagrams are
files in ``controllers/diagrams``; functions come from files that are already on this computer.

GET  /api/diagrams                              blocks, functions, files with code, diagrams
GET  /api/diagrams/{aircraft}/{setup}           the diagram of a control setup
PUT  /api/diagrams/{aircraft}/{setup}           save {diagram}; a ready-made one becomes your own
POST /api/diagrams/{aircraft}/{setup}/check     {diagram}: ports, sizes, problems; nothing is saved
POST /api/diagrams/{aircraft}/{setup}/gradients is the stored one differentiable, and why not
GET  /api/diagrams/{aircraft}/{setup}/live      the numbers on all lines now
POST /api/blocks                                {language}: a file for a function of your own
"""

from __future__ import annotations

import threading
from typing import Annotated

import jax.numpy as jnp
from fastapi import APIRouter, Body, HTTPException, Request

from ..aircraft import lookup
from ..control import diagram, functions, program
from ..control.channels import N_FRAME
from ..control.loop import Sensed, observe
from ..fdm.types import Command, Environment
from ..hangar import setups
from ..hangar import spec as store
from .hangar_api import guarded

Json = Annotated[dict, Body()]


def document(s) -> dict:
    """The diagram of a control setup."""
    if s.kind == "diagram":
        return diagram.read(s.diagram)
    return diagram.ready(s.diagram, s.controller)


def as_own(s, ident: str, doc: dict):
    """A setup whose ready-made diagram was changed and is a file now."""
    update = {"diagram": ident}
    if s.kind == "code":  # its constants belong to the block with the file
        code = next((b["id"] for b in doc["blocks"] if b["type"] == "file"), "code")
        values = {f"{code}.{k}": v for k, v in s.values.items()}
        update |= {"controller": "", "values": values}
    return s.model_copy(update=update)


def diagrams_router(session=None) -> APIRouter:
    api = APIRouter(prefix="/api")
    found: dict[tuple, dict] = {}  # gradients that were looked at
    one = threading.Lock()  # they need the whole processor

    def may_write(request: Request):
        if session is None:
            raise HTTPException(403, "view only: start 'aircraftsim fly' to change diagrams")
        if request.headers.get("x-aircraftsim") is None:
            raise HTTPException(403, "missing header X-AircraftSim")

    def find(aircraft: str, ident: str):
        book = setups.of(aircraft)
        for i, s in enumerate(book.setups):
            if s.id == ident:
                return book, i
        raise KeyError(ident)

    def craft(aircraft: str) -> diagram.Aircraft:
        try:
            e = lookup(aircraft)
            names = e.extra.get("outputs") or setups.plain_outputs(e.build())
            return diagram.Aircraft([o["name"] for o in names], e.physics_hz)
        except (ValueError, OSError):  # it can't fly yet, but its parts are there
            spec = store.load(aircraft)
            return diagram.Aircraft(
                [o["name"] for o in setups.outputs(spec)], 480.0 if spec.hovers else 240.0
            )

    def checked(aircraft: str, doc: dict) -> dict:
        built = diagram.build(doc, craft(aircraft), run=False)
        built.close()
        return {"ports": built.ports(), "problems": built.problems, "reasons": built.reasons()}

    def page(aircraft: str, s) -> dict:
        doc = document(s)
        return {
            "aircraft": aircraft, "setup": s.id, "title": s.title, "ident": s.diagram,
            "ready": s.kind != "diagram", "editable": session is not None, "diagram": doc,
            "values": s.values, "outputs": craft(aircraft).outputs, **checked(aircraft, doc),
        }  # fmt: skip

    @api.get("/diagrams")
    @guarded
    def everything():
        return diagram.catalogue() | {"diagrams": diagram.names(), "files": program.files()}

    @api.get("/diagrams/{aircraft}/{ident}")
    @guarded
    def show(aircraft: str, ident: str):
        book, i = find(aircraft, ident)
        return page(aircraft, book.setups[i])

    @api.post("/diagrams/{aircraft}/{ident}/check")
    @guarded
    def check(aircraft: str, ident: str, request: Request, data: Json):
        may_write(request)  # it starts the user's functions
        return checked(aircraft, diagram.checked(data.get("diagram")))

    @api.put("/diagrams/{aircraft}/{ident}")
    @guarded
    def save(aircraft: str, ident: str, request: Request, data: Json):
        may_write(request)
        book, i = find(aircraft, ident)
        s, doc = book.setups[i], diagram.checked(data.get("diagram"))
        if s.kind == "diagram" and s.diagram.startswith("own/"):
            diagram.write(s.diagram, doc)
        else:
            doc["title"] = s.title
            name = diagram.free(f"{aircraft}_{s.title}" if s.kind != "diagram" else s.title)
            diagram.write(name, doc)
            book.setups[i] = s = as_own(s, name, doc)
        # Constants that this aircraft had for itself and that were now set for everyone.
        gone = set(data.get("clear", ()))
        if gone & s.values.keys():
            values = {k: v for k, v in s.values.items() if k not in gone}
            book.setups[i] = s = s.model_copy(update={"values": values})
        setups.save(aircraft, book)
        session.refresh_setups()  # every loaded aircraft: the diagram may be shared
        out = page(aircraft, s)
        code = session.code_of(aircraft, s.id)
        return out | {"error": code.error if code is not None else None}

    @api.post("/diagrams/{aircraft}/{ident}/gradients")
    @guarded
    def gradients(aircraft: str, ident: str, request: Request):
        may_write(request)
        book, i = find(aircraft, ident)
        s = book.setups[i]
        doc = document(s)
        stamps = [str(functions.about(functions.path_of(b["set"]["file"])))
                  if b["type"] == "own" else "" for b in doc["blocks"]]  # fmt: skip
        key = (aircraft, diagram.form(doc), *stamps)
        with one:
            if key not in found:
                built = diagram.build(doc, craft(aircraft), s.values, run=False)
                try:
                    if built.problems:
                        return {"yes": None, "reasons": built.problems, "notes": []}
                    found[key] = look(lookup(aircraft), built)
                finally:
                    built.close()
            return found[key]

    @api.get("/diagrams/{aircraft}/{ident}/live")
    @guarded
    def live(aircraft: str, ident: str):
        code = session.code_of(aircraft, ident) if session is not None else None
        flies = code is not None and code is session.code_of(session.vehicle_name)
        on = flies and code.on and hasattr(code, "wires")
        return {"on": on, "error": getattr(code, "error", None),
                "wires": code.wires() if on else {}}  # fmt: skip

    @api.post("/blocks")
    @guarded
    def template(request: Request, data: Json):
        may_write(request)
        language = str(data.get("language", ""))
        if language not in functions.TEMPLATES:
            raise ValueError("language: jax, python or cpp")
        return {"file": functions.new(language), "folder": str(functions.folder().resolve())}

    return api


def look(entry, built) -> dict:
    """Is this diagram differentiable, flown in this aircraft?"""
    vehicle, env = entry.build(), Environment.make()
    if entry.hovers:
        state = vehicle.hover_state(20.0)
    else:
        from ..fdm.trim import trim_fixed_wing

        state = trim_fixed_wing(vehicle, entry.trim_speed or entry.cruise_speed, 100.0, env).state
    cmd = Command.make(throttle=0.5, mode=1.0, arm=1.0)
    frame = jnp.zeros(N_FRAME)
    dt = 1.0 / entry.physics_hz
    seen = lambda s, c: observe(s, Sensed.at_rest(s, env), c, env, dt, frame)
    return diagram.differentiable(built, (vehicle, env, state, cmd), seen)
