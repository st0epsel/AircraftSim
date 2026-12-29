"""Server routes for the user's flight code (``control/``). It is chosen from files that are
already on this computer; nothing is taken over the network.

GET    /api/code                {aircraft}: files, the chosen one, what it reports
POST   /api/code/choose         {aircraft, id}; id null: the pilot flies
POST   /api/code/reload         {aircraft}
POST   /api/code/copy           {id}: copy into the user's folder
POST   /api/code/param          {aircraft, name, value}; value null: as in the file
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Request

from ..control import program
from .hangar_api import guarded

Json = Annotated[dict, Body()]


def code_router(session=None) -> APIRouter:
    api = APIRouter(prefix="/api/code")

    def may_write(request: Request):
        if session is None:
            raise HTTPException(403, "view only: start 'aircraftsim fly' to fly own code")
        if request.headers.get("x-aircraftsim") is None:
            raise HTTPException(403, "missing header X-AircraftSim")

    def page(aircraft: str) -> dict:
        code = session.code_of(aircraft) if session is not None else None
        return {
            "folder": str(program.root().resolve()),
            "files": program.files(),
            "chosen": program.chosen(aircraft),
            "about": code.about() if code is not None else None,
            "changed": program.values(aircraft),
        }

    @api.get("")
    @guarded
    def show(aircraft: str):
        return page(aircraft)

    @api.post("/choose")
    @guarded
    def choose(request: Request, data: Json):
        may_write(request)
        aircraft = str(data.get("aircraft", ""))
        if data.get("id") is not None and aircraft.startswith("jsbsim"):
            raise ValueError("JSBSim's aircraft can't be flown by own code")
        program.choose(aircraft, data.get("id"))
        session.refresh_code(aircraft)
        return page(aircraft)

    @api.post("/reload")
    @guarded
    def reload(request: Request, data: Json):
        may_write(request)
        session.refresh_code(str(data.get("aircraft", "")))
        return page(str(data.get("aircraft", "")))

    @api.post("/copy")
    @guarded
    def copy(request: Request, data: Json):
        may_write(request)
        return {"id": program.copy(str(data.get("id", "")))}

    @api.post("/param")
    @guarded
    def param(request: Request, data: Json):
        may_write(request)
        aircraft, name, value = str(data["aircraft"]), str(data["name"]), data.get("value")
        code = session.code_of(aircraft)
        if code is None:
            raise ValueError("no own code is loaded for this aircraft")
        known = {p["name"]: p for p in code.params}
        if name not in known:
            raise ValueError(f"there is no parameter {name}")
        program.keep_value(aircraft, name, None if value is None else float(value))
        with session._lock:  # not between two steps of a frame
            code.set(name, known[name]["value"] if value is None else float(value))
        return page(aircraft)

    return api
