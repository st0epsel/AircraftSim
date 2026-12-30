"""Server routes of the aircraft editor. Reading works everywhere; changing needs a live session
(``aircraftsim fly``) and the header ``X-AircraftSim``, which pages of other sites can't send.

GET    /api/hangar                         own aircraft, finished or not
POST   /api/hangar                         new one {title, start}; start: empty or quad
GET    /api/hangar/{name}                  everything the editor shows
PUT    /api/hangar/{name}                  save the spec
DELETE /api/hangar/{name}
POST   /api/hangar/{name}/duplicate        {title}
PUT    /api/hangar/{name}/files/{file}     one STL file as raw body
POST   /api/hangar/{name}/suggest          unit and directions for {files}
POST   /api/hangar/{name}/import           build the mesh from {files, unit, forward, up}
GET    /api/hangar/{name}/mesh             triangles for drawing
GET    /api/hangar/{name}/cut              the wings without their drawn control surfaces, and these
POST   /api/hangar/{name}/surface          suggest a control surface {body} or {wing, side}
GET/POST/DELETE /api/hangar/{name}/job     progress of, start, stop a computation
GET    /api/hangar/{name}/tunnel           points of a wind-tunnel sweep {mesh, full}: plan, results
GET    /api/hangar/{name}/flow/{point}     picture of the flow at one point
GET    /api/hangar/{name}/air              exactly the shapes that the wind tunnel gets
GET    /api/parts                          catalogue
GET    /api/parts/uiuc                     names of all propellers in the UIUC database
POST   /api/parts/uiuc/{name}              download one of them
POST   /api/parts/ballast                  own weight {name, mass, keep}
POST   /api/parts/propeller                own propeller {name, diameter, pitch, text | points}
GET    /api/controllers                    shared hover values that control setups start from
POST   /api/controllers                    new one {title, from} or {title, design}
GET/PUT/DELETE /api/controllers/{name}     one of them; saving also reaches aircraft in flight
POST   /api/controllers/analyse            step responses and margins of {design} on {aircraft}
POST   /api/controllers/suggest            values for {design} on {aircraft}, {quickness} 0..1
"""

from __future__ import annotations

import functools
import json
import logging
import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import ValidationError

from ..aircraft import lookup
from ..hangar import (
    airflow,
    build,
    controllers,
    hover,
    importer,
    jobs,
    parts,
    ranges,
    setups,
    tuning,
)
from ..hangar import spec as store
from ..hangar.mass import body_properties
from ..hangar.stl import Mesh, render_buffers
from ..hangar.tunnel import openfoam, sweep

log = logging.getLogger("aircraftsim.hangar")
Json = Annotated[dict, Body()]
RESERVED = {"jsbsim_c172p", "parts", "controllers", "setups"}


def readable(e: Exception) -> str:
    if isinstance(e, ValidationError):
        first = e.errors()[0]
        where = " ".join(str(x) for x in first["loc"] if not isinstance(x, int))
        return f"{where}: {first['msg'].removeprefix('Value error, ')}".strip(": ")
    return str(e)


def guarded(fn):
    """Errors the user can do something about become a readable answer."""

    @functools.wraps(fn)
    def inner(*args, **kw):
        try:
            return fn(*args, **kw)
        except KeyError as e:
            what = e.args[0] if e.args else ""
            if fn.__name__ in ("write", "all_aircraft") and what != kw.get("name"):
                # Nothing that was asked for is missing: a fault in the program.
                log.exception("%s", fn.__name__)
                raise HTTPException(
                    500, f"fault in the program (KeyError: {what}); more in its terminal"
                ) from e
            raise HTTPException(404, f"not found: {what}") from e
        except ValueError as e:  # with ValidationError, BuildError, EstimateError
            raise HTTPException(422, readable(e)) from e
        except OSError as e:
            log.warning("%s: %s", fn.__name__, e)
            raise HTTPException(503, f"{type(e).__name__}: {e}") from e

    return inner


# --------------------------------------------------------------------------------- content
@lru_cache(maxsize=48)
def _bodies(name: str, version: str) -> list[dict]:
    mesh, out = store.load_mesh(name), []
    for i in range(len(mesh)):
        v, f = mesh.body(i)
        p = body_properties(v, f)
        out.append({
            "volume": p["volume"], "area": p["area"], "closed": bool(p["closed"]),
            "center": p["center"].tolist(), "min": v.min(0).tolist(), "max": v.max(0).tolist(),
            "triangles": len(f),
        })  # fmt: skip
    return out


@lru_cache(maxsize=4)
def _mesh_file(name: str, version: str) -> bytes:
    """Length of the JSON header (uint32), header, then position + normal per corner."""
    mesh = store.load_mesh(name)
    info = json.dumps({"start": [int(x) for x in mesh.start], "names": mesh.names}).encode()
    info += b" " * (-len(info) % 4)
    return struct.pack("<I", len(info)) + info + render_buffers(mesh)


@lru_cache(maxsize=8)
def _cut_file(name: str, version: str) -> bytes:
    """The same format as ``_mesh_file``: every wing with a recess is named "body <i>", every
    surface taken out of it by its id."""
    spec, mesh = store.load(name), store.load_mesh(name)
    tri: dict[str, np.ndarray] = {}
    for i, cut in sweep.cuts(spec, mesh).items():
        rest, flaps = cut.shown()
        tri |= {f"body {i}": rest, **flaps}
    verts, faces, start = [np.zeros((0, 3))], [np.zeros((0, 3), int)], [0]
    for t in tri.values():
        v, f = np.unique(np.round(t.reshape(-1, 3), 7), axis=0, return_inverse=True)
        faces.append(f.reshape(-1, 3) + sum(map(len, verts)))
        verts.append(v)
        start.append(start[-1] + len(t))
    out = Mesh(np.concatenate(verts), np.concatenate(faces), np.array(start), list(tri))
    info = json.dumps({"start": start, "names": out.names}).encode()
    info += b" " * (-len(info) % 4)
    return struct.pack("<I", len(info)) + info + render_buffers(out)


def _curves(name: str, cg, laminar: bool = True) -> dict:
    out = {}
    for source in ("estimate", "tunnel"):
        aero = store.load_aero(name, source)
        if aero and "static" in aero and cg is not None:
            raw, aero = aero, build.with_laminar(aero) if laminar else aero
            lon = build.longitudinal(aero, np.asarray(cg))
            out[source] = {
                k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in lon.items()
            }
            if raw is not aero:  # as the wind tunnel computed it
                out[source]["turbulent"] = build.longitudinal(raw, np.asarray(cg))["CD"].tolist()
            out[source]["laminar"] = source == "tunnel" and "laminar" in raw
            limit = ranges.limits(name, aero, laminar)
            for end, where in (("worst", -1.0), ("best", 1.0)):
                e = build.longitudinal(ranges.changed(aero, limit, where), np.asarray(cg))
                out[source][end] = {k: e[k].tolist() for k in ("CL", "CD")}
            out[source] |= {"S": aero["reference"]["S"], "b": aero["reference"]["b"],
                            "c": aero["reference"]["c"]}  # fmt: skip
            if "points" in aero:  # the computed points, their moments about the CG as well
                p = aero["points"]
                out[source]["speed"] = aero.get("speed")
                if more := aero.get("by_speed"):  # the curve of every other speed
                    out[source]["speeds"] = _speed_curves(aero, more, np.asarray(cg))
                k = np.array([x["k"] for x in p])[:, None]
                bare = {"reference": aero["reference"], "beta_deg": [0.0], "static": k,
                        "alpha_deg": [x["alpha"] for x in p]}  # fmt: skip
                at = build.longitudinal(bare, np.asarray(cg))
                out[source]["points"] = {n: at[n].tolist() for n in ("alpha", "CL", "CD", "Cm")}
                out[source]["points"]["settled"] = [x["settled"] for x in p]
                out[source]["points"]["speed"] = [x.get("speed") for x in p]
                out[source]["factors"] = aero["factors"]
    return out


def _speed_curves(aero: dict, more: dict, cg) -> list[dict]:
    j = int(np.argmin(np.abs(aero["beta_deg"])))
    straight = np.array(aero["static"])[:, j]
    out = []
    for v, change in zip(more["speeds"], more["change"], strict=True):
        k = (straight + np.array(change))[:, None]
        bare = {"reference": aero["reference"], "beta_deg": [0.0], "static": k,
                "alpha_deg": aero["alpha_deg"]}  # fmt: skip
        lon = build.longitudinal(bare, cg)
        out.append({"speed": v, **{n: lon[n].tolist() for n in ("alpha", "CL", "CD", "Cm")}})
    return out


def _stick_moves(spec, cg) -> dict:
    """Deflection [deg] of each surface at full stick: right, back, yaw right, flaps."""
    k = spec.control
    full = np.diag([k.roll, -k.pitch, -k.yaw, k.flap])
    d = build.mixer(spec, np.asarray(cg)) @ full
    return {
        s.id: [float(np.clip(v, -s.up, s.down)) for v in row]
        for s, row in zip(spec.surfaces, d, strict=True)
    }


def _motor_moves(name: str, spec) -> list[dict]:
    """What roll, pitch and yaw do to every motor, as soon as the aircraft can fly exactly so."""
    vehicle = None
    if spec.hovers:
        try:
            vehicle = lookup(name).extra["base"]
        except (ValueError, KeyError, OSError):
            pass
    return build.motor_moves(spec, vehicle)


def _tilt_angles(spec) -> dict:
    """Mount id -> [degrees in hover, in wing flight], as its servo turns it."""
    if not spec.of("tilt"):
        return {}
    at, ids = hover.tilts(spec), [m.id for m in hover.servos(spec)]
    one = lambda m, k: round(float(np.degrees(at[k][ids.index(hover.leader(spec, m).id)])), 1)
    return {m.id: [one(m, "hover"), one(m, "wing")] for m in spec.of("tilt")}


def _origin(name: str) -> dict:
    """Whether it comes with the program, and whether there is a changed version of it."""
    return {"shipped": store.shipped(name), "changed": not store.original(name)}


def state(name: str, spec=None) -> dict:
    """Everything that follows from a spec."""
    spec = spec or store.load(name)
    mesh = store.load_mesh(name)
    version = build.mesh_version(name) if mesh is not None else ""
    report = build.report(spec, mesh)
    cg = report.get("cg")
    source = store.folder(name) / "source"
    drag = None
    if spec.hovers and not spec.glides and mesh is not None:
        measured = store.load_aero(name, "tunnel") or {}
        given = store.load_aero(name, "estimate")
        drag = {"estimate": build.drag_areas(spec, mesh, given).tolist(),
                "tunnel": measured.get("drag_area")}  # fmt: skip
    cut, uncut = build.cut_version(spec, mesh), ""
    if cut:
        try:
            sweep.cuts(spec, mesh)
        except ValueError as e:
            cut, uncut = "", str(e)
            report["warnings"] = [*report["warnings"], uncut]
    return {
        "name": name,
        "drag": drag,
        "cut": cut,
        "spec": spec.model_dump(),
        "mesh": version,
        "bodies": _bodies(name, version) if version else [],
        "report": report,
        "curves": _curves(name, cg, spec.laminar),
        # (Before the bodies have weights, the centre of gravity says nothing about directions.)
        "moves": _stick_moves(spec, cg if cg and any(b.mass for b in spec.bodies) else (0, 0, 0)),
        "hosts": {s.id: build.host(spec, mesh, s) for s in spec.surfaces if s.body is None}
        if mesh is not None
        else {},
        "motors": _motor_moves(name, spec),
        "outputs": setups.outputs(spec),
        "tilts": _tilt_angles(spec),
        "airflow": {
            "shares": airflow.shares(spec, mesh),
            "counted": [*airflow.counted(spec, mesh)],
        },
        "hovers": spec.hovers,
        "glides": spec.glides,
        "tips": importer.tips(mesh).round(5).tolist() if mesh is not None else [],
        "files": sorted(p.name for p in source.glob("*") if p.suffix.lower() == ".stl"),
    }


@lru_cache(maxsize=64)
def _summary(name: str, version: tuple) -> dict:
    try:  # one that flies is built already
        e = lookup(name)
        return {"name": name, "title": e.title, "kind": e.kind, "hovers": e.hovers,
                "glides": e.glides, "ready": True, "visual": e.visual, "problems": [],
                "damaged": False, "description": e.description,
                "type": e.extra.get("type", "")}  # fmt: skip
    except (ValueError, KeyError, OSError):
        pass
    try:
        spec, mesh = store.load(name), store.load_mesh(name)
    except (ValueError, OSError) as e:
        why = [f"aircraft.json can't be read: {readable(e)}"]
        return {"name": name, "title": name, "kind": "fixed_wing", "ready": False,
                "damaged": True, "visual": None, "problems": why}  # fmt: skip
    visual = None
    try:
        report = build.report(spec, mesh)
    except Exception as e:  # noqa: BLE001 - one aircraft must not take the whole list along
        log.exception("%s can't be checked", name)
        report = {"ready": False, "problems": [f"Fault in the program: {type(e).__name__}: {e}"]}
    try:
        if mesh is not None or spec.hovers:
            visual = build.visual(spec, mesh, np.array(report.get("cg", (0.0, 0.0, 0.0))))
    except ValueError:
        pass
    return {"name": name, "title": spec.title, "kind": spec.kind, "hovers": spec.hovers,
            "glides": spec.glides, "ready": report["ready"],
            "visual": visual, "problems": report["problems"], "damaged": False,
            "description": spec.description, "type": spec.type}  # fmt: skip


@lru_cache(maxsize=8)
def _vehicle(entry):
    return entry.build()


# ---------------------------------------------------------------------------------- routes
def create_router(session=None) -> APIRouter:
    api = APIRouter(prefix="/api")
    running = jobs.Jobs()
    api.jobs = running

    def may_write(request: Request):
        if session is None:
            raise HTTPException(403, "view only: start 'aircraftsim fly' to change aircraft")
        if request.headers.get("x-aircraftsim") is None:
            raise HTTPException(403, "missing header X-AircraftSim")

    def idle(name: str):
        if running.busy(name):
            raise ValueError("a computation is running for this aircraft: stop it first")

    @api.get("/hangar")
    @guarded
    def all_aircraft():
        return {
            "editable": session is not None,
            "aircraft": [_summary(n, store.version(n)) | _origin(n) for n in store.names()],
        }

    @api.post("/hangar")
    @guarded
    def new(request: Request, data: Json):
        may_write(request)
        title = str(data.get("title", "")).strip() or "New aircraft"
        name = store.free_name(title, RESERVED)
        if data.get("start") == "quad":
            importer.new_quad(name, title)
        else:
            store.save(store.Spec(name=name, title=title))
        return state(name)

    @api.get("/hangar/{name}")
    @guarded
    def read(name: str):
        return (state(name) | _origin(name)
                | {"job": running.state(name), "editable": session is not None})  # fmt: skip

    @api.put("/hangar/{name}")
    @guarded
    def write(name: str, request: Request, data: Json):
        may_write(request)
        old = store.load(name)
        kept = old.model_dump(include={"source", "setups", "setup"})  # these have their own routes
        spec = store.Spec.model_validate({**data, "name": name, **kept})
        if len(spec.bodies) != len(old.bodies):
            raise ValueError("the model was imported again meanwhile: please reload the page")
        if any(b.computed for b in spec.bodies):
            spec = build.weighed(spec, store.load_mesh(name))
        if spec != old:
            store.save(spec)
        return state(name, spec)

    @api.delete("/hangar/{name}")
    @guarded
    def remove(name: str, request: Request):
        may_write(request)
        if store.original(name):
            raise HTTPException(403, "comes with the program and is as it came")
        running.stop(name)
        store.delete(name)
        return {"deleted": name}

    @api.post("/hangar/{name}/duplicate")
    @guarded
    def duplicate(name: str, request: Request, data: Json):
        may_write(request)
        title = str(data.get("title", "")).strip() or f"{store.load(name).title} (copy)"
        return {"name": store.duplicate(name, title[:80], RESERVED).name}

    # ------------------------------------------------------------------------------ model
    @api.put("/hangar/{name}/files/{file}")
    async def upload(name: str, file: str, request: Request):
        may_write(request)
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > importer.MAX_FILE:
                raise HTTPException(413, f"{file}: the file is too large")
        guarded(store.load)(name)
        return await run_in_threadpool(guarded(importer.store_file), name, file, bytes(data))

    @api.post("/hangar/{name}/suggest")
    @guarded
    def suggest(name: str, data: Json):
        return importer.suggest(name, [str(f) for f in data.get("files", [])])

    @api.post("/hangar/{name}/import")
    @guarded
    def import_model(name: str, request: Request, data: Json):
        may_write(request)
        idle(name)
        return state(name, importer.import_model(name, store.Import.model_validate(data)))

    @api.get("/hangar/{name}/mesh")
    @guarded
    def mesh(name: str):
        if not (store.folder(name) / "mesh.npz").is_file():
            raise KeyError(name)
        data = _mesh_file(name, build.mesh_version(name))
        return Response(data, media_type="application/octet-stream",
                        headers={"Cache-Control": "no-cache"})  # fmt: skip

    @api.get("/hangar/{name}/cut")
    @guarded
    def cut(name: str):
        spec, mesh = store.load(name), store.load_mesh(name)
        data = _cut_file(name, build.cut_version(spec, mesh)) if mesh else None
        if data is None:
            raise KeyError(name)
        return Response(data, media_type="application/octet-stream",
                        headers={"Cache-Control": "no-cache"})  # fmt: skip

    @api.post("/hangar/{name}/surface")
    @guarded
    def surface(name: str, data: Json):
        spec, mesh = store.load(name), store.load_mesh(name)
        if mesh is None:
            raise ValueError("import a model first")
        body, wing = data.get("body"), data.get("wing")
        for i in (body, wing):
            if i is not None and not (isinstance(i, int) and 0 <= i < len(mesh)):
                raise ValueError("this body doesn't exist")
        if body is not None:
            return importer.suggest_surface(spec, mesh, body).model_dump()
        if wing is None:
            raise ValueError("choose a body or a wing")
        side = -1 if data.get("side", 1) < 0 else 1
        return importer.draw_surface(spec, mesh, wing, side).model_dump()

    # -------------------------------------------------------------------------------- jobs
    @api.get("/hangar/{name}/tunnel")
    @guarded
    def tunnel(name: str, mesh: str = "medium", full: bool = False):
        if mesh not in (*openfoam.MESHES, "own"):
            raise ValueError("unknown mesh size")
        out = sweep.preview(name, full, mesh)
        return out | {
            "installed": openfoam.find() is not None,
            "cores": openfoam.cores(),
            "parallel": openfoam.lanes(out["grid"]["split"]["whole"]),
            "memory": openfoam.free_memory(),
        }

    @api.get("/hangar/{name}/flow/{point}")
    @guarded
    def flow(name: str, point: str):
        """What the flow looks like (``tunnel/picture.py``); point "live": the one computed now."""
        path = store.folder(name) / f"cfd/flow/{point}.bin"
        if not re.fullmatch(r"[a-z0-9_]{1,120}", point) or not path.is_file():
            raise KeyError(point)
        headers = {"Content-Encoding": "gzip", "Cache-Control": "no-cache"}
        return Response(path.read_bytes(), media_type="application/octet-stream", headers=headers)

    @api.get("/hangar/{name}/sketch")
    @guarded
    def sketch(name: str, mesh: str = "medium", turn: str = ""):
        """What these mesh settings refine, before there is a mesh. ``turn``: deflections, like
        "s1=10,s2=10"."""
        found = re.findall(r"([a-z0-9_]+)=(-?\d+(?:\.\d+)?)", turn[:500])
        deflect = {i: max(-60.0, min(60.0, float(d))) for i, d in found}
        headers = {"Content-Encoding": "gzip", "Cache-Control": "no-cache"}
        data = sweep.sketch(name, mesh, deflect)
        return Response(data, media_type="application/octet-stream", headers=headers)

    @api.get("/hangar/{name}/air")
    @guarded
    def air(name: str, mesh: str = "medium"):
        """Exactly the triangles that the mesher gets, skin and components apart."""
        headers = {"Content-Encoding": "gzip", "Cache-Control": "no-cache"}
        data = sweep.air(name, mesh)
        return Response(data, media_type="application/octet-stream", headers=headers)

    @api.get("/hangar/{name}/plane/{picture}/{axis}")
    @guarded
    def plane(name: str, picture: str, axis: str, at: float):
        """The mesh in a picture, cut somewhere else [m, editor axes]."""
        if not re.fullmatch(r"grid_[a-z0-9_]{1,120}", picture):
            raise KeyError(picture)
        data = sweep.plane(name, picture, axis, at)
        headers = {"Content-Encoding": "gzip", "Cache-Control": "no-cache"}
        return Response(data, media_type="application/octet-stream", headers=headers)

    @api.get("/hangar/{name}/case")
    @guarded
    def case(name: str):
        """The solver's own input files and logs, for looking inside."""
        root = store.folder(name) / "cfd"
        return {"folder": str(root.resolve()), "files": [
            {"name": p.relative_to(root).as_posix(), "size": p.stat().st_size}
            for p in _case_files(root)]}  # fmt: skip

    @api.get("/hangar/{name}/case/{file:path}")
    @guarded
    def case_file(name: str, file: str):
        root = store.folder(name) / "cfd"
        found = {p.relative_to(root).as_posix(): p for p in _case_files(root)}
        if file not in found:
            raise KeyError(file)
        with open(found[file], "rb") as f:  # of long logs the end
            size = f.seek(0, 2)
            f.seek(max(0, size - 150_000))
            text = f.read().decode(errors="replace")
        return {"name": file, "size": size, "text": text, "cut": size > 150_000}

    @api.get("/hangar/{name}/job")
    @guarded
    def job(name: str):
        return running.state(name)

    @api.post("/hangar/{name}/job")
    @guarded
    def start(name: str, request: Request, data: Json):
        may_write(request)
        return running.start(name, str(data.get("kind", "estimate")), _job_args(data))

    @api.delete("/hangar/{name}/job")
    @guarded
    def stop(name: str, request: Request):
        may_write(request)
        running.stop(name)
        return running.state(name)

    # ------------------------------------------------------------------------------- parts
    @api.get("/parts")
    @guarded
    def catalogue():
        return parts.catalogue()

    @api.get("/parts/uiuc")
    @guarded
    def uiuc():
        try:
            index = parts.uiuc_index()
        except OSError as e:
            raise HTTPException(503, f"no connection to the propeller database ({e})") from e
        return {k: v["title"] for k, v in index.items()}

    @api.post("/parts/uiuc/{prop}")
    @guarded
    def download(prop: str, request: Request):
        may_write(request)
        return parts.uiuc_propeller(prop)

    @api.post("/parts/propeller")
    @guarded
    def own(request: Request, data: Json):
        may_write(request)
        points = data.get("points") or []
        if text := data.get("text"):
            points = parts.parse_uiuc(str(text))[0]
        return parts.own_propeller(
            str(data.get("name", "")), float(data.get("diameter", 0)),
            float(data.get("pitch", 0)), points,
        )  # fmt: skip

    @api.post("/parts/ballast")
    @guarded
    def ballast(request: Request, data: Json):
        may_write(request)
        return parts.own_ballast(
            str(data.get("name", "")), float(data.get("mass", 0)), bool(data.get("keep"))
        )

    # ------------------------------------------------------------------- hover values
    def apply():
        if session is not None:
            session.refresh_setups()

    @api.get("/controllers")
    @guarded
    def designs():
        built_in, out = controllers.templates(), []
        for name in [*built_in, *controllers.names()]:
            try:
                d = controllers.load(name)
            except (ValueError, OSError) as e:
                out.append({"name": name, "title": name, "damaged": readable(e), "used_by": []})
                continue
            used = [*controllers.used_by(name).values()]
            out.append(d.model_dump() | {"built_in": name in built_in, "used_by": used})
        return {"editable": session is not None, "controllers": out}

    @api.post("/controllers")
    @guarded
    def new_design(request: Request, data: Json):
        may_write(request)
        title = str(data.get("title", "")).strip() or "My controller"
        start = str(data.get("from") or controllers.DEFAULT)
        if data.get("design"):
            start = controllers.Design.model_validate(data["design"])
        return controllers.create(title, start).model_dump()

    def _on_quad(data: dict):
        entry = lookup(str(data.get("aircraft", "")))
        if not entry.hovers:
            raise ValueError("these values are for aircraft that can hover")
        v = entry.extra.get("base") or _vehicle(entry)
        return controllers.Design.model_validate(data.get("design")), v

    @api.post("/controllers/analyse")
    @guarded
    def analyse(data: Json):
        return tuning.analyse(*_on_quad(data))

    @api.post("/controllers/suggest")
    @guarded
    def suggest_values(data: Json):
        return tuning.suggest(*_on_quad(data), float(data.get("quickness", 0.5))).model_dump()

    @api.get("/controllers/{name}")
    @guarded
    def design(name: str):
        return controllers.load(name).model_dump()

    @api.put("/controllers/{name}")
    @guarded
    def save_design(name: str, request: Request, data: Json):
        may_write(request)
        controllers.load(name)  # must exist: deleted ones don't come back
        d = controllers.Design.model_validate({**data, "name": name})
        controllers.save(d)
        apply()
        return d.model_dump()

    @api.delete("/controllers/{name}")
    @guarded
    def delete_design(name: str, request: Request):
        may_write(request)
        controllers.delete(name)
        return {"deleted": name}

    return api


def _case_files(root: Path) -> list[Path]:
    """What can be read as text: settings, start values and logs of each shape."""
    names = ("system/*", "constant/physicalProperties", "constant/momentumTransport",
             "constant/flow", "0/*", "log.*")  # fmt: skip
    found = [p for n in names for p in root.glob(f"*/{n}") if p.is_file() and not p.is_symlink()]
    return sorted(p for p in found if p.relative_to(root).parts[0] != "flow")


def _job_args(data: dict) -> list[str]:
    """Only known options reach the command line of the worker."""
    out = []
    if data.get("full"):
        out.append("--full")
    if data.get("mesh") in ("coarse", "medium", "fine", "own"):
        out += ["--mesh", data["mesh"]]
    if data.get("only_mesh"):
        out.append("--mesh-only")
    if isinstance(test := data.get("test"), dict):
        out += [
            f"--alpha={float(test.get('alpha', 0)):g}",
            f"--beta={float(test.get('beta', 0)):g}",
        ]
        turn = {str(i): float(d) for i, d in dict(test.get("deflect") or {}).items()}
        if any(not re.fullmatch(r"[a-z0-9_]+", i) for i in turn):
            raise ValueError("unknown control surface")
        if test.get("speed"):
            out.append(f"--speed={float(test['speed']):g}")
        if test.get("tilt") is not None:
            out.append(f"--tilt={float(test['tilt']):g}")
        if test.get("whole"):
            out.append("--whole")
        out += ["--deflect", *(f"{i}={d:g}" for i, d in turn.items())]
    if isinstance(data.get("cores"), int) and 1 <= data["cores"] <= 256:
        out += ["--cores", str(data["cores"])]
    if isinstance(data.get("parallel"), int) and 1 <= data["parallel"] <= 64:
        out += ["--parallel", str(data["parallel"])]
    return out
