"""Computes the points of the wind tunnel, one or several at a time, with stop and resume.

    python -m aircraftsim.hangar.tunnel.sweep <name> [hangar]      worker of the editor
    aircraftsim tunnel <name>                                      the same by hand

``hangar/<name>/cfd/sweep.json`` keeps every finished point. A sweep with the same shape, speed
and mesh continues there. After each point that completes something, ``fit`` writes the table
``aero_tunnel.json`` anew. ``cfd/flow/`` holds a picture of the flow at each point (``picture``).
``test`` computes a single point for looking at. Concept: docs/concepts/wind-tunnel.md."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import contextlib
import json
import re
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import airflow, build, estimate, solids
from .. import spec as store
from ..jobs import polite
from ..spec import Grid, Spec, Surface
from ..stl import Mesh
from ..surfaces import host, rotate, silhouettes
from . import experiments, options
from . import grid as grids
from .base import Flow, Shape, Solver, SolverError, Start, coefficients, lift_and_drag, nothing
from .experiments import Task, may_start, plan, seen_angles, shape_name, true_angles
from .fit import fit, fit_body
from .picture import slug

HOVER_SPEED = 15.0  # [m/s] for aircraft without a wing, if they don't say another one


# ------------------------------------------------------------------------------ geometry
def outward(tri: np.ndarray) -> np.ndarray:
    """The same body with its normals pointing outwards; an STL may have them the other way."""
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    return tri if volume >= 0 else tri[:, ::-1]


def cuts(spec: Spec, mesh: Mesh) -> dict[int, solids.Cut]:
    """The bodies that control surfaces are drawn on, with these cut out. Kept while nothing
    changes, for the page asks often."""
    drawn: dict[int, list[Surface]] = {}
    for s in spec.surfaces:
        if s.body is None and (i := host(spec, mesh, s)) is not None:
            drawn.setdefault(i, []).append(s)
    if not drawn:
        return {}
    key = estimate.fingerprint(spec, mesh, solids=True, parts=False)
    if key not in _cuts:
        while len(_cuts) > 3:
            _cuts.pop(next(iter(_cuts)))
        _cuts[key] = {
            i: solids.cut(mesh.triangles(i), list_, spec.bodies[i].name)
            for i, list_ in drawn.items()
        }
    return _cuts[key]


_cuts: dict[str, dict[int, solids.Cut]] = {}


def pieces(spec: Spec, mesh: Mesh, deflect=(), tilt: float | None = None) -> tuple[list, dict]:
    """All bodies with some control surfaces deflected, and tilt mounts at an angle [deg]; and the
    components in the airflow, by their id."""
    deg, parts = dict(deflect), []
    own = {s.body: s for s in spec.surfaces if s.body is not None and deg.get(s.id)}
    try:
        cut = cuts(spec, mesh)
        for i in airflow.bodies(spec):
            if spec.bodies[i].role == "pin":
                continue
            tri = cut[i].turned(deg) if i in cut else outward(mesh.triangles(i))
            if i in own:
                tri = rotate(tri, own[i].hinge, np.radians(deg[own[i].id]))
            parts.append(airflow.on_mount(spec, spec.bodies[i], tri, tilt))
    except solids.SolidError as e:
        raise SolverError(str(e)) from None
    out = airflow.solids(spec, mesh, tilt)
    if not parts and not out:
        raise SolverError("nothing is in the airflow")
    return parts, out


def triangles(spec: Spec, mesh: Mesh, deflect=(), tilt: float | None = None) -> np.ndarray:
    """What the mesher gets: ``pieces`` together."""
    skin, parts = pieces(spec, mesh, deflect, tilt)
    return np.concatenate([*skin, *parts.values()])


def side_faces(spec: Spec, tri: np.ndarray) -> tuple[np.ndarray, float]:
    """Those triangles that are the ends of drawn surfaces and of their recesses, and the
    narrowest gap [mm]."""
    drawn = [s for s in spec.surfaces if s.body is None]
    if not drawn:
        return nothing(), 0.0
    faces = np.concatenate([solids.ends(tri, s.hinge, s.gap) for s in drawn])
    return faces, min(s.gap for s in drawn)


# --------------------------------------------------------------------------------- state
@dataclass
class State:
    """What ``sweep.json`` holds."""

    settings: dict
    points: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, name: str) -> State | None:
        try:
            d = json.loads(_path(name).read_text(encoding="utf-8"))
            return cls(d["settings"], d["points"])
        except (OSError, ValueError, KeyError):
            return None

    def drop_failed(self):
        """A new start tries them once more."""
        self.points = {i: p for i, p in self.points.items() if "error" not in p}

    def save(self, name: str):
        text = json.dumps({"format": 1, "settings": self.settings, "points": self.points}, indent=1)
        store.write_text(_path(name), text)


def _path(name: str):
    return store.folder(name) / "cfd/sweep.json"


def cost(shape: str, cells: float) -> tuple[float, float]:
    """Rough minutes for a mesh and for a point, on four cores (on two about a quarter
    more). Measured values replace them. ``cells``: of the whole aircraft."""
    size = cells / 1e6 / (2.0 if shape.startswith("half") else 1.0)
    return 2.5 * size, 5.0 * size


def remaining(tasks: list[Task], state: State, mesh: float) -> float:
    """Minutes left, from the points that are done."""
    done = [p for p in state.points.values() if p.get("minutes")]
    left = [t for t in tasks if t.id not in state.points]
    rough = lambda t: cost(t.shape, mesh)[1]
    ratio = 1.0
    if done:
        by = {t.id: t for t in tasks}
        known = [(p["minutes"], rough(by[i])) for i, p in state.points.items()
                 if p.get("minutes") and i in by]  # fmt: skip
        if known:
            ratio = sum(a for a, _ in known) / sum(b for _, b in known)
    meshes = {t.shape for t in left} - {i.rsplit(" a", 1)[0] for i in state.points}
    return ratio * (sum(map(rough, left)) + sum(cost(s, mesh)[0] for s in meshes))


def clock(minutes: float) -> str:
    if minutes < 1.5:
        return "a minute"
    if minutes < 90:
        return f"{5 * round(minutes / 5) or round(minutes)} min"
    return f"{minutes / 60:.1f} h"


def preview(name: str, full: bool, mesh: str) -> dict:
    """What a sweep would mean, for the page and ``--plan``."""
    spec, body = store.load(name), store.load_mesh(name)
    if body is None:
        raise SolverError("import a model first")
    settings, even = _settings(spec, body, mesh, "openfoam"), _even(spec, body)
    cruise = settings["speed"]
    everything = plan(spec, even, full, cruise, everything=True)
    tasks = plan(spec, even, full, cruise)
    grid, shape = _grid(spec, body, mesh), _body(spec, body)
    split = grids.guess(grid, shape)
    cells = split["whole"]
    state = _matching(name, settings)
    old = [t for t in tasks if "k" in state.points.get(t.id, {})]
    failed = [t for t in tasks if "error" in state.points.get(t.id, {})]
    errors = {t.id: state.points[t.id] for t in failed}
    state.drop_failed()
    main = "half" if even else "full"
    wanted, planned = {t.id for t in tasks}, {t.id for t in everything}
    pictures = {p.stem for p in (store.folder(name) / "cfd/flow").glob("*.bin")}
    return {
        "runs": len(tasks), "done": len(old), "failed": len(failed),
        "minutes": remaining(tasks, state, cells),
        "unsettled": sum(not state.points[t.id].get("settled", True) for t in old),
        "speed": cruise,
        # a single test: with a mesh of its own, and from still air instead of the point before
        "one": [m + 1.8 * p for m, p in (cost(w, cells) for w in (main, "full"))],
        "points": [_describe(t, state.points.get(t.id) or errors.get(t.id), pictures, spec)
                   | {"off": t.id not in wanted, "start": t.start} for t in everything]
        # done before the plan or the direction of flight was changed: they still count
        + [_describe(_task(i, p), p, pictures, spec) | {"off": True, "start": None, "extra": True}
           for i, p in state.points.items() if "k" in p and i not in planned],
        "experiments": experiments.rows_of(spec, even, full).model_dump(),
        "direction": list(spec.flight_direction), "around": not spec.glides,
        "shapes": _shapes(name, spec, body, tasks, state, mesh, settings, pictures),
        "straight": _straight(state),
        "tests": tests(name, spec, body, pictures),
        "grid": {
            "settings": grid.model_dump(), "zones": grids.zones(grid, shape), "split": split,
            "cells": cells / (2 if main == "half" else 1), "half": main == "half",
            "memory": grids.GB_PER_MILLION * cells / 1e6,
            "span": shape.span, "chord": shape.chord,
            "pictures": sorted(p for p in pictures
                               if p.startswith(f"grid_{grids.label(mesh, grid)}_")),
        },
    }  # fmt: skip


def _describe(t: Task, p: dict | None, pictures: set, spec: Spec) -> dict:
    """One point for the page: where it is, how it went, and the name of its picture. ``seen``:
    its angles from the direction of flight."""
    out = {"id": t.id, "alpha": t.alpha, "beta": t.beta, "tilt": t.tilt,
           "seen": seen_angles(spec, t.alpha, t.beta), "deflect": list(map(list, t.deflect)),
           "speed": t.speed, "down": t.down, "shape": t.shape,
           "state": "waiting", "flow": slug(t.id) if slug(t.id) in pictures else None}  # fmt: skip
    if p and "error" in p:
        out |= {"state": "failed", "error": p["error"]}
    elif p:
        state = "done" if p.get("settled", True) else "unsettled"
        out |= {"state": state, "CL": p["k"][2], "CD": p["k"][0], "Cm": p["k"][4],
                "minutes": p.get("minutes"), "spread": p.get("spread", 0),
                "cells": p.get("cells"), "yplus": p.get("yplus"), "iterations": p.get("iterations"),
                "again": p.get("again"),
                "drawn": p.get("drawn") if p.get("drawn") in pictures else None}  # fmt: skip
    return out


def _shapes(name, spec, mesh, tasks, state, size, settings, pictures) -> list[dict]:
    """The shapes still to be computed or done, in this order: does each have its mesh?"""
    out = []
    for shape in dict.fromkeys(t.shape for t in tasks):
        t = next(t for t in tasks if t.shape == shape)
        file = f"grid_{settings['mesh']}_{_key(shape)}"
        ready = file in pictures and _drawn_now(name, file, settings["mark"])
        out.append({"shape": shape, "deflect": list(map(list, t.deflect)), "half":
                    shape.startswith("half"), "picture": file if ready else None, "left":
                    sum(o.shape == shape and "k" not in state.points.get(o.id, {})
                        for o in tasks)})  # fmt: skip
    return out


def _drawn_now(name: str, picture: str, mark: str) -> bool:
    """Is this the mesh of the present shape and settings, and are the solver's files there?"""
    try:
        head = grids.head_of(store.folder(name) / f"cfd/flow/{picture}.bin")
        files = store.folder(name) / "cfd" / head["folder"] / "shape.txt"
        return head.get("mark") == mark and files.read_text() == head["key"]
    except (OSError, ValueError, KeyError):
        return False


def _straight(state: State) -> list[str]:
    """Points that say no more than their neighbours."""
    rows: dict[tuple, list] = {}
    for i, p in state.points.items():
        if "k" in p and not p["beta"] and not p.get("down"):
            key = (str(p["deflect"]), p.get("speed"), p.get("half"))
            rows.setdefault(key, []).append((p["alpha"], p["k"][2], p["k"][0], p["k"][4], i))
    out = []
    for r in rows.values():
        left = experiments.straight_enough([x[:4] for x in r])
        out += [x[4] for x in r if x[0] in left]
    return out


def _body(spec: Spec, mesh: Mesh) -> grids.Body:
    """The aircraft as the mesh settings see it. Kept while nothing changes: the page asks often."""
    key = f"{estimate.fingerprint(spec, mesh, solids=True)} {_wind(spec)}"
    if key not in _bodies:
        tri = triangles(spec, mesh)
        chord = 0.4 * float(np.ptp(tri.reshape(-1, 3), axis=0).max())
        if spec.glides:
            chord = float(estimate.reference(estimate.lifting_surfaces(spec, mesh))["c"])
        while len(_bodies) > 3:
            _bodies.pop(next(iter(_bodies)))
        _bodies[key] = grids.Body(tri, chord, *side_faces(spec, tri), *_wind(spec))
    return _bodies[key]


def _wind(spec: Spec) -> tuple[tuple, bool]:
    """Direction of flight, and whether the wind comes from every side."""
    d = experiments.ahead(spec)[:, 0]
    return tuple(round(float(x), 5) + 0.0 for x in d), not spec.glides


_bodies: dict[str, grids.Body] = {}


def _grid(spec: Spec, mesh: Mesh, size: str) -> Grid:
    """The settings behind a mesh size; "own" are those of the aircraft's file."""
    body = _body(spec, mesh)
    if size == "own" and spec.grid is not None:
        return grids.resolve(spec.grid, body)
    size = "medium" if size == "own" else size
    if size not in grids.MESHES:
        raise SolverError(f"unknown mesh size {size}")
    return grids.preset(size, body)


def _even(spec: Spec, mesh: Mesh) -> bool:
    if not spec.glides:
        return airflow.mirrored(triangles(spec, mesh))
    return estimate.symmetric(estimate.lifting_surfaces(spec, mesh), spec, mesh)


def _settings(spec: Spec, mesh: Mesh, size: str, solver: str) -> dict:
    if not spec.glides:
        speed = spec.cruise_speed or HOVER_SPEED
    else:
        area = estimate.reference(estimate.lifting_surfaces(spec, mesh))["S"]
        mass = max(build.total_mass(spec, mesh).mass, 0.05)
        speed = spec.cruise_speed or estimate.cruise_speed(mass, area)
    grid = _grid(spec, mesh, size)
    shape, cells = estimate.fingerprint(spec, mesh, solids=True), grids.digest(grid)
    # Points don't depend on how the mesh was refined towards the wind, but the meshes do.
    turned = f" {spec.flight_direction}" if any(spec.flight_direction) else ""
    return {"solver": solver, "mesh": grids.label(size, grid), "grid": cells,
            "speed": round(float(speed), 2), "fingerprint": shape,
            "mark": f"{shape} {cells}{turned}"}  # fmt: skip


def _matching(name: str, settings: dict) -> State:
    """The points of an earlier sweep, if they still fit. Small changes of the weight move the
    cruise speed a little; that doesn't make points useless."""
    old = State.load(name)
    if old is not None:
        same = all(old.settings.get(k) == settings[k] for k in ("solver", "grid", "fingerprint"))
        if same and abs(old.settings["speed"] / settings["speed"] - 1) < 0.15:
            return old
    return State(settings)


# --------------------------------------------------------------------------------- sweep
def _key(shape: str) -> str:
    """Name of the folder of a shape."""
    return re.sub(r"[^a-z0-9]+", "_", shape.lower().replace("+", "p").replace("-", "m"))


def shape_of(task: Task, spec: Spec, mesh: Mesh, ref: dict, edges) -> Shape:
    tri = triangles(spec, mesh, task.deflect, task.tilt)
    return Shape(
        _key(task.shape), tri, task.shape.startswith("half"),
        ref["S"], ref["b"], ref["c"], tuple(ref["point"]), edges, *side_faces(spec, tri),
        *_wind(spec),
    )  # fmt: skip


class NoMesh(SolverError):
    pass


@dataclass
class Setup:
    """What all points of an aircraft have in common."""

    name: str
    spec: Spec
    mesh: Mesh
    est: dict | None  # the quick estimate; None without a wing
    even: bool
    ref: dict  # reference values
    edges: tuple

    @property
    def folder(self) -> Path:
        return store.folder(self.name) / "cfd"

    def shape(self, t: Task) -> Shape:
        return shape_of(t, self.spec, self.mesh, self.ref, self.edges)

    @property
    def middle(self) -> np.ndarray:
        """Where the mesh is cut for looking at it: the centre of gravity."""
        cg = build.total_mass(self.spec, self.mesh)
        return cg.center if cg.mass > 0 else np.array(self.ref["point"], float)

    def tidy(self, mark: str):
        """Delete the solver's files of another shape or mesh: hundreds of MB. The present ones
        stay, so that a mesh can be looked at and used again."""
        for d in self.folder.iterdir():
            if d.is_dir() and d.name != "flow":
                try:
                    old = (d / "for.txt").read_text() != mark
                except OSError:
                    old = True
                if old:
                    shutil.rmtree(d, ignore_errors=True)

    def flow(self, t: Task, speed: float) -> Flow:
        return Flow(t.speed or speed, t.alpha, t.beta)


def _setup(name: str, spec: Spec, mesh: Mesh, say) -> Setup:
    if not spec.glides:
        tri = triangles(spec, mesh)
        span = float(np.ptp(tri.reshape(-1, 3), axis=0).max())
        ref = {"S": float(silhouettes(tri, 100)[0].max()), "b": span, "c": 0.4 * span,
               "point": [0.0, 0.0, 0.0]}  # fmt: skip
        return Setup(name, spec, mesh, None, _even(spec, mesh), ref, ())
    est = store.load_aero(name, "estimate")
    if est is None or estimate.outdated(est, spec, mesh) or "laminar" not in est:
        say(progress=0.0, text="Quick estimate first: damping and control surfaces")
        est = estimate.run(name)
    edges = tuple(s.le for s in estimate.lifting_surfaces(spec, mesh))
    return Setup(name, spec, mesh, est, est["symmetric"], est["reference"], edges)


def _draw_mesh(s: Setup, shape: Shape, settings: dict) -> str | None:
    """A picture of the finished mesh, ``cfd/flow/grid_<mesh>_<shape>.bin``. Returns its name."""
    mesh = settings["mesh"]
    name = f"grid_{mesh}_{shape.key}"
    path, here = s.folder / f"flow/{name}.bin", s.folder / shape.key
    try:
        store.write_text(here / "for.txt", settings["mark"])
        if path.is_file() and grids.head_of(path)["key"] == (here / "shape.txt").read_text():
            return name
        info = {"mesh": mesh, "chord": shape.chord, "mark": settings["mark"]}
        _write(path, grids.draw(here, s.middle, shape.half, **info))
    except (OSError, ValueError, KeyError):  # another solver may have no such files
        return None
    return name


def _source(s: Setup, t: Task, solver: Solver, known: dict[str, Task], speed: float):
    """The best flow to start ``t`` from, among those the solver still has."""
    best = None
    for o in known.values() if s.est is not None else ():
        folder = s.folder / _key(o.shape)
        if o.id == t.id or not may_start(t, o, speed) or slug(o.id) not in solver.kept(folder):
            continue
        d = 0.0 if o.id == t.start else experiments.distance(t, o, speed)
        if best is None or d < best[0]:
            best = d, o, folder
    if best is None:
        return None
    _, o, folder = best
    return Start(folder, slug(o.id), s.flow(o, speed), o.shape.startswith("half"))


def _point(s: Setup, t: Task, solver: Solver, settings: dict, picture: str, tell,
           known: dict[str, Task], lane: int = 0, meshed=lambda: None) -> dict:  # fmt: skip
    """Compute one point; its picture goes to ``cfd/flow/<picture>.bin``. ``known``: points whose
    flow may still be there to start from. ``meshed`` is called when the mesh is ready."""
    live = f"live{lane}" if lane else "live"
    speed, drawn = t.speed or settings["speed"], None
    shape, flow = s.shape(t), s.flow(t, settings["speed"])
    here, shown, start = s.folder / shape.key, 0, None
    info = {"id": t.id, "alpha": t.alpha, "beta": t.beta, "speed": speed, "deflect": t.deflect}

    def progress(share, text, history=None, picture=None, residuals=None):
        nonlocal shown
        now = {
            "id": t.id,
            "share": round(min(share, 1.0), 3),
            "text": text,
            "grid": drawn,
            "start": start and [start.flow.alpha, start.flow.speed, start.folder == here],
        }
        if picture is not None:
            _write(s.folder / f"flow/{live}.bin", picture.pack(**info, live=True))
            shown += 1
        if history is not None and len(history) > 1:
            cl, cd = lift_and_drag(history, shape, flow)
            k = np.unique(np.linspace(0, len(cl) - 1, 120).astype(int))
            now |= {"iteration": len(cl), "CL": cl[k].round(4).tolist(),
                    "CD": cd[k].round(5).tolist(), "n": (k + 1).tolist()}  # fmt: skip
            now["residuals"] = {
                n: [float(f"{v[i]:.2e}") for i in k if i < len(v)]
                for n, v in (residuals or {}).items()
            }
        tell(share, text, now | {"picture": shown, "live": live})

    try:
        facts = solver.prepare(shape, here, progress)
    except SolverError as e:
        raise NoMesh(str(e)) from e
    drawn = _draw_mesh(s, shape, settings)
    if drawn:  # the box of air, to show it around the flow as well
        info["box"] = grids.head_of(s.folder / f"flow/{drawn}.bin")["report"]["domain"]
    meshed()
    t0 = time.monotonic()
    start = _source(s, t, solver, known, settings["speed"])
    r = solver.run(shape, here, flow, progress, start, lane)
    if r.picture is not None:
        _write(s.folder / f"flow/{picture}.bin", r.picture.pack(**info))
    return {
        "alpha": t.alpha, "beta": t.beta, "deflect": t.deflect, "half": shape.half,
        "speed": speed, "down": t.down, "start": start.name if start else None,
        "k": coefficients(r, shape, flow), "drag": float(-r.force @ flow.motion),
        "settled": r.settled, "spread": round(r.spread, 4), "iterations": r.iterations,
        "minutes": round((time.monotonic() - t0) / 60, 3), "cells": facts.get("cells", 0),
        "grid": settings["grid"], "mark": settings["mark"], "yplus": r.notes.get("yplus"),
        "drawn": drawn,
    } | ({"again": r.notes["again"]} if "again" in r.notes else {})  # fmt: skip


def _write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Lanes:
    """Which point comes next, with up to ``n`` at a time.

    - The mesh of a shape is built by the first point that needs it. Others on it wait.
    - A point waits for the one it starts from. If a lane would stand still, a point below the
      stall starts from another flow instead: there the way doesn't count."""

    def __init__(self, tasks: list[Task], state: State, n: int):
        self.tasks, self.free = tasks, list(range(n))
        self.waiting = {t.id: (i, t) for i, t in enumerate(tasks) if t.id not in state.points}
        self.active: dict[str, tuple[int, Task]] = {}
        self.meshed: set[str] = set()
        self.lane: dict[str, int] = {}  # of the active points
        self.finished = 0

    def left(self) -> list[Task]:
        return [t for _, t in (*self.waiting.values(), *self.active.values())]

    def next(self, source) -> tuple[int, Task, int] | None:
        """(number, point, lane), or None if nothing can start now. ``source(t)``: the point with
        the start that is there for it."""
        if not self.free:
            return None
        building = {t.shape for _, t in self.active.values()} - self.meshed
        able = [(i, t) for i, t in self.waiting.values() if t.shape not in building]
        busy = {*self.waiting, *self.active}
        for i, t in able:
            if t.start not in busy:
                return self._begin(i, source(t))
        for i, t in able:
            if abs(t.alpha) <= experiments.STALL and not t.down and (other := source(t)).start:
                return self._begin(i, other)
        return None

    def _begin(self, i: int, t: Task):
        lane = self.free.pop(0)
        del self.waiting[t.id]
        self.active[t.id] = i, t
        self.lane[t.id] = lane
        return i, t, lane

    def done(self, t: Task):
        del self.active[t.id]
        self.free = sorted([*self.free, self.lane.pop(t.id)])
        self.finished += 1


def run(
    name: str,
    solver: Solver,
    size: str = "medium",
    full: bool = False,
    say: Callable[..., None] = lambda **kw: None,
    parallel: int = 1,
) -> dict:
    """Compute everything that is missing, ``parallel`` points at a time. ``say(progress=, text=,
    points=, now=, others=)`` as it goes on; ``now`` is the point being computed, with its
    convergence so far, ``others`` are those computed at the same time."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    with _only_one(name):
        return _run(name, spec, mesh, solver, size, full, say, max(1, parallel))


def _run(name, spec, mesh, solver, size, full, say, parallel) -> dict:
    settings = _settings(spec, mesh, size, solver.name)
    state = _matching(name, settings)
    state.drop_failed()
    s = _setup(name, spec, mesh, say)
    tasks = plan(spec, s.even, full, state.settings["speed"])
    if not state.points:  # pictures of another shape or mesh
        for p in (s.folder / "flow").glob("*.bin"):
            if not p.name.startswith("test_"):
                p.unlink()
    s.tidy(settings["mark"])
    known = {t.id: t for t in tasks}
    names = {x.id: x.name for x in spec.surfaces}
    cells = grids.guess(_grid(spec, mesh, size), _body(spec, mesh))["whole"]
    here = settings | {"speed": state.settings["speed"]}
    lanes = Lanes(tasks, state, parallel)
    lock, now, failed = threading.Lock(), {}, 0

    def tell(share, text, at, n, t, lane):
        with lock:  # the lanes share one line of output
            now[lane] = at
            share = sum(min(x["share"], 1.0) for x in now.values())
            left = clock(remaining(tasks, state, cells) / parallel)
            where = f"Point {n + 1} of {len(tasks)}, {t.says(names)}"
            if len(now) > 1:
                where = f"{len(now)} points at once, {len(state.points)} of {len(tasks)} done. "
                where += t.says(names)
            first = min(now)
            say(
                progress=round(min((len(state.points) + share) / len(tasks), 1.0), 4),
                points=len(state.points),
                text=f"{where}: {text}. About {left} left",
                now=now[first],
                others=[now[k] for k in sorted(now) if k != first],
            )

    def compute(n, t, lane):
        return _point(
            s, t, solver, here, slug(t.id),
            lambda share, text, at: tell(share, text, at, n, t, lane),
            known, lane, lambda: lanes.meshed.add(t.shape),
        )  # fmt: skip

    def finish(n, t, lane, result):
        """``result()`` returns the point or raises what went wrong."""
        nonlocal failed
        try:
            point = result()
        except SolverError as e:  # this point only, unless not even the first mesh works
            if isinstance(e, NoMesh) and not state.points:
                raise
            failed += 1
            point = {"alpha": t.alpha, "beta": t.beta, "deflect": t.deflect, "error": str(e)}
            if failed >= 3 and failed > lanes.finished / 2:
                state.points[t.id] = point
                state.save(name)
                raise SolverError(f"three points failed, the last with: {e}") from e
        with lock:
            now.pop(lane, None)
            state.points[t.id] = point
        state.save(name)
        lanes.done(t)
        if "error" in point:
            return
        # Keep the flows that others will start from, and no more: some 100 MB each.
        needed = {slug(o.start) for o in lanes.left() if o.start}
        for shape in dict.fromkeys(o.shape for o in tasks if o.shape in lanes.meshed):
            mine = slug(t.id) if shape == t.shape and slug(t.id) in needed else None
            solver.keep(s.folder / _key(shape), mine, needed, lane if mine else 0)
        _store(name, s.est, state, settings, s.ref)

    def source(t):
        """The start of a point is chosen when it begins, so that the flow is kept until then."""
        start = _source(s, t, solver, known, here["speed"])
        return replace(t, start=next((o.id for o in tasks if start and slug(o.id) == start.name),
                                     None))  # fmt: skip

    if parallel == 1:
        while job := lanes.next(source):
            finish(*job, lambda job=job: compute(*job))
    else:
        pool = futures.ThreadPoolExecutor(parallel)
        running = {}
        try:
            while True:
                while job := lanes.next(source):
                    running[pool.submit(compute, *job)] = job
                if not running:
                    break
                # Not only when a point ends: a mesh may have become ready for others.
                for f in futures.wait(running, 1.0, futures.FIRST_COMPLETED).done:
                    finish(*running.pop(f), f.result)
        except BaseException:
            getattr(solver, "stop", lambda: None)()
            raise
        finally:
            pool.shutdown(cancel_futures=True)
    _store(name, s.est, state, settings, s.ref)
    say(progress=1.0, points=len(state.points), text="Done", now=None, others=[])
    return state.points


# ----------------------------------------------------------------------------- own tests
def _tests(name: str) -> dict:
    """Points the user asked for: ``cfd/tests.json``. They are only looked at; the table for
    flying comes from the sweep."""
    try:
        return json.loads((store.folder(name) / "cfd/tests.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"fingerprint": "", "points": {}}


def tests(name: str, spec: Spec, mesh: Mesh, pictures: set) -> list[dict]:
    """The tests of this shape for the page."""
    d, now = _tests(name), estimate.fingerprint(spec, mesh, solids=True)
    if d["fingerprint"].split(".")[0] != now.split(".")[0]:
        return []
    out, current = [], {}
    for key, p in d["points"].items():
        size, _, point = key.partition(" ")
        t = _task(point, p)
        file = slug(f"test {key}")
        if size not in current and size in grids.MESHES:
            current[size] = grids.digest(_grid(spec, mesh, size))
        old = size in current and p.get("grid") != current[size]
        old |= p.get("mark", d["fingerprint"]).split()[0] != now
        there = file if file in pictures else None
        out.append(_describe(t, p, pictures, spec) | {"mesh": size, "flow": there, "old": old})
    return out


def _task(point: str, p: dict) -> Task:
    """The task behind a stored point and its id."""
    speed = re.search(r" v([\d.]+)", point)
    return Task(point.rsplit(" a", 1)[0], p["alpha"], p["beta"], tuple(map(tuple, p["deflect"])),
                float(speed[1]) if speed else None, point.endswith(" down"))  # fmt: skip


def test(name: str, solver: Solver, size: str, alpha: float, beta: float, deflect: dict,
         say: Callable[..., None] = lambda **kw: None, speed: float | None = None,
         tilt: float | None = None) -> dict:  # fmt: skip
    """One point at any angles from the direction of flight, speed, deflections (surface id ->
    degrees) and angle of the tilt mounts."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    names = {x.id: x.name for x in spec.surfaces}
    for i, d in deflect.items():
        if i not in names:
            raise SolverError(f"there is no control surface “{i}”: {', '.join(names) or 'none'}")
        if abs(d) > 60:
            raise SolverError(f"{names[i]}: more than 60°")
    if not (abs(alpha) <= 180 and abs(beta) <= 90):
        raise SolverError("angles of attack go up to 180°, sideslip up to 90°")
    alpha, beta = true_angles(spec, alpha, beta)
    if speed is not None and not 1 <= speed <= 150:
        raise SolverError("the speed has to be between 1 and 150 m/s")
    with _only_one(name):
        settings = _settings(spec, mesh, size, solver.name)
        s = _setup(name, spec, mesh, say)
        turn = tuple((i, float(d)) for i, d in sorted(deflect.items()) if d)
        where = shape_name(spec, s.even, turn, beta, tilt=tilt)
        if speed is not None and abs(speed / settings["speed"] - 1) < 0.005:
            speed = None
        t = Task(where, float(alpha), float(beta), turn, speed)
        s.tidy(settings["mark"])
        d, key = _tests(name), f"{settings['mesh']} {t.id}"
        if d["fingerprint"].split(".")[0] != settings["fingerprint"].split(".")[0]:
            for p in (s.folder / "flow").glob("test_*.bin"):
                p.unlink()
            d = {"fingerprint": settings["fingerprint"], "points": {}}

        def tell(share, text, now):
            say(progress=round(min(share, 0.999), 4), text=f"Test, {t.says(names)}: {text}",
                now=now | {"id": f"test {key}"})  # fmt: skip

        # It may start from the flow of another test, or of a sweep that was stopped.
        known = {x.id: x for x in (_task(k.partition(" ")[2], p) for k, p in d["points"].items())}
        known |= {x.id: x for x in plan(spec, s.even, False, settings["speed"])}
        d["points"][key] = _point(s, t, solver, settings, slug(f"test {key}"), tell, known)
        here = s.folder / _key(t.shape)
        solver.keep(here, slug(t.id), {slug(i) for i in known} - {slug(t.id)})
        store.write_text(s.folder / "tests.json", json.dumps(d, indent=1))
    say(progress=1.0, text="Done", now=None)
    return d["points"][key]


def only_mesh(name: str, solver: Solver, size: str, beta: float, deflect: dict,
              say: Callable[..., None] = lambda **kw: None, whole: bool = False,
              tilt: float | None = None) -> str | None:  # fmt: skip
    """Build a mesh and draw it, without computing a flow. The next test of this shape uses it."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    with _only_one(name):
        settings = _settings(spec, mesh, size, solver.name)
        s = _setup(name, spec, mesh, say)
        turn = tuple((i, float(d)) for i, d in sorted(deflect.items()) if d)
        beta = true_angles(spec, 0.0, beta)[1]
        where = shape_name(spec, s.even, turn, beta, whole, tilt)
        shape = s.shape(Task(where, 0.0, beta, turn))
        s.tidy(settings["mark"])
        solver.prepare(shape, s.folder / shape.key, lambda share, text, **_: say(
            progress=round(min(share, 0.98), 3), text=text[:1].upper() + text[1:]))  # fmt: skip
        say(progress=0.98, text="Drawing the mesh")
        drawn = _draw_mesh(s, shape, settings)
    say(progress=1.0, text="Done", drawn=drawn)
    return drawn


def sketch(name: str, size: str, deflect: dict | None = None) -> bytes:
    """What will be refined with these settings, without building the mesh."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    grid, body = _grid(spec, mesh, size), _body(spec, mesh)
    if turn := tuple((i, d) for i, d in (deflect or {}).items() if d):
        tri = triangles(spec, mesh, turn)
        body = grids.Body(tri, body.chord, *side_faces(spec, tri), *_wind(spec))
    return grids.sketch(grid, body)


def air(name: str, size: str) -> bytes:
    """What the wind tunnel gets, and what it doesn't."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    skin, parts = pieces(spec, mesh)
    cell = _grid(spec, mesh, size).surface / 1000
    known, names = airflow.counted(spec, mesh), {p.id: p for p in spec.parts}
    there = [{"id": i, "name": names[i].name, "share": round(known[i], 3),
              "small": min(names[i].size) < 2 * cell} for i in parts if i in names]  # fmt: skip
    flat = lambda t: np.concatenate(t).astype(np.float32) if t else np.zeros((0, 3, 3), np.float32)
    head = {"air": True, "parts": there, "left_out": airflow.left_out(spec, mesh), "cell": cell,
            "bodies": [b.name for i, b in enumerate(spec.bodies)
                       if i not in airflow.bodies(spec) or b.role == "pin"],
            "half": _even(spec, mesh)}  # fmt: skip
    return grids.pack(head, {"skin": flat(skin), "parts": flat(list(parts.values()))})


def plane(name: str, picture: str, axis: str, at: float) -> bytes:
    """The mesh behind a picture, cut elsewhere. Works while the solver's files exist."""
    if axis not in tuple(grids.AXES) or not np.isfinite(at):
        raise ValueError("unknown plane")
    path = store.folder(name) / f"cfd/flow/{picture}.bin"
    if not path.is_file():
        raise KeyError(picture)
    head = grids.head_of(path)
    folder = store.folder(name) / "cfd" / head["folder"]
    made_for = folder / "shape.txt"
    if not made_for.is_file() or made_for.read_text() != head["key"]:
        raise ValueError("the files of this mesh have been deleted; build it again to move planes")
    cut = grids.planes(grids.parts(folder), {axis: at}, head["half"])
    return grids.pack({"half": head["half"], "at": {axis: at}}, cut)


def _store(name: str, est: dict | None, state: State, settings: dict, ref: dict):
    """Write the table from all points so far, once there are enough for one."""
    # With the tilt mounts elsewhere they are for looking at: the table is for normal flight.
    points = [p for i, p in state.points.items() if "k" in p and _task(i, p).tilt is None]
    if est is None:
        body = fit_body(points, ref)
        if body is None:
            return
        out = {"format": 1, "source": "tunnel", "fingerprint": settings["fingerprint"], **body}
    else:
        if sum(not p["beta"] and not p["deflect"] for p in points) < 5:
            return
        out = fit(est, points) | {"fingerprint": settings["fingerprint"]}
    out["mesh"], out["solver"] = settings["mesh"], settings["solver"]
    store.write_text(store.folder(name) / "aero_tunnel.json", json.dumps(out))


@contextlib.contextmanager
def _only_one(name: str):
    """Two sweeps of one aircraft would spoil each other's files. The lock ends with us."""
    store.take(name)
    path = store.folder(name) / "cfd/lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        try:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows: no lock
            pass
        except OSError:
            raise SolverError("the wind tunnel is already running for this aircraft") from None
        yield


# --------------------------------------------------------------------------- command line
def work(args, say) -> int:
    """Run a sweep with parsed options; stopping it also stops the solver."""
    from .openfoam import OpenFoam, environment

    try:
        size, own = args.mesh, None
        if size == "own":
            spec, body = store.load(args.name), store.load_mesh(args.name)
            size = "own" if spec.grid else "medium"
            own = _grid(spec, body, size) if body is not None else None
        solver = OpenFoam(own or size, args.cores)
        environment()  # is it installed?
    except KeyError:
        say(error=f"no aircraft “{args.name}” in {store.root()}")
        return 1
    except SolverError as e:
        say(error=str(e))
        return 1

    def stop(*_):
        solver.stop()
        raise SystemExit(130)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, stop)
    try:
        turn = {i: float(d) for i, d in (x.split("=", 1) for x in args.deflect)}
        if args.mesh_only:
            only_mesh(args.name, solver, size, args.beta, turn, say, args.whole, args.tilt)
        elif args.alpha is not None:
            test(args.name, solver, size, args.alpha, args.beta, turn, say, args.speed, args.tilt)
        else:
            many = args.parallel or lanes(args.name, size, args.cores)
            run(args.name, solver, size, args.full, say, many)
    except ModuleNotFoundError as e:
        if e.name not in ("aerosandbox", "neuralfoil"):
            raise
        say(error="The section data need AeroSandbox: uv sync --extra editor")
        return 1
    except KeyError:
        say(error=f"no aircraft “{args.name}” in {store.root()}")
        return 1
    except (ValueError, OSError) as e:  # with SolverError, EstimateError, BuildError
        say(error=str(e))
        return 1
    finally:
        solver.stop()
    return 0


def lanes(name: str, size: str, n_proc: int | None) -> int:
    """How many points to compute at the same time on this computer."""
    from . import openfoam

    spec, body = store.load(name), store.load_mesh(name)
    if body is None:
        return 1
    return openfoam.lanes(grids.guess(_grid(spec, body, size), _body(spec, body))["whole"], n_proc)


def main(argv: Iterable[str] | None = None) -> int:
    """Worker process for the editor: one JSON line per step of progress."""
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser()
    options(p)
    p.add_argument("root", nargs="?")
    args = p.parse_args(argv)
    polite()
    if args.root:
        store.set_root(args.root)
    return work(args, lambda **kw: print(json.dumps(kw), flush=True))


if __name__ == "__main__":
    # (An error was already reported as such; the exit code would only repeat it.)
    main()
