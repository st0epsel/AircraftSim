"""Which points the wind tunnel computes, one after the other, with stop and resume.

    python -m aircraftsim.hangar.tunnel.sweep <name> [hangar]      worker of the editor
    aircraftsim tunnel <name>                                      the same by hand

``hangar/<name>/cfd/sweep.json`` keeps every finished point. A sweep with the same shape, speed
and mesh continues there. After each point that completes something, ``fit`` writes the table
``aero_tunnel.json`` anew. ``cfd/flow/`` holds a picture of the flow at each point (``picture``).
``test`` computes a single point for looking at. Concept: docs/concepts/wind-tunnel.md."""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import signal
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import build, estimate
from .. import spec as store
from ..jobs import polite
from ..spec import Grid, Spec, Surface
from ..stl import Mesh
from ..surfaces import bend, hinge_axis, host, rotate, silhouettes
from . import grid as grids
from . import options
from .base import Flow, Shape, Solver, SolverError, coefficients, lift_and_drag
from .fit import fit
from .picture import slug

# In the order they are computed: each starts from the one before, and the stall comes last.
ALPHA = (4, 2, 0, -4, -8, 6, 8, 10, 12, 14, 16, 20)
SIDE_ALPHA, SIDE_BETA = (0, 6, 12), (5, 10, 20)
DEFLECT, DEFLECT_ALPHA = 10.0, 4  # one run per kind of surface
TABLE_DELTA, TABLE_ALPHA = (10, 20, -10, -20), (0, 8, 14)  # the full table
QUAD_SPEED = 15.0


@dataclass(frozen=True)
class Task:
    shape: str  # "half", "full", "half s1+10 s2+10", ...
    alpha: float
    beta: float = 0.0
    deflect: tuple = ()  # ((surface id, degrees), ...)

    @property
    def id(self) -> str:
        return f"{self.shape} a{self.alpha:g} b{self.beta:g}"

    def says(self, names: dict[str, str]) -> str:
        out = f"{self.alpha:g}° angle of attack"
        if self.beta:
            out += f", {self.beta:g}° sideslip"
        if self.deflect:
            out += ", " + " and ".join(f"{names[i]} at {d:g}°" for i, d in self.deflect)
        return out


# ------------------------------------------------------------------------------ geometry
def outward(tri: np.ndarray) -> np.ndarray:
    """The same body with its normals pointing outwards; an STL may have them the other way."""
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    return tri if volume >= 0 else tri[:, ::-1]


def triangles(spec: Spec, mesh: Mesh, deflect=()) -> np.ndarray:
    """All bodies with some control surfaces deflected."""
    deg, parts = dict(deflect), []
    move = [s for s in spec.surfaces if deg.get(s.id)]
    own = {s.body: s for s in move if s.body is not None}
    drawn = [(host(spec, mesh, s), s) for s in move if s.body is None]
    for i, b in enumerate(spec.bodies):
        if b.role == "pin":
            continue
        tri = outward(mesh.triangles(i))
        if i in own:
            tri = rotate(tri, own[i].hinge, np.radians(deg[own[i].id]))
        for _, s in (d for d in drawn if d[0] == i):
            try:
                tri = bend(tri, s.hinge, deg[s.id])
            except ValueError as e:
                raise SolverError(f"{s.name}: {e}") from None
        parts.append(tri)
    return np.concatenate(parts)


def kinds(spec: Spec, even: bool) -> list[list[Surface]]:
    """Control surfaces, left and right partner together."""
    left, out = list(spec.surfaces), []
    while left:
        s = left.pop(0)
        group = [s]
        if even:
            mine = np.array(s.hinge) * np.array([1, -1, 1])
            for o in left:
                other = np.array(o.hinge)
                if min(np.abs(mine - other).max(), np.abs(mine[::-1] - other).max()) < 0.01:
                    group.append(o)
                    left.remove(o)
                    break
        out.append(group)
    return out


def upright(s: Surface) -> bool:
    return abs(hinge_axis(np.array(s.hinge[0]), np.array(s.hinge[1]))[1]) < 0.3


def right_one(group: list[Surface]) -> Surface:
    return max(group, key=lambda s: s.hinge[0][1] + s.hinge[1][1])


def _shape(spec: Spec, even: bool, deflect=(), beta: float = 0.0) -> str:
    """Name of the shape with these deflections. Half of it is enough if everything is the same
    on both sides; that holds for flaps in pairs, but not for rudders."""
    deg = {i: d for i, d in deflect if d}
    if even and not beta:
        same = all(
            len(g) == 2 and not upright(g[0]) and deg.get(g[0].id) == deg.get(g[1].id)
            for g in kinds(spec, True) if any(s.id in deg for s in g)
        )  # fmt: skip
    else:
        same = False
    return " ".join(["half" if same else "full", *(f"{i}{d:+g}" for i, d in deg.items())])


def plan(spec: Spec, even: bool, full: bool) -> list[Task]:
    if spec.kind == "multirotor":
        return [Task("quad", 0), Task("quad", 0, 90), Task("quad", 90)]
    main = "half" if even else "full"
    out = [Task(main, a) for a in ALPHA]
    if not full:
        for g in kinds(spec, even):
            turn = tuple((s.id, DEFLECT) for s in g)
            out.append(Task(_shape(spec, even, turn), DEFLECT_ALPHA, 0, turn))
    side = SIDE_BETA if even else tuple(k * b for b in SIDE_BETA for k in (1, -1))
    out += [Task("full", a, b) for a in SIDE_ALPHA for b in side]
    if full:
        if even:
            out += [Task("full", a) for a in TABLE_ALPHA]
        for g in kinds(spec, even):
            s = right_one(g)
            out += [
                Task(f"full {s.id}{d:+g}", a, 0, ((s.id, float(d)),))
                for d in TABLE_DELTA for a in TABLE_ALPHA
            ]  # fmt: skip
    return out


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
    """Rough minutes for a mesh and for a point, on two cores. Measured values replace them.
    ``cells``: of the whole aircraft."""
    size = cells / 1e6 / (2.0 if shape.startswith("half") else 1.0)
    return 6.0 * size, 11.0 * size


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
    tasks = plan(spec, _even(spec, body), full)
    grid, shape = _grid(spec, body, mesh), _body(spec, body)
    split = grids.guess(grid, shape)
    cells = split["whole"]
    state = _matching(name, _settings(spec, body, mesh, "openfoam"))
    old = [t for t in tasks if "k" in state.points.get(t.id, {})]
    failed = [t for t in tasks if "error" in state.points.get(t.id, {})]
    errors = {t.id: state.points[t.id] for t in failed}
    state.drop_failed()
    main = "half" if _even(spec, body) else "full"
    pictures = {p.stem for p in (store.folder(name) / "cfd/flow").glob("*.bin")}
    return {
        "runs": len(tasks), "done": len(old), "failed": len(failed),
        "minutes": remaining(tasks, state, cells),
        "unsettled": sum(not state.points[t.id].get("settled", True) for t in old),
        "speed": state.settings["speed"],
        # a single test: with a mesh of its own, and from still air instead of the point before
        "one": [m + 1.8 * p for m, p in (cost(w, cells) for w in (main, "full"))],
        "points": [_describe(t, state.points.get(t.id) or errors.get(t.id), pictures)
                   for t in tasks],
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


def _describe(t: Task, p: dict | None, pictures: set) -> dict:
    """One point for the page: where it is, how it went, and the name of its picture."""
    out = {"id": t.id, "alpha": t.alpha, "beta": t.beta, "deflect": list(map(list, t.deflect)),
           "state": "waiting", "flow": slug(t.id) if slug(t.id) in pictures else None}  # fmt: skip
    if p and "error" in p:
        out |= {"state": "failed", "error": p["error"]}
    elif p:
        state = "done" if p.get("settled", True) else "unsettled"
        out |= {"state": state, "CL": p["k"][2], "CD": p["k"][0], "Cm": p["k"][4],
                "minutes": p.get("minutes"), "spread": p.get("spread", 0),
                "cells": p.get("cells"), "yplus": p.get("yplus"), "iterations": p.get("iterations"),
                "drawn": p.get("drawn") if p.get("drawn") in pictures else None}  # fmt: skip
    return out


def _body(spec: Spec, mesh: Mesh) -> grids.Body:
    """The aircraft as the mesh settings see it. Kept while nothing changes: the page asks often."""
    key = estimate.fingerprint(spec, mesh)
    if key not in _bodies:
        tri = triangles(spec, mesh)
        chord = 0.4 * float(np.ptp(tri.reshape(-1, 3), axis=0).max())
        if spec.kind != "multirotor":
            chord = float(estimate.reference(estimate.lifting_surfaces(spec, mesh))["c"])
        while len(_bodies) > 3:
            _bodies.pop(next(iter(_bodies)))
        _bodies[key] = grids.Body(tri, chord)
    return _bodies[key]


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
    if spec.kind == "multirotor":
        return False
    return estimate.symmetric(estimate.lifting_surfaces(spec, mesh), spec)


def _settings(spec: Spec, mesh: Mesh, size: str, solver: str) -> dict:
    if spec.kind == "multirotor":
        speed = QUAD_SPEED
    else:
        area = estimate.reference(estimate.lifting_surfaces(spec, mesh))["S"]
        mass = max(build.total_mass(spec, mesh).mass, 0.05)
        speed = spec.cruise_speed or estimate.cruise_speed(mass, area)
    grid = _grid(spec, mesh, size)
    return {"solver": solver, "mesh": grids.label(size, grid), "grid": grids.digest(grid),
            "speed": round(float(speed), 2),
            "fingerprint": estimate.fingerprint(spec, mesh)}  # fmt: skip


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
def shape_of(task: Task, spec: Spec, mesh: Mesh, ref: dict, edges) -> Shape:
    return Shape(
        re.sub(r"[^a-z0-9]+", "_", task.shape.lower().replace("+", "p").replace("-", "m")),
        triangles(spec, mesh, task.deflect), task.shape.startswith("half"),
        ref["S"], ref["b"], ref["c"], tuple(ref["point"]), edges,
    )  # fmt: skip


class NoMesh(SolverError):
    pass


@dataclass
class Setup:
    """What all points of an aircraft have in common."""

    name: str
    spec: Spec
    mesh: Mesh
    est: dict | None  # the quick estimate; None for quads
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

    def tidy(self, wanted: set[str]):
        """Delete the solver's files of shapes that nobody needs any more: hundreds of MB."""
        for d in self.folder.iterdir():
            if d.is_dir() and d.name not in wanted | {"flow"}:
                shutil.rmtree(d, ignore_errors=True)


def _setup(name: str, spec: Spec, mesh: Mesh, fingerprint: str, say) -> Setup:
    if spec.kind == "multirotor":
        tri = triangles(spec, mesh)
        span = float(np.ptp(tri.reshape(-1, 3), axis=0).max())
        ref = {"S": float(silhouettes(tri, 100)[0].max()), "b": span, "c": 0.4 * span,
               "point": [0.0, 0.0, 0.0]}  # fmt: skip
        return Setup(name, spec, mesh, None, False, ref, ())
    est = store.load_aero(name, "estimate")
    if est is None or est["fingerprint"] != fingerprint:
        say(progress=0.0, text="Quick estimate first: damping and control surfaces")
        est = estimate.run(name)
    edges = tuple(s.le for s in estimate.lifting_surfaces(spec, mesh))
    return Setup(name, spec, mesh, est, est["symmetric"], est["reference"], edges)


def _draw_mesh(s: Setup, shape: Shape, mesh: str) -> str | None:
    """A picture of the finished mesh, ``cfd/flow/grid_<mesh>_<shape>.bin``. Returns its name."""
    name = f"grid_{mesh}_{shape.key}"
    path, here = s.folder / f"flow/{name}.bin", s.folder / shape.key
    try:
        if path.is_file() and grids.head_of(path)["key"] == (here / "shape.txt").read_text():
            return name
        _write(path, grids.draw(here, s.middle, shape.half, mesh=mesh, chord=shape.chord))
    except (OSError, ValueError, KeyError):  # another solver may have no such files
        return None
    return name


def _point(s: Setup, t: Task, solver: Solver, settings: dict, picture: str, tell) -> dict:
    """Compute one point; its picture goes to ``cfd/flow/<picture>.bin``."""
    speed, drawn = settings["speed"], None
    shape, flow = s.shape(t), Flow(speed, t.alpha, t.beta)
    here, shown = s.folder / shape.key, 0
    info = {"id": t.id, "alpha": t.alpha, "beta": t.beta, "speed": speed, "deflect": t.deflect}

    def progress(share, text, history=None, picture=None, residuals=None):
        nonlocal shown
        now = {"id": t.id, "share": round(min(share, 1.0), 3), "text": text, "grid": drawn}
        if picture is not None:
            _write(s.folder / "flow/live.bin", picture.pack(**info, live=True))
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
        tell(share, text, now | {"picture": shown})

    try:
        facts = solver.prepare(shape, here, progress)
    except SolverError as e:
        raise NoMesh(str(e)) from e
    drawn = _draw_mesh(s, shape, settings["mesh"])
    t0 = time.monotonic()
    r = solver.run(shape, here, flow, progress)
    if r.picture is not None:
        _write(s.folder / f"flow/{picture}.bin", r.picture.pack(**info))
    return {
        "alpha": t.alpha, "beta": t.beta, "deflect": t.deflect, "half": shape.half,
        "k": coefficients(r, shape, flow), "drag": float(-r.force @ flow.motion),
        "settled": r.settled, "spread": round(r.spread, 4), "iterations": r.iterations,
        "minutes": round((time.monotonic() - t0) / 60, 3), "cells": facts.get("cells", 0),
        "grid": settings["grid"], "yplus": r.notes.get("yplus"), "drawn": drawn,
    }  # fmt: skip


def _write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def run(
    name: str,
    solver: Solver,
    size: str = "medium",
    full: bool = False,
    say: Callable[..., None] = lambda **kw: None,
) -> dict:
    """Compute everything that is missing. ``say(progress=, text=, points=, now=)`` as it goes
    on; ``now`` is the point being computed, with its convergence so far."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    with _only_one(name):
        return _run(name, spec, mesh, solver, size, full, say)


def _run(name, spec, mesh, solver, size, full, say) -> dict:
    settings = _settings(spec, mesh, size, solver.name)
    state = _matching(name, settings)
    state.drop_failed()
    s = _setup(name, spec, mesh, settings["fingerprint"], say)
    tasks = plan(spec, s.even, full)
    if not state.points:  # pictures of another shape or mesh
        for p in (s.folder / "flow").glob("*.bin"):
            if not p.name.startswith("test_"):
                p.unlink()
    s.tidy({s.shape(t).key for t in tasks if t.id not in state.points})
    names = {x.id: x.name for x in spec.surfaces}
    cells = grids.guess(_grid(spec, mesh, size), _body(spec, mesh))["whole"]
    failed = 0
    for n, t in enumerate(tasks):
        if t.id in state.points:
            continue

        def tell(share, text, now, n=n, t=t):
            left = clock(remaining(tasks, state, cells))
            where = f"Point {n + 1} of {len(tasks)}, {t.says(names)}"
            say(
                progress=round((n + min(share, 1)) / len(tasks), 4),
                points=len(state.points),
                text=f"{where}: {text}. About {left} left",
                now=now,
            )

        try:
            state.points[t.id] = _point(s, t, solver, state.settings, slug(t.id), tell)
        except SolverError as e:  # this point only, unless not even the first mesh works
            if isinstance(e, NoMesh) and not state.points:
                raise
            failed += 1
            state.points[t.id] = {"alpha": t.alpha, "beta": t.beta, "deflect": t.deflect,
                                  "error": str(e)}  # fmt: skip
            state.save(name)
            if failed >= 3 and failed > n / 2:
                raise SolverError(f"three points failed, the last with: {e}") from e
            continue
        state.save(name)
        if not any(o.shape == t.shape for o in tasks[n + 1 :] if o.id not in state.points):
            solver.clean(s.folder / s.shape(t).key)
        _store(name, s.est, state, settings, s.ref)
    _store(name, s.est, state, settings, s.ref)
    say(progress=1.0, points=len(state.points), text="Done", now=None)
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
    d = _tests(name)
    if d["fingerprint"] != estimate.fingerprint(spec, mesh):
        return []
    out, current = [], {}
    for key, p in d["points"].items():
        size, _, point = key.partition(" ")
        t = Task(point.rsplit(" a", 1)[0], p["alpha"], p["beta"], tuple(map(tuple, p["deflect"])))
        file = slug(f"test {key}")
        if size not in current and size in grids.MESHES:
            current[size] = grids.digest(_grid(spec, mesh, size))
        old = size in current and p.get("grid") != current[size]
        there = file if file in pictures else None
        out.append(_describe(t, p, pictures) | {"mesh": size, "flow": there, "old": old})
    return out


def test(name: str, solver: Solver, size: str, alpha: float, beta: float, deflect: dict,
         say: Callable[..., None] = lambda **kw: None) -> dict:  # fmt: skip
    """One point at any angles and deflections (surface id -> degrees)."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    names = {x.id: x.name for x in spec.surfaces}
    for i, d in deflect.items():
        if i not in names:
            raise SolverError(f"there is no control surface “{i}”: {', '.join(names) or 'none'}")
        if abs(d) > 60:
            raise SolverError(f"{names[i]}: more than 60°")
    if not (abs(alpha) <= 90 and abs(beta) <= 90):
        raise SolverError("angles of attack and sideslip go up to 90°")
    with _only_one(name):
        settings = _settings(spec, mesh, size, solver.name)
        s = _setup(name, spec, mesh, settings["fingerprint"], say)
        turn = tuple((i, float(d)) for i, d in sorted(deflect.items()) if d)
        where = "quad" if s.est is None else _shape(spec, s.even, turn, beta)
        t = Task(where, float(alpha), float(beta), turn)
        # The mesh stays for the next test, and one that an unfinished sweep needs as well.
        sweep = State.load(name)
        open_ = plan(spec, s.even, False) if sweep and s.est else []
        s.tidy({s.shape(x).key for x in open_ if x.id not in sweep.points} | {s.shape(t).key})
        d, key = _tests(name), f"{settings['mesh']} {t.id}"
        if d["fingerprint"] != settings["fingerprint"]:
            for p in (s.folder / "flow").glob("test_*.bin"):
                p.unlink()
            d = {"fingerprint": settings["fingerprint"], "points": {}}

        def tell(share, text, now):
            say(progress=round(min(share, 0.999), 4), text=f"Test, {t.says(names)}: {text}",
                now=now | {"id": f"test {key}"})  # fmt: skip

        d["points"][key] = _point(s, t, solver, settings, slug(f"test {key}"), tell)
        store.write_text(s.folder / "tests.json", json.dumps(d, indent=1))
    say(progress=1.0, text="Done", now=None)
    return d["points"][key]


def only_mesh(name: str, solver: Solver, size: str, beta: float, deflect: dict,
              say: Callable[..., None] = lambda **kw: None) -> str | None:  # fmt: skip
    """Build a mesh and draw it, without computing a flow. The next test of this shape uses it."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    with _only_one(name):
        settings = _settings(spec, mesh, size, solver.name)
        s = _setup(name, spec, mesh, settings["fingerprint"], say)
        turn = tuple((i, float(d)) for i, d in sorted(deflect.items()) if d)
        t = Task("quad" if s.est is None else _shape(spec, s.even, turn, beta), 0.0, beta, turn)
        shape = s.shape(t)
        s.tidy({shape.key})
        solver.prepare(shape, s.folder / shape.key, lambda share, text, **_: say(
            progress=round(min(share, 0.98), 3), text=text[:1].upper() + text[1:]))  # fmt: skip
        say(progress=0.98, text="Drawing the mesh")
        drawn = _draw_mesh(s, shape, settings["mesh"])
    say(progress=1.0, text="Done", drawn=drawn)
    return drawn


def sketch(name: str, size: str) -> bytes:
    """What will be refined with these settings, without building the mesh."""
    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise SolverError("import a model first")
    return grids.sketch(_grid(spec, mesh, size), _body(spec, mesh))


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
    if est is None:
        good = [state.points.get(t.id, {}) for t in (Task("quad", 0), Task("quad", 0, 90),
                                                     Task("quad", 90))]  # fmt: skip
        if not all("drag" in p for p in good):
            return
        q = 0.5 * 1.225 * state.settings["speed"] ** 2
        out = {"format": 1, "source": "tunnel", "fingerprint": settings["fingerprint"],
               "drag_area": [p["drag"] / q for p in good]}  # fmt: skip
    else:
        points = [p for p in state.points.values() if "k" in p]
        if sum(not p["beta"] and not p["deflect"] for p in points) < 5:
            return
        out = fit(est, points) | {"fingerprint": settings["fingerprint"]}
    out["mesh"], out["solver"] = settings["mesh"], settings["solver"]
    store.write_text(store.folder(name) / "aero_tunnel.json", json.dumps(out))


@contextlib.contextmanager
def _only_one(name: str):
    """Two sweeps of one aircraft would spoil each other's files. The lock ends with us."""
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
            only_mesh(args.name, solver, size, args.beta, turn, say)
        elif args.alpha is not None:
            test(args.name, solver, size, args.alpha, args.beta, turn, say)
        else:
            run(args.name, solver, size, args.full, say)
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
