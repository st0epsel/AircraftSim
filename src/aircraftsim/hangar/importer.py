"""From dropped STL files to a spec: bodies with guessed roles, suggested control surfaces, and a
quad to start from."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import build, parts
from . import spec as store
from .spec import Body, Import, Part, Propeller, Spec, Surface
from .stl import Mesh, assemble, read_stl, suggest_axes
from .surfaces import cut, pin_axis, suggest_hinge

MAX_FILE = 200_000_000  # bytes
MAX_BODIES = 200
WORDS = (  # first match wins
    ("pin", r"pin|hinge|scharnier"),
    ("surface", r"elevon|aileron|flap|rudder|elevator|ruder|klappe"),
    ("wheel", r"wheel|tire|tyre|\brad\b"),
    ("skid", r"skid|kufe"),
    ("fin", r"fin|winglet|vertical|seitenleitwerk"),
    ("tail", r"tail|stabili[sz]er|horizontal|h[oö]henleitwerk|canard"),
    ("wing", r"wing|fl[uü]gel|shell"),
    ("fuselage", r"fuselage|body|pod|hull|rumpf|boom|nacelle"),
)


# ---------------------------------------------------------------------------------- files
def store_file(name: str, file: str, data: bytes) -> dict:
    """Keep an STL file as it came. Units and directions can then be changed later."""
    if len(data) > MAX_FILE:
        raise ValueError(f"{file}: more than {MAX_FILE // 1_000_000} MB")
    safe = re.sub(r"[^\w. ()+-]+", "_", Path(file.replace("\\", "/")).name).strip(". ")[:80]
    if not safe.lower().endswith(".stl"):
        raise ValueError(f"{file}: only STL files can be imported")
    n = sum(len(tri) for _, tri in read_stl(data, Path(safe).stem))
    store.take(name)
    path = store.folder(name) / "source" / safe
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return {"file": safe, "triangles": n}


def _read(name: str, files: list[str]) -> list[tuple[str, bytes]]:
    folder = store.folder(name) / "source"
    out = []
    for f in files:
        path = folder / f
        if path.parent != folder or f.startswith(".") or not path.is_file():
            raise ValueError(f"{f}: this file isn't there any more, please drop it again")
        out.append((f, path.read_bytes()))
    if not out:
        raise ValueError("no files to import")
    return out


def suggest(name: str, files: list[str]) -> dict:
    """Unit and directions that fit the shape."""
    tri = [t for f, data in _read(name, files) for _, t in read_stl(data, f)]
    return suggest_axes(np.concatenate(tri))


def import_model(name: str, source: Import) -> Spec:
    """Build the mesh, and carry over what was entered for bodies that still have their name."""
    mesh = assemble(_read(name, source.files), source.unit, source.forward, source.up)
    if len(mesh) > MAX_BODIES:
        raise ValueError(f"{len(mesh)} separate bodies: more than {MAX_BODIES} can't be handled")
    old, last = store.load(name), store.load_mesh(name)
    # By the names in the files: the user may have renamed the bodies.
    known = last.names if last and len(last) == len(old.bodies) else [b.name for b in old.bodies]
    before = {n: (i, b) for i, (n, b) in enumerate(zip(known, old.bodies, strict=True))}
    roles = guess_roles(mesh, wing=not old.hovers)
    bodies = [
        before[n][1] if n in before else Body(name=n, role=roles[i])
        for i, n in enumerate(mesh.names)
    ]
    where = {before[n][0]: i for i, n in enumerate(mesh.names) if n in before}
    surfaces = []
    for s in old.surfaces:
        if s.body is not None and s.body not in where:
            continue
        surfaces.append(s.model_copy(update={"body": where.get(s.body), "wing": where.get(s.wing)}))
    spec = old.model_copy(update={"source": source, "bodies": bodies, "surfaces": surfaces})
    if spec.glides and not surfaces:
        found = [i for i, b in enumerate(bodies) if b.role == "surface"]
        for i in found:
            try:
                surfaces.append(suggest_surface(spec, mesh, i))
            except ValueError:
                continue
            spec = spec.model_copy(update={"surfaces": surfaces})
    if spec.glides:
        if last is None and not spec.of("light"):
            spec = spec.model_copy(update={"parts": [*spec.parts, *tip_lights(spec, mesh)]})
        elif last is not None:  # another unit or direction: lights at the tips go along
            moved = dict(zip(map(_vec, tips(last)), map(_vec, tips(mesh)), strict=True))
            items = [
                p.model_copy(update={"pos": moved.get(p.pos, p.pos)}) if p.kind == "light" else p
                for p in spec.parts
            ]
            spec = spec.model_copy(update={"parts": items})
    spec = build.weighed(Spec.model_validate(spec.model_dump()), mesh)
    store.take(name)
    mesh.save(store.folder(name) / "mesh.npz")
    store.save(spec)
    return spec


def tips(mesh: Mesh) -> np.ndarray:
    """The outermost points on the left and on the right."""
    return mesh.verts[[int(k(mesh.verts[:, 1])) for k in (np.argmin, np.argmax)]]


def tip_lights(spec: Spec, mesh: Mesh) -> list[Part]:
    """A red light at the left wing tip and a green one at the right."""
    if spec.of("light"):
        return []
    entries = {e["name"]: e for e in parts.catalogue()["other"]}
    out = []
    for word, side, p in zip(("red", "green"), ("left", "right"), tips(mesh), strict=True):
        light = new_part(f"light_{side}", "light", entries[f"Light, {word}"], _vec(p))
        out.append(light)
    return out


def guess_roles(mesh: Mesh, wing: bool = True) -> list[str]:
    """``wing``: one of the bodies has to be the wing, whatever its name."""
    roles = []
    size = np.array([np.ptp(mesh.body(i)[0], axis=0) for i in range(len(mesh))])
    for n in mesh.names:
        roles.append(next((r for r, w in WORDS if re.search(w, n.lower())), "other"))
    if "wing" not in roles and wing:
        free = [i for i, r in enumerate(roles) if r in ("other", "fuselage")]
        if free:
            i = max(free, key=lambda i: size[i, 1])
            if size[i, 1] > 1.2 * size[i, 0] or len(mesh) == 1:
                roles[i] = "wing"
    return roles


# ------------------------------------------------------------------------ control surfaces
def _free_id(spec: Spec, prefix: str) -> str:
    used, k = {x.id for x in (*spec.parts, *spec.surfaces)}, 1
    while f"{prefix}{k}" in used:
        k += 1
    return f"{prefix}{k}"


def _shares(spec: Spec, mesh: Mesh, name: str, middle: np.ndarray, upright: bool) -> dict:
    """What a surface at this place is usually for."""
    word = name.lower()
    if re.search(r"flap|klappe", word):
        return {"flap": 1.0}
    if upright or re.search(r"rudder|seitenruder", word):
        return {"yaw": 1.0}
    if re.search(r"elevator|h[oö]henruder", word):
        return {"pitch": 1.0}
    tails = [i for i, b in enumerate(spec.bodies) if b.role == "tail"]
    if tails:
        near = min(abs(middle[0] - mesh.body(i)[0][:, 0].mean()) for i in tails)
        wings = [i for i, b in enumerate(spec.bodies) if b.role == "wing"]
        at_wing = min((abs(middle[0] - mesh.body(i)[0][:, 0].mean()) for i in wings), default=9e9)
        return {"pitch": 1.0} if near < at_wing else {"roll": 1.0}
    return {"roll": 1.0, "pitch": 1.0}


def suggest_surface(spec: Spec, mesh: Mesh, body: int) -> Surface:
    """A control surface from a body: hinge along its front edge, or exactly along a pin body
    that lies there."""
    a, b = suggest_hinge(mesh.triangles(body))
    middle, along = (a + b) / 2, b - a
    for i, other in enumerate(spec.bodies):
        if other.role == "pin":
            p, q = pin_axis(mesh.body(i)[0])
            d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            off = np.linalg.norm(np.cross(middle - p, d))
            if off < 0.1 * np.linalg.norm(along) and abs(d @ along) > 0.95 * np.linalg.norm(along):
                a, b = (p + d * ((x - p) @ d) for x in (a, b))
                break
    name = spec.bodies[body].name
    upright = np.ptp(mesh.body(body)[0], axis=0)
    shares = _shares(spec, mesh, name, middle, upright[2] > upright[1])
    return Surface(id=_free_id(spec, "s"), name=name, body=body, hinge=(_vec(a), _vec(b)), **shares)


def draw_surface(spec: Spec, mesh: Mesh, wing: int, side: int, chord: float = 0.25) -> Surface:
    """A surface drawn on a wing without a body of its own: the outer part of the trailing edge,
    ``side`` = 1 right, -1 left. ``chord`` is its share of the local chord."""
    tri = mesh.triangles(wing)
    p = tri.reshape(-1, 3)
    axis = 1 if np.ptp(p[:, 1]) >= np.ptp(p[:, 2]) else 2
    if axis == 1:
        tip = np.abs(p[:, 1] * (p[:, 1] * side > 0)).max()
        if tip <= 0:
            raise ValueError("the wing has no part on this side")
        at = np.array([0.45, 0.9]) * tip * side
    else:
        at = np.array([p[:, 2].max(), p[:, 2].min()]) @ np.array([[0.85, 0.15], [0.15, 0.85]])
    ends = []
    for y in at:
        q = cut(tri, axis, y).reshape(-1, 3)
        if not len(q):
            raise ValueError("the wing has a gap there: place the hinge line by hand")
        back = q[:, 0].min()
        x = back + chord * np.ptp(q[:, 0])
        ring = q[np.abs(q[:, 0] - x) < 0.06 * np.ptp(q[:, 0])]
        e = np.zeros(3)
        e[0], e[axis] = x, y
        other = 3 - axis
        e[other] = (ring[:, other].min() + ring[:, other].max()) / 2 if len(ring) else q[0, other]
        ends.append(e)
    where = "" if axis == 2 else (" right" if side > 0 else " left")
    shares = _shares(spec, mesh, "", (ends[0] + ends[1]) / 2, axis == 2)
    label = "Rudder" if "yaw" in shares else "Elevator" if "roll" not in shares else "Elevon"
    if shares == {"roll": 1.0}:
        label = "Aileron"
    return Surface(
        id=_free_id(spec, "s"), name=label + where, wing=wing,
        hinge=(_vec(ends[0]), _vec(ends[1])), **shares,
    )  # fmt: skip


def _vec(v) -> tuple[float, float, float]:
    return tuple(round(float(x), 5) for x in v)


# -------------------------------------------------------------------------- a quad to start
def new_part(id: str, kind: str, entry: dict, pos, **kw) -> Part:
    e = {k: entry[k] for k in ("name", "mass", "size", "data", "color", "source") if k in entry}
    return Part(id=id, kind=kind, pos=tuple(pos), **e, **kw)


def new_propeller(entry: dict) -> Propeller:
    keys = ("name", "diameter", "pitch", "mass", "CT", "CP", "source")
    return Propeller(**{k: entry[k] for k in keys if k in entry})


def sample_quad(name: str, title: str) -> Spec:
    """A 5-inch quad with 125 mm arms on 4S, 0.6 kg, close to the built-in one."""
    cat = parts.catalogue()
    find = lambda kind, word: next(x for x in cat[kind] if word in x["name"])
    a = 0.125 / 2**0.5
    motor, esc = find("motors", "V2306 V2 KV1950"), find("escs", "35 A")
    prop = new_propeller(find("propellers", "DA4022"))
    items = [
        new_part(
            f"motor{i + 1}",
            "motor",
            motor,
            (x * a, y * a, 0.0),
            propeller=prop,
            tilt=90.0,
            reverse=x != y,
        )
        for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
    ]
    items += [
        new_part(f"esc{i + 1}", "esc", esc, (0.5 * m.pos[0], 0.5 * m.pos[1], 0.015))
        for i, m in enumerate(items[:4])
    ]
    items.append(new_part("battery1", "battery", find("batteries", "4S 1300"), (0, 0, -0.03)))
    # Tilted up, because the quad leans forward to fly forward.
    camera = find("other", "FPV camera 19 mm")
    items.append(new_part("camera1", "camera", camera, (0.05, 0, -0.03), rot=(0, 25, 0)))
    rest = 0.6 - sum(p.mass + (p.propeller.mass if p.propeller else 0) for p in items)
    frame = {"name": "Frame and electronics", "mass": round(rest, 3), "size": (0.12, 0.05, 0.03)}
    items.append(new_part("ballast1", "ballast", frame, (0, 0, 0.005)))
    return Spec(name=name, title=title, parts=items)


def new_quad(name: str, title: str) -> Spec:
    """``sample_quad`` with the frame of the quad that comes with the program, in the hangar."""
    folder = store.SHIPPED / "quad_x250"
    frame = Spec.model_validate_json((folder / "aircraft.json").read_text(encoding="utf-8"))
    mesh = Mesh.load(folder / "mesh.npz")
    spec = sample_quad(name, title)
    weight = sum(b.mass for b in frame.bodies if b.weighs)
    rest = lambda p: p.model_copy(update={"name": "Electronics", "mass": round(p.mass - weight, 4)})
    items = [rest(p) if p.kind == "ballast" else p for p in spec.parts]
    spec = spec.model_copy(update={"bodies": frame.bodies, "parts": items})
    store.save(spec)
    mesh.save(store.folder(name) / "mesh.npz")
    return spec
