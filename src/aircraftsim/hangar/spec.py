"""What the user enters about an own aircraft, and the folder it is kept in.

    hangar/<name>/
      aircraft.json      this file format (``Spec``)
      source/            the imported STL files as they came
      mesh.npz           all bodies in editor axes (``stl.Mesh``)
      aero_estimate.json, aero_tunnel.json      tables for ``SweepAero`` (``estimate``, ``tunnel``)
      cfd/               wind-tunnel runs

Lengths in m, weights in kg, angles in degrees; positions in editor axes (see ``hangar``)."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .stl import AXES, UNITS, Mesh

Vec3 = tuple[float, float, float]
Role = Literal["wing", "tail", "fin", "surface", "fuselage", "wheel", "skid", "pin", "other"]
# "camera" is the one on board (view "Cockpit"), "chase" the place the view "Follow" looks from.
PartKind = Literal[
    "battery", "esc", "motor", "thruster", "servo", "receiver", "ballast", "light", "camera",
    "chase",
]  # fmt: skip
LIFTING = ("wing", "tail", "fin")
PROP_GAP = 0.006  # [m] between a motor's case and its propeller

_root = Path(os.environ.get("AIRCRAFTSIM_HANGAR", "hangar"))
_lock = threading.RLock()


def root() -> Path:
    return _root


def set_root(path: str | Path):
    global _root
    _root = Path(path)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Import(Model):
    files: list[str] = []
    unit: str = "mm"
    forward: str = "+x"
    up: str = "+z"

    @model_validator(mode="after")
    def _known(self):
        if self.unit not in UNITS or self.forward not in AXES or self.up not in AXES:
            raise ValueError("unknown unit or axis")
        if self.forward[1] == self.up[1]:
            raise ValueError("forward and up have to be two different axes")
        return self


class Body(Model):
    """One body of the mesh; the list is in the order of the mesh.

    The weight is either typed in, or (``computed``) it follows from the material: a solid skin
    ``wall`` thick, and of the space inside the share ``fill``."""

    name: str
    role: Role = "other"
    mass: float = Field(0.0, ge=0, le=1000)
    hollow: bool = False  # a weight typed in is in the skin instead of the volume
    material: str = Field("", max_length=80)  # "": not said
    density: float | None = Field(None, gt=0, le=25000)  # [kg/m^3], copied from the catalogue
    wall: float = Field(0.0, ge=0, le=0.1)  # [m]
    fill: float = Field(1.0, ge=0, le=1)
    computed: bool = False
    weighs: bool = True  # counts for weight, centre of gravity and inertia
    airflow: bool = True  # is in the quick estimate and in the wind tunnel

    @model_validator(mode="after")
    def _known_material(self):
        if self.computed and self.density is None:
            raise ValueError(f"{self.name}: choose a material, or enter the weight")
        return self


class Propeller(Model):
    name: str
    diameter: float = Field(gt=0.01, le=5)
    pitch: float = Field(0.0, ge=0, le=5)
    mass: float = Field(0.0, ge=0, le=10)
    CT: Vec3  # C_T = CT0 + CT1 J + CT2 J^2 with T = C_T rho n^2 D^4
    CP: Vec3  # P = C_P rho n^3 D^5
    source: str = ""
    side: Literal["front", "behind"] = "front"  # of the motor, seen along the thrust
    offset: float | None = Field(None, ge=0, le=2)  # [m] from the motor's middle; None: beside it
    weighs: bool = True


class Part(Model):
    """A component. ``data`` holds the values from the catalogue, copied, so an aircraft doesn't
    change when the catalogue does."""

    id: str
    kind: PartKind
    name: str
    mass: float = Field(0.0, ge=0, le=2000)
    pos: Vec3 = (0.0, 0.0, 0.0)  # centre
    size: Vec3 = (0.03, 0.02, 0.02)
    rot: Vec3 = (0.0, 0.0, 0.0)  # roll, pitch, yaw [deg]; motors have ``tilt`` and ``toe``
    data: dict[str, float] = {}
    color: str = Field("", pattern=r"^(#[0-9a-fA-F]{6})?$")  # lights
    source: str = ""
    weighs: bool = True
    airflow: bool = False  # normally inside the aircraft
    # motors and simple thrust units only
    propeller: Propeller | None = None
    tilt: float = Field(0.0, ge=-180, le=180)  # thrust line, up from straight ahead
    toe: float = Field(0.0, ge=-90, le=90)  # to the right
    reverse: bool = False  # turns left-handed about the thrust line

    @property
    def turned(self) -> np.ndarray:
        """Rotation matrix from the part's own axes to editor axes."""
        (a, b, c), (d, e, f) = (g(np.radians(self.rot)) for g in (np.cos, np.sin))
        x = np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
        y = np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
        z = np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
        return z @ y @ x

    @property
    def axis(self) -> np.ndarray:
        """Unit vector of the thrust of an aeroplane's motor."""
        t, y = np.radians([self.tilt, self.toe])
        return np.array([np.cos(t) * np.cos(y), np.cos(t) * np.sin(y), -np.sin(t)])

    def hub(self, axis=None) -> np.ndarray:
        """Where the thrust acts: the propeller's hub, ``axis`` being the direction of the thrust
        if it isn't the motor's own (quads)."""
        p, at = self.propeller, np.array(self.pos, float)
        if p is None:
            return at
        far = 0.5 * self.size[0] + PROP_GAP if p.offset is None else p.offset
        return at + (far if p.side == "front" else -far) * (self.axis if axis is None else axis)


class Surface(Model):
    """A control surface: a body of its own, or drawn on a wing (``body`` = None)."""

    id: str
    name: str
    body: int | None = None
    wing: int | None = None  # the lifting body it belongs to; None: the nearest one
    hinge: tuple[Vec3, Vec3]
    gap: float = Field(1.0, ge=0, le=20)  # [mm] beside both ends, if it is drawn (``solids``)
    up: float = Field(20.0, ge=0, le=60)  # travel, trailing edge up (fins: to the left)
    down: float = Field(20.0, ge=0, le=60)
    speed: float = Field(400.0, gt=1, le=5000)  # [deg/s]
    lag: float = Field(0.03, ge=0.005, le=1.0)  # [s]
    neutral: float = Field(0.0, ge=-45, le=45)  # [deg] with sticks centred, if ``trim`` is "own"
    roll: float = Field(0.0, ge=0, le=1)  # shares; the signs follow from the geometry
    pitch: float = Field(0.0, ge=0, le=1)
    yaw: float = Field(0.0, ge=0, le=1)
    flap: float = Field(0.0, ge=-1, le=1)  # positive: more lift
    invert: bool = False  # turn all four signs around

    @field_validator("hinge")
    @classmethod
    def _has_length(cls, v):
        if np.linalg.norm(np.subtract(*v)) < 1e-3:
            raise ValueError("the hinge line has no length")
        return v


class Control(Model):
    """Stick to surface (deg at full stick) and the stabilised mode. The gains are the built-in
    flying wing's."""

    roll: float = Field(15.0, ge=0, le=60)
    pitch: float = Field(15.0, ge=0, le=60)
    yaw: float = Field(20.0, ge=0, le=60)
    flap: float = Field(25.0, ge=0, le=60)
    bank_max: float = Field(50.0, gt=0, le=85)
    pitch_max: float = Field(25.0, gt=0, le=60)
    pitch_offset: float = Field(2.0, ge=-20, le=20)
    kp_roll: float = Field(0.8, ge=0, le=20)
    kd_roll: float = Field(0.08, ge=0, le=5)
    kp_pitch: float = Field(1.2, ge=0, le=20)
    ki_pitch: float = Field(0.5, ge=0, le=20)
    kd_pitch: float = Field(0.12, ge=0, le=5)
    k_yaw_damp: float = Field(0.0, ge=0, le=5)
    trim: Literal["auto", "own"] = "auto"  # zero-points: worked out for a speed, or ``neutral``
    trim_speed: float | None = Field(None, gt=1, le=150)  # [m/s] None: cruise


class Shell(Model):
    """Around the surface up to a distance: cells 2**coarser times as big as on the surface."""

    distance: float = Field(gt=0, le=20000)  # [mm]
    coarser: int = Field(ge=0, le=10)


class Facing(Model):
    """Faces whose outward normal lies within an angle of the wind get finer cells."""

    angle: float = Field(ge=0, le=85)  # [deg] 0: squarely towards (or away from) the wind
    finer: int = Field(ge=0, le=5)  # halvings of the surface's cells


class Stall(Model):
    """Finer cells where the flow may separate: the rear part of every lifting surface."""

    finer: int = Field(1, ge=0, le=4)  # halvings of the surface's cells
    start: float = Field(0.3, ge=0, le=0.9)  # from here to the trailing edge [chords]
    height: float = Field(0.15, gt=0, le=1)  # above the skin [chords of that surface]
    below: bool = False  # the lower side of the main wing too; others always have both


class Grid(Model):
    """The wind tunnel's mesh (docs/concepts/wind-tunnel.md, section 4): a coarse global mesh,
    halved in steps until the surface, and further where faces look into the wind or away from
    it."""

    base: float = Field(gt=0.5, le=20000)  # [mm] cell of the global mesh
    memory: float | None = Field(None, ge=0.2, le=2000)  # [GB] if set, ``base`` follows from it
    steps: int = Field(4, ge=1, le=9)  # halvings from the global mesh to the surface
    front: list[Facing] = Field(
        [Facing(angle=30, finer=2), Facing(angle=45, finer=1)], max_length=2
    )
    rear: list[Facing] = Field([Facing(angle=45, finer=2)], max_length=2)
    trailing: int = Field(3, ge=0, le=6)  # halvings along trailing edges and in thin places
    ends: int = Field(4, ge=0, le=6)  # halvings at the ends of control surfaces cut out of a wing
    sharp: int = Field(1, ge=0, le=5)  # halvings along other sharp edges
    shells: list[Shell] = Field([], max_length=8)
    stall: Stall | None = None
    between: int = Field(3, ge=1, le=10)  # cells of one size before the next size
    wake: int = Field(3, ge=0, le=10)  # doublings in the wake, compared with the surface
    wake_length: float = Field(2.5, ge=0, le=40)  # [chords] behind the aircraft
    layers: int = Field(5, ge=0, le=20)  # thin layers along the wall
    growth: float = Field(1.3, ge=1, le=2)
    last: float = Field(0.4, gt=0, le=1.5)  # thickness of the outermost layer, in cells
    # how far the air reaches from the aircraft [spans]
    ahead: float = Field(2.0, ge=0.5, le=50)
    behind: float = Field(4.0, ge=0.5, le=50)
    beside: float = Field(1.5, ge=0.5, le=50)
    above: float = Field(1.5, ge=0.5, le=50)
    below: float = Field(1.5, ge=0.5, le=50)
    iterations: int = Field(700, ge=150, le=10000)  # at most, for a start from rest

    @property
    def surface(self) -> float:
        """[mm]"""
        return self.base / 2**self.steps


Angle = Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]


class Experiment(Model):
    """A row of wind-tunnel points: every angle at every sideslip and speed."""

    on: bool = True
    alpha: list[Angle] = Field(min_length=1, max_length=60)
    beta: list[Angle] = Field([0.0], min_length=1, max_length=30)
    speeds: list[Annotated[float, Field(ge=1, le=150)]] = Field([], max_length=12)  # []: cruise
    deflect: dict[str, Annotated[float, Field(ge=-60, le=60)]] = {}  # surface id -> degrees
    whole: bool = False  # the whole aircraft, also where half of it would do


class Experiments(Model):
    """What the wind tunnel computes (docs/concepts/wind-tunnel.md, section 2)."""

    rows: list[Experiment] = Field([], max_length=60)
    off: list[str] = Field([], max_length=2000)  # ids of single points that are left out
    down: bool = False  # near the stall also on the way back, to see its hysteresis


class Spec(Model):
    # 1: lights at the wing tips came by themselves, now they are parts
    # 2: motor and propeller had the same centre
    format: int = 3
    name: str
    title: str = Field(min_length=1, max_length=80)
    kind: Literal["fixed_wing", "multirotor"] = "fixed_wing"
    description: str = Field("", max_length=500)
    color: str = Field("#d8dde3", pattern=r"^#[0-9a-fA-F]{6}$")
    source: Import = Import()
    bodies: list[Body] = []
    parts: list[Part] = []
    surfaces: list[Surface] = []
    control: Control = Control()
    controller: str = "quad_x250"  # quads: which controller design
    cruise_speed: float | None = Field(None, gt=1, le=150)  # None: from the wing loading
    aero: Literal["estimate", "tunnel"] = "estimate"
    laminar: bool = True  # wind tunnel: with the drag that laminar flow saves
    fly_as: Literal["pessimistic", "expected", "optimistic"] = "expected"  # see ``ranges``
    grid: Grid | None = None  # own mesh of the wind tunnel, beside the ready-made ones
    experiments: Experiments | None = None  # None: the default sweep

    @model_validator(mode="after")
    def _consistent(self):
        ids = [p.id for p in self.parts] + [s.id for s in self.surfaces]
        if len(set(ids)) != len(ids):
            raise ValueError("two parts have the same id")
        n = len(self.bodies)
        for s in self.surfaces:
            for i in (s.body, s.wing):
                if i is not None and not 0 <= i < n:
                    raise ValueError(f"{s.name}: this body doesn't exist")
        return self

    def of(self, kind: str) -> list[Part]:
        return [p for p in self.parts if p.kind == kind]


# ------------------------------------------------------------------------------- folder
def slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40].strip("_")
    return s or "aircraft"


#: Aircraft that come with the program, in the same format; they can be copied but not changed.
SHIPPED = Path(__file__).parents[1] / "aircraft" / "shipped"


#: The built-in aircraft in this format, one folder each: what a copy of them starts from. The
#: originals are code (``aircraft/*.py``) and stay as they are. By ``tools/make_editable.py``.
EDITABLE = Path(__file__).parents[1] / "aircraft" / "editable"


def editable(name: str) -> bool:
    return valid_name(name) and (EDITABLE / name / "aircraft.json").is_file()


def shipped(name: str) -> bool:
    return valid_name(name) and (SHIPPED / name / "aircraft.json").is_file()


def shipped_names() -> list[str]:
    return sorted(p.parent.name for p in SHIPPED.glob("*/aircraft.json"))


def valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9_]{0,47}", name))


def folder(name: str) -> Path:
    if not valid_name(name):
        raise KeyError(name)
    return SHIPPED / name if shipped(name) else _root / name


def names() -> list[str]:
    if not _root.is_dir():
        return []
    return sorted(
        p.name
        for p in _root.iterdir()
        if valid_name(p.name) and (p / "aircraft.json").is_file() and not shipped(p.name)
    )


def free_name(title: str, taken=()) -> str:
    base, k = slug(title), 2
    name = base
    while name in taken or shipped(name) or (_root / name).exists():
        name, k = f"{base}_{k}", k + 1
    return name


def write_text(path: Path, text: str):
    """Write through a temporary file, so a crash can't leave half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(name: str) -> Spec:
    path = folder(name) / "aircraft.json"
    if not path.is_file():
        raise KeyError(name)
    spec = Spec.model_validate_json(path.read_text(encoding="utf-8"))
    spec = spec.model_copy(update={"name": name})  # a copied folder keeps working
    if spec.format < 2:
        from .importer import tip_lights

        mesh = load_mesh(name)
        # Without weight: the aircraft flies as before.
        lights = (
            [p.model_copy(update={"mass": 0.0}) for p in tip_lights(spec, mesh)] if mesh else []
        )
        spec = spec.model_copy(update={"format": 2, "parts": [*spec.parts, *lights]})
    if spec.format < 3:
        spec = _propellers_apart(spec, load_mesh(name))
    return spec


def _propellers_apart(spec: Spec, mesh: Mesh | None) -> Spec:
    """Format 2 to 3: the propellers of pusher aircraft go behind their motors."""
    x = mesh.verts[:, 0] if mesh is not None else [p.pos[0] for p in spec.parts] or [0.0]
    middle = 0.5 * (np.min(x) + np.max(x))
    parts = []
    for p in spec.parts:
        pusher = spec.kind == "fixed_wing" and p.pos[0] < middle and p.axis[0] > 0.5
        if p.propeller and pusher:
            prop = p.propeller.model_copy(update={"side": "behind"})
            p = p.model_copy(update={"propeller": prop})
        parts.append(p)
    return spec.model_copy(update={"format": 3, "parts": parts})


def save(spec: Spec):
    if shipped(spec.name):
        raise ValueError("this aircraft comes with the program: make a copy to change it")
    with _lock:
        write_text(folder(spec.name) / "aircraft.json", spec.model_dump_json(indent=1))


def load_mesh(name: str) -> Mesh | None:
    path = folder(name) / "mesh.npz"
    return Mesh.load(path) if path.is_file() else None


def load_aero(name: str, source: str) -> dict | None:
    path = folder(name) / f"aero_{source}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _source(name: str) -> Path:
    path = EDITABLE / name if editable(name) else folder(name)
    if not (path / "aircraft.json").is_file():
        raise KeyError(name)
    return path


def source_title(name: str) -> str:
    """Title of an aircraft that can be copied, also of a built-in one."""
    return json.loads((_source(name) / "aircraft.json").read_text(encoding="utf-8"))["title"]


def duplicate(name: str, title: str, taken=()) -> Spec:
    """A copy as an aircraft of the user's own. Of a built-in one: of its editable form."""
    with _lock:
        source = _source(name)
        new = free_name(title, taken)
        shutil.copytree(source, folder(new), ignore=shutil.ignore_patterns("*.tmp", "cfd", "*.md"))
        spec = load(new).model_copy(update={"title": title})
        save(spec)
        return spec


def delete(name: str):
    """Remove an aircraft for good. Only ever a folder directly inside the hangar."""
    with _lock:
        path = folder(name)
        if shipped(name) or not (path / "aircraft.json").is_file() or path.is_symlink():
            raise KeyError(name)
        shutil.rmtree(path)


def version(name: str) -> tuple:
    """Changes when anything changes that the flight model is built from."""
    out = []
    for f in ("aircraft.json", "mesh.npz", "aero_estimate.json", "aero_tunnel.json"):
        try:
            st = (folder(name) / f).stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)
