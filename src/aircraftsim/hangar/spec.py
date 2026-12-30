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
    "chase", "tilt",
]  # fmt: skip
#: What can be shown about an aircraft (``aircraft.entry_stats``, ``menu.js``)
Figure = Literal[
    "mass", "span", "length", "wing_area", "wing_loading", "aspect_ratio", "cruise_speed",
    "diagonal", "rotors", "thrust_to_weight", "endurance",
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
    mount: str | None = None  # id of the tilt mount it turns with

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
    airflow: bool = False  # stands still in the wind tunnel; normally it is left out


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
    airflow: bool | None = None  # None: if it sticks out (``airflow.counted``)
    # motors and simple thrust units only
    propeller: Propeller | None = None
    tilt: float = Field(0.0, ge=-180, le=180)  # thrust line, up from straight ahead
    toe: float = Field(0.0, ge=-90, le=90)  # to the right
    reverse: bool = False  # turns left-handed about the thrust line
    mount: str | None = None  # id of the tilt mount that a motor or a servo belongs to
    # tilt mounts only; ``pos`` is the pivot. The motor's own ``tilt`` and ``toe`` hold at 0 deg.
    turns: Vec3 = (0.0, 1.0, 0.0)  # axis; (0, 1, 0): positive angles turn forward to up
    low: float = Field(0.0, ge=-180, le=180)  # end stops [deg]
    high: float = Field(100.0, ge=-180, le=180)
    speed: float = Field(120.0, gt=1, le=5000)  # [deg/s] of its servo
    lag: float = Field(0.05, ge=0.005, le=2.0)  # [s]
    follows: str | None = None  # id of another mount whose servo turns this one, too

    @model_validator(mode="after")
    def _tilts(self):
        if self.kind == "tilt":
            if np.linalg.norm(self.turns) < 1e-3:
                raise ValueError(f"{self.name}: the axis has no direction")
            if self.high - self.low < 1:
                raise ValueError(f"{self.name}: the end angles are too close together")
        return self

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
    """What the sticks do to the surfaces (deg at full stick), and their zero-points."""

    roll: float = Field(15.0, ge=0, le=60)
    pitch: float = Field(15.0, ge=0, le=60)
    yaw: float = Field(20.0, ge=0, le=60)
    flap: float = Field(25.0, ge=0, le=60)
    trim: Literal["auto", "own"] = "auto"  # zero-points: worked out for a speed, or ``neutral``
    trim_speed: float | None = Field(None, gt=1, le=150)  # [m/s] None: cruise


class Route(Model):
    """A channel of the transmitter; buttons follow after the channels. -1: none."""

    axis: int = Field(ge=-1, le=200)
    invert: bool = False


_DIAGRAM = r"^(ready/(stabilised|direct|code)|(own|example)/[a-z0-9][a-z0-9_-]{0,47})$"


class Board(Model):
    """How the displays of a block diagram are arranged in flight."""

    order: list[str] = Field([], max_length=300)  # blocks; others follow as they are drawn
    plots: list[str] = Field([], max_length=300)  # those with a curve, which is recorded, too


class Setup(Model):
    """A control setup (docs/concepts/control-setups.md). It names its controller and holds the
    values of this aircraft; the controller itself is shared."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]{0,47}$")
    title: str = Field(min_length=1, max_length=60)
    #: Which block diagram: a ready-made one, or a file ("own/<name>", "example/<name>")
    diagram: str = Field("ready/stabilised", pattern=_DIAGRAM)
    #: ready/code: "own/<file>"; else: name of the hover values it starts from (``controllers``)
    controller: str = Field("", max_length=120)
    mode: Literal["switch", "acro", "angle"] | None = None  # None: as the controller says
    values: dict[str, float] = {}  # what differs from the controller's own
    #: output id -> function -> degrees or share at full deflection, where it differs
    table: dict[str, dict[str, Annotated[float, Field(ge=-180, le=180)]]] = {}
    channels: dict[str, Route] = {}  # function -> channel, where it differs from the usual one
    names: dict[str, Annotated[str, Field(max_length=30)]] = {}  # of the free functions
    board: Board = Board()  # the displays in flight

    @model_validator(mode="before")
    @classmethod
    def _once_a_kind(cls, raw):
        """Until format 4 a setup had one of three kinds. They are the ready-made diagrams now."""
        if isinstance(raw, dict) and "kind" in raw:
            raw = dict(raw)
            kind = raw.pop("kind")
            if kind != "diagram":
                raw.setdefault("diagram", f"ready/{kind}")
        return raw

    @property
    def kind(self) -> str:
        """``stabilised``, ``direct``, ``code`` or, for one that was drawn, ``diagram``."""
        where, _, name = self.diagram.partition("/")
        return name if where == "ready" else "diagram"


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


Angle = Annotated[float, Field(ge=-180, le=180, allow_inf_nan=False)]
Side = Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False)]


class Experiment(Model):
    """A row of wind-tunnel points: every angle at every sideslip and speed."""

    on: bool = True
    alpha: list[Angle] = Field(min_length=1, max_length=60)
    beta: list[Side] = Field([0.0], min_length=1, max_length=30)
    speeds: list[Annotated[float, Field(ge=1, le=150)]] = Field([], max_length=12)  # []: cruise
    deflect: dict[str, Annotated[float, Field(ge=-60, le=60)]] = {}  # surface id -> degrees
    whole: bool = False  # the whole aircraft, also where half of it would do


class Experiments(Model):
    """What the wind tunnel computes (docs/concepts/wind-tunnel.md, section 2)."""

    rows: list[Experiment] = Field([], max_length=60)
    off: list[str] = Field([], max_length=2000)  # ids of single points that are left out
    down: bool = False  # near the stall also on the way back, to see its hysteresis
    tilt: float | None = Field(None, ge=-180, le=180)  # of all mounts; None: as in wing flight


class Spec(Model):
    # 1: lights at the wing tips came by themselves, now they are parts
    # 2: motor and propeller had the same centre
    # 3: aeroplane or quad was a choice, with one set of controller values
    # 5: components weren't in the airflow unless they were switched on
    format: int = 6
    name: str
    title: str = Field(min_length=1, max_length=80)
    description: str = Field("", max_length=500)
    #: Which key figures the overview shows, nothing else; "": as its parts say (``suits``)
    type: Literal["", "fixed_wing", "hybrid", "drone", "custom"] = ""
    figures: list[Figure] = Field([], max_length=20)  # for "custom", in this order
    color: str = Field("#d8dde3", pattern=r"^#[0-9a-fA-F]{6}$")
    source: Import = Import()
    bodies: list[Body] = []
    parts: list[Part] = []
    surfaces: list[Surface] = []
    control: Control = Control()
    setups: list[Setup] = Field([], max_length=30)  # []: the usual ones (``setups.usual``)
    setup: str = ""  # id of the default one; "": the first
    #: roll, pitch, yaw [deg] of the direction it normally moves in. The wind tunnel blows
    #: against it; the aircraft's own axes stay.
    flight_direction: Vec3 = (0.0, 0.0, 0.0)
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
        if len({s.id for s in self.setups}) != len(self.setups):
            raise ValueError("two control setups have the same id")
        mounts = {p.id: p for p in self.of("tilt")}
        for p in (*self.parts, *self.bodies):
            if p.mount is not None and p.mount not in mounts:
                raise ValueError(f"{p.name}: its tilt mount doesn't exist")
        for p in mounts.values():
            if p.mount is not None:
                raise ValueError(f"{p.name}: a mount can't be on another mount")
            if p.follows is not None and (
                p.follows not in mounts or p.follows == p.id or mounts[p.follows].follows
            ):
                raise ValueError(f"{p.name}: the mount it follows needs a servo of its own")
        n = len(self.bodies)
        for s in self.surfaces:
            for i in (s.body, s.wing):
                if i is not None and not 0 <= i < n:
                    raise ValueError(f"{s.name}: this body doesn't exist")
        return self

    def of(self, kind: str) -> list[Part]:
        return [p for p in self.parts if p.kind == kind]

    @property
    def glides(self) -> bool:
        """It has a wing."""
        return any(b.role == "wing" for b in self.bodies)

    @property
    def hovers(self) -> bool:
        """Its lifting motors control lift, roll, pitch and yaw."""
        from .hover import capable

        return capable(self)

    @property
    def suits(self) -> str:
        """The type that fits its parts."""
        return ("hybrid" if self.glides else "drone") if self.hovers else "fixed_wing"

    @property
    def kind(self) -> str:
        """What it is drawn and shown as."""
        return "multirotor" if self.hovers and not self.glides else "fixed_wing"


# ------------------------------------------------------------------------------- folder
def slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40].strip("_")
    return s or "aircraft"


#: Aircraft that come with the program, one folder each. They are used like all others: the first
#: change to one makes a version of it in the hangar (``take``), and the original stays here.
SHIPPED = Path(__file__).parents[1] / "aircraft" / "shipped"


def shipped(name: str) -> bool:
    """It comes with the program, changed or not."""
    return valid_name(name) and (SHIPPED / name / "aircraft.json").is_file()


def in_hangar(name: str) -> bool:
    """Its files are the user's: an aircraft of their own, or their version of a shipped one."""
    return valid_name(name) and (_root / name / "aircraft.json").is_file()


def original(name: str) -> bool:
    """It comes with the program and nobody has changed it."""
    return shipped(name) and not in_hangar(name)


def shipped_names() -> list[str]:
    return sorted(p.parent.name for p in SHIPPED.glob("*/aircraft.json"))


def valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9_]{0,47}", name))


def folder(name: str) -> Path:
    if not valid_name(name):
        raise KeyError(name)
    return SHIPPED / name if original(name) else _root / name


def names() -> list[str]:
    """All aircraft."""
    own = [p.name for p in _root.iterdir() if in_hangar(p.name)] if _root.is_dir() else []
    return sorted({*own, *shipped_names()})


#: What a copy of an aircraft leaves behind.
_LEFT = ("*.tmp", "cfd", "*.md", "aircraft.format*.json", "setups.old.json")


def take(name: str):
    """Before an aircraft is changed: if it is an original, a version of it in the hangar."""
    with _lock:
        if not original(name):
            return
        from . import setups

        spec = setups.taken_along(name, load(name))
        _root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=_root, prefix=".new-") as tmp:
            new = Path(tmp) / name
            shutil.copytree(SHIPPED / name, new, ignore=shutil.ignore_patterns(*_LEFT))
            if spec != load(name):
                write_text(new / "aircraft.json", spec.model_dump_json(indent=1))
            to = _root / name
            if not to.exists():
                new.rename(to)
            else:  # a folder without an aircraft.json: that comes last, then it counts
                files = sorted(new.iterdir(), key=lambda p: p.name == "aircraft.json")
                for f in files:
                    f.replace(to / f.name)
        old = setups.old_file(name)  # from when their setups were kept apart
        if old.is_file():
            old.replace(_root / name / "setups.old.json")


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
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("aircraft.json is damaged")
    quad = raw.get("format", 1) < 4 and raw.get("kind") == "multirotor"
    old = raw.get("format", 1)
    if old < 4:
        raw = _setups_apart(raw, name)
    if old < 6:
        raw = _found_by_itself(raw)
    spec = Spec.model_validate(raw)
    spec = spec.model_copy(update={"name": name})  # a copied folder keeps working
    if spec.format < 2:
        from .importer import tip_lights

        mesh = load_mesh(name)
        # Without weight: the aircraft flies as before.
        lights = (
            [p.model_copy(update={"mass": 0.0}) for p in tip_lights(spec, mesh)]
            if mesh and not quad
            else []
        )
        spec = spec.model_copy(update={"format": 2, "parts": [*spec.parts, *lights]})
    if spec.format < 3:
        spec = _propellers_apart(spec, load_mesh(name), quad)
    return spec.model_copy(update={"format": 6}) if old < 6 else spec


def _found_by_itself(raw: dict) -> dict:
    """Format 5 to 6: "not in the airflow" was where the switch of a component stood by itself, so
    it becomes "automatic". One block that stands for the whole structure stays out: it is as
    large as the published inertia asks for."""
    raw = json.loads(json.dumps(raw))
    for p in raw.get("parts", []):
        stands = p.get("id") == "rest" and p.get("name") == "Structure and equipment"
        p["airflow"] = p.get("airflow") or (False if stands else None)
    return raw


#: What format 3 kept in ``control`` and is now among the values of a setup.
GAINS = ("bank_max", "pitch_max", "pitch_offset", "kp_roll", "kd_roll", "kp_pitch", "ki_pitch",
         "kd_pitch", "k_yaw_damp")  # fmt: skip


def _setups_apart(raw: dict, name: str) -> dict:
    """Format 3 to 4: no choice between aeroplane and quad, and control setups. A quad's motors
    pointed up whatever they said, and turned as their corner wants it."""
    from . import setups

    raw = json.loads(json.dumps(raw))
    quad = raw.pop("kind", "fixed_wing") == "multirotor"
    design = raw.pop("controller", "quad_x250")
    control = raw.get("control", {})
    gains = {k: control.pop(k) for k in GAINS if k in control}
    if quad:
        ms = [p for p in raw.get("parts", []) if p["kind"] == "motor"]
        for p in ms:
            p |= {"tilt": 90.0, "toe": 0.0}
        if len(ms) == 4:
            x, y = np.mean([p["pos"][:2] for p in ms], axis=0)
            corner = {(True, True): 0, (False, True): 1, (False, False): 2, (True, False): 3}
            where = [corner[bool(p["pos"][0] > x), bool(p["pos"][1] > y)] for p in ms]
            if sorted(where) == [0, 1, 2, 3]:
                for p, i in zip(ms, where, strict=True):
                    p["reverse"] = i % 2 == 1
                order = iter([ms[where.index(i)] for i in range(4)])
                raw["parts"] = [next(order) if p["kind"] == "motor" else p for p in raw["parts"]]
        for b in raw.get("bodies", []):  # no wing: it never had one
            if b.get("role") in LIFTING:
                b["role"] = "other"
    raw["setups"], raw["setup"] = setups.converted(name, quad, design, gains)
    return raw


def _propellers_apart(spec: Spec, mesh: Mesh | None, quad: bool) -> Spec:
    """Format 2 to 3: the propellers of pusher aircraft go behind their motors."""
    x = mesh.verts[:, 0] if mesh is not None else [p.pos[0] for p in spec.parts] or [0.0]
    middle = 0.5 * (np.min(x) + np.max(x))
    parts = []
    for p in spec.parts:
        pusher = not quad and p.pos[0] < middle and p.axis[0] > 0.5
        if p.propeller and pusher:
            prop = p.propeller.model_copy(update={"side": "behind"})
            p = p.model_copy(update={"propeller": prop})
        parts.append(p)
    return spec.model_copy(update={"format": 3, "parts": parts})


def save(spec: Spec):
    take(spec.name)
    with _lock:
        path = folder(spec.name) / "aircraft.json"
        _keep_old(path)
        write_text(path, spec.model_dump_json(indent=1))


def _keep_old(path: Path):
    """Before a file of an older format is written anew: a copy of it stays beside it."""
    try:
        old = json.loads(path.read_text(encoding="utf-8")).get("format", 1)
    except (OSError, ValueError, AttributeError):
        return
    kept = path.with_name(f"aircraft.format{old}.json")
    if old < 6 and not kept.exists():
        shutil.copyfile(path, kept)


def load_mesh(name: str) -> Mesh | None:
    path = folder(name) / "mesh.npz"
    return Mesh.load(path) if path.is_file() else None


def load_aero(name: str, source: str) -> dict | None:
    path = folder(name) / f"aero_{source}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def duplicate(name: str, title: str, taken=()) -> Spec:
    """A copy as a new aircraft."""
    with _lock:
        if not (folder(name) / "aircraft.json").is_file():
            raise KeyError(name)
        new = free_name(title, taken)
        shutil.copytree(folder(name), folder(new), ignore=shutil.ignore_patterns(*_LEFT))
        from . import setups

        spec = load(new).model_copy(update={"title": title})
        spec = setups.taken_along(name, spec)
        save(spec)
        return spec


def delete(name: str):
    """Remove an aircraft for good. Only ever a folder directly inside the hangar: of one that
    comes with the program goes the user's version, and the original is back."""
    with _lock:
        path = folder(name)
        if not in_hangar(name) or path.is_symlink():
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
