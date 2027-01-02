"""Maps as JSON files: format, checks with line numbers, and the versions that are kept (game
layer). ``WORLDS`` has every map as a ``World``. See docs/concepts/maps.md.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import zlib
from collections.abc import MutableMapping
from dataclasses import dataclass, field, replace
from json.decoder import scanstring
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
)

from ..hangar.spec import write_text
from .gates import Gate
from .obstacles import Box, Cylinder
from .race import course_line, curvature, flown
from .worlds import Flag, Patch, World

log = logging.getLogger("aircraftsim.maps")
SHIPPED = Path(__file__).parents[1] / "maps"
SCHEMA = "map.schema.json"
ORDER = ("flat", "gates", "canyon", "coast", "alpine", "city", "hall", "airrace")
MAX_OBSTACLES, MAX_GATES, MAX_BYTES = 3000, 200, 2_000_000
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
_root = Path(os.environ.get("AIRCRAFTSIM_MAPS", "maps"))


def root() -> Path:
    return _root


def set_root(path: str | Path):
    global _root
    _root = Path(path)


# --------------------------------------------------------------------------------- format
class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Noted(Model):
    note: str | None = Field(None, description="Your own remark; the program ignores it.")


Coord = Annotated[float, Field(ge=-20000, le=20000)]
Length = Annotated[float, Field(gt=0, le=5000)]
Height = Annotated[float, Field(ge=0, le=5000)]
Share = Annotated[float, Field(ge=0, le=1)]
Degrees = Annotated[float, Field(ge=-360, le=360)]
Point = tuple[Coord, Coord]
# Above the flat ground; in a landscape above the ground in its middle, so it can be negative.
Up = Annotated[float, Field(ge=-5000, le=5000)]
Point3 = tuple[Coord, Coord, Up]
Span = Annotated[
    tuple[Length, Length], Field(description="Smallest and largest value, chosen at random.")
]
GateNumber = Annotated[int, Field(ge=0, lt=MAX_GATES)]
Seed = Annotated[
    int, Field(ge=0, lt=2**32, description="Another number gives another arrangement.")
]
Ground = Literal["grass", "sand", "concrete", "water"]
BoxLook = Literal[
    "wall", "roof", "pole", "bridge", "arch", "beam", "pillar", "hull", "deckhouse", "cable",
    "cabin", "lake", "rock", "tower", "house", "shelf", "cliff", "stack", "mountain", "viaduct",
    "dam", "lighthouse", "pylon",
]  # fmt: skip
CylinderLook = Literal[BoxLook, "pine"]


class OnCourse(Noted):
    """A place on the course line between two gates."""

    between: tuple[GateNumber, GateNumber] = Field(description="Two gates; 0 is the start.")
    share: Share = Field(0.5, description="0: at the first gate, 1: at the second one.")
    right: Coord = Field(0.0, description="Metres to the right of the line, negative: left.")
    ahead: Coord = Field(0.0, description="Metres ahead in the direction of flight.")


Place = Annotated[
    Annotated[Point, Tag("point")] | Annotated[OnCourse, Tag("course")],
    Discriminator(lambda v: "course" if isinstance(v, dict | OnCourse) else "point"),
    Field(description="[north, east] in metres, or a place on the course."),
]
Heading = Annotated[
    Degrees,
    Field(description="Degrees clockwise from north; on the course: from the way of flight."),
]
Bottom = Annotated[Height, Field(description="Height of the lower side above the ground [m].")]


class GateEntry(Noted):
    at: Point3 = Field(description="North, east, up [m]: the middle of the opening.")
    heading: Degrees = Field(description="Direction of flight, degrees from north.")
    tilt: Annotated[float, Field(ge=-80, le=80)] = Field(
        0.0, description="The way through climbs by so many degrees, negative: falls."
    )
    size: tuple[Length, Length] | None = Field(None, description="Opening: width, height [m].")


class BoxEntry(Noted):
    type: Literal["box"]
    name: str | None = Field(None, max_length=60, description="For the message after a strike.")
    at: Place
    size: tuple[Length, Length, Length] = Field(description="Along the heading, across, up [m].")
    heading: Heading = 0.0
    bottom: Bottom = 0.0
    look: BoxLook = "wall"


class CylinderEntry(Noted):
    type: Literal["cylinder"]
    name: str | None = Field(None, max_length=60, description="For the message after a strike.")
    at: Place
    radius: Length
    height: Length
    bottom: Bottom = 0.0
    look: CylinderLook = "pole"


class FlagEntry(Noted):
    """Decoration, can't be hit."""

    type: Literal["flag"]
    at: Place
    top: Length = Field(description="Height of its upper edge [m].")
    size: Length = 2.0
    heading: Heading = 0.0
    design: Literal["ch"] = "ch"


class BuildingEntry(Noted):
    """A hut with a door and a window towards the left of its heading, and a window behind."""

    type: Literal["building"]
    at: Place
    size: tuple[
        Annotated[float, Field(ge=5.5, le=200)],
        Annotated[float, Field(ge=2, le=200)],
        Annotated[float, Field(ge=2.3, le=200)],
    ] = Field((6.0, 4.0, 3.0), description="Along the heading, across, up [m].")
    heading: Heading = 0.0


class Rule(Noted):
    from_gate: GateNumber | None = Field(None, alias="from", description="First gate, 0: start.")
    to_gate: GateNumber | None = Field(None, alias="to", description="Last gate.")
    sides: list[Literal["left", "right"]] = Field(["left", "right"], min_length=1, max_length=2)
    keep_clear: Annotated[float, Field(ge=0, le=1000)] = Field(
        0.0, description="Leave out what is nearer than this to the whole course [m]."
    )
    seed: Seed = 1


class WallsEntry(Rule):
    """Pieces of wall beside the course line."""

    type: Literal["walls"]
    name: str | None = Field(None, max_length=60)
    distance: Length = Field(description="From the line to the wall [m].")
    thickness: Length = 16.0
    step: Annotated[float, Field(ge=3, le=1000)] = Field(17.0, description="Piece length [m].")
    heights: Span
    before: Annotated[int, Field(ge=0, le=2000)] = Field(60, description="Longer at the start.")
    after: Annotated[int, Field(ge=0, le=2000)] = Field(90, description="Longer at the end.")
    look: BoxLook = "rock"


class ForestEntry(Rule):
    """Pines beside the course line."""

    type: Literal["forest"]
    spacing: Annotated[int, Field(ge=2, le=1000)] = 7
    density: Share = 0.75
    distance: Span = (21.0, 30.0)
    heights: Span = (10.0, 19.0)
    radius: Length = 1.7
    stop_before: Annotated[int, Field(ge=0, le=20000)] = Field(
        0, description="Ends this many metres before the last gate."
    )


class BlocksEntry(Noted):
    """Blocks of a city: towers, and groups of four houses."""

    type: Literal["blocks"]
    at: Point = Field(description="Middle of the block in the south-west: north, east [m].")
    rows: Annotated[int, Field(ge=1, le=50)] = Field(description="Blocks to the north.")
    columns: Annotated[int, Field(ge=1, le=50)] = Field(description="Blocks to the east.")
    spacing: Annotated[float, Field(ge=70, le=2000)] = 100.0
    houses: Share = Field(0.3, description="Share of blocks with houses in place of a tower.")
    tower_heights: Span = (40.0, 120.0)
    tower_widths: Span = (46.0, 60.0)
    house_heights: Span = (12.0, 30.0)
    seed: Seed = 1


Entry = Annotated[
    BoxEntry | CylinderEntry | FlagEntry | BuildingEntry | WallsEntry | ForestEntry | BlocksEntry,
    Field(discriminator="type"),
]


class Strip(Model):
    """Along the course line, for example a river."""

    left: Coord = Field(description="Metres to the left of the line.")
    right: Coord = Field(description="Metres to the right of the line.")
    winding: Annotated[float, Field(ge=0, le=1000)] = Field(0.0, description="Sideways [m].")
    before: Annotated[int, Field(ge=0, le=5000)] = 0
    stop_before: Annotated[int, Field(ge=0, le=20000)] = 0


class AreaEntry(Noted):
    """Ground of another kind: only a colour. Later ones lie on top."""

    ground: Ground
    outline: Annotated[list[Point], Field(min_length=3, max_length=5000)] | None = None
    strip: Strip | None = None


class Picture(Model):
    from_: Point3 = Field(alias="from", description="Camera: north, east, up [m].")
    to: Point3 = Field(description="What it looks at.")


class Map(Noted):
    """A map of AircraftSim. Positions are metres north, east, up; directions are degrees."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, title="AircraftSim map")
    schema_: str | None = Field(None, alias="$schema")
    format: Literal[1]
    title: str = Field(min_length=1, max_length=60)
    description: str = Field("", max_length=400)
    ground: Ground = "grass"
    landscape: str | None = Field(
        None,
        pattern=f"^{NAME.pattern}$",
        description="A finished landscape in maps/landscapes/, in place of ground and trees.",
    )
    runway: bool = Field(True, description="800 x 30 m, from the origin to the north.")
    trees: bool = Field(True, description="Scattered trees, only decoration.")
    gate_size: tuple[Length, Length] = Field((8.0, 5.0), description="Width, height [m].")
    gates: list[GateEntry] = Field(
        [], max_length=MAX_GATES, description="In order. The first is the start, the last the end."
    )
    laps: Annotated[int, Field(ge=0, le=100)] = Field(0, description="> 0: a loop, flown n times.")
    made_for: list[str] = Field([], max_length=100, description="Names of aircraft.")
    objects: list[Entry] = Field([], max_length=MAX_OBSTACLES)
    areas: list[AreaEntry] = Field([], max_length=100)
    pilot: Point3 = Field((60.0, -40.0, 1.7), description="Eyes of the RC pilot.")
    picture: Picture | None = Field(None, description="Camera of the picture in the menu.")
    tree_free: tuple[Coord, Coord, Coord, Coord] | None = Field(
        None, description="No trees between: north from, to, east from, to."
    )


def schema() -> str:
    """The JSON schema for editors such as VS Code."""
    s = Map.model_json_schema(by_alias=True)
    return json.dumps({"$schema": "http://json-schema.org/draft-07/schema#", **s}, indent=1) + "\n"


# ------------------------------------------------------------------- lines of the file
_SPACE = re.compile(r"[ \t\n\r]*")
_PLAIN = re.compile(r"[^\s,\]}]+")


def positions(text: str) -> tuple[dict[tuple, int], list[tuple[int, str]]]:
    """Where everything in a correct JSON text begins, as ``{path: offset}``, and the keys that
    occur twice in the same object."""
    where: dict[tuple, int] = {}
    twice: list[tuple[int, str]] = []
    skip = lambda i: _SPACE.match(text, i).end()

    def value(i: int, path: tuple) -> int:
        where.setdefault(path, i)
        if text[i] == '"':
            return scanstring(text, i + 1, True)[1]
        if text[i] not in "[{":
            return _PLAIN.match(text, i).end()
        n, inside, keyed, seen = 0, skip(i + 1), text[i] == "{", set()
        while text[inside] not in "]}":
            key = n
            begin = inside
            if keyed:
                key, inside = scanstring(text, inside + 1, True)
                if key in seen:
                    twice.append((begin, key))
                else:
                    where[(*path, key)] = begin
                seen.add(key)
                inside = skip(skip(inside) + 1)  # the colon
            inside = skip(value(inside, (*path, key)))
            if text[inside] == ",":
                inside = skip(inside + 1)
            n += 1
        return inside + 1

    value(skip(0), ())
    return where, twice


@dataclass(frozen=True)
class Problem:
    line: int  # of the file, from 1
    text: str

    def as_dict(self) -> dict:
        return {"line": self.line, "text": self.text}


class MapError(ValueError):
    """The file isn't valid; ``problems`` says where and why."""

    def __init__(self, problems: list[Problem], syntax: bool = False):
        super().__init__("; ".join(f"line {p.line}: {p.text}" for p in problems))
        self.problems = problems
        self.syntax = syntax  # not even JSON


@dataclass(frozen=True)
class Loaded:
    """A valid file: the world, and the line each obstacle and each gate comes from."""

    world: World
    text: str
    objects: tuple[int, ...] = ()
    gates: tuple[int, ...] = ()
    made_for: int = 1


def _syntax(text: str, e: json.JSONDecodeError) -> Problem:
    """The usual mistakes in words, at the line where they were made."""
    before = text[: e.pos].rstrip()
    line = before.count("\n") + 1
    after = text[e.pos : e.pos + 1]
    if not text.strip():
        return Problem(1, "the file is empty")
    if not after:
        return Problem(line, "the file ends too early: a bracket or a quotation mark is not closed")
    if text.startswith(("//", "/*", "#"), e.pos):
        return Problem(e.lineno, 'JSON has no comments; use "note": "..." in an entry')
    if before.endswith(",") and after in "]}":
        return Problem(line, f"a comma too many before the “{after}”")
    if "delimiter: ','" in e.msg or "',' delimiter" in e.msg:
        return Problem(line, "a comma is missing after this")
    if "Illegal trailing comma" in e.msg:
        return Problem(e.lineno, "a comma too many")
    return Problem(e.lineno, f"not correct JSON: {e.msg[0].lower()}{e.msg[1:]}")


def _refuse(word: str):
    raise ValueError(f"{word} is not a number that can be used")


_WORDS = {
    "float_type": "has to be a number",
    "int_type": "has to be a whole number",
    "int_from_float": "has to be a whole number",
    "float_parsing": "has to be a number",
    "int_parsing": "has to be a whole number",
    "string_type": "has to be a text in quotation marks",
    "bool_type": "has to be true or false",
    "bool_parsing": "has to be true or false",
    "list_type": "has to be a list in [ ]",
    "tuple_type": "has to be a list in [ ]",
    "model_type": "has to be an object in { }",
    "model_attributes_type": "has to be an object in { }",
}


def _fields(path: tuple, data: Any) -> list[str]:
    """The fields an entry can have, to suggest the right one."""
    kinds = {
        "box": BoxEntry, "cylinder": CylinderEntry, "flag": FlagEntry, "building": BuildingEntry,
        "walls": WallsEntry, "forest": ForestEntry, "blocks": BlocksEntry,
    }  # fmt: skip
    if not path:
        model: Any = Map
    elif path[-1] in ("at", "strip", "picture"):
        model = {"at": OnCourse, "strip": Strip, "picture": Picture}[path[-1]]
    elif path[0] == "objects":
        model = kinds.get(data.get("type"), BoxEntry) if isinstance(data, dict) else BoxEntry
    else:
        model = {"gates": GateEntry, "areas": AreaEntry}.get(path[0], Map)
    return [f.alias or k for k, f in model.model_fields.items()]


def _entry_name(path: tuple) -> str:
    """``("objects", 2, "size", 0)`` as "object 3, size"."""
    out, single = [], {"objects": "object", "gates": "gate", "areas": "area"}
    path = list(path)
    while path:
        k = path.pop(0)
        if k in single and path and isinstance(path[0], int):
            n = path.pop(0)
            out.append(f"{single[k]} {n if k == 'gates' else n + 1}")
        elif isinstance(k, str):
            out.append(k)
    return ", ".join(out)


def _invalid(e: dict, where: dict, data: Any) -> tuple[tuple, str]:
    """Path in the file and text of an error of pydantic. Its own path also has the names of
    alternatives, which aren't in the file."""
    path: tuple = ()
    rest = [k for k in e["loc"]]
    for k in rest:
        if (*path, k) in where:
            path = (*path, k)
    inner = data
    for k in path[:-1] if e["type"] == "extra_forbidden" else path:
        inner = inner[k]
    kind, last, ctx = e["type"], e["loc"][-1] if e["loc"] else "", e.get("ctx") or {}
    if kind == "missing":
        name = _entry_name(path)
        what = f"“{last}” is missing" if isinstance(last, str) else "values are missing"
        return path, f"{name}: {what}" if name else what
    if kind == "extra_forbidden":
        near = difflib.get_close_matches(str(last), _fields(path[:-1], inner), 1)
        name = _entry_name(path[:-1])
        text = f"unknown field “{last}”" + (f"; did you mean “{near[0]}”?" if near else "")
        return path, f"{name}: {text}" if name else text
    if kind == "union_tag_not_found":
        text = "“type” is missing: box, cylinder, flag, building, walls, forest or blocks"
    elif kind == "union_tag_invalid":
        text = f"unknown type “{ctx.get('tag')}”; there are {ctx.get('expected_tags')}"
        path = (*path, "type") if (*path, "type") in where else path
    elif kind in _WORDS:
        text = _WORDS[kind]
    elif kind in ("too_long", "too_short"):
        n = ctx.get("max_length", ctx.get("min_length"))
        text = f"has {ctx.get('actual_length')} values, but {n} are expected"
    elif kind == "literal_error":
        text = f"has to be one of {ctx.get('expected')}"
    else:
        msg = e["msg"].replace("Input should", "has to").replace("has to be a valid", "has to be a")
        text = msg[0].lower() + msg[1:]
    name = _entry_name(path)
    return path, f"{name}: {text}" if name else text


def read(text: str, name: str) -> Loaded:
    """The text of a map file. Raises ``MapError`` with every problem found."""
    if len(text) > MAX_BYTES:
        raise MapError([Problem(1, "the file is larger than 2 MB")])
    text = text.removeprefix("\ufeff")
    try:
        data = json.loads(text, parse_constant=_refuse)
        where, twice = positions(text)
    except json.JSONDecodeError as e:
        raise MapError([_syntax(text, e)], syntax=True) from None
    except RecursionError:
        raise MapError([Problem(1, "too many brackets inside each other")]) from None
    except ValueError as e:
        word = str(e).split()[0]
        at = re.search(rf"(?<![\w\"]){re.escape(word)}\b", text)
        line = text.count("\n", 0, at.start()) + 1 if at else 1
        raise MapError([Problem(line, str(e))]) from None
    line = lambda at: text.count("\n", 0, at) + 1
    if not isinstance(data, dict):
        raise MapError([Problem(line(where[()]), "a map is an object in { }")])
    problems = [Problem(line(at), f"“{key}” is there twice") for at, key in twice]
    try:
        m = Map.model_validate(data)
    except ValidationError as e:
        for x in e.errors(include_url=False):
            path, words = _invalid(x, where, data)
            problems.append(Problem(line(where[path]), words))
        raise MapError(_sorted(problems)) from None
    if problems:
        raise MapError(_sorted(problems))
    maker = _Maker(m)
    made = maker.world(name, hashlib.sha1(text.encode()).hexdigest()[:12])
    if maker.errors:
        found = [Problem(line(where[p]), f"{_entry_name(p)}: {t}") for p, t in maker.errors]
        raise MapError(_sorted(found))
    first = [line(where[("objects", i)]) for i in range(len(m.objects))]
    return Loaded(
        made,
        text,
        tuple(first[i] for i in maker.owner),
        tuple(line(where[("gates", i)]) for i in range(len(m.gates))),
        line(where.get(("made_for",), 0)),
    )


def _sorted(problems: list[Problem]) -> list[Problem]:
    return sorted(dict.fromkeys(problems), key=lambda p: p.line)[:50]


# ---------------------------------------------------------------- from the file to a world
class _Maker:
    def __init__(self, m: Map):
        self.m = m
        self.errors: list[tuple[tuple, str]] = []
        self.obstacles: list[Box | Cylinder] = []
        self.owner: list[int] = []  # which object of the file an obstacle belongs to
        self.flags: list[Flag] = []
        self.gates = self._gates()
        self.whole = None  # the whole course line, for ``keep_clear``

    def fail(self, path: tuple, text: str):
        self.errors.append((path, text))

    def _gates(self) -> tuple[Gate, ...]:
        m, n = self.m, len(self.m.gates)
        if n and n < (3 if m.laps else 2):
            need = "a loop needs at least three gates" if m.laps else "a course needs two gates"
            self.fail(("gates",), f"{need}, or none")
        if m.laps and not n:
            self.fail(("laps",), "there are no gates to fly laps")
        out = []
        for i, g in enumerate(m.gates):
            width, height = g.size or m.gate_size
            north, east, up = g.at
            tilt = math.radians(g.tilt)
            # In a landscape 0 is the ground in its middle; the editor says what is buried.
            if not m.landscape and up < height / 2 * math.cos(tilt):
                self.fail(("gates", i), "the opening reaches below the ground")
            before = m.gates[i - 1] if i or m.laps else None
            if before is not None and n > 1 and math.dist(before.at, g.at) < 1:
                self.fail(("gates", i), "is in the same place as the gate before")
            role = "start" if i == 0 else "finish" if i == n - 1 and not m.laps else "gate"
            name = f"gate {i}" if role == "gate" else role
            heading = math.radians(g.heading)
            at = (north, east, -up)
            out.append(Gate(name, at, heading, width, height, role=role, tilt=tilt))
        return tuple(out)

    def part(self, path: tuple, a: int | None, b: int | None):
        """The gates of a part of the course; None and an error if there is none."""
        last = len(self.gates) - 1
        a, b = 0 if a is None else a, last if b is None else b
        if last < 1:
            self.fail(path, "needs a course with gates")
        elif max(a, b) > last:
            self.fail(path, f"there is no gate {max(a, b)}; the last one is {last}")
        elif a >= b:
            self.fail(path, "“from” has to be before “to”")
        else:
            return self.gates[a : b + 1]
        return None

    def place(self, path: tuple, at) -> tuple[float, float, float] | None:
        """North, east and the direction that headings are measured from."""
        if not isinstance(at, OnCourse):
            return *at, 0.0
        a, b = at.between
        last = len(self.gates) - 1
        if last < 1:
            return self.fail((*path, "at"), "there is no course")
        if max(a, b) > last:
            text = f"there is no gate {max(a, b)}; the last one is {last}"
            return self.fail((*path, "at"), text)
        if math.dist(self.gates[a].center, self.gates[b].center) < 1:
            return self.fail((*path, "at"), "needs two gates in different places")
        line = course_line((self.gates[a], self.gates[b]), step=1.0)
        i = min(int(at.share * (len(line) - 1)), len(line) - 2)
        yaw = math.atan2(line[i + 1, 1] - line[i, 1], line[i + 1, 0] - line[i, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        north = line[i, 0] - at.right * s + at.ahead * c
        return float(north), float(line[i, 1] + at.right * c + at.ahead * s), yaw

    def world(self, name: str, revision: str) -> World | None:
        m = self.m
        if self.errors:
            return None  # everything else is measured from the gates
        for i, o in enumerate(m.objects):
            made = getattr(self, f"_{o.type}")(("objects", i), o) or []
            self.obstacles += made
            self.owner += [i] * len(made)
            if len(self.obstacles) > MAX_OBSTACLES:
                self.fail(("objects", i), f"more than {MAX_OBSTACLES} obstacles on the map")
                break
        patches = [self._area(("areas", i), a) for i, a in enumerate(m.areas)]
        if self.errors:
            return None
        up = lambda p: (p[0], p[1], -p[2])
        return World(
            name,
            m.title,
            m.description,
            obstacles=tuple(self.obstacles),
            gates=self.gates,
            laps=m.laps,
            flags=tuple(self.flags),
            suits=tuple(m.made_for),
            ground=m.ground,
            landscape=m.landscape,
            patches=tuple(patches),
            runway=m.runway and not m.landscape,
            trees=m.trees and not m.landscape,
            pilot_pos=up(m.pilot),
            view=(up(m.picture.from_), up(m.picture.to)) if m.picture else self._view(),
            clear=m.tree_free or self._tree_free(),
            revision=revision,
        )

    def _view(self):
        if not self.gates:
            return World.view
        a, b = self.gates[0], self.gates[1]
        c, s, w = math.cos(a.heading), math.sin(a.heading), a.width
        eye = (a.center[0] - 3 * w * c - w * s, a.center[1] - 3 * w * s + w * c)
        look = tuple(0.7 * p + 0.3 * q for p, q in zip(a.center, b.center, strict=True))
        return (*eye, min(a.center[2] - 1.5 * a.height, -2.0)), look

    def _tree_free(self):
        pts = [g.center[:2] for g in self.gates] + [o.middle[:2] for o in self.obstacles]
        pts += [(-150.0, -80.0), (900.0, 80.0)] if self.m.runway or not pts else []
        lo, hi = np.min(pts, axis=0) - 60, np.max(pts, axis=0) + 60
        return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])

    # ------------------------------------------------------------------------ objects
    def _box(self, path, o: BoxEntry):
        if (p := self.place(path, o.at)) is None:
            return None
        center = (p[0], p[1], -o.bottom - o.size[2] / 2)
        return [Box(o.name or o.look, center, o.size, p[2] + math.radians(o.heading), kind=o.look)]

    def _cylinder(self, path, o: CylinderEntry):
        if (p := self.place(path, o.at)) is None:
            return None
        base = (p[0], p[1], 0.0 - o.bottom)
        return [Cylinder(o.name or o.look, base, o.radius, o.height, kind=o.look)]

    def _flag(self, path, o: FlagEntry):
        if (p := self.place(path, o.at)) is not None:
            heading = p[2] + math.radians(o.heading)
            self.flags.append(Flag((p[0], p[1], -o.top), o.size, heading, o.design))

    def _building(self, path, o: BuildingEntry):
        p = self.place(path, o.at)
        return None if p is None else building(p, p[2] + math.radians(o.heading), *o.size)

    def _walls(self, path, o: WallsEntry):
        if (gates := self.part(path, o.from_gate, o.to_gate)) is None:
            return None
        if o.heights[0] > o.heights[1]:
            return self.fail((*path, "heights"), "the smaller value comes first")
        line = extended(gates, o.before, o.after)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))])
        if s[-1] / o.step * len(o.sides) > MAX_OBSTACLES:
            return self.fail(path, f"more than {MAX_OBSTACLES} pieces of wall")
        k = curvature(line)
        d = np.gradient(line[:, :2], axis=0)
        rng, boxes = np.random.default_rng(o.seed), []
        for si in np.arange(0.0, s[-1], o.step):
            i = int(np.searchsorted(s, si))
            yaw = math.atan2(d[i, 1], d[i, 0])
            for side in (-1 if x == "left" else 1 for x in o.sides):
                off = o.distance + o.thickness / 2 + rng.uniform(0.0, 3.0)
                # The outside of a bend is longer than the line, the inside shorter.
                length = o.step * max(0.35, 1 - side * k[i] * (off + o.thickness / 2)) + 5.0
                h = float(rng.uniform(*o.heights))
                n = line[i, 0] - side * off * math.sin(yaw)
                e = line[i, 1] + side * off * math.cos(yaw)
                size = (float(length), o.thickness, h)
                name = o.name or f"{o.look} wall"
                boxes.append(Box(name, (float(n), float(e), -h / 2), size, yaw, kind=o.look))
        return self._cleared(boxes, o.keep_clear)

    def _forest(self, path, o: ForestEntry):
        if (gates := self.part(path, o.from_gate, o.to_gate)) is None:
            return None
        for key in ("distance", "heights"):
            if getattr(o, key)[0] > getattr(o, key)[1]:
                return self.fail((*path, key), "the smaller value comes first")
        line = course_line(gates, step=1.0)
        if len(line) / o.spacing * len(o.sides) > MAX_OBSTACLES:
            return self.fail(path, f"more than {MAX_OBSTACLES} trees")
        rng, out = np.random.default_rng(o.seed), []
        for i in range(0, len(line) - max(o.stop_before, 1), o.spacing):
            for side in (-1 if x == "left" else 1 for x in o.sides):
                if rng.random() < o.density:
                    n, e = beside(line[i : i + 2], side * rng.uniform(*o.distance))[0]
                    h = float(round(rng.uniform(*o.heights), 1))
                    out.append(Cylinder("pine", (n, e, 0.0), r=o.radius, height=h, kind="pine"))
        return self._cleared(out, o.keep_clear)

    def _blocks(self, path, o: BlocksEntry):
        for key in ("tower_heights", "tower_widths", "house_heights"):
            if getattr(o, key)[0] > getattr(o, key)[1]:
                return self.fail((*path, key), "the smaller value comes first")
        rng, boxes = np.random.default_rng(o.seed), []
        for i in range(o.rows):
            for j in range(o.columns):
                n, e = o.at[0] + o.spacing * i, o.at[1] + o.spacing * j
                if rng.random() < o.houses:  # four small houses instead of one tower
                    for dn in (-15.5, 15.5):
                        for de in (-15.5, 15.5):
                            h = float(round(rng.uniform(*o.house_heights), 1))
                            center = (n + dn, e + de, -h / 2)
                            boxes.append(Box("house", center, (27.0, 27.0, h), kind="house"))
                    continue
                h, side = (float(round(rng.uniform(*x), 1)) for x in (o.tower_heights,
                                                                      o.tower_widths))  # fmt: skip
                boxes.append(Box("tower", (n, e, -h / 2), (side, side, h), kind="tower"))
        return boxes

    def _cleared(self, shapes, room: float):
        """Without what is nearer than ``room`` to the course line, unless it stays well below."""
        if not room:
            return shapes
        if self.whole is None:
            order = flown(self.gates, min(self.m.laps, 1))
            self.whole = course_line(order, step=1.0)[::4]
        return [o for o in shapes if not np.any(_near(o, self.whole, room))]

    def _area(self, path, a: AreaEntry) -> Patch | None:
        if (a.outline is None) == (a.strip is None):
            return self.fail(path, "needs either “outline” or “strip”")
        if a.outline is not None:
            return Patch(a.ground, tuple(a.outline))
        if self.part(path, None, None) is None:
            return None
        line = extended(self.gates, a.strip.before, 1)
        line = line[: max(len(line) - a.strip.stop_before, 11) : 5]
        way = np.arange(len(line)) * 5.0
        middle = a.strip.winding * (np.sin(way / 45.0) + 4 / 7 * np.sin(way / 19.0))
        left, right = (beside(line, middle + x) for x in (-a.strip.left, a.strip.right))
        return Patch(a.ground, (*left, *right[::-1]))


def extended(gates, before: int, after: int) -> np.ndarray:
    """The course line, extended straight at both ends by so many metres."""
    line = course_line(gates, step=1.0)
    head = line[0] + np.outer(np.arange(-before, 0), line[1] - line[0])
    tail = line[-1] + np.outer(np.arange(1, after), line[-1] - line[-2])
    return np.concatenate([head, line, tail])


def beside(line, right) -> list[tuple[float, float]]:
    """Points of a line moved to the right, by one distance or by one each."""
    d = np.gradient(line[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = line[:, :2] + np.stack([-d[:, 1], d[:, 0]], 1) * np.reshape(right, (-1, 1))
    return [(float(n), float(e)) for n, e in p.round(1)]


def _near(o, line: np.ndarray, room: float, below: float = 7.0) -> np.ndarray:
    """At which points of a line the shape is nearer than ``room`` to the side, and reaches
    higher than ``below`` metres under it."""
    d = line[:, :2] - o.middle[:2]
    if isinstance(o, Box):
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        along, across = d[:, 0] * c + d[:, 1] * s, d[:, 1] * c - d[:, 0] * s
        gap = np.hypot(
            np.maximum(np.abs(along) - o.size[0] / 2, 0),
            np.maximum(np.abs(across) - o.size[1] / 2, 0),
        )
        height = o.size[2]
    else:
        gap, height = np.maximum(np.hypot(d[:, 0], d[:, 1]) - o.r, 0), o.height
    top = -o.middle[2] + height / 2
    return (gap < room) & (-line[:, 2] - top < below)


def _wall(length: float, height: float, cutouts=()):
    """Split a wall into solid pieces around its cut-outs ``(start, width, sill, head)``.
    Pieces are ``(start, stop, bottom, top)`` along the wall and above the ground."""
    pieces, x = [], 0.0
    for start, width, sill, head in sorted(cutouts):
        pieces.append((x, start, 0.0, height))
        pieces.append((start, start + width, 0.0, sill))
        pieces.append((start, start + width, head, height))
        x = start + width
    pieces.append((x, length, 0.0, height))
    return [p for p in pieces if p[1] - p[0] > 1e-9 and p[3] - p[2] > 1e-9]


def building(middle, yaw=0.0, along=6.0, across=4.0, height=3.0, t=0.2) -> list[Box]:
    """One room. With heading north the door and one window face west, a second window south."""
    door = (3.9, 0.9, 0.0, 2.1)  # start along the wall, width, sill, head
    window = (1.0, 1.2, 1.0, 2.0)
    boxes, c, s = [], math.cos(yaw), math.sin(yaw)

    def add(pieces, place):
        for a, b, z0, z1 in pieces:
            (n, e), (dn, de) = place(0.5 * (a + b), b - a)
            center = (middle[0] + n * c - e * s, middle[1] + n * s + e * c, -0.5 * (z0 + z1))
            boxes.append(Box("building wall", center, (dn, de, z1 - z0), yaw))

    n0, e0 = -along / 2, -across / 2  # south-west corner
    west, inner = _wall(along, height, [door, window]), across - 2 * t
    add(west, lambda m, w: ((n0 + m, e0 + t / 2), (w, t)))
    add(_wall(along, height), lambda m, w: ((n0 + m, e0 + across - t / 2), (w, t)))
    south = _wall(inner, height, [((inner - 1.2) / 2, *window[1:])])
    add(south, lambda m, w: ((n0 + t / 2, e0 + t + m), (t, w)))
    add(_wall(inner, height), lambda m, w: ((n0 + along - t / 2, e0 + t + m), (t, w)))
    roof = (along + 0.4, across + 0.4, 0.2)
    center = (middle[0], middle[1], -height - 0.1)
    boxes.append(Box("building roof", center, roof, yaw, kind="roof"))
    return boxes


# ------------------------------------------------------------------------- files, versions
@dataclass
class State:
    """What is known about one map file."""

    path: Path
    stamp: tuple[int, int] | None = None  # time and size of the file when it was read
    text: str | None = None
    problems: list[Problem] = field(default_factory=list)
    valid: Loaded | None = None  # the last valid version; the file itself if no problems
    land: tuple[int, int] | None = None  # time and size of its landscape's file


NEW = """{
  "$schema": "./map.schema.json",
  "format": 1,
  "title": "TITLE",
  "description": "",
  "ground": "grass",
  "runway": false,
  "trees": true,

  "gate_size": [8, 5],
  "gates": [
    {"at": [0, 0, 12], "heading": 0, "note": "start: north, east, up [m]; heading in degrees"},
    {"at": [120, 20, 14], "heading": 20},
    {"at": [220, 110, 18], "heading": 70},
    {"at": [260, 240, 12], "heading": 80, "note": "the last gate is the finish"}
  ],

  "objects": [
    {"type": "box", "name": "tower", "at": [150, 70], "size": [12, 12, 25], "look": "tower"},
    {"type": "cylinder", "name": "needle", "at": {"between": [1, 2], "right": 12}, "radius": 2, "height": 30, "look": "rock"}
  ]
}
"""  # noqa: E501


SWISS = """{
  "$schema": "./map.schema.json",
  "format": 1,
  "title": "TITLE",
  "description": "",
  "landscape": "NAME",
  "gate_size": [8, 5],
  "gates": []
}
"""


def changed(text: str, values: dict) -> str:
    """A correct JSON object with other values for some of its keys. The rest of the text, its
    order and its lines stay."""
    for key, value in values.items():
        where, _ = positions(text)
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            rows = ",\n".join(f"    {json.dumps(v, ensure_ascii=False)}" for v in value)
            new = f"[\n{rows}\n  ]"
        else:
            new = json.dumps(value, ensure_ascii=False)
        if (start := where.get((key,))) is None:
            first = where[()] + 1
            comma = "," if len(where) > 1 else ""
            text = f'{text[:first]}\n  "{key}": {new}{comma}{text[first:]}'
            continue
        if text[start] == '"' and re.match(rf'"{re.escape(key)}"\s*:', text[start:]):
            start = _SPACE.match(text, text.index(":", start + len(key) + 2) + 1).end()
        end = json.JSONDecoder().raw_decode(text, start)[1]
        text = text[:start] + new + text[end:]
    return text


class Maps(MutableMapping):
    """All maps by name, as worlds. A file that changed is read again when it is asked for;
    the same file always gives the same object. Setting an item is for tests."""

    def __init__(self):
        self._states: dict[Path, State] = {}
        self._extra: dict[str, World] = {}
        self._lock = threading.RLock()

    # -------------------------------------------------------------------- as a mapping
    def __getitem__(self, name: str) -> World:
        if name in self._extra:
            return self._extra[name]
        valid = self._try(name)
        if valid is None:
            raise KeyError(name)
        return valid.world

    def __setitem__(self, name: str, world: World):
        self._extra[name] = world

    def __delitem__(self, name: str):
        del self._extra[name]

    def __iter__(self):
        for n in self.names():
            if n in self._extra or self._try(n) is not None:
                yield n

    def __len__(self):
        return sum(1 for _ in self)

    def _try(self, name: str) -> Loaded | None:
        try:
            return self.state(name).valid
        except (KeyError, OSError):
            return None

    # -------------------------------------------------------------------------- files
    def names(self) -> list[str]:
        """The shipped ones first, also maps that never were valid."""
        own = {p.stem for p in _root.glob("*.json") if NAME.fullmatch(p.stem)}
        return [*ORDER, *sorted((own | set(self._extra)) - set(ORDER))]

    def path(self, name: str) -> Path:
        """The file of a map: yours, or the one that comes with the program."""
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise KeyError(name)
        own = _root / f"{name}.json"
        if own.is_file():
            return own
        if name in ORDER:
            return SHIPPED / f"{name}.json"
        raise KeyError(name)

    def is_own(self, name: str) -> bool:
        return self.path(name).parent != SHIPPED

    def changed(self, name: str) -> bool:
        """A version of yours of a shipped map that differs from it."""
        if name not in ORDER or not self.is_own(name):
            return False
        return self.state(name).text != _read(SHIPPED / f"{name}.json")

    @staticmethod
    def version(name: str, which: str = "") -> Path:
        """``which``: "" the last valid one, "opened", "replaced" or "deleted"."""
        return _root / ".versions" / f"{name}{which and '.'}{which}.json"

    def state(self, name: str) -> State:
        """Look at the file, and read it if it changed."""
        with self._lock:
            path = self.path(name)
            st = self._states.setdefault(path.absolute(), State(path))
            stamp = _stamp(path)
            if stamp == st.stamp:
                return self._landed(st)
            text = _read(path)
            if text != st.text:
                text = self._take(st, name, text)
            st.stamp, st.text = stamp, text
            return self._landed(st)

    @staticmethod
    def _landed(st: State) -> State:
        """A landscape that was built again makes another world, with another revision."""
        w = st.valid.world if st.valid else None
        if w is None or w.landscape is None:
            return st
        try:
            land = _stamp(_root / "landscapes" / w.landscape / "landscape.json")
        except OSError:
            land = None
        text, _, mark = w.revision.partition("-")
        if land != st.land or bool(mark) != bool(land):
            st.land = land
            new = f"{text}-{zlib.crc32(repr(land).encode()):08x}" if land else text
            st.valid = replace(st.valid, world=replace(w, revision=new))
        return st

    def _take(self, st: State, name: str, text: str) -> str:
        try:
            loaded = read(text, name)
        except MapError as e:
            if e.syntax:  # perhaps the editor is still writing
                time.sleep(0.1)
                if (again := _read(st.path)) != text:
                    return self._take(st, name, again)
            st.problems = e.problems
            log.info("map %s isn't valid: %s", name, e)
            if st.valid is None:
                st.valid = self._kept(st, name)
            return text
        st.problems = []
        if st.valid is None or st.valid.text != loaded.text:
            st.valid = loaded
        if st.path.parent != SHIPPED:
            keep = self.version(name)
            if not keep.is_file() or _read(keep) != text:
                write_text(keep, text)
        return text

    def _kept(self, st: State, name: str) -> Loaded | None:
        """The last valid version from an earlier run, or else the shipped one."""
        for path in (self.version(name), SHIPPED / f"{name}.json"):
            try:
                return read(_read(path), name)
            except (OSError, MapError):
                continue
        return None

    # --------------------------------------------------------------- what the user asks for
    def _write(self, name: str, text: str):
        write_text(_root / f"{name}.json", text)
        write_text(_root / SCHEMA, schema())

    def free(self, title: str) -> str:
        """A name for a new map that no map and no landscape has."""
        stem = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "map"
        folders = {p.name for p in (_root / "landscapes").glob("*")}
        taken, name, n = set(self.names()) | folders, stem, 2
        while name in taken:
            name, n = f"{stem}_{n}", n + 1
        return name

    def users(self, landscape: str) -> list[str]:
        """The maps with this landscape."""
        worlds = ((n, self._try(n)) for n in self.names() if n not in self._extra)
        return [n for n, v in worlds if v and v.world.landscape == landscape]

    def create(self, title: str, like: str | None = None, landscape: str | None = None) -> str:
        """A new map, or a copy of another one's last valid version. ``landscape``: a new one that
        is there already; the map gets its name."""
        title = title.strip()[:60] or "My map"
        with self._lock:
            text = NEW
            if like is not None:
                valid = self.state(like).valid
                if valid is None:
                    raise ValueError("this map was never valid, so it can't be copied")
                text = valid.text
            elif landscape is not None:
                text = SWISS.replace("NAME", landscape)
            quoted = json.dumps(title, ensure_ascii=False)
            entry = re.compile(r'("title"\s*:\s*)"(?:[^"\\]|\\.)*"')
            text = entry.sub(lambda m: m[1] + quoted, text, count=1)
            name = landscape or self.free(title)
            for which in ("", "opened", "replaced"):
                self.version(name, which).unlink(missing_ok=True)
            self._write(name, text)
            return name

    def change(self, name: str, values: dict, seen: str | None = None) -> State:
        """Writes other values for some keys, for example the gates, into the user's file, if the
        result is valid. ``seen``: the revision these changes were made on."""
        with self._lock:
            if not self.is_own(name):
                raise ValueError("this map comes with the program: open it for editing first")
            st = self.state(name)
            if st.problems or st.valid is None:
                raise ValueError("the file has errors: correct them first")
            if seen is not None and seen != st.valid.world.revision:
                raise ValueError("the file has changed in the meantime: please try again")
            text = changed(st.text.removeprefix("\ufeff"), values)
            try:
                read(text, name)
            except MapError as e:
                raise ValueError("; ".join(p.text for p in e.problems[:3])) from None
            if text != st.text:
                write_text(self.path(name), text)
            return self.state(name)

    # A still picture for the start window, drawn by the viewer, next to the map's file.
    @staticmethod
    def picture(name: str) -> Path:
        if not NAME.fullmatch(name):
            raise KeyError(name)
        return _root / f"{name}.jpg"

    def pictured(self, name: str) -> Path | None:
        """The picture, unless the map or its landscape is newer."""
        picture, newest = self.picture(name), self.path(name).stat().st_mtime_ns
        if not picture.is_file():
            return None
        st = self.state(name)
        if st.land:
            newest = max(newest, st.land[0])
        return picture if picture.stat().st_mtime_ns >= newest else None

    def open(self, name: str) -> State:
        """Begin to edit: a shipped map gets a file of yours; how it is now is kept."""
        with self._lock:
            if not self.is_own(name):
                self._write(name, _read(self.path(name)))
            elif not (_root / SCHEMA).is_file() or _read(_root / SCHEMA) != schema():
                write_text(_root / SCHEMA, schema())
            st = self.state(name)
            if st.valid is not None:
                write_text(self.version(name, "opened"), st.valid.text)
            return st

    def revert(self, name: str, to: Literal["valid", "opened"]) -> State:
        """Write a kept version over the file. What was in the file is kept, too."""
        with self._lock:
            if not self.is_own(name):
                raise ValueError("this map has no file of yours")
            kept = self.version(name, "" if to == "valid" else "opened")
            if not kept.is_file():
                raise ValueError("there is no such version")
            text, now = _read(kept), _read(self.path(name))
            if text != now:
                write_text(self.version(name, "replaced"), now)
                self._write(name, text)
            return self.state(name)

    def remove(self, name: str, landscape: bool = False):
        """Take your file away; a shipped map is as delivered again. ``landscape``: its landscape,
        too, if no other map uses it."""
        with self._lock:
            path = self.path(name)
            if path.parent == SHIPPED:
                raise ValueError("this map comes with the program")
            valid = self.state(name).valid
            land = valid.world.landscape if valid else None
            if landscape and land and self.users(land) == [name]:
                shutil.rmtree(_root / "landscapes" / land)
            self.picture(name).unlink(missing_ok=True)
            gone = self.version(name, "deleted")
            gone.parent.mkdir(parents=True, exist_ok=True)
            path.replace(gone)
            for which in ("", "opened"):
                self.version(name, which).unlink(missing_ok=True)
            self._states.pop(path.absolute(), None)


def _stamp(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")


WORLDS = Maps()
