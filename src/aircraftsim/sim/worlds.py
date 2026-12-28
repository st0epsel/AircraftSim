"""Worlds: obstacles, race courses, decoration and the RC pilot's place (game layer, outside
the differentiable core, which only knows the flat ground).

All coordinates are NED metres from the local origin; the runway starts there and points
north. See docs/concepts/worlds.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from .gates import Gate
from .obstacles import Box, Cylinder
from .race import course_id, course_line, curvature, is_course


@dataclass(frozen=True)
class Flag:
    """A hanging flag (decoration only, no obstacle)."""

    top: tuple[float, float, float]  # NED of the upper corner at the pole [m]
    size: float  # square side [m]
    heading: float  # direction from the pole to the free end [rad]
    design: str = "ch"


@dataclass(frozen=True)
class World:
    name: str
    title: str
    description: str
    obstacles: tuple[Box | Cylinder, ...] = ()
    gates: tuple[Gate, ...] = ()  # a course: start gate, gates in order, finish gate
    flags: tuple[Flag, ...] = ()
    suits: tuple[str, ...] = ()  # aircraft the course is made for (registry names)
    ground: str = "grass"  # appearance: "grass" | "sand" | "concrete"
    runway: bool = True  # appearance: 800 x 30 m runway from the origin to the north
    trees: bool = True
    pilot_pos: tuple[float, float, float] = (60.0, -40.0, -1.7)  # the RC pilot's eyes
    # Camera position and target of the map picture.
    view: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (22.0, 20.0, -5.0),
        (58.0, 26.0, -3.4),
    )
    # North min / max, east min / max kept free of trees.
    clear: tuple[float, float, float, float] = (-150.0, 900.0, -80.0, 360.0)

    @cached_property
    def course(self) -> str | None:
        """Fingerprint of the course, None if the world has none."""
        return course_id(self.gates) if is_course(self.gates) else None

    @cached_property
    def start(self) -> tuple[tuple[float, float, float], float] | None:
        """Position and heading of an aircraft placed in the start gate."""
        return (self.gates[0].center, self.gates[0].heading) if self.course else None

    def shapes(self) -> tuple[Box | Cylinder, ...]:
        """Everything that can be hit: obstacles and gate frames."""
        return self.obstacles + tuple(b for g in self.gates for b in g.bar_boxes())

    @cached_property
    def _dict(self) -> dict:
        line = []
        if self.course:
            step = min(3.0, 0.25 * self.gates[0].width)
            line = course_line(self.gates, step).round(2).tolist()
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "obstacles": [o.as_dict() for o in self.obstacles],
            "gates": [g.as_dict() for g in self.gates],
            "flags": [asdict(f) for f in self.flags],
            "course": self.course,
            "line": line,
            "suits": self.suits,
            "ground": self.ground,
            "runway": self.runway,
            "trees": self.trees,
            "pilot_pos": self.pilot_pos,
            "view": self.view,
            "clear": self.clear,
        }

    def as_dict(self) -> dict:
        return dict(self._dict)


def make_course(rows, width: float, height: float) -> tuple[Gate, ...]:
    """Gates from rows ``(north, east, altitude, heading in degrees)``."""
    last = len(rows) - 1
    names = ["start", *(f"gate {i}" for i in range(1, last)), "finish"]
    return tuple(
        Gate(name, (n, e, -alt), math.radians(hdg), width, height, role=role)
        for name, (n, e, alt, hdg), role in zip(
            names, rows, ["start", *["gate"] * (last - 1), "finish"], strict=True
        )
    )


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


def building(north: float, east: float, along=6.0, across=4.0, height=3.0, t=0.2):
    """One room (north-south by east-west size), centred at (north, east). The door and one
    window face west (the runway), a second window faces south (the runway start)."""
    door = (3.9, 0.9, 0.0, 2.1)  # start along the wall, width, sill, head
    window = (1.0, 1.2, 1.0, 2.0)
    boxes = []

    def add(pieces, place):
        for a, b, z0, z1 in pieces:
            (n, e), (dn, de) = place(0.5 * (a + b), b - a)
            center = (n, e, -0.5 * (z0 + z1))
            boxes.append(Box("building wall", center, (dn, de, z1 - z0)))

    n0, e0 = north - along / 2, east - across / 2  # south-west corner
    west, inner = _wall(along, height, [door, window]), across - 2 * t
    add(west, lambda m, w: ((n0 + m, e0 + t / 2), (w, t)))
    add(_wall(along, height), lambda m, w: ((n0 + m, e0 + across - t / 2), (w, t)))
    south = _wall(inner, height, [((inner - 1.2) / 2, *window[1:])])
    add(south, lambda m, w: ((n0 + t / 2, e0 + t + m), (t, w)))
    add(_wall(inner, height), lambda m, w: ((n0 + along - t / 2, e0 + t + m), (t, w)))
    roof = (along + 0.4, across + 0.4, 0.2)
    boxes.append(Box("building roof", (north, east, -height - 0.1), roof, kind="roof"))
    return tuple(boxes)


POLE = Cylinder("flagpole", (50.0, 21.0, 0.0), r=0.05, height=8.0)
SCENERY = dict(
    obstacles=(*building(60.0, 32.0), POLE),
    # Turned so that both the runway start and the RC pilot see its face.
    flags=(Flag((50.0, 21.0, -7.8), 2.0, math.radians(150.0)),),
)

# ------------------------------------------------------------------ gate course
# Provisional positions for medium RC aircraft: a clockwise loop beside the runway.
LOOP = make_course(
    [(60, 0, 40, 0), (250, 0, 40, 0), (400, 140, 35, 90), (260, 280, 30, 180), (110, 140, 35, 270),
     (110, 40, 35, 270)],
    8.0,
    5.0,
)  # fmt: skip


# ----------------------------------------------------------------------- canyon
CANYON = make_course(
    [(0, 0, 18, 0), (130, 25, 12, 30), (225, 130, 22, 70), (215, 265, 10, 110), (225, 400, 18, 60),
     (345, 470, 26, 0), (470, 420, 12, 320), (560, 330, 20, 330), (690, 300, 24, 0)],
    9.0,
    6.0,
)  # fmt: skip


def _canyon_walls(gates, half=19.0, thick=16.0, step=17.0):
    """Rock walls on both sides of the course line, extended straight at both ends."""
    line = course_line(gates, step=1.0)
    head = line[0] + np.outer(np.arange(-60, 0), line[1] - line[0])
    tail = line[-1] + np.outer(np.arange(1, 90), line[-1] - line[-2])
    line = np.concatenate([head, line, tail])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))])
    k = curvature(line)
    d = np.gradient(line[:, :2], axis=0)
    rng, boxes = np.random.default_rng(3), []
    for si in np.arange(0.0, s[-1], step):
        i = int(np.searchsorted(s, si))
        yaw = math.atan2(d[i, 1], d[i, 0])
        for side in (-1, 1):
            off = half + thick / 2 + rng.uniform(0.0, 3.0)
            # The outside of a bend is longer than the line, the inside shorter.
            length = step * max(0.35, 1 - side * k[i] * (off + thick / 2)) + 5.0
            h = rng.uniform(34.0, 58.0)
            n = line[i, 0] - side * off * math.sin(yaw)
            e = line[i, 1] + side * off * math.cos(yaw)
            size = (float(length), thick, float(h))
            boxes.append(Box("rock wall", (float(n), float(e), -h / 2), size, yaw, kind="rock"))
    return tuple(boxes)


def _across(gate_a: Gate, gate_b: Gate, f: float, right=0.0):
    """Position and heading on the course line between two gates, moved to the right."""
    line = course_line((gate_a, gate_b), step=1.0)
    i = min(int(f * (len(line) - 1)), len(line) - 2)
    yaw = math.atan2(line[i + 1, 1] - line[i, 1], line[i + 1, 0] - line[i, 0])
    n, e = line[i, 0] - right * math.sin(yaw), line[i, 1] + right * math.cos(yaw)
    return float(n), float(e), yaw


def _arch(a, b, f, bottom, height=8.0, width=9.0):
    """A rock bridge across the canyon, to fly under."""
    n, e, yaw = _across(a, b, f)
    size = (width, 42.0, height)
    return Box("rock bridge", (n, e, -bottom - height / 2), size, yaw, kind="rock")


def _needle(a, b, f, right, height):
    """A rock needle standing beside the line."""
    n, e, _ = _across(a, b, f, right)
    return Cylinder("rock needle", (n, e, 0.0), r=2.6, height=height, kind="rock")


# ------------------------------------------------------------------------- city
CITY = make_course(
    [(0, 0, 20, 0), (100, 0, 14, 0), (150, 50, 24, 90), (150, 150, 34, 90), (200, 200, 22, 0),
     (300, 200, 14, 0), (350, 250, 26, 90), (300, 300, 34, 180), (200, 300, 22, 180),
     (150, 250, 16, 270)],
    9.0,
    6.0,
)  # fmt: skip


def _city(blocks_n=range(-1, 5), blocks_e=range(-2, 5)):
    """Blocks of towers, 100 m apart, with 40 m wide streets. The origin lies in the middle of
    an avenue. A sky bridge crosses the course and the finish is under an open arch."""
    rng, boxes = np.random.default_rng(11), []
    for i in blocks_n:
        for j in blocks_e:
            n, e = 100.0 * i, 50.0 + 100.0 * j
            if rng.random() < 0.3:  # four small houses instead of one tower
                for dn in (-15.5, 15.5):
                    for de in (-15.5, 15.5):
                        h = round(rng.uniform(12, 30), 1)
                        center = (n + dn, e + de, -h / 2)
                        boxes.append(Box("house", center, (27.0, 27.0, h), kind="house"))
                continue
            h, side = round(rng.uniform(40, 120), 1), round(rng.uniform(46, 60), 1)
            boxes.append(Box("tower", (n, e, -h / 2), (side, side, h), kind="tower"))
    boxes.append(Box("sky bridge", (250.0, 200.0, -34.0), (7.0, 42.0, 6.0), kind="bridge"))
    for side in (-1, 1):  # the arch over the street behind the finish
        boxes.append(Box("arch", (150.0 + 15 * side, 232, -20), (8, 14, 40), kind="arch"))
    boxes.append(Box("arch", (150.0, 232.0, -44.0), (38.0, 14.0, 8.0), kind="arch"))
    return tuple(boxes)


# -------------------------------------------------------------------- warehouse
HALL = make_course(
    [(0, 0, 1.5, 0), (18, 0, 2.2, 0), (43, 5, 3.4, 90), (22, 10, 1.4, 180), (1, 15, 3.0, 90),
     (22, 20, 1.6, 0), (43, 25, 4.0, 90), (12, 30, 1.8, 180)],
    2.4,
    1.8,
)  # fmt: skip


def _hall():
    """An open-roofed warehouse, 60 x 46 m, with rows of shelves, pillars and roof beams."""
    n0, n1, e0, e1, h, t = -8.0, 52.0, -8.0, 38.0, 8.0, 0.3
    nm, em = (n0 + n1) / 2, (e0 + e1) / 2
    walls = [
        Box("hall wall", (n0 - t / 2, em, -h / 2), (t, e1 - e0 + 2 * t, h)),
        Box("hall wall", (n1 + t / 2, em, -h / 2), (t, e1 - e0 + 2 * t, h)),
        Box("hall wall", (nm, e0 - t / 2, -h / 2), (n1 - n0, t, h)),
        Box("hall wall", (nm, e1 + t / 2, -h / 2), (n1 - n0, t, h)),
    ]
    beams = [Box("beam", (n, em, -h - 0.25), (0.4, e1 - e0, 0.5), kind="beam") for n in
             (4.0, 16.0, 28.0, 40.0)]  # fmt: skip
    shelves = [Box("shelf", (22.0, e, -2.0), (26.0, 1.3, 4.0), kind="shelf") for e in
               (5.0, 15.0, 25.0)]  # fmt: skip
    pillars = [Cylinder("pillar", (n, e, 0.0), r=0.25, height=h, kind="pillar")
               for n in (4.0, 40.0) for e in (5.0, 15.0, 25.0)]  # fmt: skip
    return (*walls, *beams, *shelves, *pillars)


# --------------------------------------------------------------------- air race
AIR_RACE = make_course(
    [(0, 0, 100, 0), (900, 0, 70, 0), (1400, 500, 95, 90), (900, 1000, 70, 180),
     (250, 1100, 90, 180), (-250, 600, 75, 270), (-250, 0, 95, 270)],
    45.0,
    28.0,
)  # fmt: skip


def _pylons():
    """Pairs of tall pylons beside the line, half way between the gates."""
    out = []
    for a, b in zip(AIR_RACE[:-1], AIR_RACE[1:], strict=True):
        for right in (-55.0, 55.0):
            n, e, _ = _across(a, b, 0.5, right)
            out.append(Cylinder("pylon", (n, e, 0.0), r=3.0, height=130.0, kind="pylon"))
    return tuple(out)


SMALL_WINGS = ("flying_wing", "aerosonde")
QUADS = ("quad_x250", "quad_x250_acro", "quad_x250_angle")

WORLDS: dict[str, World] = {
    w.name: w
    for w in (
        World(
            "flat",
            "Flat field",
            "Grass field with a runway. A small building and a flagpole show the scale. No race.",
            **SCENERY,
        ),
        World(
            "gates",
            "Gate course",
            "The flat field with a wide loop of gates. A good place to learn.",
            gates=LOOP,
            suits=(*SMALL_WINGS, *QUADS),
            view=((228.0, -7.0, -46.0), (266.0, 6.0, -37.0)),
            **SCENERY,
        ),
        World(
            "canyon",
            "Canyon",
            "A winding gorge with rock bridges to duck under and needles to dodge.",
            gates=CANYON,
            obstacles=(
                *_canyon_walls(CANYON),
                _arch(CANYON[1], CANYON[2], 0.5, 27.0),
                _arch(CANYON[4], CANYON[5], 0.55, 32.0),
                _arch(CANYON[6], CANYON[7], 0.5, 26.0, width=14.0),
                _needle(CANYON[2], CANYON[3], 0.5, 9.0, 34.0),
                _needle(CANYON[3], CANYON[4], 0.45, -9.0, 30.0),
                _needle(CANYON[5], CANYON[6], 0.5, 8.5, 36.0),
                _needle(CANYON[7], CANYON[8], 0.5, -8.5, 40.0),
            ),
            suits=(*SMALL_WINGS, *QUADS),
            ground="sand",
            runway=False,
            trees=False,
            pilot_pos=(40.0, -10.0, -1.7),
            view=((95.0, 6.0, -26.0), (180.0, 72.0, -13.0)),
        ),
        World(
            "city",
            "City",
            "Race through the streets: tight corners between towers, a sky bridge, and the finish "
            "in front of an arch.",
            gates=CITY,
            obstacles=_city(),
            suits=(*SMALL_WINGS, *QUADS),
            ground="concrete",
            runway=False,
            trees=False,
            pilot_pos=(40.0, -16.0, -1.7),
            view=((60.0, -9.0, -26.0), (150.0, 14.0, -22.0)),
        ),
        World(
            "hall",
            "Warehouse",
            "Indoor slalom for small quads, up and down between the shelves.",
            gates=HALL,
            obstacles=_hall(),
            suits=QUADS,
            ground="concrete",
            runway=False,
            trees=False,
            pilot_pos=(-6.0, -5.0, -1.7),
            view=((-7.0, -6.5, -7.0), (24.0, 13.0, -1.0)),
        ),
        World(
            "airrace",
            "Air race",
            "A fast, wide circuit between tall pylons with gates big enough for the Cessna.",
            gates=AIR_RACE,
            obstacles=_pylons(),
            suits=("c172p", "jsbsim_c172p", "aerosonde"),
            view=((800.0, -45.0, -112.0), (950.0, 25.0, -76.0)),
            clear=(-150.0, 900.0, -80.0, 80.0),
        ),
    )
}
DEFAULT_WORLD = "flat"
