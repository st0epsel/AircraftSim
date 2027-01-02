"""What a world is: obstacles, race courses, decoration and the RC pilot's place (game layer,
outside the differentiable core, which only knows the ground). The worlds themselves are
files, read by ``maps.py``.

All coordinates are NED metres from the local origin; the runway starts there and points
north. See docs/concepts/worlds.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import cached_property

from .gates import Gate
from .obstacles import Box, Cylinder
from .race import course_id, course_line, flown, is_course
from .solid import Land, land

MIN_FLOOR_DISTANCE = 3.0  # [m] from the start gate to the start on the floor behind it


@dataclass(frozen=True)
class Flag:
    """A hanging flag (decoration only, no obstacle)."""

    top: tuple[float, float, float]  # NED of the upper corner at the pole [m]
    size: float  # square side [m]
    heading: float  # direction from the pole to the free end [rad]
    design: str = "ch"


@dataclass(frozen=True)
class Patch:
    """A piece of flat ground of another kind (appearance only)."""

    ground: str  # as ``World.ground``
    outline: tuple[tuple[float, float], ...]  # north, east [m]


@dataclass(frozen=True)
class World:
    name: str
    title: str
    description: str
    obstacles: tuple[Box | Cylinder, ...] = ()
    gates: tuple[Gate, ...] = ()  # a course: start gate, gates in order, finish gate
    laps: int = 0  # > 0: a closed course without a finish gate, flown this many times
    flags: tuple[Flag, ...] = ()
    suits: tuple[str, ...] = ()  # aircraft the course is made for (registry names)
    ground: str = "grass"  # appearance: "grass" | "sand" | "concrete" | "water"
    patches: tuple[Patch, ...] = ()  # a beach, a river
    landscape: str | None = None  # a real one from maps/landscapes/, in place of ground and trees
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
    revision: str = ""  # fingerprint of the file it comes from

    @cached_property
    def course(self) -> str | None:
        """Fingerprint of the course, None if the world has none."""
        return course_id(self.gates, self.laps) if is_course(self.gates, self.laps) else None

    @cached_property
    def start(self) -> tuple[tuple[float, float, float], float] | None:
        """Position and heading of an aircraft placed in the start gate."""
        return (self.gates[0].center, self.gates[0].heading) if self.course else None

    @property
    def land(self) -> Land | None:
        """The solid side of its landscape, None on flat ground."""
        return land(self.landscape)

    @property
    def floor_start(self) -> tuple[tuple[float, float, float], float] | None:
        """Place on the ground behind the start gate and heading, for aircraft that take off
        vertically. As far back as the gate is high, so the way up to it rises by 45 degrees.
        In a landscape a level place near there, None if there isn't any."""
        if self.start is None:
            return None
        (n, e, d), heading = self.start
        if (land := self.land) is not None:
            return land.floor(n, e, heading, -d)
        back = max(MIN_FLOOR_DISTANCE, -d)
        return (n - back * math.cos(heading), e - back * math.sin(heading), 0.0), heading

    @property
    def loop(self) -> tuple[Gate, ...]:
        """The gates in the order they are flown through, on a closed course for one lap."""
        return flown(self.gates, min(self.laps, 1))

    def shapes(self) -> tuple[Box | Cylinder, ...]:
        """Everything that can be hit: obstacles and gate frames."""
        return self.obstacles + tuple(b for g in self.gates for b in g.bar_boxes())

    @cached_property
    def _dict(self) -> dict:
        line = []
        if self.course:
            step = min(3.0, 0.25 * self.gates[0].width)
            line = course_line(self.loop, step).round(2).tolist()
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "obstacles": [o.as_dict() for o in self.obstacles],
            "gates": [g.as_dict() for g in self.gates],
            "flags": [asdict(f) for f in self.flags],
            "course": self.course,
            "laps": self.laps,
            "line": line,
            "suits": self.suits,
            "ground": self.ground,
            "landscape": self.landscape,
            "patches": [asdict(p) for p in self.patches],
            "runway": self.runway,
            "trees": self.trees,
            "pilot_pos": self.pilot_pos,
            "view": self.view,
            "clear": self.clear,
            "revision": self.revision,
        }

    def as_dict(self) -> dict:
        return dict(self._dict)


def make_course(rows, width: float, height: float, closed=False) -> tuple[Gate, ...]:
    """Gates from rows ``(north, east, altitude, heading in degrees)``. ``closed``: a loop, for
    laps, without a finish gate."""
    last = len(rows) - 1
    end = f"gate {last}" if closed else "finish"
    names = ["start", *(f"gate {i}" for i in range(1, last)), end]
    return tuple(
        Gate(name, (n, e, -alt), math.radians(hdg), width, height, role=role)
        for name, (n, e, alt, hdg), role in zip(
            names, rows, ["start", *["gate"] * (last - 1), end.split()[0]], strict=True
        )
    )


DEFAULT_WORLD = "flat"
