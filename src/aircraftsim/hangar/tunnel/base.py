"""What the wind tunnel needs from a flow solver. Sweep, fit and editor only know this file.

A solver gets a ``Shape`` once (``prepare``, may take minutes: the mesh) and then any number of
``Flow`` conditions on it (``run``). It returns body-axis force and moment; the conversion to
coefficients is done here, the same for every solver."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .picture import Picture

RHO, NU = 1.225, 1.46e-5  # air at 15 degrees C, sea level


def nothing() -> np.ndarray:
    """No triangles."""
    return np.zeros((0, 3, 3))


class SolverError(ValueError):
    """The solver can't do this; the message is for the user."""


@dataclass(frozen=True)
class Flow:
    speed: float  # [m/s]
    alpha: float  # [deg]
    beta: float = 0.0  # [deg] wind from the right is positive

    @property
    def motion(self) -> np.ndarray:
        """Unit vector of the aircraft's motion through the air, body axes."""
        a, b = np.radians([self.alpha, self.beta])
        return np.array([np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)])


@dataclass(frozen=True, eq=False)
class Shape:
    """Closed bodies as triangles in editor axes (x forward, y right, z down, metres).

    ``half``: the shape and all flows on it are symmetric about y = 0, so computing y > 0 is
    enough. The solver returns the values of the whole aircraft all the same."""

    key: str  # names the folder of this shape
    triangles: np.ndarray  # (n, 3, 3)
    half: bool
    area: float  # reference values
    span: float
    chord: float
    point: tuple[float, float, float]  # moments are about this point
    edges: tuple = ()  # (n, 3) the leading edges
    ends: np.ndarray = field(default_factory=nothing)  # triangles at the ends of control surfaces
    gap: float = 0.0  # [mm] beside them
    ahead: tuple = (1.0, 0.0, 0.0)  # the usual direction of flight, for refining the mesh
    around: bool = False  # without a wing: the wind comes from every side in turn


@dataclass(frozen=True)
class Start:
    """An earlier point whose flow a new one starts from. The solver was told to ``keep`` it."""

    folder: Path  # of its shape
    name: str
    flow: Flow  # what it was computed for
    half: bool


@dataclass
class Result:
    force: np.ndarray  # (3,) [N] body axes, whole aircraft
    moment: np.ndarray  # (3,) [N m] about ``Shape.point``
    settled: bool = True  # False: the flow kept changing, the values are averages
    spread: float = 0.0  # how much the lift still moved, as a coefficient
    iterations: int = 0
    seconds: float = 0.0
    picture: Picture | None = None  # what the flow looks like, if the solver can tell
    notes: dict = field(default_factory=dict)


# progress(share of the current step, what is going on). A solver that iterates can add
# ``history``: (n, 7) iteration, force and moment (as in ``Result``) up to now, and
# ``picture``: a new ``Picture`` of the unfinished flow, and ``residuals``: name of the equation ->
# its error at every iteration.
Progress = Callable[..., None]


class Solver(Protocol):
    name: str

    def prepare(self, shape: Shape, folder: Path, progress: Progress) -> dict:
        """Get ready for a shape, or find out that this was done before. Returns facts about the
        mesh for the record. Raises ``SolverError``."""

    def run(self, shape: Shape, folder: Path, flow: Flow, progress: Progress,
            start: Start | None = None, lane: int = 0) -> Result:  # fmt: skip
        """Compute one point, from rest or from the flow of an earlier one. Points in different
        lanes may run at the same time, also on the same shape."""

    def keep(self, folder: Path, name: str | None, only: set[str], lane: int = 0):
        """Keep the flow of the point just computed in this lane under a name, and of the others
        kept before only those named."""

    def kept(self, folder: Path) -> set[str]:
        """Names of the flows that can be started from."""

    def ready(self, shape: Shape, folder: Path) -> bool:
        """Is this shape prepared already?"""


def lift_and_drag(history: np.ndarray, shape: Shape, flow: Flow) -> tuple[np.ndarray, np.ndarray]:
    """CL and CD over the iterations of a ``history``."""
    f = history[:, 1:4] / (0.5 * RHO * flow.speed**2 * shape.area)
    s, c = np.sin(np.radians(flow.alpha)), np.cos(np.radians(flow.alpha))
    return f[:, 0] * s - f[:, 2] * c, -(f[:, 0] * c + f[:, 2] * s)


def coefficients(r: Result, shape: Shape, flow: Flow) -> list[float]:
    """[CD, CY, CL, Cl, Cm, Cn]: lift and drag in stability axes, the rest in body axes."""
    q = 0.5 * RHO * flow.speed**2 * shape.area
    a = np.radians(flow.alpha)
    x, y, z = np.asarray(r.force) / q
    roll, pitch, yaw = np.asarray(r.moment) / q
    out = [
        -(x * np.cos(a) + z * np.sin(a)), y, x * np.sin(a) - z * np.cos(a),
        roll / shape.span, pitch / shape.chord, yaw / shape.span,
    ]  # fmt: skip
    if shape.half:
        out[1] = out[3] = out[5] = 0.0
    return [round(float(v), 6) for v in out]


__all__ = [
    "NU", "RHO", "Flow", "Progress", "Result", "Shape", "Solver", "SolverError", "Start", "asdict",
    "coefficients", "lift_and_drag",
]  # fmt: skip
