"""Wire protocol between simulator sources and the browser viewer (JSON over WebSocket).

Every source (live FDM, JSBSim, replay, RL rollouts written to logs) produces
``StateFrame`` dicts; the browser sends ``ControlFrame`` dicts. Positions are
NED metres relative to the local origin, quaternions [w, x, y, z] body -> NED.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class StateFrame(BaseModel):
    t: float
    vid: str = "0"
    pos: list[float]  # NED [m]
    quat: list[float]  # [w, x, y, z]
    omega: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    vel_ned: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    airspeed: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    altitude: float = 0.0
    height_agl: float = 0.0
    euler: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    controls: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class ControlFrame(BaseModel):
    sticks: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0]
    )  # roll, pitch, yaw, thr
    mode: float = 0.0
    trim: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    aux: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 1.0, 0.0]
    )  # brake, flaps, arm, transition to wing flight, up to six free ones
    code: bool = True  # may the user's flight code fly, if there is some
    seq: int = 0


class VehicleInfo(BaseModel):
    name: str
    kind: str
    hovers: bool = False
    glides: bool = True
    title: str
    visual: dict[str, Any]
    spawns: list[str] = Field(default_factory=lambda: ["air", "runway"])


def _num(x) -> float:
    return float(np.asarray(x))


def _vec(x) -> list[float]:
    return [float(v) for v in np.asarray(x).ravel()]


def frame_from_outputs(
    t, rb, out: dict, controls: dict | None = None, vid: str = "0", extra=None
) -> dict:
    """Build a StateFrame dict from a core ``RigidBodyState`` + outputs dict (NumPy-converted)."""
    return {
        "t": _num(t),
        "vid": vid,
        "pos": _vec(rb.pos),
        "quat": _vec(rb.quat),
        "omega": _vec(rb.omega),
        "vel_ned": _vec(out["vel_ned"]),
        "airspeed": _num(out["airspeed"]),
        "alpha": _num(out["alpha"]),
        "beta": _num(out["beta"]),
        "altitude": _num(out["altitude"]),
        "height_agl": _num(out["height_agl"]),
        "euler": _vec(out["euler"]),
        "controls": controls or {},
        "extra": extra or {},
    }
