"""Source interface: anything that can produce StateFrames for the live viewer."""

from __future__ import annotations

from typing import Protocol

from ..viz.protocol import ControlFrame, VehicleInfo


class SimSource(Protocol):
    info: VehicleInfo

    def reset(self, spawn: str = "air", start=None) -> dict:
        """Reset to a spawn condition; returns the first StateFrame dict. The spawn ``"gate"``
        is the air spawn moved to ``start = (NED position, heading)`` (a start gate)."""

    def step(self, control: ControlFrame, frame_dt: float) -> dict:
        """Advance by ``frame_dt`` seconds of simulated time under ``control``."""

    def warmup(self) -> None:
        """Compile / prepare (called once before real-time stepping)."""
