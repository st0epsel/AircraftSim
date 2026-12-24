"""Sample vehicles. Each entry: builder (-> Vehicle pytree), viewer visual, spawn settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AircraftEntry:
    name: str
    title: str
    kind: str  # "fixed_wing" | "multirotor"
    build: Callable
    visual: dict
    cruise_speed: float = 25.0  # m/s, fixed-wing air spawn
    spawn_altitude: float = 150.0  # m AGL
    physics_hz: float = 240.0
    spawns: tuple = ("air", "runway")
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _registry() -> dict[str, AircraftEntry]:
    from . import aerosonde

    reg = {
        "aerosonde": AircraftEntry(
            "aerosonde",
            "Aerosonde UAV (Beard & McLain)",
            "fixed_wing",
            aerosonde.build,
            aerosonde.VISUAL,
            cruise_speed=25.0,
            spawn_altitude=150.0,
        ),
    }
    try:
        from . import quad_x250

        reg["quad_x250"] = AircraftEntry(
            "quad_x250",
            "250-class quadrotor (Acro / Angle)",
            "multirotor",
            quad_x250.build,
            quad_x250.VISUAL,
            spawn_altitude=10.0,
            physics_hz=480.0,
            spawns=("air", "ground"),
        )
    except ImportError:  # pragma: no cover - optional during development
        pass
    try:
        from . import c172p

        reg["c172p"] = AircraftEntry(
            "c172p",
            "Cessna 172P (JSBSim aero tables)",
            "fixed_wing",
            c172p.build,
            c172p.VISUAL,
            cruise_speed=50.0,
            spawn_altitude=300.0,
        )
    except ImportError:  # pragma: no cover
        pass
    try:
        from . import rc_trainer

        reg["rc_trainer"] = AircraftEntry(
            "rc_trainer",
            "RC trainer, 1.5 m (AeroSandbox tables)",
            "fixed_wing",
            rc_trainer.build,
            rc_trainer.VISUAL,
            cruise_speed=14.0,
            spawn_altitude=60.0,
        )
    except ImportError:  # pragma: no cover
        pass
    return reg


REGISTRY = _registry()
