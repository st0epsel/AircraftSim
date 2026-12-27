"""Sample vehicles. Each entry: builder (-> Vehicle pytree), viewer visual, spawn settings,
crash limits and fly-through gates (game logic, ``sim/crash.py``, ``sim/gates.py``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..sim.crash import CrashLimits
from ..sim.gates import Gate, gate_ahead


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
    spawns: tuple = ("air", "runway")  # "air" | "runway" / "ground" | "launch"
    crash: CrashLimits | None = None
    launch_speed: float = 0.0  # m/s, "launch" spawn (hand launch: trimmed at this speed...)
    launch_height: float = 1.8  # m AGL (...and this height)
    gates: tuple[Gate, ...] = ()  # fly-through gates (display + events only, for now)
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
            crash=aerosonde.CRASH,
            gates=(gate_ahead(300.0, 150.0, 16.0, 10.0),),
        ),
    }
    try:
        from . import quad_x250

        quad = dict(
            kind="multirotor",
            visual=quad_x250.VISUAL,
            spawn_altitude=10.0,
            physics_hz=480.0,
            spawns=("air", "ground"),
            crash=quad_x250.CRASH,
            gates=(gate_ahead(25.0, 10.0, 3.0, 2.0),),
        )
        reg["quad_x250"] = AircraftEntry(
            "quad_x250", "250-class quadrotor (Acro / Angle switch)", build=quad_x250.build, **quad
        )
        reg["quad_x250_acro"] = AircraftEntry(
            "quad_x250_acro",
            "250-class quadrotor, Acro only",
            build=lambda: quad_x250.build(mode_lock=0.0, name="quad_x250_acro"),
            **quad,
        )
        reg["quad_x250_angle"] = AircraftEntry(
            "quad_x250_angle",
            "250-class quadrotor, Angle (self-level) only",
            build=lambda: quad_x250.build(mode_lock=1.0, name="quad_x250_angle"),
            **quad,
        )
    except ImportError:  # pragma: no cover - optional during development
        pass
    try:
        from . import flying_wing

        reg["flying_wing"] = AircraftEntry(
            "flying_wing",
            "Flying wing 1.24 m, elevons, pusher (CFD + VLM)",
            "fixed_wing",
            flying_wing.build,
            flying_wing.VISUAL,
            cruise_speed=14.0,
            spawn_altitude=60.0,
            spawns=("air", "launch", "ground"),
            crash=flying_wing.CRASH,
            launch_speed=11.0,
            launch_height=1.8,
            gates=(gate_ahead(150.0, 60.0, 8.0, 5.0),),
        )
    except ImportError:  # pragma: no cover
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
            crash=c172p.CRASH,
            gates=(gate_ahead(600.0, 300.0, 40.0, 25.0),),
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
