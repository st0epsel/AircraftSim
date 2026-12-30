"""All aircraft. Each entry: builder (-> Vehicle pytree), viewer visual, spawn settings, crash
limits (game logic, ``sim/crash.py``) and a description for the viewer's start screen.

Every aircraft that flies is in the editor's format, on the one model ``Airframe``: those in
``aircraft/shipped`` and those in the user's hangar. ``REGISTRY`` has five of them written in
Python as well. They are references for tests and for ``tools/make_editable.py``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

from ..sim.crash import CrashLimits


@dataclass(frozen=True, eq=False)  # hashed by identity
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
    trim_speed: float = 0.0  # m/s, at which centred sticks fly level and a flight begins; 0: cruise
    description: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def hovers(self) -> bool:
        """It can take off and hover on its motors."""
        return self.extra.get("hovers", self.kind == "multirotor")

    @property
    def glides(self) -> bool:
        """It has a wing to fly on."""
        return self.extra.get("glides", self.kind != "multirotor")


def suits(e: AircraftEntry) -> str:
    """The type that fits what it can do; which one it is shown as is up to the user."""
    return ("hybrid" if e.glides else "drone") if e.hovers else "fixed_wing"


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
            description="Long-endurance survey drone with a slender wing and a tricycle gear. "
            "Steady and efficient; lands fast for its size.",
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
        )
        reg["quad_x250"] = AircraftEntry(
            "quad_x250",
            "250-class quadrotor (Acro / Angle switch)",
            build=quad_x250.build,
            description="Small racing-size quad. Switch between Acro and Angle in flight.",
            **quad,
        )
        reg["quad_x250_acro"] = AircraftEntry(
            "quad_x250_acro",
            "250-class quadrotor, Acro only",
            build=lambda: quad_x250.build(mode_lock=0.0, name="quad_x250_acro"),
            description="The same quad, rate control only: it keeps the attitude you leave it in.",
            **quad,
        )
        reg["quad_x250_angle"] = AircraftEntry(
            "quad_x250_angle",
            "250-class quadrotor, Angle (self-level) only",
            build=lambda: quad_x250.build(mode_lock=1.0, name="quad_x250_angle"),
            description="The same quad, self-levelling only: centre the stick and it goes level.",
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
            description="Tailless foam wing with elevons and a pusher propeller. Hand-launched, "
            "lands on its belly.",
            launch_speed=11.0,
            launch_height=1.8,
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
            description="Four-seat light aircraft in full size. Heavy and stable, needs a long "
            "take-off run.",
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


@lru_cache(maxsize=48)
def _own(name: str, version: tuple) -> AircraftEntry:
    from ..hangar.build import entry

    return entry(name)


def lookup(name: str) -> AircraftEntry:
    """An aircraft, built again when its files have changed. ``KeyError`` if there is none,
    ``hangar.build.BuildError`` if it can't fly yet."""
    from ..hangar import spec

    if not (spec.shipped(name) or spec.in_hangar(name)):
        raise KeyError(name)
    return _own(name, spec.version(name))


def entries() -> list[AircraftEntry]:
    """All aircraft that can fly."""
    from ..hangar import spec

    out = []
    for name in spec.names():
        try:
            out.append(lookup(name))
        except (ValueError, KeyError, OSError):  # unfinished, or a damaged file
            continue
    return out


def stats(name: str) -> dict:
    """Basic characteristics from the built model, in SI units (None where not applicable)."""
    return entry_stats(lookup(name))


@lru_cache(maxsize=64)
def entry_stats(e: AircraftEntry) -> dict:
    """All key figures that exist for this aircraft (SI units)."""
    v = e.build()
    out = {"mass": float(v.mass)}
    if e.extra.get("thrust"):  # in the editor's format: with a full battery, standing still
        out["thrust_to_weight"] = e.extra["thrust"] / (out["mass"] * 9.80665)
    if e.hovers:
        own = hasattr(v, "lift")  # an aircraft in the editor's format
        rotors = int(round(float(v.lift.sum()))) if own else v.n_act
        most = float((v.top * v._up()).sum()) if own else rotors * float(v.rotor_thrust_max())
        out |= {
            "diagonal": 2 * float(e.visual["arm"]),
            "rotor_diameter": float(e.visual["rotor_diameter"]),
            "rotors": rotors,
        }
        out.setdefault("thrust_to_weight", most / (out["mass"] * 9.80665))
    if e.glides:
        area, span = float(v.aero.S), float(v.aero.b)
        out |= {
            "span": span,
            "length": float(e.visual["length"]),
            "wing_area": area,
            "wing_loading": out["mass"] / area,
            "aspect_ratio": span**2 / area,
            "cruise_speed": e.cruise_speed,
        }
    if e.extra.get("endurance"):
        out["endurance"] = 60 * e.extra["endurance"]
    return out
