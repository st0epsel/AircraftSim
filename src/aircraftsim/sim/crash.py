"""Crash and touchdown detection: game logic, outside the differentiable core.

Nothing here feeds back into the simulation. The core only *reports* contact kinematics,
per contact point and physics substep (outputs ``contact_depth``, ``contact_vn``,
``gear_load``); a source reduces them to per-frame peaks (``contact_peaks`` inside the
jit-compiled frame step, so a 5 ms touchdown spike between two 60 Hz frames is not
missed); ``CrashDetector`` judges the peaks against the vehicle's ``CrashLimits``.

Criteria (see docs/concepts/ground-contact-and-crashes.md):

1. **Normal speed per contact point** at the moment it touches the ground: landing gear
   (wheels, skids, pads) may touch down at up to ``vn_gear`` (sink-rate limit, the
   quantity landing-gear certification is based on); any other point (wing tip, nose,
   tail, canopy) only at up to ``vn_structure``.
2. **Total contact load factor** (contact normal force / weight) up to ``load_factor``,
   a backstop for hard bounces and multi-point impacts.

The first violation latches a crash until the next reset. Touchdowns after at least
``airborne_time`` in the air are reported with their sink speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class CrashLimits:
    names: tuple[str, ...]  # one per contact point, same order as the vehicle's contacts
    gear: tuple[bool, ...]  # True: landing gear / skid / pad (meant to touch the ground)
    vn_gear: float  # max sink speed at a gear point [m/s]
    vn_structure: float  # max normal speed at any other point [m/s]
    load_factor: float  # max total contact normal force / weight [-]

    def __post_init__(self):
        if len(self.names) != len(self.gear):
            raise ValueError("names and gear must have one entry per contact point")

    def vn_limits(self) -> np.ndarray:
        return np.where(np.asarray(self.gear), self.vn_gear, self.vn_structure)


def contact_peaks(out: dict) -> dict:
    """Per-substep contact metrics (JAX); ``substeps(..., peaks=contact_peaks)`` returns
    their maximum over a frame.

    ``impact_vn[i]``: speed of point i into the ground while it penetrates (0 otherwise);
    the first substep in contact sees (almost exactly) the touchdown speed.
    """
    touching = out["contact_depth"] > 0.0
    return {
        "impact_vn": jnp.where(touching, jnp.maximum(out["contact_vn"], 0.0), 0.0),
        "gear_load": out["gear_load"],
        "touching": jnp.any(touching).astype(out["gear_load"].dtype),
    }


def contact_report(peaks: dict, out: dict, weight: float) -> dict:
    """JSON-ready contact report for a frame (peaks over the frame + the current state)."""
    return {
        "impact_vn": [float(v) for v in np.asarray(peaks["impact_vn"])],
        "load_factor": float(np.asarray(peaks["gear_load"])) / weight,
        "touched": bool(float(np.asarray(peaks["touching"])) > 0.5),
        "on_ground": bool(np.any(np.asarray(out["contact_depth"]) > 0.0)),
    }


class CrashDetector:
    """Latching crash flag + touchdown reports from per-frame contact reports."""

    def __init__(self, limits: CrashLimits | None, airborne_time: float = 0.5):
        self.limits = limits
        self.airborne_time = airborne_time
        self.reset()

    def reset(self, on_ground: bool = False):
        self.crash: dict | None = None
        self._airborne = 0.0 if on_ground else self.airborne_time
        self._t_last: float | None = None

    def update(self, t: float, report: dict | None) -> list[dict]:
        """Judge one frame; returns new events ``{"kind": "crash" | "touchdown", "msg", ...}``."""
        if self.limits is None or report is None:
            return []
        dt = 0.0 if self._t_last is None else max(0.0, t - self._t_last)
        self._t_last = t
        lim = self.limits
        vn = np.asarray(report["impact_vn"], dtype=float)
        events: list[dict] = []

        if report["touched"] and self._airborne >= self.airborne_time:
            gear_vn = vn[np.asarray(lim.gear)]
            sink = float(gear_vn.max()) if gear_vn.size else float(vn.max())
            msg = f"touchdown {sink:.1f} m/s"
            events.append({"kind": "touchdown", "t": t, "sink": sink, "msg": msg})
        self._airborne = 0.0 if report["on_ground"] or report["touched"] else self._airborne + dt

        if self.crash is None:
            crash = self._judge(t, vn, report["load_factor"])
            if crash is not None:
                self.crash = crash
                events.append({"kind": "crash", **crash})
        return events

    def report(self, events: list[dict]) -> list[dict]:
        """Latch a crash found elsewhere (obstacle strikes); returns the events that are new."""
        if self.crash is not None or not events:
            return []
        self.crash = {k: v for k, v in events[0].items() if k != "kind"}
        return [events[0]]

    def _judge(self, t: float, vn: np.ndarray, load_factor: float) -> dict | None:
        lim = self.limits
        ratio = vn / lim.vn_limits()
        i = int(np.argmax(ratio))
        if ratio[i] > 1.0:
            name, v, limit = lim.names[i], float(vn[i]), float(lim.vn_limits()[i])
            if lim.gear[i]:
                reason, msg = "hard_landing", f"hard landing: {name} {v:.1f} m/s sink"
            else:
                reason, msg = "structure_strike", f"{name} hit the ground at {v:.1f} m/s"
            msg = f"CRASH: {msg} (limit {limit:.1f} m/s)"
            return {"t": t, "reason": reason, "point": name, "value": v, "limit": limit, "msg": msg}
        if load_factor > lim.load_factor:
            limit = lim.load_factor
            msg = f"CRASH: contact load {load_factor:.1f} g (limit {limit:.1f} g)"
            return {
                "t": t,
                "reason": "overload",
                "point": None,
                "value": load_factor,
                "limit": limit,
                "msg": msg,
            }
        return None
