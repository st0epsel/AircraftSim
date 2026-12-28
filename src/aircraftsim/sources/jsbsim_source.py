"""JSBSim reference source (non-differentiable oracle, CPU).

Flies a JSBSim model (default c172p) through the same viewer pipeline as the JAX
FDM, so the two can be compared side by side. Positions are converted to a
local flat-earth NED frame around the initial position.

Measured sign conventions of JSBSim's normalised commands:
+aileron rolls right, +elevator pitches nose-down, +rudder yaws nose-left.
"""

from __future__ import annotations

import math

import jsbsim
import numpy as np

from ..viz.protocol import ControlFrame, VehicleInfo

R_EARTH = 6378137.0
FT = 0.3048
KT = 0.514444

C172_VISUAL = {
    "type": "fixed_wing",
    "span": 11.0,
    "length": 8.3,
    "chord": 1.5,
    "fuselage_diameter": 1.2,
    "tail_arm": 4.6,
    "prop_diameter": 1.9,
    "high_wing": True,
    "color": "#f0f0f0",
}

JSBSIM_INFO = VehicleInfo(
    name="jsbsim_c172p",
    kind="fixed_wing",
    title="JSBSim c172p (reference, non-differentiable)",
    visual=C172_VISUAL,
    spawns=["air", "runway"],
)


def _quat_from_euler(phi, theta, psi):
    cr, sr = math.cos(phi / 2), math.sin(phi / 2)
    cp, sp = math.cos(theta / 2), math.sin(theta / 2)
    cy, sy = math.cos(psi / 2), math.sin(psi / 2)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


class JSBSimSource:
    def __init__(
        self,
        model: str = "c172p",
        frame_hz: float = 60.0,
        physics_hz: float = 120.0,
        cruise_kts: float = 100.0,
        altitude_m: float = 300.0,
        lat0: float = 47.0,
        lon0: float = 8.0,
    ):
        self.model = model
        self.frame_hz = frame_hz
        self.n_sub = max(1, int(round(physics_hz / frame_hz)))
        self.dt = 1.0 / (frame_hz * self.n_sub)
        self.cruise_kts = cruise_kts
        self.altitude_m = altitude_m
        self.lat0, self.lon0 = lat0, lon0
        self.info = JSBSIM_INFO
        self.crash_limits = None
        self.body_points, self.point_names = None, ()
        self._units: list[str] = []
        if model == "c172p":  # contact units = the imported spec's, in the same order
            from ..aircraft.c172p import crash_limits, load_spec

            gear = load_spec()["gear"]
            self.crash_limits = crash_limits(gear)
            self.body_points = np.array([g["pos_b_m"] for g in gear])
            self.point_names = self.crash_limits.names
            self._units = [
                f"{'gear' if g['type'] == 'BOGEY' else 'contact'}/unit[{i}]"
                for i, g in enumerate(gear)
            ]
        self.fdm = None
        self.spawn = "air"
        self.t = 0.0

    def _new(self, spawn: str, start=None):
        f = jsbsim.FGFDMExec(None)
        f.set_debug_level(0)
        f.load_model(self.model)
        f.set_dt(self.dt)
        (north, east, down), heading = start or ((0.0, 0.0, -self.altitude_m), 0.0)
        cos_lat = math.cos(math.radians(self.lat0))
        f["ic/lat-geod-deg"] = self.lat0 + math.degrees(north / R_EARTH)
        f["ic/long-gc-deg"] = self.lon0 + math.degrees(east / (R_EARTH * cos_lat))
        f["ic/psi-true-deg"] = math.degrees(heading)
        f["ic/terrain-elevation-ft"] = 0.0
        if spawn != "runway":
            f["ic/h-sl-ft"] = -down / FT
            f["ic/vc-kts"] = self.cruise_kts
        else:
            f["ic/h-agl-ft"] = 0.0
            f["ic/vc-kts"] = 0.0
        f.run_ic()
        f["propulsion/set-running"] = -1
        f["fcs/mixture-cmd-norm"] = 1.0
        if spawn != "runway":
            f["fcs/throttle-cmd-norm"] = 0.7
            f["simulation/do_simple_trim"] = 1
        return f

    def warmup(self):
        self.reset("air")

    def reset(self, spawn: str = "air", start=None) -> dict:
        gate = spawn == "gate" and start is not None
        self.spawn = spawn if gate or spawn == "runway" else "air"
        self.fdm = self._new(self.spawn, start if gate else None)
        self.t = 0.0
        frame = self._frame(ControlFrame())
        if self._units:
            frame["contact"] = self._contact(np.zeros(len(self._units)), 0.0, False)
        return frame

    def step(self, control: ControlFrame, frame_dt: float) -> dict:
        f = self.fdm
        roll, pitch, yaw, thr = control.sticks
        f["fcs/aileron-cmd-norm"] = float(np.clip(roll + control.trim[0], -1, 1))
        f["fcs/elevator-cmd-norm"] = float(np.clip(-(pitch + control.trim[1]), -1, 1))
        f["fcs/rudder-cmd-norm"] = float(np.clip(-(yaw + control.trim[2]), -1, 1))
        f["fcs/throttle-cmd-norm"] = float(np.clip(thr, 0, 1)) * float(control.aux[2] > 0.5)
        brake = float(np.clip(control.aux[0], 0, 1))
        f["fcs/left-brake-cmd-norm"] = brake
        f["fcs/right-brake-cmd-norm"] = brake
        f["fcs/flap-cmd-norm"] = float(np.clip(control.aux[1], 0, 1))
        impact = np.zeros(len(self._units))
        load, touched = 0.0, False
        for _ in range(self.n_sub):
            f.run()
            # Contact peaks per JSBSim step (crash detection is done by the live session).
            for i, u in enumerate(self._units):
                if f[f"{u}/WOW"] > 0.5:
                    touched = True
                    impact[i] = max(impact[i], f[f"{u}/compression-velocity-fps"] * FT)
            load = max(load, -f["forces/fbz-gear-lbs"])
        self.t += self.n_sub * self.dt
        frame = self._frame(control)
        if self._units:
            frame["contact"] = self._contact(impact, load, touched)
        return frame

    def _contact(self, impact, load_lbs: float, touched: bool) -> dict:
        f = self.fdm
        return {
            "impact_vn": [float(v) for v in impact],
            "load_factor": float(load_lbs / f["inertia/weight-lbs"]),
            "touched": touched,
            "on_ground": bool(f["gear/wow"] > 0.5) or any(f[f"{u}/WOW"] > 0.5 for u in self._units),
        }

    def _frame(self, control: ControlFrame) -> dict:
        f = self.fdm
        lat = f["position/lat-geod-rad"]
        lon = f["position/long-gc-rad"]
        lat0 = math.radians(self.lat0)
        n = (lat - lat0) * R_EARTH
        e = (lon - math.radians(self.lon0)) * R_EARTH * math.cos(lat0)
        h = f["position/h-sl-meters"]
        phi, theta, psi = f["attitude/phi-rad"], f["attitude/theta-rad"], f["attitude/psi-rad"]
        return {
            "t": self.t,
            "vid": "jsbsim_c172p",
            "pos": [n, e, -h],
            "quat": _quat_from_euler(phi, theta, psi),
            "omega": [
                f["velocities/p-rad_sec"],
                f["velocities/q-rad_sec"],
                f["velocities/r-rad_sec"],
            ],
            "vel_ned": [
                f["velocities/v-north-fps"] * FT,
                f["velocities/v-east-fps"] * FT,
                f["velocities/v-down-fps"] * FT,
            ],
            "airspeed": f["velocities/vt-fps"] * FT,
            "alpha": f["aero/alpha-rad"],
            "beta": f["aero/beta-rad"],
            "altitude": h,
            "height_agl": f["position/h-agl-ft"] * FT,
            "euler": [phi, theta, psi],
            "controls": {
                "sticks": list(control.sticks),
                "mode": 0.0,
                "throttle": f["fcs/throttle-cmd-norm"],
                "surfaces": [
                    f["fcs/left-aileron-pos-rad"],
                    f["fcs/elevator-pos-rad"],
                    f["fcs/rudder-pos-rad"],
                    f["fcs/flap-pos-rad"],
                ],
            },
            "extra": {"prop_speed": f["propulsion/engine/engine-rpm"] * 2 * math.pi / 60},
        }
