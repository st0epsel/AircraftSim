"""Cessna 172P built from JSBSim's ``c172p`` definition (``aircraft/data/c172p.json``).

Imported one-to-one (``tools/jsbsim_import.py``, see ``importers/jsbsim.py``):
aerodynamics (all function trees, ground effect, propwash on elevator and rudder, alphadot
terms, stall hysteresis), mass / CG / inertia with pilot and fuel, gear and structure
contact points with JSBSim's spring and damping rates, propeller C_T(J) / C_P(J) tables,
thruster location, surface ranges.

Validated against JSBSim (``tests/test_c172p.py``): aero forces / moments to ~1e-4 of
q S; trim alpha / elevator within 0.03 deg; doublet responses within a few % of peak for the
short period and roll mode, ~20 % for the phugoid (engine fit). JSBSim's own propeller file
uses its legacy gyroscopic-moment sign (no ``version`` attribute); this model uses the
physical sign, so the comparison runs JSBSim with a corrected propeller definition.

Simplified: the IO-320 piston engine (JSBSim models manifold pressure, mixture and
volumetric efficiency; here a torque/power-limited engine whose idle and friction terms are
set so that static and cruise RPM come close to JSBSim's), tyre side forces (Coulomb-like
friction instead of JSBSim's cornering-stiffness model), propeller P-factor (not modelled).
Changed on purpose: the wheels roll with our grass field's friction (0.10, not 0.02).
Aero data: JSBSim aircraft library, LGPL-2.1.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ..fdm.ground import MU_ROLL_GRASS, ContactParams
from ..fdm.models.fixed_wing import FixedWing, FixedWingGains, PistonPropulsion
from ..fdm.models.jsbsim_aero import JSBSimAero
from ..sim.crash import CrashLimits

DEG = np.pi / 180.0
SPEC_PATH = Path(__file__).parent / "data" / "c172p.json"

VISUAL = {
    "type": "fixed_wing",
    "span": 11.0,
    "length": 8.3,
    "chord": 1.5,
    "fuselage_diameter": 1.2,
    "tail_arm": 4.6,
    "prop_diameter": 1.9,
    "high_wing": True,
    "color": "#e8e8e8",
}


def f(x):
    return jnp.asarray(x, dtype=jnp.result_type(float))


def load_spec(path: str | Path = SPEC_PATH) -> dict:
    return json.loads(Path(path).read_text())


def contacts_from_spec(gear: list[dict], mass: float, g0: float = 9.80665) -> ContactParams:
    bogey = np.array([c["type"] == "BOGEY" for c in gear])
    return ContactParams(
        points=f([c["pos_b_m"] for c in gear]),
        stiffness=f([c["k_N_m"] for c in gear]),
        damping=f([c["c_N_s_m"] for c in gear]),
        # Wheels roll along their heading and slide sideways at the dynamic friction;
        # structure points (skids, wing tips) scrape at their static friction both ways.
        # Rolling friction is our grass field's, not the spec's (0.02, tyres on pavement).
        mu_roll=f(
            [MU_ROLL_GRASS if b else c["mu_static"] for c, b in zip(gear, bogey, strict=True)]
        ),
        mu_lat=f(
            [c["mu_dynamic"] if b else c["mu_static"] for c, b in zip(gear, bogey, strict=True)]
        ),
        mu_brake=f([0.5 if c["brake"] else 0.0 for c in gear]),
        steer_gain=f([c["max_steer_rad"] for c in gear]),
        force_scale=f(0.01 * mass * g0),
        pen_scale=f(0.002),
        v_eps=f(0.05),
    )


def build(spec: dict | None = None) -> FixedWing:
    spec = load_spec() if spec is None else spec
    m = spec["mass"]
    mass = m["mass_kg"]
    p = spec["propulsion"]
    pr, eng = p["propeller"], p["engine"]
    rpm = 2 * np.pi / 60
    # Engine fitted to JSBSim's IO-320 (FGPiston: manifold pressure, volumetric efficiency,
    # friction) by least squares on torque from JSBSim samples (static runs at 0 and 5000 ft,
    # level-flight trims 65-110 kt at 1000-9000 ft): gross torque
    # Q = sigma (0.12 + 0.88 thr) * 776 N m minus 1.129 N m s * omega; rms error 58 N m over
    # 63-578 N m; the idle fraction is chosen so that idle comes out at the IO-320's 550 rpm.
    # JSBSim's model delivers ~206 hp static, more than the 160 hp rating, hence the high
    # gross-power cap. This structure cannot follow JSBSim's rise of torque with RPM at fixed
    # throttle, so trim throttle differs by up to ~0.1 (a tabulated Q(thr, rpm) would fix it).
    q_full = 776.0
    p_cap = 330 * 745.7
    del eng  # rated values (eng["maxhp"], eng["maxrpm"]) are not used by the fitted model
    prop = PistonPropulsion(
        D=f(pr["D_m"]),
        J_grid=f(pr["J"]),
        CT_table=f(pr["CT"]),
        CP_table=f(pr["CP"]),
        P_max=f(p_cap),
        omega_rated=f(p_cap / q_full),
        idle_frac=f(0.12),
        density_exp=f(1.0),
        J_rotor=f(pr["ixx_kgm2"]),
        omega_floor=f(20.0),
        friction=f(1.129),
        omega_max=f(3200 * rpm),
    )
    fcs = spec["fcs"]
    da = fcs.get("left-aileron", [-20 * DEG, 15 * DEG])
    de = fcs.get("elevator", [-28 * DEG, 23 * DEG])
    dr = fcs.get("rudder", [-16 * DEG, 16 * DEG])
    df = fcs.get("flaps", [0.0, 30 * DEG])
    gains = FixedWingGains(
        da_max=f(max(abs(da[0]), abs(da[1]))),
        de_max=f(max(abs(de[0]), abs(de[1]))),
        dr_max=f(max(abs(dr[0]), abs(dr[1]))),
        flap_max=f(df[1]),
        phi_max=f(45 * DEG),
        theta_max=f(20 * DEG),
        theta_offset=f(3 * DEG),
        kp_phi=f(1.0),
        kd_p=f(0.3),
        kp_theta=f(1.5),
        ki_theta=f(0.5),
        kd_q=f(0.5),
        k_yaw_damp=f(0.5),
        steer_max_frac=f(1.0),
    )
    return FixedWing(
        mass=f(mass),
        inertia=f(m["inertia_kgm2"]),
        aero=JSBSimAero.from_spec(spec),
        prop=prop,
        # JSBSim's c172 moves its surfaces instantly (aerosurface_scale only); near-instant
        # servos here keep responses comparable (flaps: electric, ~2 s per 10 deg).
        act_tau=f([0.005, 0.005, 0.005, 1.0]),
        act_rate=f([50.0, 50.0, 50.0, 5 * DEG]),
        act_min=f([da[0], de[0], dr[0], df[0]]),
        act_max=f([da[1], de[1], dr[1], df[1]]),
        contacts=contacts_from_spec(spec["gear"], mass),
        gains=gains,
        prop_axis_offset=f(p["location_b_m"]),
        prop_spin=f(p["sense"]),
        name="c172p",
    )


def crash_limits(gear: list[dict]) -> CrashLimits:
    """Crash limits for the imported contact units (game logic, not part of the model).

    Gear (JSBSim ``BOGEY``) units may touch down at up to 3 m/s (10 ft/s). For reference,
    14 CFR 23.473 designs light-aircraft gear for a limit descent velocity of
    4.4 (W/S)^(1/4) ft/s, clamped to 7..10 ft/s: 8.5 ft/s = 2.6 m/s for the C172
    (2400 lb, 174 ft^2). Structure units (skids, wing tips) at up to 1 m/s.
    """
    return CrashLimits(
        names=tuple(g["name"].lower().replace("_", " ") for g in gear),
        gear=tuple(g["type"] == "BOGEY" for g in gear),
        vn_gear=3.0,
        vn_structure=1.0,
        load_factor=21.0,  # backstop: ~1.5x a 3 m/s drop (14 g: JSBSim's stiff gear damping)
    )


CRASH = crash_limits(load_spec()["gear"])
