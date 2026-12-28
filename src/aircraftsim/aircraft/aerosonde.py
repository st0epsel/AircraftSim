"""Aerosonde-class small UAV (~11 kg, 2.9 m span).

Aerodynamic, mass and propulsion parameters from Beard & McLain,
*Small Unmanned Aircraft: Theory and Practice* (2012) and its companion
``mavsim`` parameter file (2nd-edition motor/prop model). A tricycle landing
gear was added (the real Aerosonde launches from a car roof) so the model can
take off and land in the simulator.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..fdm.ground import MU_ROLL_GRASS, concat_contacts, make_contacts
from ..fdm.models.fixed_wing import ElectricPropulsion, FixedWing, FixedWingGains, LinearAero
from ..fdm.rigid_body import inertia_matrix
from ..sim.crash import CrashLimits

DEG = jnp.pi / 180.0


def f(x):
    return jnp.asarray(x, dtype=jnp.result_type(float))


def build() -> FixedWing:
    mass = 11.0
    aero = LinearAero(
        S=f(0.55),
        b=f(2.8956),
        c=f(0.18994),
        e=f(0.9),
        CL0=f(0.23),
        CLa=f(5.61),
        CLq=f(7.95),
        CLde=f(0.13),
        CLdf=f(0.6),
        CD0=f(0.043),
        CDq=f(0.0),
        CDde=f(0.0135),
        CDdf=f(0.05),
        Cm0=f(0.0135),
        Cma=f(-2.74),
        Cmq=f(-38.21),
        Cmde=f(-0.99),
        Cmdf=f(-0.05),
        CY0=f(0.0),
        CYb=f(-0.98),
        CYp=f(0.0),
        CYr=f(0.0),
        CYda=f(0.075),
        CYdr=f(0.19),
        Cl0=f(0.0),
        Clb=f(-0.13),
        Clp=f(-0.51),
        Clr=f(0.25),
        Clda=f(0.17),
        Cldr=f(0.0024),
        Cn0=f(0.0),
        Cnb=f(0.073),
        Cnp=f(0.069),
        Cnr=f(-0.095),
        Cnda=f(-0.011),
        Cndr=f(-0.069),
        M=f(50.0),
        # Stall: Beard & McLain's alpha0 = 0.47 rad (27 deg) lets the linear lift reach
        # C_L 2.4. 0.25 rad gives C_L,max 1.26 at 11.6 deg (stall ~16 m/s), typical for this
        # class; cruise and trim are unaffected (docs/concepts/aerodynamics.md).
        alpha0=f(0.25),
    )
    kv = (1.0 / 145.0) * 60.0 / (2.0 * jnp.pi)
    prop = ElectricPropulsion(
        D=f(20 * 0.0254),
        CT=f([0.09357, -0.06044, -0.1079]),
        CQ=f([0.005230, 0.004970, -0.01664]),
        KV=f(kv),
        KQ=f(kv),
        R=f(0.042),
        i0=f(1.5),
        V_max=f(3.7 * 12),
        J_rotor=f(0.002),
    )
    h = 0.35  # CG height above the wheel contact points [m]
    wheels = make_contacts(
        [[0.60, 0.0, h], [-0.08, -0.45, h], [-0.08, 0.45, h]],
        mass,
        static_deflection=0.02,
        zeta=0.7,
        load_share=[0.15, 0.425, 0.425],
        mu_roll=MU_ROLL_GRASS,
        mu_lat=0.8,
        mu_brake=[0.0, 0.5, 0.5],
        steer_gain=[25 * DEG, 0.0, 0.0],
    )
    skids = make_contacts(
        [
            [0.0, -1.45, 0.0],
            [0.0, 1.45, 0.0],
            [-1.3, 0.0, 0.05],
            [0.55, 0.0, -0.15],
            [0.0, 0.0, -0.2],
        ],
        mass,
        static_deflection=0.01,
        zeta=0.9,
        mu_roll=0.5,
        mu_lat=0.5,
    )
    gains = FixedWingGains(
        da_max=f(20 * DEG),
        de_max=f(20 * DEG),
        dr_max=f(20 * DEG),
        flap_max=f(30 * DEG),
        phi_max=f(50 * DEG),
        theta_max=f(25 * DEG),
        theta_offset=f(2 * DEG),
        kp_phi=f(0.9),
        kd_p=f(0.12),
        kp_theta=f(1.4),
        ki_theta=f(0.6),
        kd_q=f(0.2),
        k_yaw_damp=f(0.3),
        steer_max_frac=f(1.0),
    )
    return FixedWing(
        mass=f(mass),
        inertia=inertia_matrix(0.8244, 1.135, 1.759, jxz=0.1204),
        aero=aero,
        prop=prop,
        act_tau=f([0.04, 0.04, 0.04, 0.3]),
        act_rate=f([4.0, 4.0, 4.0, 0.5]),
        act_min=f([-25 * DEG, -25 * DEG, -25 * DEG, 0.0]),
        act_max=f([25 * DEG, 25 * DEG, 25 * DEG, 30 * DEG]),
        contacts=concat_contacts(wheels, skids),
        gains=gains,
        prop_axis_offset=f([0.0, 0.0, 0.0]),
        prop_spin=f(1.0),
        name="aerosonde",
    )


VISUAL = {
    "type": "fixed_wing",
    "span": 2.9,
    "length": 1.9,
    "chord": 0.19,
    "fuselage_diameter": 0.18,
    "tail_arm": 1.2,
    "prop_diameter": 0.508,
    "color": "#d9534f",
}

# Contact order: tricycle gear (nose, left main, right main), then the skid points:
# wing tips, tail, nose top, canopy (the last two only touch when inverted).
CRASH = CrashLimits(
    names=(
        "nose wheel",
        "left main wheel",
        "right main wheel",
        "left wing tip",
        "right wing tip",
        "tail",
        "nose (top)",
        "canopy",
    ),
    gear=(True,) * 3 + (False,) * 5,
    vn_gear=2.0,
    vn_structure=1.0,
    load_factor=9.0,  # backstop: ~1.5x the peak load of a drop at vn_gear (6 g)
)
