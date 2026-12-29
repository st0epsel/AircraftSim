"""250-class quad-X (5" props, 4S), tuned to be flyable by hand in Acro and Angle mode.

Numbers are representative of a freestyle/sport 5" quad rather than one specific build:
0.6 kg all-up, thrust-to-weight ~3.5, 125 mm motor-to-centre arm, ~30 ms motor time
constant, torque/thrust ratio 0.016 m and rotor drag of a few tenths of N per m/s at hover
(Faessler et al., RA-L 2018; Kaufmann et al., "Champion-level drone racing", Nature 2023).

Rotor order and spin (seen from above): 0 front-right CCW, 1 rear-right CW,
2 rear-left CCW, 3 front-left CW.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..fdm.ground import make_contacts
from ..fdm.models.multirotor import Multirotor, MultirotorGains
from ..fdm.rigid_body import inertia_matrix
from ..sim.crash import CrashLimits

DEG = jnp.pi / 180.0
LOAD_LIMIT = 36.0  # backstop: ~1.5x the peak contact load of a drop at vn_gear (24 g)
ARM = 0.125  # motor axis to centre [m]
ROTOR_D = 0.127  # 5 inch
CAMERA_TILT = 25.0  # [deg] of the FPV camera, up

VISUAL = {
    "type": "multirotor",
    "arm": ARM,
    "rotor_diameter": ROTOR_D,
    "color": "#3a7bd5",
    # Tilted up, because the quad leans forward to fly forward.
    "cameras": {"fpv": {"pos": [0.05, 0.0, -0.03], "rot": [0.0, CAMERA_TILT, 0.0], "fov": 60.0}},
}


def f(x):
    return jnp.asarray(x, dtype=jnp.result_type(float))


def build(mode_lock: float | None = None, name: str = "quad_x250") -> Multirotor:
    """``mode_lock``: None = Acro/Angle from the mode switch, 0.0 = Acro only, 1.0 = Angle only."""
    mass = 0.6
    g0 = 9.80665
    tw = 3.5  # thrust-to-weight
    w_max = 2800.0  # rad/s (~26.7k RPM)
    t_max_rotor = tw * mass * g0 / 4
    k_t = t_max_rotor / w_max**2
    a = ARM / jnp.sqrt(2.0)
    rotor_pos = [[a, a, 0.0], [-a, a, 0.0], [-a, -a, 0.0], [a, -a, 0.0]]
    inertia = inertia_matrix(3.0e-3, 3.2e-3, 5.5e-3)

    pads = [[a, a, 0.035], [-a, a, 0.035], [-a, -a, 0.035], [a, -a, 0.035]]
    top = [[0.06, 0.0, -0.035], [-0.06, 0.0, -0.035], [0.0, 0.05, -0.035], [0.0, -0.05, -0.035]]
    contacts = make_contacts(
        pads + top,
        mass,
        g=g0,
        static_deflection=0.004,
        zeta=0.9,
        load_share=[0.25] * 4 + [0.25] * 4,
        mu_roll=0.6,
        mu_lat=0.6,
    )

    gains = MultirotorGains(
        rate_center=f([200 * DEG, 200 * DEG, 150 * DEG]),
        rate_max=f([600 * DEG, 600 * DEG, 400 * DEG]),
        tilt_max=f(45 * DEG),
        k_tilt=f(7.0),
        # PI on an integrating plant must overshoot a step (the integral has to unwind);
        # these gains give ~10 % on a full step, t90 ~ 0.1 s. Betaflight-style I-term relax
        # would remove it if ever needed.
        kp=f([18.0, 18.0, 12.0]),
        ki=f([18.0, 18.0, 20.0]),
        i_max=f([0.3, 0.3, 0.3]),
        inertia_est=inertia,
        thrust_max_est=f(4 * t_max_rotor),
        idle_frac=f(0.04),
    )
    return Multirotor(
        mass=f(mass),
        inertia=inertia,
        rotor_pos=f(rotor_pos),
        rotor_spin=f([1.0, -1.0, 1.0, -1.0]),
        k_thrust=f(k_t),
        k_torque=f(0.016 * k_t),
        w_max=f(w_max),
        motor_tau=f(0.03),
        rotor_inertia=f(7e-6),
        k_rotor_drag=f(4e-5),
        cd_area=f([0.012, 0.012, 0.025]),
        rot_damping=f([2e-4, 2e-4, 2e-4]),
        contacts=contacts,
        gains=gains,
        name=name,
        mode_lock=mode_lock,
    )


# Contact order: 4 landing pads (FR, RR, RL, FL), then 4 points on the top of the frame.
# Pads: a racing quad shrugs off ~3 m/s; anything landing on its back counts as a crash.
CRASH = CrashLimits(
    names=(
        "front-right pad",
        "rear-right pad",
        "rear-left pad",
        "front-left pad",
        "frame top (front)",
        "frame top (rear)",
        "frame top (right)",
        "frame top (left)",
    ),
    gear=(True,) * 4 + (False,) * 4,
    vn_gear=3.0,
    vn_structure=1.5,
    load_factor=LOAD_LIMIT,
)
