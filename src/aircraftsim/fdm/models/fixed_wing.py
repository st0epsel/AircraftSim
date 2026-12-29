"""Fixed-wing aircraft: aerodynamic models, propulsion and the vehicle.

Aerodynamics (pluggable, all smooth):

* ``LinearAero``: Beard & McLain coefficient build-up with the sigmoid
  linear -> flat-plate lift blend (``M``, ``alpha0``) extended to drag; the
  pitching-moment alpha term uses ``sin(alpha)`` so it stays bounded post-stall.
* ``TableAero``: alpha-scheduled coefficient tables (``aircraft/rc_trainer``).
* ``JSBSimAero``: imported JSBSim function trees (``aircraft/c172p``).

Propulsion: ``ElectricPropulsion`` (DC motor + propeller with quadratic
C_T(J), C_Q(J) written without dividing by the prop speed, so it is smooth at
standstill) and ``PistonPropulsion`` (power-limited engine).

The controller works with four *virtual* surfaces [aileron, elevator, rudder, flaps]
(rad). By default each one is a physical actuator, so ``act`` = [da, de, dr, df]; an
optional surface mixer maps them onto other layouts (elevons: ``act`` = [left, right]),
see ``FixedWing.surface_mix``. ``ext`` = [propeller speed rad/s, aero states...];
``ctrl`` = [pitch-hold integrator].
Sign conventions (Beard & McLain): +aileron rolls right, +elevator pitches
nose-down, +rudder yaws nose-left; a single elevon is positive trailing-edge down.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..actuators import first_order_rate_limited, limit_command
from ..ground import ContactParams, contact_wrench
from ..rigid_body import rigid_body_derivative
from ..rotations import euler_from_quat
from ..smooth import smooth_abs, smooth_sign, soft_clip, softplus, wrap_angle
from ..vehicle import AirData, Vehicle, air_data, standard_outputs

Array = jax.Array


def wind_to_body(alpha: Array, beta: Array, f_w: Array) -> Array:
    """Rotate a wind-axis vector (x along the relative wind) into body axes."""
    ca, sa, cb, sb = jnp.cos(alpha), jnp.sin(alpha), jnp.cos(beta), jnp.sin(beta)
    x, y, z = f_w[0], f_w[1], f_w[2]
    return jnp.stack(
        [ca * cb * x - ca * sb * y - sa * z, sb * x + cb * y, sa * cb * x - sa * sb * y + ca * z]
    )


def stall_blend(alpha: Array, m: Array, alpha0: Array) -> Array:
    """Beard & McLain sigma(alpha): ~0 in attached flow, ~1 beyond +-alpha0.

    sigma = (1 + A + B) / ((1 + A)(1 + B)), A = e^{-M(a-a0)}, B = e^{M(a+a0)}
          = 1 - sigmoid(-M(a-a0)) * sigmoid(M(a+a0))   (overflow-free form)
    """
    return 1.0 - jax.nn.sigmoid(-m * (alpha - alpha0)) * jax.nn.sigmoid(m * (alpha + alpha0))


def ground_effect_factors(height, ar, b, k_ge=1.0, sweep_c2=0.0):
    """Lift factor and induced-drag factor of a wing at ``height`` [m] above the ground.

    * induced drag x phi, phi = (16 h/b)^2 / (1 + (16 h/b)^2)   (Wieselsberger, as given
      by McCormick, *Aerodynamics, Aeronautics and Flight Mechanics*);
    * lift slope x a(AR/phi) / a(AR), with the finite-wing lift slope
      a(A) = 2 pi A / (2 + sqrt(A^2 (1 + tan^2 sweep) + 4))  (Helmbold / DATCOM): the
      ground acts like a larger effective aspect ratio.

    The height is kept >= 0 smoothly. Both factors -> 1 for h >> b.
    """
    h = softplus(height, 1.0 / (0.005 * b))
    x = (16.0 * h / b) ** 2
    phi = x / (1.0 + x)
    k = 1.0 + jnp.tan(sweep_c2) ** 2
    a_oge = ar / (2.0 + jnp.sqrt(ar * ar * k + 4.0))
    a_ige = ar / (2.0 * phi + jnp.sqrt(ar * ar * k + 4.0 * phi * phi))
    return 1.0 + k_ge * (a_ige / a_oge - 1.0), 1.0 - k_ge * (1.0 - phi)


# --------------------------------------------------------------------------- aero


class LinearAero(eqx.Module):
    S: Array
    b: Array
    c: Array
    e: Array
    CL0: Array
    CLa: Array
    CLq: Array
    CLde: Array
    CLdf: Array
    CD0: Array
    CDq: Array
    CDde: Array
    CDdf: Array
    Cm0: Array
    Cma: Array
    Cmq: Array
    Cmde: Array
    Cmdf: Array
    CY0: Array
    CYb: Array
    CYp: Array
    CYr: Array
    CYda: Array
    CYdr: Array
    Cl0: Array
    Clb: Array
    Clp: Array
    Clr: Array
    Clda: Array
    Cldr: Array
    Cn0: Array
    Cnb: Array
    Cnp: Array
    Cnr: Array
    Cnda: Array
    Cndr: Array
    M: Array
    alpha0: Array
    # Ground effect (see ``ground_effect``); k_ge = 0 switches it off.
    k_ge: Array = eqx.field(default_factory=lambda: jnp.asarray(1.0))
    z_wing: Array = eqx.field(default_factory=lambda: jnp.asarray(0.0))  # body z of wing [m]
    sweep_c2: Array = eqx.field(default_factory=lambda: jnp.asarray(0.0))  # half-chord sweep

    def ground_effect(self, height_agl: Array):
        """Lift factor and induced-drag factor at a CG height ``height_agl`` [m]; the wing's
        height is the CG's minus ``z_wing``, attitude ignored (``ground_effect_factors``)."""
        ar = self.b * self.b / self.S
        return ground_effect_factors(height_agl - self.z_wing, ar, self.b, self.k_ge, self.sweep_c2)

    def coefficients(self, ad: AirData, omega: Array, act: Array, height_agl=None):
        da, de, dr, df = act[0], act[1], act[2], act[3]
        a, bt = ad.alpha, ad.beta
        vs = ad.airspeed_safe
        ph = omega[0] * self.b / (2 * vs)
        qh = omega[1] * self.c / (2 * vs)
        rh = omega[2] * self.b / (2 * vs)
        sig = stall_blend(a, self.M, self.alpha0)
        sa, ca = jnp.sin(a), jnp.cos(a)
        ar = self.b * self.b / self.S
        k_lift, k_drag = (1.0, 1.0) if height_agl is None else self.ground_effect(height_agl)
        cl_lin = k_lift * (self.CL0 + self.CLa * a)
        cl_fp = 2.0 * sa * jnp.sqrt(sa * sa + 1e-6) * ca
        cl = (1 - sig) * cl_lin + sig * cl_fp + self.CLq * qh + self.CLde * de + self.CLdf * df
        cd_lin = self.CD0 + k_drag * cl_lin * cl_lin / (jnp.pi * self.e * ar)
        cd_fp = self.CD0 + 2.0 * sa * sa
        cd = (
            (1 - sig) * cd_lin
            + sig * cd_fp
            + self.CDq * qh
            + self.CDde * smooth_abs(de)
            + self.CDdf * df
        )
        cm = self.Cm0 + self.Cma * sa + self.Cmq * qh + self.Cmde * de + self.Cmdf * df
        cy = (
            self.CY0
            + self.CYb * bt
            + self.CYp * ph
            + self.CYr * rh
            + self.CYda * da
            + self.CYdr * dr
        )
        cll = (
            self.Cl0
            + self.Clb * bt
            + self.Clp * ph
            + self.Clr * rh
            + self.Clda * da
            + self.Cldr * dr
        )
        cn = (
            self.Cn0
            + self.Cnb * bt
            + self.Cnp * ph
            + self.Cnr * rh
            + self.Cnda * da
            + self.Cndr * dr
        )
        return cd, cy, cl, cll, cm, cn

    def forces_moments(self, ad: AirData, omega: Array, act: Array, height_agl: Array, **_):
        cd, cy, cl, cll, cm, cn = self.coefficients(ad, omega, act, height_agl)
        qs = ad.qbar * self.S
        sa, ca = jnp.sin(ad.alpha), jnp.cos(ad.alpha)
        # Beard & McLain: lift/drag in stability axes, side force in body y.
        fx = qs * (-cd * ca + cl * sa)
        fz = qs * (-cd * sa - cl * ca)
        fy = qs * cy
        m = jnp.stack([qs * self.b * cll, qs * self.c * cm, qs * self.b * cn])
        return jnp.stack([fx, fy, fz]), m, {"CL": cl, "CD": cd}


class TableAero(eqx.Module):
    """Alpha-scheduled coefficient build-up (tables over alpha for every term).

    coefficient k (one of CD, CY, CL, Cl, Cm, Cn) =
        T0_k(a) + Tb_k(a) beta + Tp_k(a) p_hat + Tq_k(a) q_hat + Tr_k(a) r_hat
        + Tda_k(a) da + Tde_k(a) de + Tdr_k(a) dr + Tdf_k(a) df
    tables: (n_alpha, 9, 6) = [term, coefficient]. Forces in wind axes (like JSBSim).
    """

    S: Array
    b: Array
    c: Array
    alpha_grid: Array  # (n,) rad, strictly increasing, should span [-pi, pi]
    tables: Array  # (n, 9, 6)
    cubic: bool = eqx.field(static=True, default=True)

    def coefficients(self, ad: AirData, omega: Array, act: Array):
        from ..interp import interp1d, interp1d_cubic

        f = interp1d_cubic if self.cubic else interp1d
        t = f(ad.alpha, self.alpha_grid, self.tables)  # (9, 6)
        vs = ad.airspeed_safe
        x = jnp.stack(
            [
                jnp.ones_like(ad.beta),
                ad.beta,
                omega[0] * self.b / (2 * vs),
                omega[1] * self.c / (2 * vs),
                omega[2] * self.b / (2 * vs),
                act[0],
                act[1],
                act[2],
                act[3],
            ]
        )
        return x @ t  # (6,)

    def forces_moments(self, ad: AirData, omega: Array, act: Array, height_agl: Array, **_):
        cd, cy, cl, cll, cm, cn = self.coefficients(ad, omega, act)
        qs = ad.qbar * self.S
        f_b = wind_to_body(ad.alpha, ad.beta, jnp.stack([-qs * cd, qs * cy, -qs * cl]))
        m = jnp.stack([qs * self.b * cll, qs * self.c * cm, qs * self.b * cn])
        return f_b, m, {"CL": cl, "CD": cd}


# --------------------------------------------------------------------- propulsion


class ElectricPropulsion(eqx.Module):
    D: Array
    CT: Array  # (3,) C_T = CT0 + CT1 J + CT2 J^2
    CQ: Array  # (3,)
    KV: Array  # back-emf constant [V s/rad]
    KQ: Array  # torque constant [N m/A]
    R: Array  # winding resistance [ohm]
    i0: Array  # no-load current [A]
    V_max: Array  # battery voltage [V]
    J_rotor: Array  # rotor + prop inertia [kg m^2]

    def thrust_torque(self, omega_p: Array, va: Array, rho: Array):
        d = self.D
        tp = (
            rho * d**4 / (4 * jnp.pi**2) * self.CT[0] * omega_p * omega_p
            + rho * d**3 / (2 * jnp.pi) * self.CT[1] * va * omega_p
            + rho * d**2 * self.CT[2] * va * va
        )
        qp = (
            rho * d**5 / (4 * jnp.pi**2) * self.CQ[0] * omega_p * omega_p
            + rho * d**4 / (2 * jnp.pi) * self.CQ[1] * va * omega_p
            + rho * d**3 * self.CQ[2] * va * va
        )
        return tp, qp

    def dynamics(self, omega_p: Array, va: Array, throttle: Array, rho: Array):
        tp, qp = self.thrust_torque(omega_p, va, rho)
        v_in = throttle * self.V_max
        q_motor = self.KQ * (
            (v_in - self.KV * omega_p) / self.R - self.i0 * smooth_sign(omega_p, 5.0)
        )
        return (q_motor - qp) / self.J_rotor, tp, qp


class PistonPropulsion(eqx.Module):
    """Piston engine driving a fixed-pitch prop with tabulated C_T(J), C_P(J).

    A normally aspirated piston engine at fixed throttle delivers roughly constant
    torque over RPM, capped by its rated power:
    ``Q_eng = (idle + (1 - idle) throttle) sigma^k min(Q_max, P_max / omega)``
    (smooth min), minus viscous friction; ``sigma = rho / rho0``. A smooth rev limiter
    keeps an unloaded engine from overspeeding.
    """

    D: Array
    J_grid: Array
    CT_table: Array
    CP_table: Array
    P_max: Array  # rated power [W]
    omega_rated: Array  # [rad/s] where P_max is reached at full torque
    idle_frac: Array
    density_exp: Array
    J_rotor: Array
    omega_floor: Array
    friction: Array  # viscous engine friction [N m s/rad]
    omega_max: Array

    def thrust_torque(self, omega_p: Array, va: Array, rho: Array):
        from ..interp import interp1d

        n = omega_p / (2 * jnp.pi)
        n_safe = jnp.sqrt(n * n + 1.0)
        j = jnp.maximum(va, 0.0) / (n_safe * self.D)
        ct = interp1d(j, self.J_grid, self.CT_table)
        cp = interp1d(j, self.J_grid, self.CP_table)
        tp = ct * rho * n * n * self.D**4
        power = cp * rho * n * n * n_safe * self.D**5
        qp = power / (2 * jnp.pi * n_safe)
        return tp, qp

    def engine_torque(self, omega_p: Array, throttle: Array, rho: Array):
        from ..smooth import smooth_min

        sigma = rho / 1.225
        w = jnp.sqrt(omega_p * omega_p + self.omega_floor**2)
        q_max = self.P_max / self.omega_rated
        q_cap = smooth_min(q_max, self.P_max / w, 1.0 / (0.02 * q_max))
        q = (self.idle_frac + (1 - self.idle_frac) * throttle) * sigma**self.density_exp * q_cap
        return q * jax.nn.sigmoid((self.omega_max - omega_p) / 5.0)

    def dynamics(self, omega_p: Array, va: Array, throttle: Array, rho: Array):
        tp, qp = self.thrust_torque(omega_p, va, rho)
        q_eng = self.engine_torque(omega_p, throttle, rho)
        return (q_eng - qp - self.friction * omega_p) / self.J_rotor, tp, qp


# ---------------------------------------------------------------------- vehicle


class FixedWingGains(eqx.Module):
    da_max: Array
    de_max: Array
    dr_max: Array
    flap_max: Array
    phi_max: Array
    theta_max: Array
    theta_offset: Array
    kp_phi: Array
    kd_p: Array
    kp_theta: Array
    ki_theta: Array
    kd_q: Array
    k_yaw_damp: Array
    steer_max_frac: Array  # nose-wheel steering = yaw stick * this (via contact steer gain)


class FixedWing(Vehicle):
    mass: Array
    inertia: Array
    aero: eqx.Module
    prop: eqx.Module
    act_tau: Array  # (4,)
    act_rate: Array  # (4,)
    act_min: Array  # (4,)
    act_max: Array  # (4,)
    contacts: ContactParams
    gains: FixedWingGains
    prop_axis_offset: Array  # (3,) prop thrust point relative to CG (body)
    prop_spin: Array  # +1: reaction torque -Q about body x (right-hand prop seen from behind)
    name: str = eqx.field(static=True, default="fixed_wing")
    kind: str = eqx.field(static=True, default="fixed_wing")
    #: Optional surface mixer. Physical surface commands = ``surface_mix @ [da, de, dr, df]``
    #: (n_act x 4) and the aero model sees ``surface_unmix @ act`` (4 x n_act). ``None``
    #: means one actuator per virtual surface. Elevons: rows [left, right] =
    #: [[1, 1, 0, 0], [-1, 1, 0, 0]] (left = de + da, right = de - da), unmix
    #: [[.5, -.5], [.5, .5], [0, 0], [0, 0]]. Limits, lag and rate apply per physical surface.
    surface_mix: Array | None = None
    surface_unmix: Array | None = None
    #: Position of the physical surfaces with centred sticks [rad]; ``None``: 0.
    surface_zero: Array | None = None

    n_ctrl = 1

    @property
    def n_act(self) -> int:
        return 4 if self.surface_mix is None else self.surface_mix.shape[0]

    def mix_surfaces(self, virtual: Array) -> Array:
        """Virtual [da, de, dr, df] -> physical actuator commands."""
        act = virtual if self.surface_mix is None else self.surface_mix @ virtual
        return act if self.surface_zero is None else act + self.surface_zero

    def unmix_surfaces(self, act: Array) -> Array:
        """Physical actuator positions -> virtual [da, de, dr, df] seen by the aero model."""
        return act if self.surface_unmix is None else self.surface_unmix @ act

    @property
    def n_aero_states(self) -> int:
        return getattr(self.aero, "n_states", 0)

    #: How many entries of ``ext`` belong to the propulsion; the aero states follow.
    n_prop_states = 1

    @property
    def n_ext(self) -> int:
        return self.n_prop_states + self.n_aero_states

    def trim_ext(self, speeds: Array) -> Array:
        """Propulsion states with the propellers at ``speeds`` (one per propeller)."""
        return speeds

    def make_state(self, rb, act=None, ext=None, ctrl=None):
        """``ext`` may be given as just ``[prop_speed]``; aero states are then initialised
        consistently with the current alpha (no spurious alphadot at t = 0)."""
        ext = jnp.zeros((1,), rb.pos.dtype) if ext is None else jnp.atleast_1d(jnp.asarray(ext))
        if self.n_aero_states and ext.shape[0] == 1:
            from ..smooth import safe_atan2

            alpha = safe_atan2(rb.vel[2], rb.vel[0])  # no wind assumed at initialisation
            ext = jnp.concatenate([ext, self.aero.initial_states(alpha)])
        return super().make_state(rb, act=act, ext=ext, ctrl=ctrl)

    # --- onboard controller / command mapping (ZOH over one physics step)
    def controller(self, s, cmd, dt):
        g = self.gains
        roll, pitch, yaw, thr = cmd.sticks[0], cmd.sticks[1], cmd.sticks[2], cmd.sticks[3]
        ta, te, tr = cmd.trim[0], cmd.trim[1], cmd.trim[2]
        mode = jnp.clip(cmd.mode, 0.0, 1.0)

        da_m = (roll + ta) * g.da_max
        de_m = -(pitch + te) * g.de_max
        dr_m = -(yaw + tr) * g.dr_max

        eul = euler_from_quat(s.rb.quat)
        phi, theta = eul[0], eul[1]
        p, q, r = s.rb.omega[0], s.rb.omega[1], s.rb.omega[2]
        phi_des = roll * g.phi_max
        theta_des = pitch * g.theta_max + g.theta_offset
        e_th = wrap_angle(theta_des - theta)
        i_th = soft_clip(s.ctrl[0] + e_th * dt, -0.5, 0.5, 20.0)
        da_s = g.kp_phi * wrap_angle(phi_des - phi) - g.kd_p * p
        de_s = -(g.kp_theta * e_th + g.ki_theta * i_th - g.kd_q * q) - te * g.de_max
        dr_s = dr_m + g.k_yaw_damp * r

        da = (1 - mode) * da_m + mode * da_s
        de = (1 - mode) * de_m + mode * de_s
        dr = (1 - mode) * dr_m + mode * dr_s
        df = cmd.aux[1] * g.flap_max
        surf = self.mix_surfaces(jnp.stack([da, de, dr, df]))
        surf = limit_command(surf, self.act_min, self.act_max)
        throttle = soft_clip(thr, 0.0, 1.0, 200.0) * jnp.clip(cmd.aux[2], 0.0, 1.0)
        act_cmd = jnp.concatenate([surf, throttle[None]])  # [physical surfaces..., throttle]
        ctrl_next = jnp.stack([mode * i_th])
        return act_cmd, ctrl_next, {"theta_des": theta_des, "phi_des": phi_des, "mode": mode}

    def from_torque(self, u, cmd, env=None, state=None):
        """Shares of the travel of aileron, elevator and rudder, with the trim on top."""
        g, u = self.gains, soft_clip(u[:4], jnp.asarray([-1.0, -1.0, -1.0, 0.0]), 1.0, 100.0)
        da = (u[0] + cmd.trim[0]) * g.da_max
        de = -(u[1] + cmd.trim[1]) * g.de_max
        dr = -(u[2] + cmd.trim[2]) * g.dr_max
        surf = self.mix_surfaces(jnp.stack([da, de, dr, cmd.aux[1] * g.flap_max]))
        surf = limit_command(surf, self.act_min, self.act_max)
        return jnp.concatenate([surf, (u[3] * jnp.clip(cmd.aux[2], 0.0, 1.0))[None]])

    def from_actuators(self, u, cmd, env=None, state=None):
        """Each surface as a share of its travel to that side, then the throttle."""
        n = self.act_min.shape[0]
        s = soft_clip(u[:n], -1.0, 1.0, 100.0)
        surf = jnp.where(s >= 0, s * self.act_max, -s * self.act_min)
        throttle = soft_clip(u[n], 0.0, 1.0, 200.0) * jnp.clip(cmd.aux[2], 0.0, 1.0)
        return jnp.concatenate([surf, throttle[None]])

    # --- continuous dynamics
    def propulsion(self, rb, ext, throttle, ad):
        """Propeller part of ``dynamics``: derivative of the ``n_prop_states`` first entries of
        ``ext``, force and moment about the CG, keywords for the aero model, outputs."""
        omega_p = ext[0]
        w_dot, tp, qp = self.prop.dynamics(omega_p, ad.v_rel_b[0], throttle, ad.rho)
        f_p = jnp.stack([tp, 0.0 * tp, 0.0 * tp])
        h_p = jnp.stack([self.prop_spin * self.prop.J_rotor * omega_p, 0.0 * tp, 0.0 * tp])
        m_p = (
            jnp.cross(self.prop_axis_offset, f_p)
            + jnp.stack([-self.prop_spin * qp, 0.0 * qp, 0.0 * qp])
            - jnp.cross(rb.omega, h_p)  # gyroscopic moment of the spinning prop
        )
        wash = {"thrust": tp, "prop_area": jnp.pi * self.prop.D**2 / 4}
        return w_dot[None], f_p, m_p, wash, {"thrust": tp, "prop_speed": omega_p}

    def dynamics(self, rb, act, ext, act_cmd, cmd, env, gust):
        ad = air_data(rb, env, gust)
        n_prop = self.n_prop_states
        prop_dot, f_p, m_p, wash, pinfo = self.propulsion(rb, ext, act_cmd[-1], ad)
        f_a, m_a, ainfo = self.aero.forces_moments(
            ad, rb.omega, self.unmix_surfaces(act), ad.height_agl, x=ext[n_prop:], **wash
        )
        steer = jnp.clip(cmd.sticks[2], -1.0, 1.0) * self.gains.steer_max_frac
        f_c, m_c, normal, cinfo = contact_wrench(
            self.contacts, rb.pos, rb.vel, rb.quat, rb.omega, steer, cmd.aux[0], env.ground_z
        )
        force = f_a + f_p + f_c + env.ext_force_b
        moment = m_a + m_p + m_c + env.ext_moment_b
        rb_dot = rigid_body_derivative(rb, self.mass, self.inertia, force, moment, env.g)
        act_dot = first_order_rate_limited(act, act_cmd[:-1], self.act_tau, self.act_rate)
        ext_dot = jnp.concatenate([prop_dot, ainfo.get("x_dot", jnp.zeros((0,), prop_dot.dtype))])
        out = standard_outputs(rb, ad)
        out.update(
            {
                **pinfo,
                "throttle": act_cmd[-1],
                "surfaces": act,
                "gear_load": jnp.sum(normal),
                "contact_normal": normal,
                "contact_depth": cinfo["depth"],
                "contact_vn": cinfo["vn"],
                "force_b": force,
                "moment_b": moment,
                "CL": ainfo["CL"],
                "CD": ainfo["CD"],
            }
        )
        return (rb_dot, act_dot, ext_dot), out
