"""Multirotor (quad-X and other planar layouts) with an onboard Acro / Angle flight controller.

Physics (FRD body axes, rotors in the body x-y plane, thrust along -z):

* rotor i at ``rotor_pos[i]`` spins with speed ``w_i`` (the actuator state ``act``); a
  first-order motor lag ``w_dot = (w_cmd - w) / tau`` stands in for the ESC + motor;
* thrust ``T_i = k_T w_i^2`` along -z, aerodynamic torque ``spin_i k_Q w_i^2`` about z
  (``spin = +1`` for rotors turning counter-clockwise seen from above);
* rotor inertia: ``-d/dt H_r`` (yaw kick when a rotor speeds up) and gyroscopic
  ``-omega x H_r`` with ``H_r = -J_r sum(spin_i w_i) e_z``;
* rotor drag (blade flapping / induced drag) ``-k_drag sum(w_i) v_xy`` plus quadratic body
  drag and a small rotational damping;
* optional battery (``supply``): the voltage under load limits the rotor speed; without it the
  rotors always reach what the controller asks for;
* soft ground contact through skid points (landing pads + top, for crash landings).

Flight controller (runs every physics step, zero-order hold, pure JAX):

* **Acro** (``mode = 0``): sticks command body rates with an RC-style rate curve;
* **Angle** (``mode = 1``): roll / pitch sticks command a tilt (``tilt_max``), converted
  to body-rate setpoints from the tilt error vector (no Euler singularity, recovers from
  inverted); yaw stick commands yaw rate;
* rate loop: PI, optionally with D on the low-passed measured rate, scaled by the
  *controller's own* inertia estimate ``gains.inertia_est`` (randomising the plant does not
  silently retune the controller), plus a gyroscopic feed-forward term;
* mixer in physical units (total thrust + torques -> per-rotor thrust) with smooth
  **airmode**: torques have priority over collective thrust when a motor would saturate
  or drop below idle (active above ~3 % throttle, so an armed quad on the ground does not
  hop; below that the rate loop keeps the authority left above idle thrust). Integrators
  are reset at zero throttle.

All saturations are smooth (softplus / soft_clip) so the step stays differentiable.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..ground import ContactParams, contact_wrench
from ..power import RotorSupply
from ..rigid_body import rigid_body_derivative
from ..rotations import quat_from_euler, quat_to_dcm
from ..smooth import (
    safe_atan2,
    safe_norm,
    safe_sqrt,
    sigmoid,
    smooth_min,
    soft_clip,
    softplus,
    tanh_saturate,
)
from ..vehicle import Vehicle, air_data, standard_outputs

Array = jax.Array


def smooth_min_all(x: Array, sharpness: float) -> Array:
    return -jax.nn.logsumexp(-sharpness * x) / sharpness


def smooth_max_all(x: Array, sharpness: float) -> Array:
    return jax.nn.logsumexp(sharpness * x) / sharpness


def rate_curve(stick: Array, center: Array, rate_max: Array) -> Array:
    """RC-style rate curve: slope ``center`` around zero stick, ``rate_max`` at full stick."""
    a = jnp.abs(stick)
    return stick * (center + (rate_max - center) * a * a * a)


class MultirotorGains(eqx.Module):
    rate_center: Array  # (3,) rad/s per unit stick at centre (roll, pitch, yaw)
    rate_max: Array  # (3,) rad/s at full stick
    tilt_max: Array  # () rad, Angle mode
    k_tilt: Array  # () 1/s, Angle-mode tilt error -> rate setpoint
    kp: Array  # (3,) 1/s, rate loop
    ki: Array  # (3,) 1/s^2
    i_max: Array  # (3,) rad, integrator clamp
    inertia_est: Array  # (3, 3) controller's inertia model
    thrust_max_est: Array  # () N, collective thrust at full throttle (controller model)
    idle_frac: Array  # () per-rotor idle thrust as a fraction of its maximum (armed)
    # D on the measured rate (so a stick movement gives no kick), through a first-order filter.
    kd: Array = eqx.field(default_factory=lambda: jnp.zeros(3))  # (3,) -, rate loop
    d_tau: Array = eqx.field(default_factory=lambda: jnp.asarray(0.004))  # () s, its filter


class Multirotor(Vehicle):
    mass: Array
    inertia: Array  # (3, 3)
    rotor_pos: Array  # (n, 3) body [m]
    rotor_spin: Array  # (n,) +1 CCW seen from above, -1 CW
    k_thrust: Array  # () N / (rad/s)^2
    k_torque: Array  # () N m / (rad/s)^2
    w_max: Array  # () rad/s
    motor_tau: Array  # () s
    rotor_inertia: Array  # () kg m^2 (prop + bell)
    k_rotor_drag: Array  # () N / (m/s) / (rad/s)
    cd_area: Array  # (3,) m^2, body drag Cd*A per body axis
    rot_damping: Array  # (3,) N m s
    contacts: ContactParams
    gains: MultirotorGains
    name: str = eqx.field(static=True, default="multirotor")
    kind: str = eqx.field(static=True, default="multirotor")
    #: ``None``: the command's ``mode`` selects Acro (0) / Angle (1); a number locks the
    #: flight controller to that mode (like a flight controller configured without a mode
    #: switch), whatever the transmitter sends.
    mode_lock: float | None = eqx.field(static=True, default=None)
    #: Battery and motors; its charge is then the one entry of ``ext``. ``None``: ideal supply.
    supply: RotorSupply | None = None

    n_ctrl = 6  # rate integrators, filtered body rates (for D)

    @property
    def n_ext(self) -> int:
        return 0 if self.supply is None else 1

    def make_state(self, rb, act=None, ext=None, ctrl=None):
        if ext is None and self.supply is not None:
            ext = jnp.ones((1,), rb.pos.dtype)  # a full battery
        if ctrl is None:
            ctrl = jnp.concatenate([jnp.zeros(3, rb.pos.dtype), rb.omega])
        return super().make_state(rb, act=act, ext=ext, ctrl=ctrl)

    @property
    def n_act(self) -> int:
        return self.rotor_pos.shape[0]

    # ----------------------------------------------------------------- helpers
    def rotor_thrust_max(self) -> Array:
        return self.k_thrust * self.w_max**2

    def hover_speed(self, g: float = 9.80665) -> Array:
        return jnp.sqrt(self.mass * g / (self.n_act * self.k_thrust))

    def hover_throttle(self, g: float = 9.80665) -> Array:
        """Throttle that carries the weight. The mixer's smooth idle limits add a little thrust,
        which matters for strong quads that hover close to idle; both are inverted here."""
        top = self.gains.thrust_max_est / self.n_act
        idle, sh = self.gains.idle_frac * top, 40.0 / top
        x = self.mass * g / self.n_act
        for floor in (idle, idle + jnp.log(self.n_act) / sh):  # clip, then airmode
            x = floor + jnp.log(jnp.expm1(jnp.maximum(sh * (x - floor), 0.01))) / sh
        return x / top

    def hover_state(self, altitude: float, heading: float = 0.0):
        from ..rigid_body import RigidBodyState

        rb = RigidBodyState.make(pos=(0.0, 0.0, -altitude), quat=quat_from_euler(0.0, 0.0, heading))
        return self.make_state(rb, act=jnp.full((self.n_act,), self.hover_speed()))

    def allocation(self) -> Array:
        """Rows [T, Mx, My, Mz] = A @ per-rotor thrust."""
        x, y = self.rotor_pos[:, 0], self.rotor_pos[:, 1]
        c = self.k_torque / self.k_thrust
        return jnp.stack([jnp.ones_like(x), -y, x, self.rotor_spin * c])

    # -------------------------------------------------------------- controller
    def controller(self, s, cmd, dt):
        g = self.gains
        roll, pitch, yaw, thr = cmd.sticks[0], cmd.sticks[1], cmd.sticks[2], cmd.sticks[3]
        if self.mode_lock is None:
            mode = jnp.clip(cmd.mode, 0.0, 1.0)
        else:
            mode = jnp.full_like(cmd.mode, self.mode_lock)
        armed = jnp.clip(cmd.aux[2], 0.0, 1.0)
        thr = soft_clip(thr, 0.0, 1.0, 200.0)
        omega = s.rb.omega

        # Acro: sticks -> body rates.
        rates_acro = rate_curve(jnp.stack([roll, pitch, yaw]), g.rate_center, g.rate_max)

        # Angle: sticks -> desired tilt; tilt error vector -> roll/pitch rate setpoints.
        r_bn = quat_to_dcm(s.rb.quat)  # body -> NED
        psi = safe_atan2(r_bn[1, 0], r_bn[0, 0])  # heading of the body x axis
        q_des = quat_from_euler(roll * g.tilt_max, pitch * g.tilt_max, psi)
        z_des_b = r_bn.T @ quat_to_dcm(q_des)[:, 2]  # desired "down" axis seen from the body
        axis = jnp.stack([-z_des_b[1], z_des_b[0], 0.0 * z_des_b[0]])  # e_z x z_des
        sin_a = safe_norm(axis)
        angle = safe_atan2(sin_a, z_des_b[2])
        tilt_rate = g.k_tilt * angle * axis / jnp.sqrt(sin_a * sin_a + 1e-8)
        tilt_rate = tanh_saturate(tilt_rate, g.rate_max)
        rates_angle = jnp.stack([tilt_rate[0], tilt_rate[1], rates_acro[2]])

        rates_des = (1 - mode) * rates_acro + mode * rates_angle

        # Rate loop (PI, D on the measurement); integrators reset at zero throttle (no wind-up
        # on the ground).
        e = rates_des - omega
        active = armed * sigmoid((thr - 0.03) * 200.0)
        i_next = soft_clip(s.ctrl[:3] + e * dt, -g.i_max, g.i_max, 20.0) * active
        slow = s.ctrl[3:]
        rate_dot = (omega - slow) / g.d_tau
        slow_next = slow + (omega - slow) * (1.0 - jnp.exp(-dt / g.d_tau))
        alpha_cmd = g.kp * e + g.ki * i_next - g.kd * rate_dot
        j = g.inertia_est
        torque = j @ alpha_cmd + jnp.cross(omega, j @ omega)

        # Mixer with smooth airmode, in physical units.
        t_rotor_max = g.thrust_max_est / self.n_act
        t_idle = g.idle_frac * t_rotor_max
        collective = thr * g.thrust_max_est
        wrench = jnp.concatenate([collective[None], torque])
        per_rotor = jnp.linalg.solve(self.allocation(), wrench)
        per_rotor = self._airmode(per_rotor, t_idle, t_rotor_max, active)
        w_cmd = safe_sqrt(per_rotor / self.k_thrust) * armed
        out = {
            "rates_des": rates_des,
            "throttle": thr * armed,
            "rotor_thrust_cmd": per_rotor,
            "mode": mode,
        }
        return w_cmd, jnp.concatenate([i_next, slow_next]), out

    @staticmethod
    def _airmode(per_rotor, low, high, active):
        """Shift the thrusts of all rotors together so that each one stays within its range."""
        sh = 40.0 / high  # smoothing sharpness in 1/N
        lift = softplus(low - smooth_min_all(per_rotor, sh), sh) * active
        per_rotor = per_rotor + lift
        per_rotor = per_rotor - softplus(smooth_max_all(per_rotor, sh) - high, sh)
        return soft_clip(per_rotor, low, high, sh)

    def torque_factors(self) -> Array:
        """(3, n) Effect of a roll, pitch and yaw command on each rotor, -1..1, like the factors
        of ArduPilot's AP_MotorsMatrix."""
        f = jnp.stack([-self.rotor_pos[:, 1], self.rotor_pos[:, 0], self.rotor_spin])
        return f / jnp.max(jnp.abs(f), axis=1, keepdims=True)

    def from_torque(self, u, cmd, env=None, state=None):
        """The mixer of ArduPilot: shares of the largest thrust, see signal-channels.md."""
        armed = jnp.clip(cmd.aux[2], 0.0, 1.0)
        thr = soft_clip(u[3], 0.0, 1.0, 200.0)
        turn = soft_clip(u[:3], -1.0, 1.0, 100.0)
        share = thr + 0.5 * turn @ self.torque_factors()
        active = armed * sigmoid((thr - 0.03) * 200.0)
        share = self._airmode(share, self.gains.idle_frac, 1.0, active)
        return self.w_max * safe_sqrt(share) * armed

    def from_actuators(self, u, cmd, env=None, state=None):
        """Shares of the largest rotor speed, like the signal to an ESC."""
        armed = jnp.clip(cmd.aux[2], 0.0, 1.0)
        return self.w_max * soft_clip(u[: self.n_act], 0.0, 1.0, 200.0) * armed

    # ---------------------------------------------------------------- dynamics
    def dynamics(self, rb, act, ext, act_cmd, cmd, env, gust):
        ad = air_data(rb, env, gust)
        w = act
        ext_dot, power = jnp.zeros_like(ext), {}
        if self.supply is not None:
            volts, amps = self.supply.load(ext[0], w, self.k_torque)
            w_top = self.supply.speed_limit(ext[0], volts, self.k_torque, self.n_act)
            act_cmd = smooth_min(act_cmd, w_top, 100.0 / self.w_max)
            ext_dot = self.supply.battery.charge_rate(amps)[None]
            power = {"battery": jnp.stack([ext[0], volts, amps])}
        w_dot = (act_cmd - w) / self.motor_tau
        thrust = self.k_thrust * w * w
        zeros = jnp.zeros_like(thrust)
        f_rotors = jnp.stack([zeros, zeros, -thrust], axis=-1)  # (n, 3)
        m_rotors = jnp.sum(jnp.cross(self.rotor_pos, f_rotors), axis=0)
        yaw_aero = jnp.sum(self.rotor_spin * self.k_torque * w * w)
        yaw_kick = self.rotor_inertia * jnp.sum(self.rotor_spin * w_dot)
        h_r = jnp.stack([0.0, 0.0, -self.rotor_inertia * jnp.sum(self.rotor_spin * w)])
        m_gyro = -jnp.cross(rb.omega, h_r)

        v = ad.v_rel_b
        w_sum = jnp.sum(w)
        f_rotor_drag = -self.k_rotor_drag * w_sum * jnp.stack([v[0], v[1], 0.0 * v[2]])
        f_body_drag = -0.5 * ad.rho * self.cd_area * safe_norm(v) * v

        f_c, m_c, normal, cinfo = contact_wrench(
            self.contacts, rb.pos, rb.vel, rb.quat, rb.omega, 0.0, 0.0, env.ground_z
        )
        force = jnp.sum(f_rotors, axis=0) + f_rotor_drag + f_body_drag + f_c + env.ext_force_b
        moment = (
            m_rotors
            + jnp.stack([0.0, 0.0, yaw_aero + yaw_kick])
            + m_gyro
            - self.rot_damping * rb.omega
            + m_c
            + env.ext_moment_b
        )
        rb_dot = rigid_body_derivative(rb, self.mass, self.inertia, force, moment, env.g)
        out = standard_outputs(rb, ad)
        out.update(
            {
                "thrust": jnp.sum(thrust),
                "motor_speed": w,
                "gear_load": jnp.sum(normal),
                "contact_normal": normal,
                "contact_depth": cinfo["depth"],
                "contact_vn": cinfo["vn"],
                "force_b": force,
                "moment_b": moment,
                **power,
            }
        )
        return (rb_dot, w_dot, ext_dot), out
