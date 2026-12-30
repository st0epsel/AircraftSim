"""One model for every aircraft of the editor: with or without a wing, any number of motors that
point anywhere or tilt (docs/concepts/control-setups.md).

Actuators, in this order and all with lag, speed limit and end stops: control surfaces [rad],
tilt servos [rad], the ESCs' duty 0..1. ``ext`` = [propeller speeds..., charge]. The controller is
a set of numbers (``Law``), so another control setup needs no compiling."""

from __future__ import annotations

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp

from ..actuators import first_order_rate_limited, limit_command
from ..ground import ContactParams, contact_wrench
from ..power import LinearDrive
from ..rigid_body import RigidBodyState, rigid_body_derivative
from ..rotations import euler_from_quat, quat_from_euler, quat_to_dcm
from ..smooth import safe_atan2, safe_norm, safe_sqrt, sigmoid, soft_clip, softplus, tanh_saturate
from ..vehicle import Vehicle, air_data, standard_outputs
from .fixed_wing import FixedWingGains, wrap_angle
from .multirotor import MultirotorGains, rate_curve, smooth_max_all, smooth_min_all

Array = jax.Array

#: What the sticks and switches of the transmitter are for. The table of a setup has these columns.
FUNCTIONS = (
    "roll", "pitch", "yaw", "throttle", "flaps", "transition",
    "aux1", "aux2", "aux3", "aux4", "aux5", "aux6",
)  # fmt: skip
N_AUX = 10  # of a command: brake, flaps, arm, transition, six free ones


def all_aux(aux: Array) -> Array:
    """A command's switches with all entries, however many it came with."""
    return jnp.concatenate([aux, jnp.zeros(N_AUX, aux.dtype)])[:N_AUX]


class BodyDrag(eqx.Module):
    """Aerodynamics of an aircraft without a wing: drag along each axis, damping of rotation."""

    cd_area: Array  # (3,) [m^2]
    rot_damping: Array  # (3,) [N m s]

    def forces_moments(self, ad, omega, act, height_agl, **_):
        f = -0.5 * ad.rho * self.cd_area * safe_norm(ad.v_rel_b) * ad.v_rel_b
        return f, -self.rot_damping * omega, {"CL": 0.0 * f[0], "CD": 0.0 * f[0]}


class BodyTable(eqx.Module):
    """The same measured in the wind tunnel: force and moment coefficients in body axes over the
    whole sphere of flow directions, about a point fixed in the airframe."""

    S: Array
    c: Array
    ref: Array  # (3,) relative to the CG [m]
    alpha_grid: Array  # -180 to 180 deg, in rad
    beta_grid: Array  # -90 to 90 deg
    table: Array  # (na, nb, 6)
    rot_damping: Array

    def forces_moments(self, ad, omega, act, height_agl, **_):
        from ..interp import interp2d_cubic

        v = ad.v_rel_b + jnp.cross(omega, self.ref)
        speed = safe_norm(v)
        alpha = safe_atan2(v[2], v[0])
        beta = safe_atan2(v[1], jnp.sqrt(v[0] * v[0] + v[2] * v[2] + 1e-12))
        k = interp2d_cubic(alpha, beta, self.alpha_grid, self.beta_grid, self.table)
        q = 0.5 * ad.rho * speed * speed * self.S
        f = q * k[:3]
        m = q * self.c * k[3:] + jnp.cross(self.ref, f) - self.rot_damping * omega
        return f, m, {"CL": 0.0 * q, "CD": 0.0 * q}


class Tilts(eqx.Module):
    """Tilt mounts, per motor. A motor that is fixed has a row of zeros in ``gain``."""

    pivot: Array  # (nm, 3) relative to the CG [m]
    axis: Array  # (nm, 3) unit vector
    gain: Array  # (nm, nt) angle of the mount per angle of the servo
    hover: Array  # (nt,) [rad]
    wing: Array  # (nt,)


class Law(eqx.Module):
    """A control setup as numbers."""

    direct: Array  # () 1: the table alone
    lock: Array  # () 0 or 1: fixed to this flight mode; -1: the pilot's switch decides
    mix: Array  # (n_act, len(FUNCTIONS)) change of every actuator at full deflection
    zero: Array  # (n_act,) with everything at 0
    hover: MultirotorGains
    wing: FixedWingGains
    speeds: Array  # (2,) airspeeds between which the wing takes over [m/s]


class Airframe(Vehicle):
    mass: Array
    inertia: Array
    aero: eqx.Module  # ``SweepAero``, ``BodyDrag`` or ``BodyTable``
    prop: eqx.Module  # ``ElectricDrive`` or ``LinearDrive``, thrust lines with tilts at 0
    act_tau: Array  # (n_act,)
    act_rate: Array
    act_min: Array
    act_max: Array
    contacts: ContactParams
    law: Law
    rotor_drag: Array  # (nm,) N / (m/s) / (rad/s)
    lift: Array  # (nm,) 1: a motor that carries the aircraft in hover
    forward: Array  # (nm,) 1: one that drives it in wing flight
    top: Array  # (nm,) largest thrust at standstill [N]
    alloc: Array  # (nm + nt, 4) thrusts [N], tilts [rad] per [lift N, roll, pitch, yaw N m]
    motor_tau: Array  # () lag of the lifting motors in hover [s], for the analysis
    tilts: Tilts | None = None
    name: str = eqx.field(static=True, default="airframe")
    hovers: bool = eqx.field(static=True, default=False)
    glides: bool = eqx.field(static=True, default=True)
    n_tilt: int = eqx.field(static=True, default=0)

    n_ctrl = 7  # rate integrators, filtered rates, pitch integrator

    @property
    def kind(self) -> str:
        return "fixed_wing" if self.glides else "multirotor"

    @property
    def n_act(self) -> int:
        return self.act_tau.shape[0]

    @property
    def n_motors(self) -> int:
        return self.prop.n_motors

    n_props = n_motors

    @property
    def n_surf(self) -> int:
        return self.n_act - self.n_motors - self.n_tilt

    @property
    def n_ext(self) -> int:
        return self.prop.n_states

    @property
    def gains(self) -> MultirotorGains | FixedWingGains:
        return self.law.hover if self.hovers else self.law.wing

    def with_gains(self, g) -> Airframe:
        law = dataclasses.replace(self.law, **{"hover" if self.hovers else "wing": g})
        return dataclasses.replace(self, law=law)

    # -------------------------------------------------------------------- states
    def trim_ext(self, speeds: Array) -> Array:
        """Propeller speeds, and a full battery if there is one."""
        if self.prop.battery is None:
            return speeds
        return jnp.concatenate([speeds, jnp.ones((1,), speeds.dtype)])

    def make_state(self, rb, act=None, ext=None, ctrl=None):
        n = self.n_surf
        if act is None:
            act = jnp.concatenate([self.law.zero[: n + self.n_tilt], jnp.zeros(self.n_motors)])
        if ext is None:
            ext = self.trim_ext(jnp.zeros((self.n_motors,), rb.pos.dtype))
        if ctrl is None:
            z = jnp.zeros(3, rb.pos.dtype)
            ctrl = jnp.concatenate([z, rb.omega, z[:1]])
        return super().make_state(rb, act=act, ext=ext, ctrl=ctrl)

    def trim_act(self, virtual: Array, throttle: Array) -> Array:
        """Actuators in wing flight for the trim's [aileron, elevator, rudder, flaps] [rad]."""
        g = self.law.wing
        full = jnp.stack([g.da_max, -g.de_max, -g.dr_max])
        f = jnp.zeros(len(FUNCTIONS), virtual.dtype).at[:3].set(virtual[:3] / full)
        act = (self.law.zero + self.law.mix @ f)[: self.n_surf]
        turned = self.tilts.wing if self.tilts is not None else jnp.zeros(0, act.dtype)
        return jnp.concatenate([act, turned, self.forward * throttle])

    def typical_prop_speeds(self) -> Array:
        """In wing flight, to start the search for level flight; standing ones at rest."""
        if isinstance(self.prop, LinearDrive):
            full = jnp.full((self.n_motors,), 0.5 * self.prop.SCALE / 0.6)
        else:
            b = self.prop.battery
            full = (self.prop.V_const if b is None else b.cells * 3.8) / self.prop.K
        return 0.6 * full * self.forward + 1e-3

    def hover_thrusts(self, g: float = 9.80665) -> Array:
        """Of every motor, so that it hovers level."""
        return self.alloc[: self.n_motors, 0] * self.mass * g

    def hover_throttle(self, g: float = 9.80665) -> Array:
        """Stick that carries the weight. The mixer's smooth limits change the thrust a little."""

        def lift(throttle):
            wrench = jnp.stack([throttle * self.law.hover.thrust_max_est, 0.0, 0.0, 0.0])
            t, _ = self.share(wrench, jnp.ones(()))
            return jnp.sum(t * self._up())

        def halve(_, ends):
            lo, hi = ends
            mid = 0.5 * (lo + hi)
            low = lift(mid) < self.mass * g
            return jnp.where(low, mid, lo), jnp.where(low, hi, mid)

        zero = jnp.zeros((), self.mass.dtype)
        return jax.lax.fori_loop(0, 22, halve, (zero, zero + 1.0))[1]

    def _up(self) -> Array:
        """Share of each lifting motor's thrust that points up in hover."""
        at = self.tilts.hover if self.tilts is not None else None
        return -self.thrusters(at)[1][:, 2] * self.lift

    def hover_state(self, altitude: float, heading: float = 0.0):
        rb = RigidBodyState.make(pos=(0.0, 0.0, -altitude), quat=quat_from_euler(0.0, 0.0, heading))
        t = self.hover_thrusts()
        ext = self.trim_ext(self._speeds(t))
        turned = self.alloc[self.n_motors :, 0] * self.mass * 9.80665
        if self.tilts is not None:
            turned = turned + self.tilts.hover
        act = jnp.concatenate([self.law.zero[: self.n_surf], turned, self.duty(t, ext)])
        return self.make_state(rb, act=act, ext=ext)

    # -------------------------------------------------------------------- motors
    def _speeds(self, thrust: Array) -> Array:
        """State of the drive that gives a thrust at standstill."""
        p = self.prop
        if isinstance(p, LinearDrive):
            return p.SCALE * (thrust - p.T0) / (p.T1 - p.T0)
        k = self._k_static()[0]
        return safe_sqrt(softplus(thrust, 200.0 / self.top) / k)

    def _k_static(self):
        """Thrust and torque over speed squared at standstill, in the drive's air."""
        p, k = self.prop, 1 / (4 * math.pi**2)
        return 1.225 * k * p.D**4 * p.CT[:, 0], 1.225 * k * p.D**5 * p.CQ[:, 0]

    def duty(self, thrust: Array, ext: Array) -> Array:
        """What the ESCs need for these thrusts at standstill with the battery as it is, the way
        flight controllers correct for its voltage."""
        p, x = self.prop, self._speeds(thrust)
        if isinstance(p, LinearDrive):
            return x / p.SCALE
        amps = self._k_static()[1] * x * x / p.K + p.i0 * jnp.tanh(x / 5.0)
        need = p.K * x + p.R * amps
        volts = p.V_const
        if p.battery is not None:
            volts = p.battery.loaded_voltage(ext[-1], jnp.sum(need * amps), p.I_aux)
        return need / volts

    def thrusters(self, tilt: Array | None):
        """Hubs and thrust directions with the mounts at these angles."""
        p, t = self.prop, self.tilts
        if t is None or tilt is None:
            return p.pos, p.axis
        a = (t.gain @ tilt)[:, None]
        c, s = jnp.cos(a), jnp.sin(a)

        def turn(v):
            along = jnp.sum(v * t.axis, -1, keepdims=True) * t.axis
            return c * v + s * jnp.cross(t.axis, v) + (1 - c) * along

        return t.pivot + turn(p.pos - t.pivot), turn(p.axis)

    # ---------------------------------------------------------------- controller
    def share(self, wrench: Array, active: Array):
        """Lift [N] and torques [N m] as thrusts of the motors and turns of the tilt servos."""
        n, g = self.n_motors, self.law.hover
        out = self.alloc @ wrench
        return self._airmode(out[:n], g.idle_frac * self.top, active), out[n:]

    def _airmode(self, t: Array, low: Array, active: Array) -> Array:
        """More or less lift, so that every motor stays within its range and the torques remain."""
        way = self.alloc[: self.n_motors, 0]
        way = way / jnp.max(jnp.abs(way)) + (1.0 - self.lift)  # 1 for all motors of a normal quad
        off = 1e3 * (1.0 - self.lift)  # motors that don't lift never count
        top, sh = jnp.max(self.top * self.lift), 40.0 / jnp.max(self.top * self.lift)
        way = jnp.where(self.lift > 0, jnp.maximum(way, 0.2), 1.0)
        t = t + way * softplus(-smooth_min_all((t - low) / way + off * top, sh), sh) * active
        t = t - way * softplus(smooth_max_all((t - self.top) / way - off * top, sh), sh)
        return soft_clip(t, low, self.top, sh) * self.lift

    def functions(self, cmd) -> Array:
        """Every function of the transmitter, with the trim."""
        aux = all_aux(cmd.aux)
        turns = cmd.sticks[:3] + cmd.trim
        rest = jnp.stack([soft_clip(cmd.sticks[3], 0.0, 1.0, 200.0), aux[1], aux[3]])
        return jnp.concatenate([turns, rest, aux[4:]])

    def _limited(self, act: Array, armed: Array) -> Array:
        k = self.n_act - self.n_motors
        moving = limit_command(act[:k], self.act_min[:k], self.act_max[:k])
        return jnp.concatenate([moving, soft_clip(act[k:], 0.0, 1.0, 200.0) * armed])

    def by_table(self, f: Array, armed: Array) -> Array:
        return self._limited(self.law.zero + self.law.mix @ f, armed)

    def wing_share(self, s, cmd, env):
        """How far the pilot wants wing flight, how far the wing carries already, and the
        airspeed ahead."""
        if not (self.hovers and self.glides):
            one = jnp.full((), float(self.glides), s.rb.pos.dtype)
            return one, one, 0.0 * one
        want = jnp.clip(all_aux(cmd.aux)[3], 0.0, 1.0)
        wind = 0.0 if env is None else quat_to_dcm(s.rb.quat).T @ (env.wind_ned + s.gust)
        va = (s.rb.vel - wind)[0]
        x = (va - self.law.speeds[0]) / (self.law.speeds[1] - self.law.speeds[0])
        x = soft_clip(x, 0.0, 1.0, 50.0)
        return want, want * x * x * (3 - 2 * x), va

    def controller(self, s, cmd, dt):
        """In still air."""
        return self.control(s, cmd, dt, None)

    def control(self, s, cmd, dt, env):
        g, k = self.law.hover, self.law.wing
        roll, pitch, yaw = cmd.sticks[0], cmd.sticks[1], cmd.sticks[2]
        f = self.functions(cmd)
        thr = f[3]
        mode = jnp.where(self.law.lock < 0, jnp.clip(cmd.mode, 0.0, 1.0), self.law.lock)
        armed = jnp.clip(cmd.aux[2], 0.0, 1.0)
        want, w, va = self.wing_share(s, cmd, env)
        omega = s.rb.omega
        eul = euler_from_quat(s.rb.quat)
        i_rate, i_slow, i_pitch = s.ctrl[:3], s.ctrl[3:6], s.ctrl[6]

        # Wing: stick positions that hold bank and pitch angle.
        level = want * (pitch * k.theta_max + k.theta_offset) + (1 - want) * pitch * g.tilt_max
        e_th = wrap_angle(level - eul[1])
        i_pitch = soft_clip(i_pitch + e_th * dt, -0.5, 0.5, 20.0)
        bank = roll * (want * k.phi_max + (1 - want) * g.tilt_max)
        held = jnp.stack([
            (k.kp_phi * wrap_angle(bank - eul[0]) - k.kd_p * omega[0]) / k.da_max,
            (k.kp_theta * e_th + k.ki_theta * i_pitch - k.kd_q * omega[1]) / k.de_max + cmd.trim[1],
            f[2] - k.k_yaw_damp * omega[2] / k.dr_max,
        ])  # fmt: skip
        held = f.at[:3].set((1 - mode) * f[:3] + mode * held)
        act = self.law.zero + self.law.mix @ held
        n = self.n_surf
        drive = act[n + self.n_tilt :] * self.forward * want
        out = {"mode": mode, "throttle": thr * armed}
        i_pitch = mode * i_pitch * w
        ctrl = jnp.concatenate([i_rate, i_slow, i_pitch[None]])

        if self.hovers:
            thrust, turn, i_rate, i_slow, rates = self._hover(
                s, jnp.stack([roll, pitch, yaw]), thr, mode, armed, (want, w, va), bank, level, dt
            )
            tilt = self.law.zero[n : n + self.n_tilt]
            if self.tilts is not None:
                t = self.tilts
                far = want * (0.35 + 0.65 * w)  # of the way from hover to wing flight
                tilt = t.hover + (t.wing - t.hover) * far + turn * (1 - w)
                # What is tilted forwards already has to push harder for the same lift.
                lean = 1.0 / jnp.maximum(jnp.cos((t.gain @ (t.hover - t.wing)) * far), 0.5)
                thrust = jnp.minimum(thrust * lean, self.top)
            up = self.duty(thrust, s.ext) * self.lift  # armed, they never stand still in hover
            both = self.lift * self.forward
            motors = (1 - w) * up + jnp.where(both > 0, w, 1.0) * drive
            act = jnp.concatenate([act[:n], tilt, motors])
            ctrl = jnp.concatenate([i_rate, i_slow, i_pitch[None]])
            out |= {"rates_des": rates, "rotor_thrust_cmd": thrust, "wing_share": w}
        act = self._limited(act, armed)
        d = self.law.direct
        act = (1 - d) * act + d * self.by_table(f, armed)
        return act, (1 - d) * ctrl, out

    def _hover(self, s, sticks, thr, mode, armed, shares, bank, level, dt):
        """The quads' controller (``multirotor.py``) for any set of lifting motors."""
        want, w, va = shares
        g, omega = self.law.hover, s.rb.omega
        acro = rate_curve(sticks, g.rate_center, g.rate_max)
        r_bn = quat_to_dcm(s.rb.quat)
        psi = safe_atan2(r_bn[1, 0], r_bn[0, 0])
        z_des = r_bn.T @ quat_to_dcm(quat_from_euler(bank, level, psi))[:, 2]
        axis = jnp.stack([-z_des[1], z_des[0], 0.0 * z_des[0]])
        sin_a = safe_norm(axis)
        rate = g.k_tilt * safe_atan2(sin_a, z_des[2]) * axis / jnp.sqrt(sin_a * sin_a + 1e-8)
        rate = tanh_saturate(rate, g.rate_max)
        rates = (1 - mode) * acro + mode * jnp.stack([rate[0], rate[1], acro[2]])

        e = rates - omega
        active = armed * sigmoid((jnp.maximum(thr, want) - 0.03) * 200.0)
        i_next = soft_clip(s.ctrl[:3] + e * dt, -g.i_max, g.i_max, 20.0) * active * (1 - w)
        slow = s.ctrl[3:6]
        rate_dot = (omega - slow) / g.d_tau
        slow_next = slow + (omega - slow) * (1.0 - jnp.exp(-dt / g.d_tau))
        j = g.inertia_est
        torque = j @ (g.kp * e + g.ki * i_next - g.kd * rate_dot) + jnp.cross(omega, j @ omega)

        lift = thr * g.thrust_max_est
        if self.glides:  # on the way to wing flight: what the wing doesn't carry yet
            weight = self.mass * 9.80665
            x = soft_clip(va / self.law.speeds[1], 0.0, 1.0, 50.0)
            sink = (r_bn @ s.rb.vel)[2]
            hold = weight * (1 - x * x + soft_clip(0.2 * sink, -0.3, 0.3, 20.0) * (1 - w))
            lift = (1 - want) * lift + want * hold
        wrench = jnp.concatenate([lift[None], torque]) * (1 - w)
        thrust, turn = self.share(wrench, active * (1 - w))
        return thrust, turn, i_next, slow_next, rates

    # ------------------------------------------------------------- flight code
    def torque_factors(self) -> Array:
        """(3, nm) Effect of a roll, pitch and yaw command on each motor, -1..1."""
        a = self.alloc[: self.n_motors, 1:].T
        return a / (jnp.max(jnp.abs(a), axis=1, keepdims=True) + 1e-9)

    def from_torque(self, u, cmd, env=None, state=None):
        """[roll, pitch, yaw, throttle] as shares: surfaces by the table, lifting motors like
        ArduPilot's mixer, forward motors by the throttle."""
        armed = jnp.clip(cmd.aux[2], 0.0, 1.0)
        turn, thr = soft_clip(u[:3], -1.0, 1.0, 100.0), soft_clip(u[3], 0.0, 1.0, 200.0)
        f = self.functions(cmd).at[:4].set(jnp.append(turn + cmd.trim, thr))
        act = self.law.zero + self.law.mix @ f
        if not self.hovers:
            return self._limited(act, armed)
        want, w, _ = self.wing_share(state, cmd, env)
        k = self.n_surf + self.n_tilt
        share = thr * self.alloc[: self.n_motors, 0] * self.law.hover.thrust_max_est
        share = share + 0.5 * (turn @ self.torque_factors()) * self.top
        active = armed * sigmoid((thr - 0.03) * 200.0)
        t = self._airmode(share, self.law.hover.idle_frac * self.top, active)
        up = self.duty(t, state.ext) * self.lift
        tilt = act[self.n_surf : k]
        if self.tilts is not None:
            x, n = self.tilts, self.n_motors
            by = self.alloc[n:, 1:] / (jnp.max(jnp.abs(self.alloc[n:, 1:]), axis=0) + 1e-9)
            tilt = x.hover + (x.wing - x.hover) * want * (0.35 + 0.65 * w)
            tilt = tilt + (1 - w) * 0.35 * by @ turn
        both = self.lift * self.forward
        motors = (1 - w) * up + jnp.where(both > 0, w, 1.0) * thr * self.forward * want
        return self._limited(jnp.concatenate([act[: self.n_surf], tilt, motors]), armed)

    def from_actuators(self, u, cmd, env=None, state=None):
        """Surfaces -1..1 as shares of their travel to that side, tilt servos 0..1 from one end to
        the other, motors 0..1."""
        n, k = self.n_surf, self.n_surf + self.n_tilt
        s = soft_clip(u[:n], -1.0, 1.0, 100.0)
        surf = jnp.where(s >= 0, s * self.act_max[:n], -s * self.act_min[:n])
        lo, hi = self.act_min[n:k], self.act_max[n:k]
        act = jnp.concatenate([surf, lo + u[n:k] * (hi - lo), u[k : self.n_act]])
        return self._limited(act, jnp.clip(cmd.aux[2], 0.0, 1.0))

    def as_shares(self, act: Array) -> Array:
        """The other way round: actuators as ``from_actuators`` wants them."""
        n, k = self.n_surf, self.n_surf + self.n_tilt
        hi, lo = self.act_max[:n], self.act_min[:n]
        some = lambda x: jnp.where(jnp.abs(x) > 1e-6, x, 1.0)
        surf = jnp.where(act[:n] >= 0, act[:n] / some(hi), -act[:n] / some(lo))
        lo, hi = self.act_min[n:k], self.act_max[n:k]
        return jnp.concatenate([surf, (act[n:k] - lo) / some(hi - lo), act[k:]])

    # ------------------------------------------------------------------ dynamics
    def dynamics(self, rb, act, ext, act_cmd, cmd, env, gust):
        n, k = self.n_surf, self.n_surf + self.n_tilt
        ad = air_data(rb, env, gust)
        act_dot = first_order_rate_limited(act, act_cmd, self.act_tau, self.act_rate)
        p, m = self.prop, self.n_motors
        pos, axis = self.thrusters(act[n:k])
        v_hub = ad.v_rel_b + jnp.cross(rb.omega, pos)
        along = jnp.sum(v_hub * axis, -1)
        ext_dot, tp, qp, info = p.dynamics(ext, along, act[k:], ad.rho)
        w, w_dot = ext[:m], ext_dot[:m]
        thrust = tp[:, None] * axis
        spin = (p.spin * p.J_rotor)[:, None] * axis
        torque = -(p.spin * qp)[:, None] * axis - w_dot[:, None] * spin
        h = jnp.sum(w[:, None] * spin, 0)
        moment = jnp.sum(jnp.cross(pos, thrust) + torque, 0) - jnp.cross(rb.omega, h)
        if self.tilts is not None:  # the propellers' angular momentum turns with the mounts
            rate = (self.tilts.gain @ act_dot[n:k])[:, None] * self.tilts.axis
            moment = moment - jnp.sum(jnp.cross(rate, w[:, None] * spin), 0)
        across = ad.v_rel_b - jnp.sum(ad.v_rel_b * axis, -1, keepdims=True) * axis
        turning = 0.0 * w if isinstance(p, LinearDrive) else w
        drag = -jnp.sum((self.rotor_drag * turning)[:, None] * across, 0)

        f_a, m_a, ainfo = self.aero.forces_moments(
            ad, rb.omega, act[:n], ad.height_agl, thrust=tp, prop_area=jnp.pi * p.D**2 / 4
        )
        steer = jnp.clip(cmd.sticks[2], -1.0, 1.0) * self.law.wing.steer_max_frac
        f_c, m_c, normal, cinfo = contact_wrench(
            self.contacts, rb.pos, rb.vel, rb.quat, rb.omega, steer, cmd.aux[0], env.ground_z
        )
        force = jnp.sum(thrust, 0) + drag + f_a + f_c + env.ext_force_b
        moment = moment + m_a + m_c + env.ext_moment_b
        rb_dot = rigid_body_derivative(rb, self.mass, self.inertia, force, moment, env.g)
        out = standard_outputs(rb, ad)
        out.update({
            **info, "thrust": jnp.sum(tp), "surfaces": act[:n], "tilts": act[n:k],
            "gear_load": jnp.sum(normal), "contact_normal": normal,
            "contact_depth": cinfo["depth"], "contact_vn": cinfo["vn"],
            "force_b": force, "moment_b": moment, "CL": ainfo["CL"], "CD": ainfo["CD"],
        })  # fmt: skip
        if not isinstance(p, LinearDrive):
            out |= {"prop_speed": jnp.max(w), "motor_speed": w}
        return (rb_dot, act_dot, ext_dot), out
