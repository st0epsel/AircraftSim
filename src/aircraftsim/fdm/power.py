"""Electric power: battery, ESCs, motors and propellers (docs/concepts/electric-power.md).

* ``Battery``: open-circuit voltage over charge, internal resistance, low-voltage cut-off. Its
  one state is the charge ``s`` (1 = full). ``drain = 0`` makes it endless. A drive with
  ``battery=None`` runs on a constant voltage and has no such state at all. (In float32 the
  charge is good to about 1 %: a step takes off only some 1e-6.)
* ``ElectricDrive``: N motors with ESC and propeller, each with its own position and axis,
  for ``AssembledAircraft``. States: N propeller speeds, then the charge.
* ``RotorSupply``: what a battery means for a multirotor, whose controller commands rotor
  speeds: the voltage under load limits the speed that can be reached.

Everything is smooth, and every step does the same amount of work: the voltage under load is
found by a fixed number of Newton steps on one scalar equation.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .interp import interp1d_cubic
from .smooth import smooth_min, softplus

Array = jax.Array

# Resting voltage of a lithium-polymer cell over charge (usual hobby-battery table; the value
# at 0 is where the curve ends, not a voltage to fly down to).
LIPO_CHARGE = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LIPO_VOLTS = (3.27, 3.61, 3.69, 3.73, 3.77, 3.80, 3.84, 3.87, 3.95, 4.02, 4.11, 4.20)

NEWTON_STEPS = 5


def _f(x):
    return jnp.asarray(x, dtype=jnp.result_type(float))


class Battery(eqx.Module):
    cells: Array  # number of cells in series
    capacity: Array  # [Ah]
    R: Array  # resistance of the whole pack [ohm]
    v_cut: Array  # low-voltage cut-off under load, per cell [V]
    drain: Array  # 1 = realistic, 0 = endless (the charge stays)
    charge_grid: Array
    volts_grid: Array  # per cell [V]

    @staticmethod
    def make(cells, capacity, R, v_cut=3.3, drain=1.0, curve=(LIPO_CHARGE, LIPO_VOLTS)):
        return Battery(_f(cells), _f(capacity), _f(R), _f(v_cut), _f(drain), *map(_f, curve))

    def open_voltage(self, charge: Array) -> Array:
        return self.cells * interp1d_cubic(charge, self.charge_grid, self.volts_grid)

    def power_limit(self, charge: Array, i_aux: Array) -> Array:
        """What the motors may take [W] before the voltage under load falls to the cut-off."""
        v = self.cells * self.v_cut
        room = self.open_voltage(charge) - v
        return v * softplus(room / self.R - i_aux, 400.0 * self.R / v)

    def loaded_voltage(self, charge: Array, power: Array, i_aux: Array) -> Array:
        """Voltage while the motors take ``power`` [W]: V = e - R P / V."""
        e = self.open_voltage(charge) - self.R * i_aux
        # The guard keeps the root real when more is asked than the battery can give.
        return 0.5 * (e + jnp.sqrt(softplus(e * e - 4 * self.R * power, 20.0 / (e * e))))

    def charge_rate(self, current: Array) -> Array:
        return -self.drain * current / (3600.0 * self.capacity)


class ElectricDrive(eqx.Module):
    pos: Array  # (n, 3) propeller hub relative to the CG, body axes [m]
    axis: Array  # (n, 3) unit vector of the thrust, body axes
    spin: Array  # (n,) +1: turns right-handed about ``axis`` (reaction torque -Q axis)
    D: Array  # (n,) [m]
    CT: Array  # (n, 3) C_T = CT0 + CT1 J + CT2 J^2
    CQ: Array  # (n, 3)
    K: Array  # (n,) motor constant [V s/rad] = [N m/A]
    R: Array  # (n,) winding + ESC [ohm]
    i0: Array  # (n,) no-load current [A]
    I_max: Array  # (n,) current limit of the ESC [A]
    J_rotor: Array  # (n,) rotor + propeller [kg m^2]
    I_aux: Array  # () receiver, servos, ... [A]
    V_const: Array  # () supply voltage without a battery [V]
    battery: Battery | None = None

    @property
    def n_motors(self) -> int:
        return self.pos.shape[0]

    @property
    def n_states(self) -> int:
        return self.n_motors + (self.battery is not None)

    def thrust_torque(self, w: Array, va: Array, rho: Array):
        """Per propeller; C_T(J), C_Q(J) multiplied out, so nothing is divided by the speed."""
        d, k = self.D, 1.0 / (2 * jnp.pi)
        terms = jnp.stack([(k * d * w) ** 2, k * d * w * va, va * va], -1)  # [n^2 D^2, n D V, V^2]
        tp = rho * d**2 * jnp.sum(self.CT * terms, -1)
        qp = rho * d**3 * jnp.sum(self.CQ * terms, -1)
        return tp, qp

    def _currents(self, v: Array, u: Array, w: Array):
        """Motor currents at the supply voltage ``v``, never negative; without the ESC's limit."""
        return softplus((u * v - self.K * w) / self.R, 1.0 / (0.004 * self.I_max))

    def _limited(self, i: Array) -> Array:
        return smooth_min(i, self.I_max, 1.0 / (0.004 * self.I_max))

    def _bus_voltage(self, e: Array, u: Array, w: Array) -> Array:
        """Solve V = e - R_b (sum(u_i I_i(V)) + I_aux). The currents are convex in V, so Newton's
        method comes down to the one solution from above without overshooting."""
        rb = self.battery.R

        def residual(v):
            return v - e + rb * (jnp.sum(u * self._currents(v, u, w)) + self.I_aux)

        v = e
        for _ in range(NEWTON_STEPS):
            r, slope = jax.jvp(residual, (v,), (jnp.ones_like(v),))
            v = v - r / slope
        return v

    def supply(self, x: Array, throttle: Array):
        """Voltage, motor currents and battery current. x = [speeds..., charge]."""
        w = x[: self.n_motors]
        u = jnp.broadcast_to(throttle, w.shape)
        if self.battery is None:
            i = self._limited(self._currents(self.V_const, u, w))
            return self.V_const, i, jnp.sum(u * i) + self.I_aux
        b, charge = self.battery, x[-1]
        i = self._limited(self._currents(self._bus_voltage(b.open_voltage(charge), u, w), u, w))
        # Low-voltage cut-off: all currents x k, so that the power (K w + R k I) k I summed over
        # the motors stays within what the battery gives at the cut-off voltage.
        heat, mech = jnp.sum(self.R * i * i), jnp.sum(self.K * w * i)
        p_max = b.power_limit(charge, self.I_aux)
        # (1e-6 W^2: a finite gradient when the propeller turns the motor and no current flows.)
        k = 2 * p_max / (mech + jnp.sqrt(mech * mech + 4 * heat * p_max + 1e-6) + 1e-6)
        i = smooth_min(1.0, k, 60.0) * i
        power = jnp.sum((self.K * w + self.R * i) * i)
        v = b.loaded_voltage(charge, power, self.I_aux)
        return v, i, power / v + self.I_aux

    def dynamics(self, x: Array, va: Array, throttle: Array, rho: Array):
        """x_dot, thrust and torque per propeller, and what the pilot's display shows."""
        w = x[: self.n_motors]
        tp, qp = self.thrust_torque(w, va, rho)
        v, i, total = self.supply(x, throttle)
        w_dot = (self.K * (i - self.i0 * jnp.tanh(w / 5.0)) - qp) / self.J_rotor
        info = {"motor_current": i}
        if self.battery is None:
            return w_dot, tp, qp, info
        x_dot = jnp.concatenate([w_dot, self.battery.charge_rate(total)[None]])
        info["battery"] = jnp.stack([x[-1], v, total])
        return x_dot, tp, qp, info


class LinearDrive(eqx.Module):
    """Thrust units for early designs, in place of an ``ElectricDrive``: thrust is linear in the
    throttle and, with ``fade``, falls linearly with the airspeed. States: thrust of each as a
    share of its range, times ``SCALE`` so that they are as big as propeller speeds (for the
    trim)."""

    pos: Array  # (n, 3) relative to the CG, body axes [m]
    axis: Array  # (n, 3) unit vector of the thrust, body axes
    T0: Array  # (n,) thrust at 0 % throttle [N]
    T1: Array  # (n,) at 100 %
    tau: Array  # (n,) [s]
    D: Array  # (n,) diameter of the jet [m]
    fade: Array | None = None  # (n,) 1 / airspeed at which the thrust is gone [s/m]; 0: never

    battery = None
    SCALE = 500.0

    @property
    def n_motors(self) -> int:
        return self.pos.shape[0]

    @property
    def n_states(self) -> int:
        return self.n_motors

    @property
    def spin(self) -> Array:
        return jnp.zeros_like(self.T0)

    J_rotor = spin

    def dynamics(self, x: Array, va: Array, throttle: Array, rho: Array):
        """As ``ElectricDrive.dynamics``."""
        x_dot = (self.SCALE * throttle - x) / self.tau
        thrust = self.T0 + (self.T1 - self.T0) * x / self.SCALE
        if self.fade is not None:
            thrust = thrust * softplus(1.0 - va * self.fade, 50.0)
        return x_dot, thrust, jnp.zeros_like(thrust), {}


class RotorSupply(eqx.Module):
    """Battery, ESCs and motors of a multirotor with equal rotors (torque ``k_q w^2``)."""

    battery: Battery
    K: Array  # () motor constant [V s/rad]
    R: Array  # () winding + ESC [ohm]
    i0: Array  # () [A]
    I_max: Array  # () ESC limit per motor [A]
    I_aux: Array  # () [A]

    def motor_current(self, w: Array, k_q: Array) -> Array:
        return k_q * w * w / self.K + self.i0 * jnp.tanh(w / 5.0)

    def rotor_power(self, w: Array, k_q: Array) -> Array:
        i = self.motor_current(w, k_q)
        return (self.K * w + self.R * i) * i

    def load(self, charge: Array, w: Array, k_q: Array):
        """Voltage and battery current with the rotors at the speeds ``w``."""
        power = jnp.sum(self.rotor_power(w, k_q))
        v = self.battery.loaded_voltage(charge, power, self.I_aux)
        return v, power / v + self.I_aux

    def speed_limit(self, charge: Array, v: Array, k_q: Array, n: int) -> Array:
        """Highest speed of each of ``n`` rotors at the voltage ``v``. Three limits: voltage,
        K w + R I(w) = v; the ESC's current; and the low-voltage cut-off."""
        a = self.R * k_q / self.K
        room = softplus(v - self.R * self.i0, 20.0)
        w_volt = 2 * room / (self.K + jnp.sqrt(self.K**2 + 4 * a * room))
        w_esc = jnp.sqrt(self.K * (self.I_max - self.i0) / k_q)
        p = self.battery.power_limit(charge, self.I_aux) / n
        w_cut = (p / k_q) ** (1 / 3)  # without losses, so too high: Newton comes down from there
        for _ in range(NEWTON_STEPS):
            r, slope = jax.jvp(
                lambda w: self.rotor_power(w, k_q) - p, (w_cut,), (jnp.ones_like(w_cut),)
            )
            w_cut = w_cut - r / slope
        s = 60.0 / w_esc
        return smooth_min(smooth_min(w_volt, w_esc, s), w_cut, s)


def motor_lag(K, R, J, k_q, w):
    """Time constant [s] of a rotor speed about ``w``: back-EMF and propeller drag slow it down
    against the inertia, 1/tau = (K^2/R + 2 k_q w) / J."""
    return J / (K * K / R + 2 * k_q * w)
