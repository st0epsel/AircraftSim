"""Aircraft assembled in the editor (docs/concepts/aircraft-editor.md).

* ``SweepAero``: aerodynamics as smooth tables over alpha and beta, from a wind-tunnel sweep or
  the quick estimate, with rate derivatives and one table per *physical* surface. The tables
  are about a point fixed in the airframe: the flow is evaluated there and the moments carried
  over to the CG, so moving the CG needs no new tables.
* ``AssembledAircraft``: a ``FixedWing`` with N electric motors and an optional battery. The
  controller works with the same virtual [aileron, elevator, rudder, flaps]; ``surface_mix``
  maps them onto the physical surfaces, which the tables use directly (``surface_unmix`` is
  not needed). ``ext`` = [propeller speeds..., charge]; without a battery just the speeds.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..interp import _hermite_weights, interp1d, interp2d_cubic
from ..power import LinearDrive
from ..smooth import safe_atan2, safe_norm, sigmoid, softplus
from ..vehicle import AirData, Vehicle
from .fixed_wing import FixedWing, ground_effect_factors

Array = jax.Array


class PlateBody(eqx.Module):
    """Very rough aerodynamics for any flow direction: the shape's projections as flat plates.

    Areas are relative to the reference area, points relative to the aero reference point.
    Used outside the swept range only."""

    area: Array  # (3,) projected area seen along x, y, z, over S
    center: Array  # (3, 3) centroid of those projections [m]
    ar: Array  # aspect ratio of the wing

    def force(self, d: Array) -> tuple[Array, Array]:
        """Force and moment over (qbar S) for the direction ``d`` of the motion (unit vector)."""
        mag = jnp.sqrt(d * d + 1e-4)
        # Lindenburg's post-stall normal force of a plate with the wing's aspect ratio; for the
        # front and side views (bodies, fins) a drag coefficient of 1.2.
        lift = 2.0 * (1.0 / (0.56 + 0.44 * mag[2]) - 0.41 * (1.0 - jnp.exp(-17.0 / self.ar)))
        f = -self.area * d * jnp.stack([1.2 * mag[0], 1.2 * mag[1], lift])
        return f, jnp.sum(jnp.cross(self.center, jnp.diag(f)), axis=0)


class SweepAero(eqx.Module):
    """Coefficients are [CD, CY, CL, Cl, Cm, Cn]: lift and drag in stability axes, side force and
    moments in body axes, the moments about the aero reference point."""

    S: Array
    b: Array
    c: Array
    ref: Array  # (3,) aero reference point relative to the CG, body axes [m]
    alpha_grid: Array  # (na,) rad
    beta_grid: Array  # (nb,) rad, both signs
    static: Array  # (na, nb, 6)
    rates: Array  # (na, 3, 6) per p b/2V, q c/2V, r b/2V
    delta_grid: Array  # (nd,) rad, trailing edge down positive
    surfaces: Array  # (ns, na, nd, 6) change due to one deflected surface
    wash: Array  # (ns, n_motors) share of the surface inside the propeller's jet
    plates: PlateBody
    e: Array  # span efficiency (ground effect)
    k_ge: Array
    z_wing: Array  # body z of the wing relative to the CG [m]
    sweep_c2: Array
    edge: Array = eqx.field(default_factory=lambda: jnp.asarray(0.052))  # blend beyond the sweep
    speed_grid: Array | None = None  # (nv,) m/s, if the change with the speed is known
    by_speed: Array | None = None  # (nv, na, 6) added to ``static``; constant beyond the grid

    def outside(self, alpha: Array, beta: Array) -> Array:
        """0 inside the swept range, 1 well outside; the change takes about 6 degrees."""
        inside, k = 1.0, 60.0
        for x, g in ((alpha, self.alpha_grid), (beta, self.beta_grid)):
            inside = inside * sigmoid(k * (x - g[0] + self.edge))
            inside = inside * sigmoid(k * (g[-1] + self.edge - x))
        return 1.0 - inside

    def surface_effect(self, alpha: Array, act: Array) -> Array:
        """(ns, 6) change of the coefficients by each surface."""
        ia, wa = _hermite_weights(alpha, self.alpha_grid)
        at_alpha = jnp.einsum("a,sadk->sdk", wa, self.surfaces[:, ia])

        def one(table, d):
            i, w = _hermite_weights(d, self.delta_grid)
            return w @ table[i]

        return jax.vmap(one)(at_alpha, act)

    def forces_moments(
        self, ad: AirData, omega: Array, act: Array, height_agl: Array, thrust, prop_area, **_
    ):
        # The flow at the reference point, not at the CG.
        v = ad.v_rel_b + jnp.cross(omega, self.ref)
        speed = safe_norm(v)
        alpha = safe_atan2(v[2], v[0])
        beta = safe_atan2(v[1], jnp.sqrt(v[0] * v[0] + v[2] * v[2] + 1e-12))
        q = 0.5 * ad.rho * speed * speed
        sig = self.outside(alpha, beta)

        k = interp2d_cubic(alpha, beta, self.alpha_grid, self.beta_grid, self.static)
        if self.by_speed is not None:
            k = k + interp2d_cubic(speed, alpha, self.speed_grid, self.alpha_grid, self.by_speed)
        k_lift, k_drag = ground_effect_factors(
            height_agl - self.z_wing, self.b**2 / self.S, self.b, self.k_ge, self.sweep_c2
        )
        induced = k[2] ** 2 * self.S / (jnp.pi * self.e * self.b**2)
        k = k.at[0].add((k_drag - 1.0) * induced).at[2].multiply(k_lift)

        half = 0.5 / jnp.sqrt(speed * speed + 0.25)
        hat = omega * jnp.stack([self.b, self.c, self.b]) * half
        k_rate = hat @ interp1d(alpha, self.alpha_grid, self.rates)
        d_surf = self.surface_effect(alpha, act)
        k_in = (1.0 - sig) * k + k_rate + jnp.sum(d_surf, 0)

        arms = jnp.stack([self.b, self.c, self.b])
        sa, ca = jnp.sin(alpha), jnp.cos(alpha)
        cd, cy, cl = k_in[0], k_in[1], k_in[2]
        f = q * self.S * jnp.stack([-cd * ca + cl * sa, cy, -cd * sa - cl * ca])
        m = q * self.S * arms * k_in[3:]

        f_p, m_p = self.plates.force(v / speed)
        f = f + sig * q * self.S * f_p
        m = m + sig * q * self.S * m_p

        # Surfaces in a propeller jet: extra dynamic pressure T / A, along the body axis.
        jet = softplus(thrust / prop_area, 1.0)
        blown = (self.wash @ jet) @ d_surf * self.S
        f = f + jnp.stack([-blown[0], blown[1], -blown[2]])
        m = m + arms * blown[3:]

        m = m + jnp.cross(self.ref, f)
        qs = q * self.S + 1e-9
        info = {"CL": (f[0] * sa - f[2] * ca) / qs, "CD": -(f[0] * ca + f[2] * sa) / qs}
        return f, m, info


class AssembledAircraft(FixedWing):
    """``prop`` is an ``ElectricDrive`` or a ``LinearDrive``, ``aero`` a ``SweepAero``."""

    @property
    def n_props(self) -> int:
        return self.prop.n_motors

    @property
    def n_prop_states(self) -> int:
        return self.prop.n_states

    def trim_ext(self, speeds: Array) -> Array:
        """Propeller speeds, and a full battery if there is one."""
        if self.prop.battery is None:
            return speeds
        return jnp.concatenate([speeds, jnp.ones((1,), speeds.dtype)])

    def typical_prop_speeds(self) -> Array:
        if isinstance(self.prop, LinearDrive):
            return jnp.full((self.n_props,), 0.5 * self.prop.SCALE)
        full = self.prop.V_const if self.prop.battery is None else self.prop.battery.cells * 3.8
        return 0.6 * full / self.prop.K

    def make_state(self, rb, act=None, ext=None, ctrl=None):
        if ext is None:
            ext = self.trim_ext(jnp.zeros((self.n_props,), rb.pos.dtype))
        return Vehicle.make_state(self, rb, act=act, ext=ext, ctrl=ctrl)

    def propulsion(self, rb, ext, throttle, ad):
        p = self.prop
        v_hub = ad.v_rel_b + jnp.cross(rb.omega, p.pos)  # (n, 3)
        x_dot, tp, qp, info = p.dynamics(ext, jnp.sum(v_hub * p.axis, -1), throttle, ad.rho)
        w = ext[: p.n_motors]
        thrust = tp[:, None] * p.axis
        torque = -(p.spin * qp)[:, None] * p.axis
        h = jnp.sum((p.spin * p.J_rotor * w)[:, None] * p.axis, 0)
        moment = jnp.sum(jnp.cross(p.pos, thrust) + torque, 0) - jnp.cross(rb.omega, h)
        wash = {"thrust": tp, "prop_area": jnp.pi * p.D**2 / 4}
        info = {**info, "thrust": jnp.sum(tp)}
        if not isinstance(p, LinearDrive):  # nothing turns there
            info |= {"prop_speed": jnp.max(w), "motor_speed": w}
        return x_dot, jnp.sum(thrust, 0), moment, wash, info
