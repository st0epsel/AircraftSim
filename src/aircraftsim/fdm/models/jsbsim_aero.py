"""Differentiable evaluation of JSBSim aerodynamics function trees.

``aircraftsim.importers.jsbsim`` turns an aircraft's ``<aerodynamics>`` XML into a JSON
spec; ``JSBSimAero.from_spec`` turns that into an ``equinox.Module`` in which every
``<value>`` constant and every table is a differentiable array leaf, while the tree
structure is static. Evaluating the tree with JAX ops reproduces JSBSim's
``FGAerodynamics`` (wind-axis DRAG/SIDE/LIFT, body-axis ROLL/PITCH/YAW about the
aerodynamic reference point, transferred to the CG), in JSBSim's English units
internally and SI at the interface.

Supported function-tree subset: ``product sum difference quotient abs sin cos pow
max min value property table`` (1-3 D tables, clamped like JSBSim). ``abs`` is smoothed.

Stateful JSBSim quantities become smooth ODE states (the aero states, carried in the
vehicle's ``ext`` vector after the propeller speed):

* ``x[0]``: alpha seen through a first-order lag; ``alphadot = (alpha - x0) / tau``
  (JSBSim differentiates the state; a washout keeps the step explicit and smooth);
* ``x[1]``: the stall hysteresis flag ``aero/stall-hyst-norm`` as a bistable relaxation
  ``h' = k [sig((a - a_max)/w)(1 - h) - sig((a_min - a)/w) h]`` (holds its value between
  the limits, like JSBSim's switch, but differentiably).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from ..interp import interp1d, interpnd
from ..smooth import safe_sqrt, smooth_abs, softplus
from ..vehicle import AirData

Array = jax.Array

FT = 0.3048
LBF = 4.4482216152605
PSF = 47.880258980336
SLUG_FT3 = 515.378818
LBFFT = LBF * FT

#: JSBSim properties the evaluator can provide (anything else is rejected at build time).
PROVIDED = frozenset(
    {
        "aero/qbar-psf",
        "metrics/Sw-sqft",
        "metrics/bw-ft",
        "metrics/cbarw-ft",
        "aero/alpha-rad",
        "aero/beta-rad",
        "aero/mag-beta-rad",
        "aero/alphadot-rad_sec",
        "aero/bi2vel",
        "aero/ci2vel",
        "aero/h_b-mac-ft",
        "aero/stall-hyst-norm",
        "velocities/p-aero-rad_sec",
        "velocities/q-aero-rad_sec",
        "velocities/r-aero-rad_sec",
        "velocities/u-aero-fps",
        "velocities/vt-fps",
        "velocities/mach",
        "atmosphere/rho-slugs_ft3",
        "propulsion/engine/prop-induced-velocity_fps",
        "fcs/elevator-pos-rad",
        "fcs/mag-elevator-pos-rad",
        "fcs/left-aileron-pos-rad",
        "fcs/rudder-pos-rad",
        "fcs/flap-pos-deg",
    }
)

AXES = ("DRAG", "SIDE", "LIFT", "ROLL", "PITCH", "YAW")


def _compile(expr: dict, values: list, tables: list, defined: set):
    """JSON expression -> hashable static tree; constants and tables go to the leaf lists."""
    op = expr["op"]
    if op == "value":
        values.append(float(expr["v"]))
        return ("value", len(values) - 1)
    if op == "property":
        name = expr["name"]
        if name not in PROVIDED and name not in defined:
            raise KeyError(f"JSBSim property not supported by the evaluator: {name}")
        return ("property", name)
    if op == "table":
        grids = tuple(jnp.asarray(g, dtype=jnp.result_type(float)) for g in expr["grids"])
        data = jnp.asarray(expr["data"], dtype=jnp.result_type(float))
        for v in expr["vars"]:
            if v not in PROVIDED and v not in defined:
                raise KeyError(f"JSBSim property not supported by the evaluator: {v}")
        tables.append((grids, data))
        return ("table", len(tables) - 1, tuple(expr["vars"]))
    if op in ("product", "sum", "difference", "quotient", "abs", "sin", "cos", "pow", "max", "min"):
        return (op, tuple(_compile(a, values, tables, defined) for a in expr["args"]))
    raise ValueError(f"unsupported JSBSim function op: {op}")


class JSBSimAero(eqx.Module):
    S: Array  # [m^2]
    b: Array  # [m]
    c: Array  # [m]
    rp_b: Array  # (3,) aerodynamic reference point relative to CG, body axes [m]
    values: Array  # (n,) every <value> constant in the trees
    tables: tuple  # ((grids...), data) per table
    alpha_tau: Array  # alphadot washout time constant [s]
    hyst_k: Array  # stall-hysteresis relaxation rate [1/s]
    hyst_width: Array  # smoothing width of the hysteresis switches [rad]
    hyst_limits: Array  # (2,) [alpha_min, alpha_max] [rad]; unused if no hysteresis
    functions: tuple = eqx.field(static=True)  # ((name, tree), ...) evaluated in order
    axes: tuple = eqx.field(static=True)  # ((axis, ((name, tree), ...)), ...)
    has_hysteresis: bool = eqx.field(static=True, default=False)

    n_states = 2

    @staticmethod
    def from_spec(spec: dict, alpha_tau: float = 0.02) -> JSBSimAero:
        f = lambda x: jnp.asarray(x, dtype=jnp.result_type(float))  # noqa: E731
        values: list = []
        tables: list = []
        defined: set = set()
        functions = []
        for fn in spec["functions"]:
            functions.append((fn["name"], _compile(fn["expr"], values, tables, defined)))
            defined.add(fn["name"])
        axes = []
        for axis in AXES:
            terms = []
            for fn in spec["axes"].get(axis, []):
                terms.append((fn["name"], _compile(fn["expr"], values, tables, defined)))
            axes.append((axis, tuple(terms)))
        hyst = spec.get("hysteresis")
        m = spec["metrics"]
        return JSBSimAero(
            S=f(m["S_m2"]),
            b=f(m["b_m"]),
            c=f(m["c_m"]),
            rp_b=f(spec["aerorp_b_m"]),
            values=f(values),
            tables=tuple(tables),
            alpha_tau=f(alpha_tau),
            hyst_k=f(20.0),
            hyst_width=f(0.005),
            hyst_limits=f(hyst if hyst else [0.0, 0.0]),
            functions=tuple(functions),
            axes=tuple(axes),
            has_hysteresis=bool(hyst),
        )

    # ------------------------------------------------------------- evaluation
    def _eval(self, node, props: dict):
        op = node[0]
        if op == "value":
            return self.values[node[1]]
        if op == "property":
            return props[node[1]]
        if op == "table":
            grids, data = self.tables[node[1]]
            xs = tuple(props[v] for v in node[2])
            if len(grids) == 1:
                return interp1d(xs[0], grids[0], data)
            return interpnd(xs, grids, data)
        args = [self._eval(a, props) for a in node[1]]
        if op == "product":
            out = args[0]
            for a in args[1:]:
                out = out * a
            return out
        if op == "sum":
            return sum(args[1:], args[0])
        if op == "difference":
            return args[0] - sum(args[2:], args[1]) if len(args) > 1 else -args[0]
        if op == "quotient":
            return args[0] / args[1]
        if op == "abs":
            return smooth_abs(args[0])
        if op == "sin":
            return jnp.sin(args[0])
        if op == "cos":
            return jnp.cos(args[0])
        if op == "pow":
            return args[0] ** args[1]
        if op == "max":
            return jnp.max(jnp.stack(args))
        if op == "min":
            return jnp.min(jnp.stack(args))
        raise ValueError(op)  # pragma: no cover - rejected at build time

    def initial_states(self, alpha: Array) -> Array:
        return jnp.stack([alpha, jnp.zeros_like(alpha)])

    def properties(self, ad: AirData, omega, act, height_agl, x, thrust, prop_area) -> dict:
        vs = ad.airspeed_safe
        u = ad.v_rel_b[0]
        # Momentum-theory induced velocity at the disk (JSBSim FGPropeller::Calculate).
        rad = u * u + 2.0 * thrust / (ad.rho * prop_area)
        v_ind = 0.5 * (-u + safe_sqrt(softplus(rad, 1.0)))
        # Height of the aero reference point above ground, over span (JSBSim h_b-mac).
        h_rp = height_agl - self.rp_b[2]
        return {
            "aero/qbar-psf": ad.qbar / PSF,
            "metrics/Sw-sqft": self.S / FT**2,
            "metrics/bw-ft": self.b / FT,
            "metrics/cbarw-ft": self.c / FT,
            "aero/alpha-rad": ad.alpha,
            "aero/beta-rad": ad.beta,
            "aero/mag-beta-rad": smooth_abs(ad.beta),
            "aero/alphadot-rad_sec": (ad.alpha - x[0]) / self.alpha_tau,
            "aero/bi2vel": self.b / (2.0 * vs),
            "aero/ci2vel": self.c / (2.0 * vs),
            "aero/h_b-mac-ft": h_rp / self.b,
            "aero/stall-hyst-norm": x[1],
            "velocities/p-aero-rad_sec": omega[0],
            "velocities/q-aero-rad_sec": omega[1],
            "velocities/r-aero-rad_sec": omega[2],
            "velocities/u-aero-fps": u / FT,
            "velocities/vt-fps": ad.airspeed / FT,
            "velocities/mach": ad.mach,
            "atmosphere/rho-slugs_ft3": ad.rho / SLUG_FT3,
            "propulsion/engine/prop-induced-velocity_fps": v_ind / FT,
            "fcs/elevator-pos-rad": act[1],
            "fcs/mag-elevator-pos-rad": smooth_abs(act[1]),
            "fcs/left-aileron-pos-rad": act[0],
            "fcs/rudder-pos-rad": act[2],
            "fcs/flap-pos-deg": act[3] * (180.0 / jnp.pi),
        }

    def forces_moments(
        self, ad: AirData, omega, act, height_agl, x=None, thrust=0.0, prop_area=1.0
    ):
        from .fixed_wing import wind_to_body

        x = self.initial_states(ad.alpha) if x is None else x
        props = self.properties(ad, omega, act, height_agl, x, thrust, prop_area)
        for name, tree in self.functions:
            props[name] = self._eval(tree, props)
        totals = {}
        terms = {}
        for axis, fns in self.axes:
            tot = jnp.zeros_like(ad.alpha)
            for name, tree in fns:
                v = self._eval(tree, props)
                terms[name] = v
                tot = tot + v
            totals[axis] = tot
        f_w = jnp.stack([-totals["DRAG"], totals["SIDE"], -totals["LIFT"]]) * LBF
        f_b = wind_to_body(ad.alpha, ad.beta, f_w)
        m_rp = jnp.stack([totals["ROLL"], totals["PITCH"], totals["YAW"]]) * LBFFT
        m_b = m_rp + jnp.cross(self.rp_b, f_b)

        # Aero state derivatives.
        a = ad.alpha
        alpha_f_dot = (a - x[0]) / self.alpha_tau
        if self.has_hysteresis:
            lo, hi = self.hyst_limits[0], self.hyst_limits[1]
            w = self.hyst_width
            up = jax.nn.sigmoid((a - hi) / w)
            down = jax.nn.sigmoid((lo - a) / w)
            h_dot = self.hyst_k * (up * (1.0 - x[1]) - down * x[1])
        else:
            h_dot = jnp.zeros_like(a)
        qs = ad.qbar * self.S + 1e-6
        info = {
            "CL": totals["LIFT"] * LBF / qs,
            "CD": totals["DRAG"] * LBF / qs,
            "x_dot": jnp.stack([alpha_f_dot, h_dot]),
            "terms": terms,
        }
        return f_b, m_b, info
