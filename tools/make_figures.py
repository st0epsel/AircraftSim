"""Generate the figures of docs/concepts/ from the simulator's own code (media/*.png).

    uv sync --extra tools                      # matplotlib + scipy (via AeroSandbox)
    uv run python tools/make_figures.py        # all figures (a few minutes on a laptop CPU)
    uv run python tools/make_figures.py modes drop_test   # selected ones

Every figure is computed from the current models, so re-running this script after a model
change keeps the documentation in step with the code. Numbers quoted in the docs (mode
table, drop-test loads, integrator errors) are also written to media/figures.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

# float64 everywhere, except in the child process that measures RK4 in float32
F32_CHILD = os.environ.get("AIRCRAFTSIM_FIG_F32") == "1"
jax.config.update("jax_enable_x64", not F32_CHILD)

from aircraftsim.aircraft import REGISTRY  # noqa: E402
from aircraftsim.fdm.integrators import INTEGRATORS  # noqa: E402
from aircraftsim.fdm.rigid_body import RigidBodyState  # noqa: E402
from aircraftsim.fdm.trim import linearize, trim_fixed_wing  # noqa: E402
from aircraftsim.fdm.types import Command, Environment  # noqa: E402
from aircraftsim.fdm.vehicle import AirData, step, substeps  # noqa: E402
from aircraftsim.sim.crash import contact_peaks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "media"
DEG = np.pi / 180
G0 = 9.80665
KEY = jax.random.PRNGKey(0)
C = ["#2f6db5", "#e0782a", "#3a9a4f", "#b5405a", "#7a5cb8", "#8a6d3b", "#4a4a4a"]
NAMES = {
    "aerosonde": "Aerosonde (11 kg)",
    "c172p": "Cessna 172P",
    "flying_wing": "Flying wing (0.85 kg)",
    "quad_x250": "Quad 250 (0.6 kg)",
}
TRIM = {"aerosonde": (25.0, 150.0), "c172p": (50.0, 300.0), "flying_wing": (14.0, 60.0)}
NUMBERS: dict = {}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    MEDIA.mkdir(exist_ok=True)
    fig.savefig(MEDIA / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("  wrote", f"media/{name}.png")


_vehicles: dict = {}
_trims: dict = {}


def vehicle(name):
    if name not in _vehicles:
        _vehicles[name] = REGISTRY[name].build()
    return _vehicles[name]


def trimmed(name):
    if name not in _trims:
        v = vehicle(name)
        _trims[name] = trim_fixed_wing(v, *TRIM[name], Environment.make())
    return _trims[name]


def airdata(alpha, beta=0.0, V=30.0, rho=1.225, h=300.0):
    a, b = jnp.asarray(alpha), jnp.asarray(beta)
    v_rel = V * jnp.stack([jnp.cos(a) * jnp.cos(b), jnp.sin(b), jnp.sin(a) * jnp.cos(b)])
    return AirData(
        rho=jnp.asarray(rho),
        speed_of_sound=jnp.asarray(340.3),
        v_rel_b=v_rel,
        airspeed=jnp.asarray(V),
        airspeed_safe=jnp.sqrt(jnp.asarray(V) ** 2 + 0.25),
        alpha=a,
        beta=b,
        qbar=jnp.asarray(0.5 * rho * V * V),
        mach=jnp.asarray(V / 340.3),
        altitude=jnp.asarray(h),
        height_agl=jnp.asarray(h),
    )


def aero_cl_cd(name, alphas, hyst=0.0, h=300.0, de=0.0):
    """CL, CD, Cm over alpha with neutral surfaces (or elevator ``de``), zero rates (out of
    ground effect)."""
    v = vehicle(name)
    aero = v.aero
    cl, cd, cm = [], [], []
    for a in alphas:
        ad = airdata(a, h=h)
        zero = jnp.zeros(3)
        act = jnp.asarray([0.0, de, 0.0, 0.0])
        if name == "c172p":
            f_b, m_b, info = aero.forces_moments(
                ad, zero, act, jnp.asarray(h), x=jnp.asarray([a, hyst])
            )
            cm.append(float(m_b[1]) / (float(ad.qbar) * float(aero.S) * float(aero.c)))
        else:
            co = aero.coefficients(ad, zero, act, jnp.asarray(h))
            info = {"CL": co[2], "CD": co[0]}
            cm.append(float(co[4]))
        cl.append(float(info["CL"]))
        cd.append(float(info["CD"]))
    return np.array(cl), np.array(cd), np.array(cm)


# =========================================================================== dynamics
def fig_frames():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-2.6, 3.2)
        ax.set_ylim(-2.0, 2.2)

    def arrow(ax, p, d, color, label, lw=2, off=(0.08, 0.08), ha="left", ls="-"):
        ax.add_patch(
            FancyArrowPatch(
                p,
                (p[0] + d[0], p[1] + d[1]),
                arrowstyle="-|>",
                mutation_scale=14,
                color=color,
                lw=lw,
                linestyle=ls,
            )
        )
        ax.text(p[0] + d[0] + off[0], p[1] + d[1] + off[1], label, color=color, ha=ha, fontsize=10)

    # --- side view: body x forward (right on paper), body z down
    th = 12 * DEG  # pitch attitude
    a = 7 * DEG  # angle of attack -> flight path angle gamma = theta - alpha
    rot = lambda v, t: (v[0] * np.cos(t) - v[1] * np.sin(t), v[0] * np.sin(t) + v[1] * np.cos(t))  # noqa: E731
    body = [
        (-1.6, 0.05),
        (1.4, 0.1),
        (1.7, 0.0),
        (1.4, -0.15),
        (-1.6, -0.1),
        (-1.9, 0.5),
        (-1.6, 0.5),
    ]
    ax1.add_patch(Polygon([rot(p, th) for p in body], closed=True, fc="#dfe6ef", ec="#7a8899"))
    o = (0.0, 0.0)
    arrow(ax1, o, rot((2.4, 0), th), C[0], r"$x_b$ (forward)")
    arrow(ax1, o, rot((0, -1.25), th), C[0], r"$z_b$ (down)", off=(0.12, -0.05))
    gam = th - a
    arrow(ax1, o, rot((2.2, 0), gam), C[1], r"$V$ (rel. wind)", off=(0.05, -0.3))
    arrow(ax1, o, rot((0, 1.5), gam), C[2], "L  (⊥ V)", off=(-0.15, 0.08))
    arrow(ax1, o, rot((-1.0, 0), gam), C[3], "D  (∥ −V)", off=(-0.35, -0.32))
    arrow(ax1, o, (0, -1.75), C[6], "W = mg\n(NED down)", off=(-0.12, -0.35), ha="right")
    tail = rot((-2.45, -0.3), th)
    arrow(ax1, tail, rot((0.75, 0), th), C[4], "", lw=1.8)
    ax1.text(tail[0] - 0.05, tail[1] - 0.3, "T (pusher, along $x_b$)", color=C[4], fontsize=9)
    t = np.linspace(gam, th, 20)
    ax1.plot(1.3 * np.cos(t), 1.3 * np.sin(t), color=C[1], lw=1)
    ax1.text(1.38, 0.24, r"$\alpha$", color=C[1], fontsize=12)
    ax1.plot([-0.5, 3.0], [0, 0], color="#999", lw=0.8, ls="--")
    t = np.linspace(0, th, 20)
    ax1.plot(2.6 * np.cos(t), 2.6 * np.sin(t), color=C[0], lw=1)
    ax1.text(2.65, 0.25, r"$\theta$", color=C[0], fontsize=12)
    ax1.set_title("Side view: angle of attack, forces in the symmetry plane")
    # --- top view: body x forward (up on paper), body y right
    wing = [(-0.25, -2.0), (0.25, -2.0), (0.4, 0), (0.25, 2.0), (-0.25, 2.0)]
    ax2.add_patch(
        Polygon([(p[1] * 0.6, p[0]) for p in wing], closed=True, fc="#dfe6ef", ec="#7a8899")
    )
    ax2.add_patch(
        Polygon(
            [(-0.12, 1.6), (0.12, 1.6), (0.15, -1.7), (-0.15, -1.7)], fc="#c9d3df", ec="#7a8899"
        )
    )
    b = 15 * DEG
    arrow(ax2, (0, 0), (0, 2.0), C[0], r"$x_b$", off=(0.08, -0.1))
    arrow(ax2, (0, 0), (1.9, 0), C[0], r"$y_b$ (right)", off=(-0.3, 0.12))
    arrow(ax2, (0, 0), (1.9 * np.sin(b), 1.9 * np.cos(b)), C[1], r"$V$", off=(0.08, -0.1))
    t = np.linspace(np.pi / 2 - b, np.pi / 2, 20)
    ax2.plot(1.2 * np.cos(t), 1.2 * np.sin(t), color=C[1], lw=1)
    ax2.text(0.22, 1.25, r"$\beta$", color=C[1], fontsize=12)
    ax2.text(-2.5, -1.9, "relative wind from the right: v > 0, β > 0", color="#555", fontsize=8.5)
    ax2.set_title("Top view: sideslip")
    fig.text(
        0.5,
        0.01,
        "α = atan2(w, u),  β = atan2(v, √(u² + w²)),  "
        "(u, v, w) = body-axis velocity relative to the air",
        ha="center",
        fontsize=9,
        color="#444",
    )
    save(fig, "frames_alpha_beta")


def fig_force_flow():
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    ax.axis("off")
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.6, 4.6)

    def box(x, y, w, h, text, color):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#556", lw=1)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6)

    def link(p, q, text=""):
        ax.add_patch(
            FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color="#445", lw=1.1)
        )
        if text:
            ax.text(
                (p[0] + q[0]) / 2,
                (p[1] + q[1]) / 2 + 0.08,
                text,
                fontsize=7.5,
                ha="center",
                color="#445",
            )

    # once per step (zero-order hold)
    box(0.1, 3.3, 1.5, 0.9, "Command\nsticks, mode,\ntrim, aux", "#f3e6c8")
    box(2.0, 3.3, 1.7, 0.9, "controller()\nmixer, PID, limits", "#f3e6c8")
    # evaluated at every RK4 stage
    box(0.1, 1.5, 1.5, 1.0, "State\nrb, act, ext,\nctrl, gust, t", "#dce8f5")
    box(2.0, 1.5, 1.7, 1.0, "air_data()\nV, α, β, q̄, ρ,\nMach, h_agl", "#dce8f5")
    box(4.1, 3.3, 1.7, 0.9, "actuators\nlag + rate limit", "#e3f0dd")
    box(6.3, 3.0, 1.8, 0.7, "propulsion\nthrust, torque, Ω̇", "#e3f0dd")
    box(6.3, 2.1, 1.8, 0.7, "aerodynamics\nforces, moments", "#e3f0dd")
    box(6.3, 1.2, 1.8, 0.7, "ground contact\nsprings, friction", "#e3f0dd")
    box(6.3, 0.3, 1.8, 0.7, "env. perturbation\nF_ext, M_ext", "#e3f0dd")
    box(8.6, 1.5, 1.5, 1.0, "Σ F, Σ M\n(body, about CG)\n+ gravity", "#f5dcdc")
    box(10.5, 1.5, 1.9, 1.0, "rigid body\nNewton–Euler\nṗ, v̇, q̇, ω̇", "#f5dcdc")
    box(10.5, 3.3, 1.9, 0.9, "RK4 over\n(rb, act, ext)\n4 evaluations / step", "#ece3f5")
    link((1.6, 3.75), (2.0, 3.75))
    link((0.85, 2.5), (2.4, 3.3))
    link((1.6, 2.0), (2.0, 2.0))
    link((3.7, 3.75), (4.1, 3.75), "act_cmd")
    link((5.8, 3.6), (6.3, 3.4), "throttle")
    link((5.8, 3.45), (6.3, 2.55), "δ surfaces")
    link((3.7, 2.15), (6.3, 3.15))
    link((3.7, 2.0), (6.3, 2.4))
    link((3.7, 1.75), (6.3, 1.55), "h, v (per point)")
    for y in (3.35, 2.45, 1.55, 0.65):
        link((8.1, y), (8.6, 2.0))
    link((10.1, 2.0), (10.5, 2.0))
    link((11.45, 2.5), (11.45, 3.3), "derivatives")
    # feedback path routed below the diagram
    ax.plot([12.4, 12.55, 12.55, 0.85], [3.75, 3.75, -0.35, -0.35], color="#445", lw=1.1)
    link((0.85, -0.35), (0.85, 1.5))
    ax.text(
        6.5,
        -0.28,
        "next state, after 4 stages; dt = 1/physics_hz",
        ha="center",
        fontsize=7.8,
        color="#445",
    )
    ax.text(2.9, 4.35, "once per step (zero-order hold)", ha="center", fontsize=8.2, color="#445")
    ax.text(
        7.2, 4.35, "vehicle.dynamics(): at every RK4 stage", ha="center", fontsize=8.2, color="#445"
    )
    ax.set_title("One physics step: step(vehicle, env, state, cmd, key, dt)")
    save(fig, "step_dataflow")


def _shares(vec, lam, V, omega_ext):
    """(rigid-body share, longitudinal share, lateral share) of one eigenvector.

    Components are compared as angle equivalents: velocities / V, quaternion parts × 2
    (half angles), body rates / |λ|, positions · |λ| / V (since ẋ = λ x), actuator
    propeller speed relative to its trim value. Propeller-speed modes come out with a small
    rigid-body share and are dropped.
    """
    w = np.abs(vec).copy()
    li = max(abs(lam), 1e-9)
    w[0:3] *= li / V
    w[3:6] /= V
    w[6:10] *= 2
    w[10:13] /= li
    w[13:] /= np.maximum(np.abs(omega_ext), 1.0)
    e = w**2
    lon = e[[0, 2, 3, 5, 8, 11]].sum()  # x, z, u, w, pitch, q
    lat = e[[1, 4, 7, 9, 10, 12]].sum()  # y, v, roll, yaw, p, r
    return (lon + lat) / e.sum(), lon / (lon + lat), lat / (lon + lat)


def classify_modes(name):
    """Name the classical rigid-body modes of a trimmed fixed-wing from the linearized step.

    Actuator, gust and time states are removed first: in manual mode nothing in the rigid
    body feeds back into them, so the step Jacobian is block-triangular and the remaining
    eigenvalues are exactly the airframe's (with propeller-speed dynamics kept).
    """
    v = vehicle(name)
    tr = trimmed(name)
    env = Environment.make()
    V = TRIM[name][0]
    dt = 1e-3
    a, _, _ = linearize(v, env, tr.state, tr.command(v), dt)
    n_act, n_ext = tr.state.act.size, tr.state.ext.size
    # flattened SimState: rb (13), act, ext, ctrl, gust, t
    keep = np.r_[0:13, 13 + n_act : 13 + n_act + n_ext]
    w, vecs = np.linalg.eig(np.asarray(a)[np.ix_(keep, keep)])
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.log(w.astype(complex)) / dt
    omega_ext = np.asarray(tr.state.ext)
    groups = {"lon_osc": [], "lon_real": [], "lat_osc": [], "lat_real": []}
    for i, li in enumerate(lam):
        # heading / position / altitude modes are at |λ| < 1e-4; a near-neutral spiral (flying
        # wing, ~1e-3) is kept, but only used when there is no slower-than-roll mode above 3e-3
        if not np.isfinite(li) or abs(li) < 1e-3 or abs(li) > 200 or li.imag < -1e-6:
            continue
        rb, lon, lat = _shares(vecs[:, i], li, V, omega_ext)
        if rb < 0.5:
            continue
        kind = ("lon" if lon > lat else "lat") + ("_osc" if abs(li.imag) > 1e-6 else "_real")
        groups[kind].append(li)
    out = []
    lon_osc = sorted(groups["lon_osc"], key=abs)
    if len(lon_osc) >= 2:
        out += [("short period", lon_osc[-1]), ("phugoid", lon_osc[0])]
    elif lon_osc:  # the other pair split into two real roots (heavily damped)
        slow = abs(lon_osc[0]) < 2.0
        out.append(("phugoid" if slow else "short period", lon_osc[0]))
        out += [
            ("short period (real)" if slow else "phugoid (real)", x)
            for x in sorted(groups["lon_real"], key=lambda x: x.real)[:2]
        ]
    if groups["lat_osc"]:
        out.append(("dutch roll", max(groups["lat_osc"], key=lambda x: abs(x.imag))))
    lat_real = sorted(groups["lat_real"], key=lambda x: x.real)
    if lat_real:
        out.append(("roll subsidence", lat_real[0]))
    slow = [x for x in lat_real[1:] if abs(x) < 1.0]
    spiral = [x for x in slow if abs(x) >= 3e-3] or slow
    if spiral:
        out.append(("spiral", spiral[-1]))
    return out


def fig_modes():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    table = []
    marker = {
        "short period": "o",
        "phugoid": "s",
        "dutch roll": "D",
        "roll subsidence": "^",
        "spiral": "v",
        "short period (real)": "o",
        "phugoid (real)": "s",
    }
    for k, name in enumerate(TRIM):
        for mode, lam in classify_modes(name):
            wn = abs(lam)
            zeta = -lam.real / wn if wn > 0 else 1.0
            row = {
                "aircraft": name,
                "mode": mode,
                "re": lam.real,
                "im": lam.imag,
                "wn": wn,
                "zeta": zeta,
            }
            if abs(lam.imag) > 1e-6:
                row["period_s"] = 2 * np.pi / abs(lam.imag)
            else:
                row["time_constant_s"] = -1 / lam.real
            table.append(row)
            for axi in ax:
                axi.plot(
                    lam.real,
                    abs(lam.imag),
                    marker[mode],
                    color=C[k],
                    ms=7,
                    mfc="none" if "spiral" in mode else C[k],
                    label=f"{NAMES[name]}: {mode}",
                )
    lim = max(abs(r["re"]) for r in table) * 1.08
    ax[0].set_xlim(-lim, 2)
    ax[0].set_ylim(-0.5, max(r["im"] for r in table) * 1.15)
    ax[1].set_xlim(-1.0, 0.25)
    ax[1].set_ylim(-0.1, 3.6)
    ax[1].set_title("Zoom: phugoid, spiral, dutch roll")
    ax[0].set_title("Rigid-body modes at trim (upper half plane)")
    for axi in ax:
        axi.axvline(0, color="k", lw=0.8)
        axi.set_xlabel("Re λ [1/s]  (left = stable)")
        axi.set_ylabel("Im λ [rad/s]")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.2))
    NUMBERS["modes"] = table
    save(fig, "modes_pole_map")


# ======================================================================= aerodynamics
def fig_lift_curves():
    alphas = np.linspace(-20, 60, 161) * DEG
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for k, name in enumerate(["aerosonde", "flying_wing", "c172p"]):
        cl, cd, cm = aero_cl_cd(name, alphas)
        ax[0].plot(alphas / DEG, cl, color=C[k], label=NAMES[name])
        ax[1].plot(alphas / DEG, cd, color=C[k])
        ax[2].plot(alphas / DEG, cm, color=C[k])
        if name == "c172p":
            cl1, cd1, cm1 = aero_cl_cd(name, alphas, hyst=1.0)
            ax[0].plot(
                alphas / DEG,
                cl1,
                color=C[k],
                ls="--",
                label="C172P, stalled branch (hysteresis = 1)",
            )
    # flying wing: the CFD runs the coefficients were fitted to (elevons undeflected, i.e.
    # without the rigged reflex) against the model with the reflex undone
    spec = json.loads((ROOT / "src/aircraftsim/aircraft/data/flying_wing.json").read_text())
    pts = spec["cfd_fit"]["points"]
    k = 1
    a_c = np.asarray(pts["alpha"]) / DEG
    a_m = np.linspace(-2, 16, 60) * DEG
    cl1, cd1, cm1 = aero_cl_cd("flying_wing", a_m, de=-spec["elevon_reflex_deg"] * DEG)
    for i, (y_m, y_c) in enumerate(((cl1, pts["CL"]), (cd1, pts["CD"]), (cm1, pts["Cm_cg"]))):
        ax[i].plot(
            a_m / DEG,
            y_m,
            color=C[k],
            ls=":",
            lw=1.2,
            label="flying wing, elevons undeflected (no reflex)" if i == 0 else None,
        )
        ax[i].plot(a_c, y_c, "x", color=C[k], ms=4.5,
                   label="flying wing CFD (8.5 + 14 m/s)" if i == 0 else None)  # fmt: skip
    ax[0].set_ylabel("C_L")
    ax[1].set_ylabel("C_D")
    ax[2].set_ylabel("C_m about the CG")
    for a in ax:
        a.set_xlabel("α [deg]")
        a.axhline(0, color="k", lw=0.6)
    ax[0].set_title("Lift: linear, then stall")
    ax[1].set_title("Drag")
    ax[2].set_title("Pitching moment (δe = 0)")
    ax[0].legend(fontsize=7.5)
    save(fig, "lift_drag_moment_vs_alpha")


def fig_stall_hysteresis():
    v = vehicle("c172p")
    aero = v.aero
    lo, hi = (float(x) for x in aero.hyst_limits)
    t = np.linspace(0, 40, 4001)
    dt = t[1] - t[0]
    alpha = np.where(t < 20, t / 20 * 26, (40 - t) / 20 * 26) * DEG
    h = 0.0
    cl, hs = [], []
    zero = jnp.zeros(3)
    f = jax.jit(
        lambda a, hh: aero.forces_moments(
            airdata(a), zero, jnp.zeros(4), jnp.asarray(300.0), x=jnp.stack([a, hh])
        )[2]
    )
    for a in alpha:
        info = f(a, h)
        h = h + dt * float(info["x_dot"][1])
        cl.append(float(info["CL"]))
        hs.append(h)
    cl, hs = np.array(cl), np.array(hs)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    up, dn = t < 20, t >= 20
    ax[0].plot(alpha[up] / DEG, cl[up], color=C[0], label="α increasing")
    ax[0].plot(alpha[dn] / DEG, cl[dn], color=C[3], label="α decreasing")
    ax[0].set_xlabel("α [deg]")
    ax[0].set_ylabel("C_L")
    ax[0].set_title("C172P lift through a slow stall and recovery")
    ax[0].legend()
    ax[1].plot(alpha[up] / DEG, hs[up], color=C[0])
    ax[1].plot(alpha[dn] / DEG, hs[dn], color=C[3])
    for x in (lo, hi):
        ax[1].axvline(x / DEG, color="#888", ls=":")
    ax[1].text(hi / DEG + 0.3, 0.5, "α_max", color="#555")
    ax[1].text(lo / DEG + 0.3, 0.5, "α_min", color="#555")
    ax[1].set_xlabel("α [deg]")
    ax[1].set_ylabel("hysteresis state h")
    ax[1].set_title("Smooth bistable switch (JSBSim: hard switch)")
    save(fig, "stall_hysteresis")


def fig_drag():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    alphas = np.linspace(-4, 14, 60) * DEG
    for k, name in enumerate(["aerosonde", "flying_wing", "c172p"]):
        cl, cd, _ = aero_cl_cd(name, alphas)
        ax[0].plot(cd, cl, color=C[k], label=NAMES[name])
    ax[0].set_xlabel("C_D")
    ax[0].set_ylabel("C_L")
    ax[0].set_title("Drag polars (out of ground effect)")
    ax[0].legend()
    # drag breakdown in level flight for the flying wing
    v = vehicle("flying_wing")
    a = v.aero
    S, b, e, cd0 = (float(x) for x in (a.S, a.b, a.e, a.CD0))
    W = float(v.mass) * G0
    V = np.linspace(8, 30, 200)
    q = 0.5 * 1.225 * V**2
    cl = W / (q * S)
    d_par = q * S * cd0
    d_ind = q * S * cl**2 / (np.pi * e * b * b / S)
    ax[1].plot(V, d_par, color=C[0], label="zero-lift (skin friction + form): ∝ V²")
    ax[1].plot(V, d_ind, color=C[1], label="lift-dependent (induced + profile): ∝ 1/V²")
    ax[1].plot(V, d_par + d_ind, color="k", label="total")
    i = int(np.argmin(d_par + d_ind))
    ax[1].plot(V[i], (d_par + d_ind)[i], "ko")
    ax[1].annotate(
        f"min. drag {V[i]:.1f} m/s, L/D = {W / (d_par + d_ind)[i]:.1f}",
        (V[i], (d_par + d_ind)[i]),
        xytext=(V[i] + 2, (d_par + d_ind)[i] + 0.6),
        fontsize=8,
    )
    ax[1].set_ylim(0, 2.5)
    ax[1].set_xlabel("airspeed [m/s]")
    ax[1].set_ylabel("drag [N]")
    ax[1].set_title("Flying wing: drag in level flight")
    ax[1].legend(fontsize=7.5)
    NUMBERS["flying_wing_min_drag"] = {"V": float(V[i]), "L_over_D": float(W / (d_par + d_ind)[i])}
    save(fig, "drag_polar_and_breakdown")


def fig_ground_effect():
    hb = np.linspace(0.0, 1.2, 121)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, name in enumerate(["aerosonde", "flying_wing"]):
        a = vehicle(name).aero
        b = float(a.b)
        lift, drag = zip(
            *[(float(x), float(y)) for x, y in (a.ground_effect(jnp.asarray(h * b)) for h in hb)],
            strict=True,
        )
        ar = b * b / float(a.S)
        ax[0].plot(hb, lift, color=C[k], label=f"{NAMES[name]} (AR {ar:.1f}), our model")
        ax[1].plot(hb, drag, color=C[k], label=f"{NAMES[name]}, our model")
    spec = json.loads((ROOT / "src/aircraftsim/aircraft/data/c172p.json").read_text())
    fn = {f["name"]: f["expr"] for f in spec["functions"]}
    for key, axi, lab in (
        ("aero/function/kCLge", ax[0], "C172P (JSBSim table kCLge)"),
        ("aero/function/kCDge", ax[1], "C172P (JSBSim table kCDge, × CD_wbh)"),
    ):
        ex = fn[key]
        axi.plot(ex["grids"][0], ex["data"], "o-", color=C[2], ms=3, label=lab)
    ax[0].set_ylabel("lift factor")
    ax[1].set_ylabel("induced-drag factor φ")
    ax[0].set_title("Ground effect: more lift…")
    ax[1].set_title("…and less induced drag near the ground")
    for a in ax:
        a.set_xlabel("wing height above ground / span  (h / b)")
        a.legend(fontsize=7.5)
    save(fig, "ground_effect")


# ======================================================================== turbulence
def fig_turbulence():
    from scipy.signal import welch

    from aircraftsim.fdm.atmosphere import turbulence_step

    V, dt, T = 25.0, 1 / 240, 600.0
    L = np.array([200.0, 200.0, 50.0])
    sig = np.array([1.5, 1.5, 1.5])
    n = int(T / dt)

    @jax.jit
    def run(key):
        def body(g, k):
            g2 = turbulence_step(g, jnp.asarray(V), jnp.asarray(sig), jnp.asarray(L), k, dt)
            return g2, g2

        return jax.lax.scan(body, jnp.zeros(3), jax.random.split(key, n))[1]

    g = np.asarray(run(KEY))
    t = np.arange(n) * dt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, lab in enumerate(["north", "east", "down"]):
        m = t < 60
        ax[0].plot(t[m], g[m, i], color=C[i], lw=0.8, label=f"{lab} (L = {L[i]:.0f} m)")
    ax[0].set_xlabel("t [s]")
    ax[0].set_ylabel("gust velocity [m/s]")
    ax[0].set_title(f"Gust time series, σ = 1.5 m/s, V = {V:.0f} m/s")
    ax[0].legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    f, p_u = welch(g[:, 0], fs=1 / dt, nperseg=2**14)
    _, p_w = welch(g[:, 2], fs=1 / dt, nperseg=2**14)
    s = sig[0]
    tau_u, tau_w = L[0] / V, L[2] / V
    dryden_u = 4 * s**2 * tau_u / (1 + (2 * np.pi * f * tau_u) ** 2)
    x = 2 * np.pi * f * tau_w
    dryden_w = 2 * s**2 * tau_w * (1 + 3 * x**2) / (1 + x**2) ** 2
    ax[1].loglog(f[1:], p_u[1:], color=C[0], lw=0.8, alpha=0.6, label="simulated, horizontal axis")
    ax[1].loglog(
        f[1:], dryden_u[1:], color=C[0], lw=1.8, label="Dryden longitudinal (= our process)"
    )
    ax[1].loglog(f[1:], p_w[1:], color=C[2], lw=0.8, alpha=0.6, label="simulated, vertical axis")
    ax[1].loglog(
        f[1:], dryden_w[1:], color=C[2], lw=1.8, ls="--", label="Dryden vertical (2nd order)"
    )
    ax[1].set_xlim(1e-2, 20)
    ax[1].set_ylim(1e-6, 1e3)
    ax[1].set_xlabel("frequency [Hz]")
    ax[1].set_ylabel("PSD [(m/s)² / Hz]")
    ax[1].set_title("Spectra: first-order Gauss–Markov vs Dryden")
    ax[1].legend(fontsize=7.5)
    save(fig, "turbulence")


# ===================================================================== ground contact
def fig_contact_model():
    from aircraftsim.fdm.smooth import softplus

    v = vehicle("aerosonde")
    c = v.contacts
    k, cdamp = float(c.stiffness[1]), float(c.damping[1])
    ps, fs = float(c.pen_scale), float(c.force_scale)
    d = np.linspace(-0.004, 0.03, 400)
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
    for zd, col, lab in (
        (0.0, C[0], "ż = 0"),
        (0.5, C[1], "ż = +0.5 m/s (compressing)"),
        (-0.5, C[2], "ż = −0.5 m/s (extending)"),
    ):
        pen = softplus(jnp.asarray(d), 1.0 / ps)
        gate = jax.nn.sigmoid(jnp.asarray(d) / ps)
        n = softplus(k * pen + cdamp * gate * zd, 1.0 / fs) * gate
        ax[0].plot(d * 1000, np.asarray(n), color=col, label=lab)
    ax[0].plot(d * 1000, np.maximum(0, k * d), color="k", ls=":", label="ideal spring max(0, k d)")
    ax[0].set_xlabel("penetration d [mm]")
    ax[0].set_ylabel("normal force [N]")
    ax[0].set_title("Normal force: smooth spring–damper (never pulls)")
    ax[0].legend(fontsize=7.5)
    vs = np.linspace(-0.4, 0.4, 400)
    eps = float(c.v_eps)
    ax[1].plot(
        vs, -vs / np.sqrt(vs**2 + eps**2), color=C[0], label=f"ours: −v / √(v² + ε²), ε = {eps} m/s"
    )
    ax[1].plot(vs, -np.sign(vs), color="k", ls=":", label="Coulomb: −sign(v)")
    ax[1].set_xlabel("slip velocity v [m/s]")
    ax[1].set_ylabel("friction force / (μ N)")
    ax[1].set_title("Friction: smooth Coulomb")
    ax[1].legend(fontsize=7.5, loc="lower left")
    # touchdown time history
    env = Environment.make()
    h0 = 0.15
    rb = RigidBodyState.make(pos=(0, 0, -(0.35 + h0)))
    s = v.make_state(rb)
    cmd = Command.make(throttle=0.0, arm=0.0)
    dt = 1 / 240

    def body(s, _):
        s2, out = step(v, env, s, cmd, KEY, dt)
        return s2, (out["gear_load"], out["contact_vn"][1], out["height_agl"])

    _, (load, vn, hh) = jax.jit(lambda s: jax.lax.scan(body, s, None, length=240))(s)
    t = np.arange(240) * dt
    W = float(v.mass) * G0
    ax[2].plot(t, np.asarray(load) / W, color=C[3], label="contact load / weight")
    ax[2].plot(t, np.asarray(vn), color=C[0], label="main-wheel speed into ground [m/s]")
    ax[2].set_xlabel("t [s]")
    ax[2].set_ylabel("load / weight,  speed [m/s]")
    ax[2].set_title(f"Aerosonde dropped from {h0 * 100:.0f} cm")
    ax[2].legend(fontsize=7.5)
    save(fig, "contact_model")


def gear_level_pitch(v, gear) -> float:
    """Pitch at which all gear points touch together (same as tests/test_crash.py)."""
    pts = np.asarray(v.contacts.points)[np.asarray(gear)]
    th = np.linspace(-0.2, 0.2, 4001)
    z = -pts[:, 0, None] * np.sin(th) + pts[:, 2, None] * np.cos(th)
    return float(th[np.argmin(np.ptp(z, axis=0))])


def fig_drop_test():
    from aircraftsim.fdm.rotations import quat_from_euler, quat_to_dcm

    env = Environment.make()
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    res = {}
    sinks = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    for k, name in enumerate(["aerosonde", "flying_wing", "quad_x250", "c172p"]):
        e = REGISTRY[name]
        v = vehicle(name)
        dt = 1 / e.physics_hz
        W = float(v.mass) * G0
        th_gear = gear_level_pitch(v, e.crash.gear)
        res[name] = {
            "sink": sinks.tolist(),
            "vn_gear": e.crash.vn_gear,
            "load_limit": e.crash.load_factor,
            "gear_level_pitch_deg": th_gear / DEG,
        }
        for att, th, ls in (("all_gear", th_gear, "-"), ("level", 0.0, "--")):
            if att == "level" and abs(th_gear) < 0.2 * DEG:
                continue  # same drop
            q = quat_from_euler(0.0, th, 0.0)
            zmax = float((np.asarray(v.contacts.points) @ np.asarray(quat_to_dcm(q)).T)[:, 2].max())
            loads = []
            for vs in sinks:
                h = vs**2 / (2 * G0)
                s = v.make_state(RigidBodyState.make(pos=(0, 0, -(zmax + h)), quat=q))
                n = int((np.sqrt(2 * h / G0) + 0.4) / dt)
                _, out = substeps(v, env, s, Command.make(arm=0.0), KEY, dt, n, peaks=contact_peaks)
                loads.append(float(out["peaks"]["gear_load"]) / W)
            lab = NAMES[name] + ("" if att == "all_gear" else ", fuselage level")
            ax.plot(
                sinks, loads, "o" + ls, color=C[k], ms=3.5, label=lab, lw=1.6 if ls == "-" else 1
            )
            res[name]["load_factor_" + att] = loads
        ax.axvline(e.crash.vn_gear, color=C[k], ls=":", lw=1)
        ax.plot([e.crash.vn_gear], [e.crash.load_factor], "x", color=C[k], ms=8, mew=2)
    ax.set_xlabel("touchdown sink speed [m/s]")
    ax.set_ylabel("peak gear load / weight")
    ax.set_title(
        "Drop tests, all gear touching together: peak load vs sink rate\n"
        "(dotted: sink limit vn_gear, ×: load-factor backstop)"
    )
    ax.legend(fontsize=7.5)
    NUMBERS["drop_test"] = res
    save(fig, "drop_test")


# ======================================================================== integration
def rk2(f, x, dt):
    k1, aux = f(x)
    xm = jax.tree.map(lambda a, b: a + 0.5 * dt * b, x, k1)
    k2, _ = f(xm)
    return jax.tree.map(lambda a, b: a + dt * b, x, k2), aux


def semi_implicit_euler(f, x, dt):
    """Velocities first, then positions with the *new* velocities (MuJoCo's default)."""
    k1, aux = f(x)
    rb, act, ext = x
    d_rb, d_act, d_ext = k1
    rb_v = eqx.tree_at(
        lambda r: (r.vel, r.omega), rb, (rb.vel + dt * d_rb.vel, rb.omega + dt * d_rb.omega)
    )
    act2, ext2 = act + dt * d_act, ext + dt * d_ext
    k2, _ = f((rb_v, act2, ext2))  # only its kinematics (p_dot, q_dot) are used
    rb2 = eqx.tree_at(
        lambda r: (r.pos, r.quat), rb_v, (rb.pos + dt * k2[0].pos, rb.quat + dt * k2[0].quat)
    )
    return (rb2, act2, ext2), aux


INTEGRATORS.setdefault("rk2", rk2)
INTEGRATORS.setdefault("semi_implicit_euler", semi_implicit_euler)


def _rk4_float32(name, s0, cmd, hz, T):
    """Final positions of float32 RK4 runs, computed in a child process without x64."""
    from jax.flatten_util import ravel_pytree

    payload = {
        "name": name,
        "state": np.asarray(ravel_pytree(s0)[0]).tolist(),
        "cmd": np.asarray(ravel_pytree(cmd)[0]).tolist(),
        "hz": list(map(int, hz)),
        "T": T,
    }
    env = {**os.environ, "AIRCRAFTSIM_FIG_F32": "1"}
    r = subprocess.run(
        [sys.executable, __file__, "_rk4_f32"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return [np.asarray(p) for p in json.loads(r.stdout.strip().splitlines()[-1])]


def _rk4_f32_child():
    from jax.flatten_util import ravel_pytree

    p = json.loads(sys.stdin.read())
    v = REGISTRY[p["name"]].build()
    env = Environment.make()
    _, un_s = ravel_pytree(v.make_state(RigidBodyState.make()))
    _, un_c = ravel_pytree(Command.make())
    s0 = un_s(jnp.asarray(p["state"], jnp.float32))
    cmd = un_c(jnp.asarray(p["cmd"], jnp.float32))
    assert s0.rb.pos.dtype == jnp.float32
    out = []
    for f_hz in p["hz"]:
        s, _ = substeps(v, env, s0, cmd, KEY, 1.0 / f_hz, int(round(p["T"] * f_hz)))
        out.append(np.asarray(s.rb.pos, dtype=np.float64).tolist())
    print(json.dumps(out))


def fig_integrators():
    from jax.flatten_util import ravel_pytree
    from scipy.integrate import solve_ivp

    name = "aerosonde"
    v = vehicle(name)
    tr = trimmed(name)
    env = Environment.make()
    cmd = eqx.tree_at(
        lambda c: c.sticks, tr.command(v), tr.command(v).sticks.at[0].set(0.3).at[1].set(0.2)
    )
    T = 4.0
    act_cmd, _, _ = v.controller(tr.state, cmd, 1e-3)  # manual mode: constant over the run
    s0 = tr.state
    x0, unravel = ravel_pytree((s0.rb, s0.act, s0.ext))

    @jax.jit
    def rhs(x):
        rb, act, ext = unravel(x)
        d, _ = v.dynamics(rb, act, ext, act_cmd, cmd, env, jnp.zeros(3))
        return ravel_pytree(d)[0]

    ref = solve_ivp(
        lambda t, x: np.asarray(rhs(jnp.asarray(x))),
        (0, T),
        np.asarray(x0),
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
    )
    ref_pos = unravel(jnp.asarray(ref.y[:, -1]))[0].pos
    stages = {"euler": 1, "semi_implicit_euler": 1, "rk2": 2, "rk4": 4}
    labels = {
        "euler": "explicit Euler (1st order)",
        "semi_implicit_euler": "semi-implicit Euler (1st, MuJoCo)",
        "rk2": "midpoint RK2 (2nd order)",
        "rk4": "RK4 (4th order, ours)",
    }
    hz = np.array([30, 60, 120, 240, 480, 960, 1920, 3840])
    res = {}
    pos32 = _rk4_float32(name, s0, cmd, hz, T)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for k, integ in enumerate(stages):
        errs = []
        errs32 = (
            [float(np.linalg.norm(p - np.asarray(ref_pos))) for p in pos32]
            if integ == "rk4"
            else []
        )
        for f_hz in hz:
            dt = 1.0 / f_hz
            n = int(round(T * f_hz))
            s, _ = substeps(v, env, s0, cmd, KEY, dt, n, integrator=integ)
            errs.append(float(jnp.linalg.norm(s.rb.pos - ref_pos)))
        errs = np.maximum(np.array(errs), 1e-13)
        res[integ] = {"hz": hz.tolist(), "pos_error_m": errs.tolist()}
        ax[0].loglog(1 / hz, errs, "o-", color=C[k], ms=3.5, label=labels[integ])
        ax[1].loglog(stages[integ] * hz, errs, "o-", color=C[k], ms=3.5, label=labels[integ])
        if errs32:
            res["rk4_float32"] = {"hz": hz.tolist(), "pos_error_m": errs32}
            ax[0].loglog(1 / hz, errs32, "x--", color=C[k], ms=5, label="RK4 in float32")
            ax[1].loglog(4 * hz, errs32, "x--", color=C[k], ms=5)
    ax[0].axvline(1 / 240, color="#888", ls=":")
    ax[0].text(1 / 240 * 1.08, 3e-3, "our dt = 1/240 s", color="#555", fontsize=8, rotation=90)
    ax[0].set_xlabel("time step dt [s]")
    ax[0].set_ylabel("position error after 4 s [m]")
    ax[0].set_title("Convergence (Aerosonde, rolling pull-up)")
    ax[1].set_xlabel("dynamics evaluations per simulated second (cost)")
    ax[1].set_title("Accuracy per cost")
    ax[1].legend(fontsize=7.5, loc="lower left")
    NUMBERS["integrators"] = res
    save(fig, "integrator_convergence")


def _ground_state(name):
    e = REGISTRY[name]
    v = vehicle(name)
    env = Environment.make()
    dt = 1 / e.physics_hz
    zmax = float(np.asarray(v.contacts.points)[np.asarray(e.crash.gear), 2].max())
    s = v.make_state(RigidBodyState.make(pos=(0, 0, -zmax)))
    s, _ = substeps(v, env, s, Command.make(brake=1.0, arm=0.0), KEY, dt, int(2.0 / dt))
    return eqx.tree_at(lambda x: (x.rb.vel, x.rb.omega), s, (jnp.zeros(3), jnp.zeros(3)))


def fig_stability_regions():
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x, y = np.meshgrid(np.linspace(-4, 1, 600), np.linspace(-3.5, 3.5, 600))
    z = x + 1j * y
    polys = {
        "Euler": 1 + z,
        "RK2": 1 + z + z**2 / 2,
        "RK4": 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
    }
    for k, (lab, r) in enumerate(polys.items()):
        ax.contour(
            x, y, np.abs(r), levels=[1.0], colors=[C[6], C[5], C[0]][k], linewidths=[1, 1, 2]
        )
        ax.plot([], [], color=[C[6], C[5], C[0]][k], label=f"|R(λΔt)| = 1: {lab}")
    env = Environment.make()
    mk = {"air": "o", "ground": "s"}
    stab = {}
    for k, name in enumerate(["aerosonde", "flying_wing", "c172p", "quad_x250"]):
        e = REGISTRY[name]
        v = vehicle(name)
        dt = 1 / e.physics_hz
        states = {"ground": _ground_state(name)}
        if name in TRIM:
            states["air"] = trimmed(name).state
            cmd_air = trimmed(name).command(v)
        else:
            states["air"] = v.hover_state(10.0)
            cmd_air = Command.make(throttle=float(v.hover_throttle()), mode=1.0)
        for where, s in states.items():
            cmd = cmd_air if where == "air" else Command.make(brake=1.0, arm=0.0)
            a, _, _ = linearize(v, env, s, cmd, 1e-4)
            w = np.linalg.eigvals(np.asarray(a)).astype(complex)
            # drop states the step overwrites (|w| ~ 0: reset integrators, the radial
            # quaternion direction removed by renormalisation): not seen by the integrator
            w = w[np.abs(w) > 0.5]
            lam = np.log(w) / 1e-4
            lam = lam[np.abs(lam) > 1e-6]
            z = lam * dt
            stab[f"{name}/{where}"] = {
                "dt": dt,
                "min_re_lam_dt": float(z.real.min()),
                "max_abs_lam_dt": float(np.abs(z).max()),
            }
            ax.plot(
                (lam * dt).real,
                (lam * dt).imag,
                mk[where],
                color=C[k + 1],
                ms=4,
                alpha=0.8,
                label=f"{NAMES[name]}, {where} (dt = 1/{e.physics_hz:.0f} s)",
            )
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlim(-4, 1)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Re(λ Δt)")
    ax.set_ylabel("Im(λ Δt)")
    ax.set_title("Explicit stability regions and the models' eigenvalues × time step")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    NUMBERS["stability"] = stab
    save(fig, "stability_regions")


# ============================================================================ rotors
_prop_fns: dict = {}


def _steady_omega(prop, va, thr, rho=1.225):
    """Steady propeller speed (prop acceleration = 0) by bracketing + Brent's method."""
    from scipy.optimize import brentq

    key = id(prop)
    if key not in _prop_fns:
        _prop_fns[key] = jax.jit(lambda w, v_, t_, r_: prop.dynamics(w, v_, t_, r_))
    f = _prop_fns[key]
    g = lambda w: float(f(jnp.asarray(w), jnp.asarray(va), jnp.asarray(thr), jnp.asarray(rho))[0])  # noqa: E731
    lo, hi = 1.0, 100.0
    while g(hi) > 0:
        hi *= 2
    w = brentq(g, lo, hi, xtol=1e-6) if g(lo) > 0 else lo
    _, tp, qp = f(jnp.asarray(w), jnp.asarray(va), jnp.asarray(thr), jnp.asarray(rho))
    return w, float(tp), float(qp)


def fig_prop_curves():
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
    j = np.linspace(0, 1.0, 100)
    e = vehicle("aerosonde").prop
    ct = e.CT[0] + e.CT[1] * j + e.CT[2] * j * j
    cq = e.CQ[0] + e.CQ[1] * j + e.CQ[2] * j * j
    cp = 2 * np.pi * np.asarray(cq)
    ax[0].plot(j, ct, color=C[0], label="C_T, electric props (Aerosonde / flying wing)")
    ax[0].plot(j, cp, color=C[0], ls="--", label="C_P")
    p = vehicle("c172p").prop
    ax[0].plot(
        np.asarray(p.J_grid), np.asarray(p.CT_table), color=C[2], label="C_T, C172P (JSBSim table)"
    )
    ax[0].plot(np.asarray(p.J_grid), np.asarray(p.CP_table), color=C[2], ls="--", label="C_P")
    ax[0].set_xlim(0, 1.0)
    ax[0].set_ylim(-0.02, 0.12)
    ax[0].set_xlabel("advance ratio J = V / (n D)")
    ax[0].set_title("Propeller coefficients")
    ax[0].legend(fontsize=7)
    eta_e = np.where(cp > 1e-4, j * np.asarray(ct) / cp, np.nan)
    ax[1].plot(j, np.clip(eta_e, 0, 1), color=C[0], label="electric props")
    jg = np.asarray(p.J_grid)
    eta_c = np.where(
        np.asarray(p.CP_table) > 1e-4, jg * np.asarray(p.CT_table) / np.asarray(p.CP_table), np.nan
    )
    ax[1].plot(jg, np.clip(eta_c, 0, 1), color=C[2], label="C172P")
    ax[1].set_xlim(0, 1.0)
    ax[1].set_xlabel("J")
    ax[1].set_ylabel("efficiency η = J C_T / C_P")
    ax[1].set_title("Propeller efficiency")
    ax[1].legend(fontsize=7.5)
    # thrust available vs airspeed at full / half throttle, and thrust required (trim)
    res = {}
    for k, name in enumerate(["flying_wing", "aerosonde", "c172p"]):
        v = vehicle(name)
        W = float(v.mass) * G0
        vmax = {"flying_wing": 30, "aerosonde": 40, "c172p": 75}[name]
        Vs = np.linspace(0, vmax, 16)
        for thr, ls in ((1.0, "-"), (0.5, ":")):
            T = [_steady_omega(v.prop, V, thr)[1] / W for V in Vs]
            ax[2].plot(
                Vs / TRIM[name][0],
                T,
                ls,
                color=C[k],
                label=f"{NAMES[name]}, throttle {thr:.0%}" if thr == 1 else None,
            )
            if thr == 1.0:
                res[name] = {"V": Vs.tolist(), "T_over_W_full": T}
    ax[2].set_xlabel("airspeed / cruise speed")
    ax[2].set_ylabel("thrust / weight")
    ax[2].set_title("Thrust lapse with airspeed (dotted: 50 %)")
    ax[2].legend(fontsize=7)
    NUMBERS["thrust_lapse"] = res
    save(fig, "propellers")


def fig_motor_operating_point():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    v = vehicle("flying_wing")
    p = v.prop
    w = np.linspace(1, 2200, 300)
    rpm = w * 60 / (2 * np.pi)
    for thr in (0.25, 0.5, 0.75, 1.0):
        q = float(p.KQ) * ((thr * float(p.V_max) - float(p.KV) * w) / float(p.R) - float(p.i0))
        ax[0].plot(rpm, q, color=C[0], alpha=0.35 + 0.65 * thr, label=f"motor, throttle {thr:.0%}")
    for k, V in enumerate((0.0, 14.0, 25.0)):
        qp = [
            float(p.thrust_torque(jnp.asarray(wi), jnp.asarray(V), jnp.asarray(1.225))[1])
            for wi in w
        ]
        ax[0].plot(rpm, qp, color=C[1 + k], ls="--", label=f"prop load, V = {V:.0f} m/s")
    ax[0].set_ylim(0, 0.25)
    ax[0].set_xlabel("rpm")
    ax[0].set_ylabel("torque [N m]")
    ax[0].set_title("Flying wing: DC motor vs prop (operating point = crossing)")
    ax[0].legend(fontsize=7)
    v = vehicle("c172p")
    p = v.prop
    w = np.linspace(20, 3000 * 2 * np.pi / 60, 300)
    rpm = w * 60 / (2 * np.pi)
    for thr in (0.25, 0.5, 0.75, 1.0):
        q = (
            np.asarray(p.engine_torque(jnp.asarray(w), jnp.asarray(thr), jnp.asarray(1.225)))
            - float(p.friction) * w
        )
        ax[1].plot(
            rpm, q, color=C[0], alpha=0.35 + 0.65 * thr, label=f"engine (net), throttle {thr:.0%}"
        )
    for k, V in enumerate((0.0, 30.0, 55.0)):
        qp = [
            float(p.thrust_torque(jnp.asarray(wi), jnp.asarray(V), jnp.asarray(1.225))[1])
            for wi in w
        ]
        ax[1].plot(rpm, qp, color=C[1 + k], ls="--", label=f"prop load, V = {V:.0f} m/s")
    ax[1].set_ylim(0, 900)
    ax[1].set_xlabel("rpm")
    ax[1].set_ylabel("torque [N m]")
    ax[1].set_title("C172P: piston engine vs prop")
    ax[1].legend(fontsize=7)
    save(fig, "motor_operating_point")


def fig_quad_rotor():
    v = vehicle("quad_x250")
    kt, kq, wmax = float(v.k_thrust), float(v.k_torque), float(v.w_max)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2))
    w = np.linspace(0, wmax, 200)
    a = ax[0, 0]
    krpm = w * 60 / (2 * np.pi) / 1000
    a.plot(krpm, kt * w**2, color=C[0], label="thrust T = k_T ω²")
    wh = float(v.hover_speed())
    a.axvline(wh * 60 / (2 * np.pi) / 1000, color="#888", ls=":")
    a.text(wh * 60 / (2 * np.pi) / 1000 + 0.3, kt * wmax**2 * 0.8, "hover", color="#555")
    a.text(
        0.03,
        0.62,
        f"drag torque Q = k_Q ω² = (k_Q / k_T) T\nk_Q / k_T = {kq / kt * 1000:.1f} mm\n"
        f"(yaw authority comes from Q only)",
        transform=a.transAxes,
        fontsize=8,
        color="#444",
    )
    a.set_xlabel("rotor speed [krpm]")
    a.set_ylabel("thrust per rotor [N]")
    a.set_title("Per rotor: quadratic in speed")
    a.legend(loc="upper left", fontsize=7.5)
    # throttle -> thrust: the mixer works in thrust units, so collective is linear in throttle
    a = ax[0, 1]
    s = v.hover_state(10.0)
    thr = np.linspace(0.0, 1.0, 81)
    ctrl = jax.jit(
        lambda t, r: v.controller(s, Command.make(throttle=t, roll=r), 1 / 480)[2][
            "rotor_thrust_cmd"
        ]
    )
    tot = np.array([float(jnp.sum(ctrl(t, 0.0))) for t in thr])
    W = float(v.mass) * G0
    a.plot(thr, tot / W, color=C[0], label="ours: mixer in thrust units (linear)")
    a.plot(
        thr,
        (thr**2) * kt * wmax**2 * 4 / W,
        color=C[3],
        ls="--",
        label="naive: ω ∝ throttle (quadratic)",
    )
    a.axhline(1.0, color="#888", ls=":")
    a.set_xlabel("throttle stick")
    a.set_ylabel("total thrust / weight")
    a.set_title("Collective throttle → thrust")
    a.legend(fontsize=7.5)
    # airmode: per-rotor thrust commands with a roll command
    a = ax[1, 0]
    per = np.array([np.asarray(ctrl(t, 0.25)) for t in thr])
    tmax = float(v.gains.thrust_max_est) / 4
    for i, lab in enumerate(["front-right", "rear-right", "rear-left", "front-left"]):
        a.plot(thr, per[:, i] / tmax, color=C[i], label=lab)
    a.plot(thr, per.sum(1) / (4 * tmax), "k--", lw=1, label="collective (mean)")
    a.axhline(float(v.gains.idle_frac), color="#888", ls=":")
    a.axhline(1.0, color="#888", ls=":")
    a.set_xlabel("throttle stick")
    a.set_ylabel("rotor thrust command / max")
    a.set_title("Mixer + airmode, roll stick 0.25 at zero rate")
    a.legend(fontsize=7, ncol=2)
    # what the model leaves out: thrust lapse in axial flow at fixed rotor speed
    a = ax[1, 1]
    n_h = wh / (2 * np.pi)
    D = 0.127
    vc = np.linspace(-12, 15, 200)
    e = vehicle("aerosonde").prop
    jj = np.clip(vc, 0, None) / (n_h * D)
    ratio = 1 + float(e.CT[1] / e.CT[0]) * jj + float(e.CT[2] / e.CT[0]) * jj**2
    a.plot(vc, np.ones_like(vc), color=C[0], label="our quad model: T(ω) only")
    a.plot(
        vc[vc >= 0],
        ratio[vc >= 0],
        color=C[3],
        ls="--",
        label="climb: typical prop C_T(J) (illustrative)",
    )
    vh = np.sqrt(kt * wh**2 / (2 * 1.225 * np.pi * (D / 2) ** 2))
    a.axvspan(
        -1.5 * vh,
        -0.5 * vh,
        color=C[1],
        alpha=0.15,
        label=f"descent ~0.5–1.5 v_h: vortex ring state (v_h ≈ {vh:.1f} m/s)",
    )
    a.set_xlabel("axial (climb) speed [m/s], hover rpm held")
    a.set_ylabel("thrust / static thrust")
    a.set_title("Not modelled yet: inflow effects")
    a.set_ylim(0, 1.3)
    a.set_xlim(-12, 15)
    a.legend(fontsize=7)
    fig.tight_layout()
    NUMBERS["quad"] = {"hover_rpm": wh * 60 / (2 * np.pi), "v_h": vh}
    save(fig, "quad_rotor")


def fig_airfoil_benchmark():
    """Measured / computed for three airfoils (tools/airfoil_benchmark.py report)."""
    path = ROOT / "src/aircraftsim/hangar/benchmark.json"
    table = json.loads(path.read_text(encoding="utf-8"))["all"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7), sharex=True)
    rows = (
        ("neuralfoil", "quick estimate (NeuralFoil)", "o", C[0]),
        ("openfoam_tunnel", "wind tunnel as computed, y⁺ ≈ 8", "s", C[1]),
        ("openfoam_tunnel_laminar", "wind tunnel with laminar correction", "D", C[2]),
        ("openfoam_fine", "wall mesh y⁺ ≈ 1", "^", C[4]),
    )
    for i, (key, label, mark, color) in enumerate(rows):
        for a, what in zip(ax, ("drag", "lift"), strict=True):
            x = np.array([r["re"] / 1e3 for r in table[key]]) + 5 * (i - 1.5)
            y, e = np.array([r[what] for r in table[key]]).T
            a.errorbar(x, y, e, fmt=mark, color=color, ms=5, capsize=2, lw=1.2, label=label)
    for a, title in zip(ax, ("Drag, lift 0.1 to 0.95", "Highest lift"), strict=True):
        a.axhline(1, color="#444", lw=1)
        a.set_title(title)
        a.set_xlabel("Reynolds number [thousands]")
    ax[0].set_ylabel("measured / computed")
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "airfoil_benchmark")


FIGURES = {
    "airfoil_benchmark": fig_airfoil_benchmark,
    "frames": fig_frames,
    "force_flow": fig_force_flow,
    "modes": fig_modes,
    "lift_curves": fig_lift_curves,
    "stall_hysteresis": fig_stall_hysteresis,
    "drag": fig_drag,
    "ground_effect": fig_ground_effect,
    "turbulence": fig_turbulence,
    "contact_model": fig_contact_model,
    "drop_test": fig_drop_test,
    "integrators": fig_integrators,
    "stability_regions": fig_stability_regions,
    "prop_curves": fig_prop_curves,
    "motor_operating_point": fig_motor_operating_point,
    "quad_rotor": fig_quad_rotor,
}


def main(argv):
    if argv[:1] == ["_rk4_f32"]:
        return _rk4_f32_child()
    names = argv or list(FIGURES)
    for n in names:
        print(n)
        FIGURES[n]()
    path = MEDIA / "figures.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(NUMBERS)
    path.write_text(json.dumps(old, indent=1, default=float) + "\n")
    print("  wrote media/figures.json")


if __name__ == "__main__":
    main(sys.argv[1:])
