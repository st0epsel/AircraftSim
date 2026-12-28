"""Generate the flying wing's aerodynamic model (offline, once) -> aircraft/data/flying_wing.json.

    uv sync --extra tools
    uv run python tools/gen_flying_wing_aero.py            # write the JSON
    uv run python tools/gen_flying_wing_aero.py --check    # VLM mesh convergence

Airframe (design sheet, 2026-12): 1.243 m span, 0.258 m2, AR 6, taper 0.65 (0.251 / 0.163 m
root / tip chord), 24 deg quarter-chord sweep, SD7037 airfoil, root incidence +4 deg and
tip -0.5 deg (4.5 deg geometric washout), 6 deg dihedral, 850 g. Elevons over the outer
wing (25 % chord, root at y = 0.13 m), small tip winglets, a centre pod with a rear pusher.

Methods, per coefficient (recorded in the JSON):

* Longitudinal static aerodynamics, from the user's CFD study (data/flying_wing_cfd.json,
  8.5 and 14 m/s, alpha 0..12 deg): C_L(alpha) -> CL0, CLa (linear fit 0..8 deg) and the
  stall blend alpha0, M (fit over 0..12 deg); C_D -> CD0 and the Oswald factor e
  (CD = CD0 + CL^2 / (pi e AR), 0..8 deg); C_m transferred from the CFD reference point
  (root leading edge) to the CG -> Cm0, Cma. The neutral point from the same data places
  the CG at the chosen static margin.
* Rate and lateral derivatives (q, beta, p, r) from AeroSandbox's vortex lattice method on
  the same geometry (inviscid; it captures sweep + dihedral -> Clb < 0, winglets -> Cnb > 0,
  pitch and roll damping). AeroSandbox's AeroBuildup gets these wrong for swept wings.
* Elevon rigging: the CFD wing has a nose-down C_m,ac, so the elevons are rigged reflexed
  (trailing edge up) by the amount that trims it hands-off at 14 m/s; CL0 and Cm0 are
  given about that rigged neutral.
* Elevon derivatives: VLM with AVL-style flaps (panel normals behind the hinge rotated),
  scaled by NeuralFoil's flap effectiveness tau of the SD7037 section over the thin-airfoil
  tau; elevon drag from AeroBuildup (NeuralFoil).
* The VLM lattice is checked for mesh convergence (``--check``): the winglets sit 15 mm
  outboard of the tip in the VLM model only, because a winglet root on the tip's trailing
  vortex makes the lattice singular.

Expect ~20-30 % uncertainty on the damping and control derivatives (no wind tunnel). The
output is deterministic for a given AeroSandbox / NeuralFoil version.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import aerosandbox as asb
import numpy as onp
from scipy.optimize import least_squares

DATA = Path(__file__).resolve().parents[1] / "src" / "aircraftsim" / "aircraft" / "data"
RAD = onp.pi / 180

# ---------------------------------------------------------------- geometry (AeroSandbox
# geometry axes: x aft from the root leading edge, y right, z up)
B, CR, CT, SWEEP_C4 = 1.243, 0.251, 0.163, 24.0
INC_ROOT, INC_TIP = 4.0, -0.5  # section incidence to the body x axis [deg]
DIHEDRAL = 6.0  # [deg], as built and as in the CFD runs
Y_ELEVON = 0.13  # elevons from here to the tip
HINGE = 0.75  # elevon hinge at 75 % chord
VLM_GAP = 0.015  # [m] winglet offset in the VLM model, see winglets()
STATIC_MARGIN = 0.10  # of the MAC
V_CRUISE, ALPHA_REF = 14.0, 1.0  # cruise; alpha of the (linear) VLM flap derivatives
MASS, RHO, G0 = 0.85, 1.225, 9.80665  # elevon reflex rigged for hands-off trim at V_CRUISE
WINGLET = {"height": 0.15, "root_chord": CT, "tip_chord": 0.10, "x_offset": 0.0, "sweep_x": 0.08}
# ^ not in the design sheet: sized for Dutch-roll damping (MIL-F-8785C level 1) with a
#   spiral doubling time > 12 s, see docs/concepts/aerodynamics.md
POD = [(-0.08, 0.0), (-0.04, 0.03), (0.05, 0.035), (0.20, 0.03), (0.28, 0.012)]  # (x, r)
TL = onp.tan(SWEEP_C4 * RAD) + (CR - CT) / (4 * B / 2)  # leading-edge sweep tangent
TD = onp.tan(DIHEDRAL * RAD)
X_TIP, Z_TIP = B / 2 * TL, B / 2 * TD
AIRFOIL = asb.Airfoil("sd7037")
WL_AIRFOIL = asb.Airfoil("naca0008")
S_REF = B * (CR + CT) / 2
TAPER = CT / CR
C_REF = 2 / 3 * CR * (1 + TAPER + TAPER**2) / (1 + TAPER)  # mean aerodynamic chord
AR = B * B / S_REF


def chord(y):
    return CR + (CT - CR) * abs(y) / (B / 2)


def incidence(y):
    return INC_ROOT + (INC_TIP - INC_ROOT) * abs(y) / (B / 2)


def winglets(gap: float = 0.0) -> asb.Wing:
    """Tip winglets; ``gap`` moves them outboard (VLM only: a winglet root on the wing tip's
    trailing vortex is a singular lattice and the derivatives do not converge)."""
    w = WINGLET
    x0 = X_TIP + w["x_offset"]
    return asb.Wing(
        name="winglet",
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[x0, B / 2 + gap, Z_TIP], chord=w["root_chord"],
                         airfoil=WL_AIRFOIL),
            asb.WingXSec(xyz_le=[x0 + w["sweep_x"], B / 2 + gap, Z_TIP + w["height"]],
                         chord=w["tip_chord"], airfoil=WL_AIRFOIL),
        ],
    )  # fmt: skip


def wing(de: float = 0.0, da: float = 0.0) -> asb.Wing:
    """The main wing with elevons [deg]: ``de`` symmetric, ``da`` antisymmetric (positive =
    right trailing edge up, left down = roll right). VLM rotates the panel normals behind the
    hinge (AVL's thin-surface model); AeroBuildup runs the deflected section in NeuralFoil."""
    cs = []
    if de:
        cs.append(asb.ControlSurface("elevator", symmetric=True, deflection=de, hinge_point=HINGE))
    if da:
        cs.append(asb.ControlSurface("aileron", symmetric=False, deflection=-da, hinge_point=HINGE))
    xs = [
        asb.WingXSec(xyz_le=[y * TL, y, y * TD], chord=chord(y), twist=incidence(y),
                     airfoil=AIRFOIL, control_surfaces=cs if y == Y_ELEVON else None)
        for y in (0.0, Y_ELEVON, B / 2)
    ]  # fmt: skip
    return asb.Wing(name="wing", symmetric=True, xsecs=xs)


def pod() -> asb.Fuselage:
    return asb.Fuselage(
        name="pod", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in POD]
    )


def vlm_plane(x_cg: float, de: float = 0.0, da: float = 0.0) -> asb.Airplane:
    return asb.Airplane(name="flying_wing", xyz_ref=[x_cg, 0, 0],
                        wings=[wing(de, da), winglets(VLM_GAP)],
                        s_ref=S_REF, c_ref=C_REF, b_ref=B)  # fmt: skip


def buildup_plane(x_cg: float, de: float = 0.0) -> asb.Airplane:
    return asb.Airplane(name="flying_wing", xyz_ref=[x_cg, 0, 0],
                        wings=[wing(de), winglets()], fuselages=[pod()],
                        s_ref=S_REF, c_ref=C_REF, b_ref=B)  # fmt: skip


def fl(x) -> float:
    return float(onp.asarray(x).ravel()[0])


def vlm(plane, alpha, stability=False, res=(14, 8)):
    op = asb.OperatingPoint(velocity=V_CRUISE, alpha=alpha)
    a = asb.VortexLatticeMethod(plane, op, spanwise_resolution=res[0], chordwise_resolution=res[1])
    return a.run_with_stability_derivatives() if stability else a.run()


def check_convergence(x_cg: float) -> None:
    """Print the VLM derivatives at three mesh resolutions (they should agree to a few %)."""
    names = ["CLa", "Cma", "CLq", "Cmq", "CYb", "Clb", "Cnb", "Clp", "Cnp", "Clr", "Cnr"]
    for res in [(8, 6), (14, 8), (24, 12)]:
        st = vlm(vlm_plane(x_cg), ALPHA_REF, True, res)
        b, s, a = (vlm(vlm_plane(x_cg, *d), ALPHA_REF, res=res) for d in [(0, 0), (3, 0), (0, 3)])
        flap = {
            f"d{k}/d{n}": round(fl(x[k]) - fl(b[k]), 5)
            for n, x, ks in [("e", s, ["CL", "Cm"]), ("a", a, ["Cl", "Cn", "CY"])]
            for k in ks
        }
        print(res, {n: round(fl(st[n]), 4) for n in names}, flap)  # fmt: skip


# ------------------------------------------------------------------------- CFD fits
def cfd_points(cfd: dict):
    """Coefficients from the raw CFD forces (half model doubled, alpha >= 0 only)."""
    k = 2.0 if cfd["interpretation"]["half_model"] else 1.0
    rows = []
    for v, runs in cfd["runs"].items():
        q = 0.5 * cfd["rho"] * float(v) ** 2
        for a_deg, fy, fz, tx in runs:
            if a_deg < 0:
                continue  # clamped AoA in the CFD study (identical to alpha = 0)
            rows.append((float(v), a_deg * RAD, -k * fy / (q * S_REF), -k * fz / (q * S_REF),
                         k * tx / (q * S_REF * C_REF)))  # fmt: skip
    return onp.array(rows)  # V, alpha, CL, CD, Cm about the root leading edge


def stall_cl(a, cl0, cla, m, a0):
    sig = 1 - 1 / (1 + onp.exp(m * (a - a0))) / (1 + onp.exp(-m * (a + a0)))
    sa = onp.sin(a)
    return (1 - sig) * (cl0 + cla * a) + sig * 2 * sa * onp.abs(sa) * onp.cos(a)


def fit_cfd(cfd: dict) -> dict:
    p = cfd_points(cfd)
    a, cl, cd, cm_le = p[:, 1], p[:, 2], p[:, 3], p[:, 4]
    lin = a <= 8.01 * RAD
    cla, cl0 = onp.polyfit(a[lin], cl[lin], 1)
    res = least_squares(lambda x: stall_cl(a, cl0, cla, x[0], x[1]) - cl, [25.0, 14 * RAD],
                        bounds=([5.0, 9 * RAD], [80.0, 22 * RAD]))  # fmt: skip
    m, a0 = (float(x) for x in res.x)
    cl_lin = cl0 + cla * a
    k_ind, cd0 = onp.polyfit(cl_lin[lin] ** 2, cd[lin], 1)
    e = 1 / (onp.pi * AR * k_ind)
    cn = cl * onp.cos(a) + cd * onp.sin(a)  # normal-force coefficient
    slope, _ = onp.polyfit(cn[lin], cm_le[lin], 1)
    x_np = -slope * C_REF  # aft of the root leading edge
    x_cg = x_np - STATIC_MARGIN * C_REF
    cm_cg = cm_le + x_cg / C_REF * cn
    cma, cm0 = onp.polyfit(onp.sin(a[lin]), cm_cg[lin], 1)
    rms = lambda r: float(onp.sqrt(onp.mean(r**2)))  # noqa: E731
    return {
        "CL0": float(cl0), "CLa": float(cla), "M": m, "alpha0": a0, "CD0": float(cd0),
        "e": float(e), "Cm0": float(cm0), "Cma": float(cma), "x_np": float(x_np),
        "x_cg": float(x_cg),
        "fit_rms": {"CL": rms(stall_cl(a, cl0, cla, m, a0) - cl),
                    "CD": rms(cd0 + k_ind * cl_lin[lin] ** 2 - cd[lin]),
                    "Cm": rms(cm0 + cma * onp.sin(a[lin]) - cm_cg[lin])},
        "points": {"V": p[:, 0].tolist(), "alpha": a.tolist(), "CL": cl.tolist(),
                   "CD": cd.tolist(), "Cm_cg": cm_cg.tolist()},
    }  # fmt: skip


def main():
    cfd = json.loads((DATA / "flying_wing_cfd.json").read_text())
    fit = fit_cfd(cfd)
    x_cg = fit["x_cg"]
    if "--check" in sys.argv:
        check_convergence(x_cg)
        return
    re = V_CRUISE * C_REF / 1.5e-5
    # section data from NeuralFoil
    s0 = AIRFOIL.get_aero_from_neuralfoil(alpha=onp.array([0.0, 1.0]), Re=re)
    sd = AIRFOIL.add_control_surface(deflection=5.0, hinge_point_x=HINGE).get_aero_from_neuralfoil(
        alpha=onp.array([0.0]), Re=re
    )
    cl_a_sec = float(s0["CL"][1] - s0["CL"][0]) / RAD
    tau = float(sd["CL"][0] - s0["CL"][0]) / (5 * RAD) / cl_a_sec
    dcm_sec = float(sd["CM"][0] - s0["CM"][0]) / (5 * RAD)
    # elevons: VLM (thin-surface flap), scaled by NeuralFoil tau / thin-airfoil tau (viscous
    # loss of flap effectiveness; the same factor is applied to the flap's pitching moment)
    th = onp.arccos(2 * (1 - HINGE) - 1)
    tau_thin = 1 - (th - onp.sin(th)) / onp.pi
    d = 3.0
    base = vlm(vlm_plane(x_cg), ALPHA_REF)
    sym = vlm(vlm_plane(x_cg, de=d), ALPHA_REF)
    asym = vlm(vlm_plane(x_cg, da=d), ALPHA_REF)
    per = tau / tau_thin / (d * RAD)
    # elevon drag from AeroBuildup / NeuralFoil
    op = asb.OperatingPoint(velocity=V_CRUISE, alpha=ALPHA_REF)
    ab0 = asb.AeroBuildup(buildup_plane(x_cg), op).run()
    ab_p, ab_m = (asb.AeroBuildup(buildup_plane(x_cg, de=d), op).run() for d in (5.0, -5.0))
    # the model applies CDde |de|: the even part (the odd part is induced drag of the lift change)
    cd_de = (fl(ab_p["CD"]) + fl(ab_m["CD"]) - 2 * fl(ab0["CD"])) / 2 / (5 * RAD)

    # elevon rigging: neutral reflexed so that the wing trims hands-off at cruise; the model's
    # de is measured from this rigged neutral (CL0, Cm0 shifted by CLde, Cmde x reflex)
    cl_de, cm_de = (fl(sym[n]) - fl(base[n]) for n in ("CL", "Cm"))
    cl_de, cm_de = cl_de * per, cm_de * per
    cl_cruise = MASS * G0 / (0.5 * RHO * V_CRUISE**2 * S_REF)
    # CL0 + CLa a + CLde r = cl_cruise and Cm0 + Cma a + Cmde r = 0 (small angles)
    a_mat = onp.array([[fit["CLa"], cl_de], [fit["Cma"], cm_de]])
    a_tr, reflex = onp.linalg.solve(a_mat, [cl_cruise - fit["CL0"], -fit["Cm0"]])
    # VLM rate and lateral derivatives at the cruise condition: reflexed elevons, at the alpha
    # where the (inviscid, so steeper) VLM lift equals the cruise CL -- Clr, Cnp, ... scale with
    # the lift distribution. Neutral point for comparison with the CFD one.
    de_vlm = float(onp.degrees(reflex)) * tau_thin / tau  # physical reflex, thin-surface model
    c_lo, c_hi = (fl(vlm(vlm_plane(x_cg, de=de_vlm), a)["CL"]) for a in (0.0, 2.0))
    alpha_vlm = 2.0 * (cl_cruise - c_lo) / (c_hi - c_lo)
    st = vlm(vlm_plane(x_cg, de=de_vlm), alpha_vlm, stability=True)

    def k(name):
        return fl(st[name])

    coef = {
        "CL0": fit["CL0"] + cl_de * reflex,
        "CLa": fit["CLa"],
        "CLq": k("CLq"),
        "CLde": cl_de,
        "CD0": fit["CD0"],
        "CDq": 0.0,
        "CDde": cd_de,
        "Cm0": fit["Cm0"] + cm_de * reflex,
        "Cma": fit["Cma"],
        "Cmq": k("Cmq"),
        "Cmde": cm_de,
        "CY0": 0.0,
        "CYb": k("CYb"),
        "CYp": k("CYp"),
        "CYr": k("CYr"),
        "CYda": (fl(asym["CY"]) - fl(base["CY"])) * per,
        "Cl0": 0.0,
        "Clb": k("Clb"),
        "Clp": k("Clp"),
        "Clr": k("Clr"),
        "Clda": (fl(asym["Cl"]) - fl(base["Cl"])) * per,
        "Cn0": 0.0,
        "Cnb": k("Cnb"),
        "Cnp": k("Cnp"),
        "Cnr": k("Cnr"),
        "Cnda": (fl(asym["Cn"]) - fl(base["Cn"])) * per,
        "e": fit["e"],
        "alpha0": fit["alpha0"],
        "M": fit["M"],
    }
    cfd_m = "CFD (data/flying_wing_cfd.json)"
    methods = {
        "CL0": f"{cfd_m}: linear fit 0..8 deg, + CLde x elevon reflex",
        "CLa": f"{cfd_m}: linear fit 0..8 deg",
        "alpha0": f"{cfd_m}: stall-blend fit 0..12 deg",
        "M": f"{cfd_m}: stall-blend fit 0..12 deg",
        "CD0": f"{cfd_m}: CD = CD0 + CL^2/(pi e AR), 0..8 deg",
        "e": f"{cfd_m}: CD = CD0 + CL^2/(pi e AR), 0..8 deg",
        "Cm0": f"{cfd_m}: Cm moved from the root LE to the CG, fit Cm0 + Cma sin(alpha),"
        " + Cmde x elevon reflex",
        "Cma": f"{cfd_m}: Cm moved from the root LE to the CG, fit Cm0 + Cma sin(alpha)",
        **{
            n: "VLM"
            for n in ["CLq", "Cmq", "CYb", "CYp", "CYr", "Clb", "Clp", "Clr", "Cnb", "Cnp", "Cnr"]
        },  # fmt: skip
        **{
            n: "VLM flap x NeuralFoil tau / thin-airfoil tau"
            for n in ["CLde", "Cmde", "CYda", "Clda", "Cnda"]
        },
        "CDde": "AeroBuildup (NeuralFoil), even part of CD at +-5 deg",
        **{n: "0 (symmetric airframe / neglected)" for n in ["CDq", "CY0", "Cl0", "Cn0"]},
    }
    spec = {
        "source": "tools/gen_flying_wing_aero.py",
        "aerosandbox_version": asb.__version__,
        "reference": {
            "S": S_REF,
            "b": B,
            "c": C_REF,
            "V": V_CRUISE,
            "Re": re,
            "vlm_alpha_deg": alpha_vlm,
            "vlm_flap_alpha_deg": ALPHA_REF,
        },  # fmt: skip
        "geometry": {
            "span": B,
            "root_chord": CR,
            "tip_chord": CT,
            "sweep_c4_deg": SWEEP_C4,
            "sweep_le_deg": float(onp.degrees(onp.arctan(TL))),
            "dihedral_deg": DIHEDRAL,
            "incidence_root_deg": INC_ROOT,
            "incidence_tip_deg": INC_TIP,
            "airfoil": "sd7037",
            "elevon_y0": Y_ELEVON,
            "elevon_hinge": HINGE,
            "winglet": WINGLET,
            "pod": POD,
        },  # fmt: skip
        "x_np_from_root_le": fit["x_np"],
        "x_np_vlm_from_root_le": fl(st["x_np"]),
        "x_cg_from_root_le": x_cg,
        "static_margin": STATIC_MARGIN,
        "elevon_reflex_deg": float(onp.degrees(reflex)),  # rigged neutral, TE up < 0
        "cruise_trim": {
            "V": V_CRUISE,
            "CL": float(cl_cruise),
            "alpha_deg": float(onp.degrees(a_tr)),
        },
        "section": {
            "tau": tau,
            "tau_thin_airfoil": float(tau_thin),
            "dcm_dflap": dcm_sec,
            "cl_alpha": cl_a_sec,
        },  # fmt: skip
        "vlm_longitudinal": {"CLa": k("CLa"), "Cma": k("Cma")},
        "cfd_fit": {"rms": fit["fit_rms"], "points": fit["points"]},
        "coefficients": coef,
        "methods": methods,
    }
    path = DATA / "flying_wing.json"
    path.write_text(json.dumps(spec, indent=1) + "\n")
    print("wrote", path)
    print(f"  elevon reflex {onp.degrees(reflex):.2f} deg, cruise alpha {onp.degrees(a_tr):.2f},"
          f" VLM alpha {alpha_vlm:.2f} deg (CL {cl_cruise:.3f})")  # fmt: skip
    print(f"  x_np CFD {fit['x_np']:.4f} m, VLM {fl(st['x_np']):.4f} m; x_cg {x_cg:.4f} m;"
          f" fit rms {fit['fit_rms']}")  # fmt: skip
    for n, v in coef.items():
        print(f"  {n:6s} {v: .4f}   ({methods[n]})")


if __name__ == "__main__":
    main()
