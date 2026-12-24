"""Import a JSBSim aircraft definition into an aircraftsim JSON spec.

What is imported, and how:

* ``<aerodynamics>``: every ``<function>`` (top level and per axis) as an expression tree
  (``product sum difference quotient abs sin cos pow max min value property table``);
  ``alphalimits`` / ``hysteresis_limits``. Evaluated differentiably by
  ``fdm.models.jsbsim_aero.JSBSimAero``.
* ``<metrics>``: wing area, span, chord, the aero reference point (relative to the CG).
* mass properties: total mass, CG and inertia tensor *as JSBSim computes them* (empty
  weight + point masses + fuel), read from a JSBSim instance after ``run_ic``.
* ``<ground_reactions>``: contact points, spring / damping coefficients, friction,
  steering and brakes.
* ``<propulsion>``: thruster location / sense and the propeller's C_T(J), C_P(J) tables
  and inertia; piston engine rated power / RPM (the engine model itself is simplified).
* ``<flight_control>``: surface deflection ranges of the standard aerosurface_scale
  components and the flap travel.

Coordinates: JSBSim's structural frame (x aft, y right, z up, usually inches) is converted
to body axes (x forward, y right, z down) relative to the CG, in metres. Everything else is
converted to SI, except the aero function trees, which stay in JSBSim's English units and
are converted at the evaluator's interface.

Usage::

    python tools/jsbsim_import.py c172p   # writes src/aircraftsim/aircraft/data/c172p.json
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

IN = 0.0254
FT = 0.3048
LB = 0.45359237
SLUG = 14.5939029
LBF = 4.4482216152605

_LENGTH = {"IN": IN, "FT": FT, "M": 1.0}
_AREA = {"FT2": FT**2, "M2": 1.0}
_SPRING = {"LBS/FT": LBF / FT, "N/M": 1.0}
_DAMP = {"LBS/FT/SEC": LBF / FT, "N/M/SEC": 1.0}
_ANGLE = {"DEG": np.pi / 180, "RAD": 1.0}

OPS = ("product", "sum", "difference", "quotient", "abs", "sin", "cos", "pow", "max", "min")


def _num(el, conv: dict | None = None, default_unit: str | None = None) -> float:
    v = float(el.text.strip())
    if conv is None:
        return v
    unit = el.get("unit", default_unit)
    if unit not in conv:
        raise ValueError(f"unsupported unit {unit!r} in <{el.tag}>")
    return v * conv[unit]


def _location(el, default_unit="IN") -> np.ndarray:
    unit = el.get("unit", default_unit)
    k = _LENGTH[unit]
    return np.array([float(el.find(a).text) * k for a in ("x", "y", "z")])


def struct_to_body(p_struct_m: np.ndarray, cg_struct_m: np.ndarray) -> list[float]:
    d = p_struct_m - cg_struct_m
    return [float(-d[0]), float(d[1]), float(-d[2])]


# ------------------------------------------------------------------- functions
def parse_table(el) -> dict:
    vars_ = {}
    for iv in el.findall("independentVar"):
        vars_[iv.get("lookup", "row")] = iv.text.strip()
    blocks = el.findall("tableData")

    def rows_of(block):
        return [
            list(map(float, ln.split())) for ln in block.text.strip().splitlines() if ln.strip()
        ]

    if len(vars_) == 1:
        r = np.array(rows_of(blocks[0]))
        return {
            "op": "table",
            "vars": [vars_["row"]],
            "grids": [r[:, 0].tolist()],
            "data": r[:, 1].tolist(),
        }

    def two_d(block):
        rows = rows_of(block)
        cols = rows[0]
        body = np.array(rows[1:])
        return body[:, 0], np.array(cols), body[:, 1:]

    if len(vars_) == 2:
        rg, cg, data = two_d(blocks[0])
        return {
            "op": "table",
            "vars": [vars_["row"], vars_["column"]],
            "grids": [rg.tolist(), cg.tolist()],
            "data": data.tolist(),
        }
    bps, datas = [], []
    for b in blocks:
        bps.append(float(b.get("breakPoint")))
        rg, cg, data = two_d(b)
        datas.append(data)
    return {
        "op": "table",
        "vars": [vars_["table"], vars_["row"], vars_["column"]],
        "grids": [bps, rg.tolist(), cg.tolist()],
        "data": np.stack(datas).tolist(),
    }


def parse_expr(el) -> dict:
    tag = el.tag
    if tag == "value":
        return {"op": "value", "v": float(el.text)}
    if tag == "property":
        name = el.text.strip()
        if name.startswith("-"):
            return {
                "op": "product",
                "args": [{"op": "value", "v": -1.0}, {"op": "property", "name": name[1:]}],
            }
        return {"op": "property", "name": name}
    if tag == "table":
        return parse_table(el)
    if tag in OPS:
        return {"op": tag, "args": [parse_expr(c) for c in el if c.tag != "description"]}
    raise ValueError(f"unsupported JSBSim function element <{tag}>")


def parse_function(el) -> dict:
    body = [c for c in el if c.tag != "description"]
    if len(body) != 1:
        raise ValueError(f"function {el.get('name')}: expected one root element, got {len(body)}")
    return {"name": el.get("name"), "expr": parse_expr(body[0])}


# ------------------------------------------------------------------- the rest
def mass_properties(root_dir: str, model: str) -> dict:
    """Mass, CG and inertia as JSBSim computes them (empty + point masses + fuel)."""
    import jsbsim

    fdm = jsbsim.FGFDMExec(root_dir)
    fdm.set_debug_level(0)
    fdm.load_model(model)
    fdm.run_ic()
    g = fdm.get_property_value
    cg = np.array([g("inertia/cg-x-in"), g("inertia/cg-y-in"), g("inertia/cg-z-in")]) * IN
    j = np.array(
        [
            [g("inertia/ixx-slugs_ft2"), g("inertia/ixy-slugs_ft2"), g("inertia/ixz-slugs_ft2")],
            [g("inertia/ixy-slugs_ft2"), g("inertia/iyy-slugs_ft2"), g("inertia/iyz-slugs_ft2")],
            [g("inertia/ixz-slugs_ft2"), g("inertia/iyz-slugs_ft2"), g("inertia/izz-slugs_ft2")],
        ]
    )
    return {
        "mass_kg": g("inertia/mass-slugs") * SLUG,
        "cg_struct_m": cg.tolist(),
        # JSBSim reports the products already as tensor entries (J = [[Ixx, -Ixy, -Ixz], ...]
        # in the usual notation) in the structural frame; body axes flip x and z, which
        # leaves J_xz unchanged and negates J_xy and J_yz.
        "inertia_kgm2": (
            j * SLUG * FT**2 * np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]])
        ).tolist(),
        "jsbsim_version": jsbsim.__version__,
    }


def _child_float(el, tag: str, default: float = 0.0) -> float:
    child = el.find(tag)
    return float(child.text) if child is not None else default


def parse_ground(root, cg) -> list[dict]:
    out = []
    for c in root.find("ground_reactions").findall("contact"):
        loc = _location(c.find("location"))
        brake = c.find("brake_group")
        steer = c.find("max_steer")
        out.append(
            {
                "name": c.get("name"),
                "type": c.get("type"),
                "pos_b_m": struct_to_body(loc, cg),
                "k_N_m": _num(c.find("spring_coeff"), _SPRING),
                "c_N_s_m": _num(c.find("damping_coeff"), _DAMP),
                "mu_static": _child_float(c, "static_friction"),
                "mu_dynamic": _child_float(
                    c, "dynamic_friction", _child_float(c, "static_friction")
                ),
                "mu_rolling": _child_float(c, "rolling_friction"),
                "max_steer_rad": _num(steer, _ANGLE, "DEG") if steer is not None else 0.0,
                "brake": brake is not None and brake.text.strip() not in ("NONE", ""),
            }
        )
    return out


def _tables_by_name(el) -> dict:
    out = {}
    for t in el.findall("table"):
        rows = np.array(
            [
                list(map(float, ln.split()))
                for ln in t.find("tableData").text.strip().splitlines()
                if ln.strip()
            ]
        )
        out[t.get("name")] = rows
    return out


def parse_propulsion(root, root_dir: Path, cg) -> dict:
    prop = root.find("propulsion")
    eng = prop.find("engine")
    thr = eng.find("thruster")
    loc = _location(thr.find("location"))
    sense = float(thr.find("sense").text) if thr.find("sense") is not None else 1.0
    pfile = root_dir / "engine" / f"{thr.get('file')}.xml"
    proot = ET.parse(pfile).getroot()
    tabs = _tables_by_name(proot)
    ct, cp = tabs["C_THRUST"], tabs["C_POWER"]
    grid = np.union1d(ct[:, 0], cp[:, 0])
    efile = root_dir / "engine" / f"{eng.get('file')}.xml"
    eroot = ET.parse(efile).getroot()
    engine = {"type": eroot.tag}
    for tag in ("maxhp", "maxrpm", "idlerpm", "displacement"):
        if eroot.find(tag) is not None:
            engine[tag] = float(eroot.find(tag).text)
    return {
        "location_b_m": struct_to_body(loc, cg),
        "sense": sense,
        "propeller": {
            "file": pfile.name,
            "D_m": _num(proot.find("diameter"), _LENGTH, "IN"),
            "ixx_kgm2": float(proot.find("ixx").text) * SLUG * FT**2,
            "J": grid.tolist(),
            "CT": np.interp(grid, ct[:, 0], ct[:, 1]).tolist(),
            "CP": np.interp(grid, cp[:, 0], cp[:, 1]).tolist(),
        },
        "engine": {"file": efile.name, **engine},
    }


def parse_fcs(root) -> dict:
    """Deflection ranges [rad] of the standard surfaces, flap travel [rad]."""
    out = {}
    for comp in root.iter("aerosurface_scale"):
        o = comp.find("output")
        if o is None:
            continue
        name = o.text.strip()
        if name not in ("fcs/elevator-pos-rad", "fcs/left-aileron-pos-rad", "fcs/rudder-pos-rad"):
            continue
        gain = float(comp.find("gain").text) if comp.find("gain") is not None else 1.0
        rng = comp.find("range")
        lo, hi = float(rng.find("min").text) * gain, float(rng.find("max").text) * gain
        out[name.split("/")[1].replace("-pos-rad", "")] = sorted([lo, hi])
    flap = [
        float(p.text)
        for k in root.iter("kinematic")
        if k.find("output") is not None and "flap" in k.find("output").text
        for p in k.iter("position")
    ]
    if flap:
        out["flaps"] = [min(flap) * np.pi / 180, max(flap) * np.pi / 180]
    return out


def import_aircraft(model: str, root_dir: str | None = None) -> dict:
    import jsbsim

    root_dir = Path(root_dir or jsbsim.get_default_root_dir())
    path = root_dir / "aircraft" / model / f"{model}.xml"
    root = ET.parse(path).getroot()
    mass = mass_properties(str(root_dir), model)
    cg = np.array(mass["cg_struct_m"])

    met = root.find("metrics")
    rp = next(loc for loc in met.findall("location") if loc.get("name") == "AERORP")
    aero = root.find("aerodynamics")
    spec_axes = {}
    for axis in aero.findall("axis"):
        name = axis.get("name")
        if axis.get("frame", "WIND") not in ("WIND",) and name in ("DRAG", "SIDE", "LIFT"):
            raise ValueError(f"axis {name}: only wind-frame DRAG/SIDE/LIFT are supported")
        spec_axes[name] = [parse_function(f) for f in axis.findall("function")]
    hyst = aero.find("hysteresis_limits")
    hyst_lim = None
    if hyst is not None:
        k = _ANGLE[hyst.get("unit", "RAD")]
        hyst_lim = [float(hyst.find("min").text) * k, float(hyst.find("max").text) * k]

    return {
        "source": f"JSBSim aircraft/{model}/{model}.xml (jsbsim {mass['jsbsim_version']})",
        "license": "JSBSim aircraft data, LGPL-2.1",
        "name": root.get("name"),
        "metrics": {
            "S_m2": _num(met.find("wingarea"), _AREA),
            "b_m": _num(met.find("wingspan"), _LENGTH, "FT"),
            "c_m": _num(met.find("chord"), _LENGTH, "FT"),
        },
        "aerorp_b_m": struct_to_body(_location(rp), cg),
        "hysteresis": hyst_lim,
        "functions": [parse_function(f) for f in aero.findall("function")],
        "axes": spec_axes,
        "mass": mass,
        "gear": parse_ground(root, cg),
        "propulsion": parse_propulsion(root, root_dir, cg),
        "fcs": parse_fcs(root),
    }


def write_spec(model: str, out: str | Path, root_dir: str | None = None) -> Path:
    spec = import_aircraft(model, root_dir)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1))
    return out
