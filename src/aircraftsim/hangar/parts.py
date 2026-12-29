"""Catalogue of motors, ESCs, batteries, servos, propellers and materials.

Stored in ``parts/*.json`` with a source for every entry. Propeller curves are measurements from
the UIUC Propeller Database. Four are stored here so that everything works offline; any other is
downloaded when it is chosen, one at a time, and kept in ``hangar/parts/``."""

from __future__ import annotations

import json
import re
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np

from . import spec as store

DATA = Path(__file__).parent / "parts"
UIUC = "https://m-selig.ae.illinois.edu/props"
CITATION = (
    "J.B. Brandt, R.W. Deters, G.K. Ananda, O.D. Dantsker, and M.S. Selig, UIUC Propeller "
    "Database, Vols 1-4, University of Illinois at Urbana-Champaign, Department of Aerospace "
    f"Engineering, retrieved from {UIUC}/propDB.html"
)
INCH = 0.0254
BALLAST_DENSITY = 2000.0  # [kg/m^3] of own ballast, for its size: between batteries and steel


@cache
def _load(kind: str) -> dict:
    return json.loads((DATA / f"{kind}.json").read_text(encoding="utf-8"))


def catalogue() -> dict:
    """Everything the editor offers without internet."""
    out = {k: _load(k)["entries"] for k in ("motors", "escs", "batteries", "servos", "other",
                                         "materials")}  # fmt: skip
    own = _own()
    out["other"] = [*out["other"], *(d for d in own if d.get("kind") == "ballast")]
    out["propellers"] = [
        *_load("propellers")["entries"], *(d for d in own if "CT" in d and "CP" in d)
    ]  # fmt: skip
    out["citation"] = CITATION
    return out


def _own() -> list[dict]:
    """What the user has kept in ``hangar/parts/``."""
    out = []
    for p in sorted((store.root() / "parts").glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and "name" in d:
            out.append(d)
    return out


# -------------------------------------------------------------------------------- curves
def fit(points, static=()) -> dict:
    """Quadratics C_T(J), C_P(J) through measured (J, CT, CP) and static (CT, CP) points."""
    p = np.array([(*q[:3],) for q in points] + [(0.0, *q) for q in static], dtype=float)
    if len(p) < 3 or np.ptp(p[:, 0]) < 0.1:
        raise ValueError("at least three points over a range of J are needed")
    if not np.all(np.isfinite(p)) or p[:, 0].min() < 0:
        raise ValueError("J, C_T and C_P have to be numbers, J not below 0")
    order = 2 if len(np.unique(np.round(p[:, 0], 3))) > 2 else 1
    out = {}
    for k, name in ((1, "CT"), (2, "CP")):
        c = np.polyfit(p[:, 0], p[:, k], order)[::-1]
        c = np.r_[c, np.zeros(3 - len(c))]
        out[name] = [round(float(v), 6) for v in c]
        out[f"rms_{name}"] = round(float(np.std(np.polyval(c[::-1], p[:, 0]) - p[:, k])), 5)
    if out["CT"][0] <= 0 or out["CP"][0] <= 0:
        raise ValueError("C_T and C_P have to be above 0 at standstill")
    return out


def parse_uiuc(text: str) -> tuple[list, list]:
    """A UIUC file: rows of J CT CP eta, or RPM CT CP for a static run."""
    lines = [x.split() for x in text.strip().splitlines() if x.strip()]
    if not lines or lines[0][0].upper() not in ("J", "RPM"):
        raise ValueError("this is not a UIUC propeller file (first line: J CT CP eta)")
    rows = [[float(v) for v in x[:3]] for x in lines[1:]]
    return ([], rows) if lines[0][0].upper() == "RPM" else (rows, [])


def guess_mass(diameter: float) -> float:
    """[kg], for a plastic propeller of this diameter: about 2.5 g at 5 in, 25 g at 10 in."""
    return round(1.5 * diameter**3, 4)


def from_runs(name: str, entry: dict, runs: dict[str, tuple[list, list]], source: str) -> dict:
    """One propeller from its measured runs. The slowest runs are left out of the fit: at small
    Reynolds numbers the curves are worse, and in flight the propeller turns fast."""
    d, pitch = entry["diameter"], entry["pitch"]
    adv = {k: r[0] for k, r in runs.items() if r[0]}
    rpm = {k: float(re.search(r"_(\d+)$", k)[1]) if re.search(r"_(\d+)$", k) else 0 for k in adv}
    top = max(rpm.values(), default=0)
    use = [k for k in adv if rpm[k] >= 0.7 * top]
    static = [s for r in runs.values() for s in r[1]]
    fast = max((s[0] for s in static), default=0)
    f = fit(
        [p for k in use for p in adv[k]],
        [s[1:] for s in static if s[0] >= 0.7 * fast],
    )
    return {
        "name": entry["title"], "uiuc": name, "diameter": round(d, 5), "pitch": round(pitch, 5),
        "mass": guess_mass(d), "CT": f["CT"], "CP": f["CP"],
        "rms": [f["rms_CT"], f["rms_CP"]],
        "J": [[round(v, 4) for v in p[:3]] for k in use for p in adv[k]],
        "static": [[round(v, 4) for v in s] for s in static],
        "source": source,
    }  # fmt: skip


# ------------------------------------------------------------------------------ download
def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (propeller data)"})
    with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310 - fixed https host
        return r.read(3_000_000).decode("utf-8", "replace")


def parse_index(html: str, volume: int) -> dict[str, dict]:
    """Propellers on one page of the database. Brand, type and size stand in headings above the
    links to the data files."""
    out: dict[str, dict] = {}
    brand = kind = ""
    size = None
    token = (
        r"<h3><span>([^<]+)</span>|<font color=.\#047.><b>([^<]+)</b>|data/([A-Za-z0-9_.+-]+\.txt)"
    )
    for h3, bold, file in re.findall(token, html):
        if h3:
            brand, kind, size = h3.strip().replace("_", " "), "", None
        elif bold:
            m = re.match(r"\s*([\d.]+)\s*(mm|in)?\s*[xX]\s*([\d.]+)\s*(mm|in)?(.*)", bold)
            if not m:
                kind, size = "" if re.match(r"\d+ in$", bold.strip()) else bold.strip(), None
                continue
            unit = 1e-3 if "mm" in (m[2], m[4]) else INCH
            text = f"{m[1]}x{m[3]}" + (" mm" if unit == 1e-3 else "")
            text += f" {m[5].strip()}" if m[5].strip() else ""
            size = (float(m[1]) * unit, float(m[3]) * unit, text)
        elif size and "_geom" not in file:
            m = re.match(
                r"(.+?)_(?:static_)?(?:[a-z]{2}\d{3,4}|\d{3,4}[a-z]{2})(?:_\d+)?\.txt$", file
            )
            if m:
                blades = re.search(r"_([34])b$", m[1])
                title = " ".join(x for x in (brand, kind, size[2]) if x)
                title += f" ({blades[1]} blades)" if blades and "blade" not in title else ""
                e = out.setdefault(m[1], {"title": title, "volume": volume, "files": []})
                e |= {"diameter": round(size[0], 5), "pitch": round(size[1], 5)}
                if file not in e["files"]:
                    e["files"].append(file)
    return out


def uiuc_index(fetch=_fetch) -> dict[str, dict]:
    """Names of all propellers in the database and their files; asked for once, then kept."""
    path = store.root() / "parts" / "uiuc_index.txt"  # .txt: not a propeller
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for v in (1, 2, 3, 4):
        for k, e in parse_index(fetch(f"{UIUC}/volume-{v}/propDB-volume-{v}.html"), v).items():
            out.setdefault(k, e)
    if not out:
        raise OSError("the database page has changed, no propellers found")
    store.write_text(path, json.dumps(out))
    return out


def uiuc_propeller(name: str, fetch=_fetch) -> dict:
    """Download one propeller (or read it, if it was downloaded before)."""
    for p in catalogue()["propellers"]:
        if p.get("uiuc") == name:
            return p
    entry = uiuc_index(fetch).get(name)
    if entry is None:
        raise KeyError(name)
    runs = {
        f[:-4]: parse_uiuc(fetch(f"{UIUC}/volume-{entry['volume']}/data/{f}"))
        for f in entry["files"]
    }
    return save_propeller(from_runs(name, entry, runs, CITATION))


def save_propeller(prop: dict) -> dict:
    file = re.sub(r"[^A-Za-z0-9.x-]+", "_", prop.get("uiuc") or prop["name"]).strip("._")[:60]
    store.write_text(store.root() / "parts" / f"{file or 'propeller'}.json", json.dumps(prop))
    return prop


def own_propeller(name: str, diameter: float, pitch: float, points: list) -> dict:
    """A propeller the user enters: rows of J, C_T, C_P."""
    if not 0.02 <= diameter <= 3 or not name.strip():
        raise ValueError("name and diameter are needed")
    f = fit(points)
    return save_propeller(
        {
            "name": name.strip()[:60], "diameter": diameter, "pitch": pitch,
            "mass": guess_mass(diameter), "CT": f["CT"], "CP": f["CP"],
            "rms": [f["rms_CT"], f["rms_CP"]], "J": points, "static": [], "source": "own data",
        }
    )  # fmt: skip


def own_ballast(name: str, mass: float, keep: bool = False) -> dict:
    """A weight with a name. ``keep``: offer it for other aircraft, too."""
    name = name.strip()[:60]
    if not name or not 0 < mass <= 100:
        raise ValueError("a name and a weight are needed")
    size = round((mass / BALLAST_DENSITY) ** (1 / 3), 4)
    out = {"kind": "ballast", "name": name, "mass": mass, "size": [size] * 3, "data": {},
           "source": "own"}  # fmt: skip
    if keep:
        file = re.sub(r"[^A-Za-z0-9.-]+", "_", name).strip("._")[:50] or "weight"
        store.write_text(store.root() / "parts" / f"ballast_{file}.json", json.dumps(out))
    return out


# --------------------------------------------------------------------- derived quantities
def pack_resistance(cells: float, capacity: float, c_rating: float) -> float:
    """[ohm], if the data sheet doesn't say: 0.5 V per cell of sag at the rated current."""
    return 0.5 * cells / max(c_rating * capacity, 1.0)


def rotor_inertia(motor_mass: float, motor_diameter: float, prop_mass: float, d: float) -> float:
    """[kg m^2] of bell and propeller. The bell is half the motor's weight on 42 % of its
    diameter; a propeller has 0.8 of the inertia of a rod, because its hub is heavy."""
    return 0.5 * motor_mass * (0.42 * motor_diameter) ** 2 + 0.8 * prop_mass * d * d / 12.0
