"""How good are our section data and our wind tunnel? Measured airfoils against NeuralFoil (behind
the quick estimate) and OpenFOAM in two dimensions with the settings of the wind tunnel.

    python tools/airfoil_benchmark.py fetch         measurements, into build/airfoils (git-ignored)
    python tools/airfoil_benchmark.py flow          OpenFOAM: hours; finished points are kept
    python tools/airfoil_benchmark.py report        table, figure and hangar/benchmark.json

The measurements are those of the UIUC low-speed airfoil tests (Selig et al., *Summary of Low-Speed
Airfoil Data*, volumes 1 and 3, https://m-selig.ae.illinois.edu/uiuc_lsat.html). They are under the
GPL, so the repository only holds the errors of our models. Concept: docs/concepts/wind-tunnel.md,
section 7."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, FLOWS = ROOT / "build/airfoils", ROOT / "build/airfoil_flows"
SITE = "https://m-selig.ae.illinois.edu"
# airfoil -> its tests (volume, file); "tripped": turbulent from 2 % (top) and 5 % (bottom)
TESTS = {
    "sd7037": {"clean": [(1, "SD7037A"), (1, "SD7037B"), (3, "SD7037D")],
               "tripped": [(3, "SD7037BT")]},
    "e387": {"clean": [(1, "E387A"), (3, "E387C")]},
    "sd7003": {"clean": [(1, "SD7003")]},
}  # fmt: skip
TRIP = {"xtr_upper": 0.02, "xtr_lower": 0.05}
LINEAR, NU = (0.0, 6.0), 1.46e-5
FLOW_CASES = {"sd7037": (100e3, 200e3, 300e3), "e387": (200e3,), "sd7003": (100e3,)}
FLOW_ALPHA = (0.0, 4.0, 7.0, 10.0, 12.0)
WALLS = {"tunnel": 8.0, "fine": 1.0}  # mean y+ of the cells at the skin


# --------------------------------------------------------------------------- measurements
def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    names = [f"ads/coord/{a}.dat" for a in TESTS]
    names += [f"pd/pub/lsat/vol{v}/{f}.{x}" for t in TESTS.values() for files in t.values()
              for v, f in files for x in ("LFT", "DRG")]  # fmt: skip
    for n in names:
        path = DATA / Path(n).name
        if not path.is_file():
            with urllib.request.urlopen(f"{SITE}/{n}", timeout=60) as r:
                path.write_bytes(r.read())


def read(path: Path) -> list[tuple[float, np.ndarray]]:
    """(Reynolds number, rows of angle, lift, and drag or moment) per run."""
    out, rows, re = [], [], None
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Average Reynolds"):
            re, rows = float(lines[i + 1]), []
            out.append((re, rows))
            continue
        try:
            v = [float(x) for x in line.split()]
        except ValueError:
            continue
        if re and len(v) >= 3:
            rows.append(v[:3])
    return [(re, np.array(r)) for re, r in out if r]


def runs(airfoil: str, state: str) -> list[dict]:
    """Every measured run: lift over the angle on the way up, and drag over the lift."""
    out = []
    for _, f in TESTS[airfoil].get(state, ()):
        lift, drag = read(DATA / f"{f}.LFT"), read(DATA / f"{f}.DRG")
        for re, d in drag:
            near = min(lift, key=lambda x: abs(x[0] / re - 1))
            if abs(near[0] / re - 1) > 0.05:
                continue
            up = near[1][: int(np.argmax(near[1][:, 0])) + 1]
            out.append({"test": f, "re": re, "lift": up[:, :2], "drag": d})
    return out


# ------------------------------------------------------------------------------- our models
def coordinates(airfoil: str) -> np.ndarray:
    rows = []
    for line in (DATA / f"{airfoil}.dat").read_text().splitlines()[1:]:
        v = line.split()
        if len(v) == 2:
            rows.append([float(x) for x in v])
    return np.array(rows)


def neural(airfoil: str, re: float, alpha, **kw) -> dict:
    import aerosandbox as asb

    foil = asb.Airfoil(airfoil, coordinates=coordinates(airfoil))
    a = foil.get_aero_from_neuralfoil(
        alpha=np.asarray(alpha, float), Re=re, model_size="large", **kw
    )
    return {k: np.broadcast_to(a[k], np.shape(alpha)).astype(float) for k in ("CL", "CD", "CM")}


# ----------------------------------------------------------------------------------- flow
def conformal(xy: np.ndarray, around: int, first: float, far: float, growth: float):
    """An O-grid from the exact conformal map of the airfoil to a circle, so it is orthogonal
    everywhere. Returns (layers + 1, around) complex points; the first row is the skin."""
    from scipy.interpolate import CubicSpline

    z = xy[:, 0] + 1j * xy[:, 1]
    s = np.r_[0, np.cumsum(np.abs(np.diff(z)))]
    fx, fy = (CubicSpline(s, v) for v in xy.T)
    t = s[-1] * (1 - np.cos(np.linspace(0, np.pi, 4001))) / 2
    z = fx(t) + 1j * fy(t)
    tail = z[0] = z[-1] = (z[0] + z[-1]) / 2
    nose = int(np.argmin(z.real))
    # Karman-Trefftz opens the corner at the trailing edge
    wedge = np.angle((z[20] - tail) / (z[-21] - tail))
    kappa = 2 - abs(wedge) / np.pi
    bend = 1 / abs(fx(t[nose], 2) + 1j * fy(t[nose], 2))
    inner = z[nose] + bend / 2 * np.exp(1j * np.angle(tail - z[nose]))
    q = (z[1:-1] - tail) / (z[1:-1] - inner)
    turn = np.unwrap(np.angle(q))  # from pi at the tail over 0 at the nose to -pi
    turn -= 2 * np.pi * np.round(turn[nose] / (2 * np.pi))
    w = np.exp((np.log(np.abs(q)) + 1j * turn) / kappa)
    p1, p2 = tail / kappa, inner / kappa
    c = np.r_[p1, (p1 - w * p2) / (1 - w), p1]
    mid = c[:-1].mean()
    phi = np.unwrap(np.angle(c - mid))
    if phi[-1] < phi[0]:
        raise ValueError("coordinates must run from the trailing edge over the upper side")
    log_r = lambda a: np.interp((a - phi[0]) % (2 * np.pi) + phi[0], phi, np.log(np.abs(c - mid)))
    n = 1024
    theta = 2 * np.pi * np.arange(n) / n
    now, k = theta.copy(), np.arange(n // 2)
    for _ in range(300):  # Theodorsen
        f = np.fft.fft(log_r(now)) / n
        coef = 2 * np.conj(f[: n // 2])
        coef[0] = f[0].real
        new = theta + (np.exp(-1j * np.outer(theta, k)) @ coef).imag
        now = 0.5 * now + 0.5 * new
    coef[k > n // 4] = 0
    # the angle on the circle that belongs to the trailing edge
    a = np.interp(phi[0], np.r_[now, now[0] + 2 * np.pi], np.r_[theta, 2 * np.pi])
    if not now[0] <= phi[0] <= now[-1]:
        a = np.interp(phi[0] % (2 * np.pi), np.r_[now, now[0] + 2 * np.pi], np.r_[theta, 2 * np.pi])
    rho = [1.0]
    step = first
    while rho[-1] < far:
        rho.append(rho[-1] + step)
        step *= growth
    u = np.array(rho)[:, None] * np.exp(1j * (a + 2 * np.pi * np.arange(around) / around))[None]
    grow = np.zeros_like(u)
    for kk in range(n // 4, 0, -1):
        grow = (grow + coef[kk]) / u
    zeta = mid + u * np.exp(coef[0] + grow)
    v = ((zeta - p1) / (zeta - p2)).ravel()
    big = np.exp(kappa * (np.log(np.abs(v)) + 1j * np.angle(v)))
    out = (tail - big * inner) / (1 - big)
    out = out.reshape(u.shape)
    out[0, 0] = tail
    return out


def write_mesh(folder: Path, p: np.ndarray):
    """One layer of cells between two planes, in OpenFOAM's own format."""
    nr, na = p.shape
    layers = nr - 1
    pts = np.concatenate(
        [np.c_[p.real.ravel(), np.full(p.size, y), p.imag.ravel()] for y in (0.0, 1.0)]
    )
    node = lambda i, j, k: i * na + j % na + k * p.size
    cell = lambda i, j: i * na + j % na
    inner, bodies, fars, fronts, backs = [], [], [], [], []
    for i in range(layers):
        for j in range(na):
            c = cell(i, j)
            side = [
                node(i, j + 1, 0),
                node(i + 1, j + 1, 0),
                node(i + 1, j + 1, 1),
                node(i, j + 1, 1),
            ]
            o = cell(i, j + 1)
            inner.append((min(c, o), max(c, o), side if c < o else side[::-1]))
            top = [
                node(i + 1, j, 0),
                node(i + 1, j, 1),
                node(i + 1, j + 1, 1),
                node(i + 1, j + 1, 0),
            ]
            if i + 1 < layers:
                inner.append((c, cell(i + 1, j), top))
            else:
                fars.append((c, top))
            if i == 0:
                bodies.append(
                    (c, [node(0, j, 0), node(0, j + 1, 0), node(0, j + 1, 1), node(0, j, 1)])
                )
            f = [node(i, j, 0), node(i + 1, j, 0), node(i + 1, j + 1, 0), node(i, j + 1, 0)]
            fronts.append((c, f))
            backs.append((c, [x + p.size for x in f[::-1]]))
    inner.sort(key=lambda x: x[:2])
    # Which way round? Every face must point out of its owner.
    mid = pts.reshape(2, nr, na, 3).mean(0)
    ring = 0.25 * (mid[:-1] + mid[1:] + np.roll(mid, -1, 1)[:-1] + np.roll(mid, -1, 1)[1:])
    ring[..., 1] = 0.5
    ring = ring.reshape(-1, 3)

    def outwards(owner, face):
        a = pts[face]
        n = np.cross(a[1] - a[0], a[2] - a[0]) + np.cross(a[2] - a[0], a[3] - a[0])
        return face if n @ (a.mean(0) - ring[owner]) > 0 else face[::-1]

    faces = [(o, n, outwards(o, f)) for o, n, f in inner]
    patches, start = [], len(faces)
    for name, kind, group in (("body", "wall", bodies), ("far", "patch", fars),
                              ("sides", "empty", fronts + backs)):  # fmt: skip
        patches.append(f"{name} {{ type {kind}; nFaces {len(group)}; startFace {start}; }}")
        start += len(group)
        faces += [(o, None, outwards(o, f)) for o, f in group]
    from aircraftsim.hangar.tunnel.openfoam import _file

    mesh, text = folder / "constant/polyMesh", lambda x: f"{len(x)}\n(\n" + "\n".join(x) + "\n)\n"
    _file(mesh, "points", text([f"({a:.12g} {b:.12g} {c:.12g})" for a, b, c in pts]), "vectorField")
    _file(mesh, "faces", text([f"4({' '.join(map(str, f))})" for _, _, f in faces]), "faceList")
    _file(mesh, "owner", text([str(o) for o, _, _ in faces]), "labelList")
    _file(mesh, "neighbour", text([str(n) for _, n, _ in faces if n is not None]), "labelList")
    _file(mesh, "boundary", text(patches), "polyBoundaryMesh")


def flow(airfoil: str, re: float, alpha: float, wall: str, around=256, most=2400) -> dict:
    """One point with the schemes, the turbulence model and the wall functions of the tunnel."""
    from aircraftsim.hangar.tunnel import openfoam as of

    name = f"{airfoil}_{re / 1e3:.0f}k_{alpha:g}_{wall}" + (f"_{around}" if around != 256 else "")
    done = FLOWS / f"{name}.json"
    if done.is_file():
        return json.loads(done.read_text())
    folder = FLOWS / name
    subprocess.run(["rm", "-rf", str(folder)], check=True)
    folder.mkdir(parents=True)
    speed = re * NU  # chord 1 m
    # Height of the first cell from the mean friction of a turbulent plate; its middle counts.
    friction = speed * np.sqrt(0.5 * 0.074 / re**0.2)
    first = 2 * WALLS[wall] * NU / friction
    probe = conformal(coordinates(airfoil), around, 1e-4, 1.001, 1.0)
    scale = np.median(np.abs(probe[1] - probe[0])) / 1e-4
    grid = conformal(coordinates(airfoil), around, first / scale, 400.0, 1.15)
    write_mesh(folder, grid)
    a = np.radians(alpha)
    u = speed * np.array([np.cos(a), 0.0, np.sin(a)])
    of._fields(folder / "0", u)
    of._file(folder, "system/fvSchemes", of.SCHEMES)
    of._file(folder, "system/fvSolution", of.SOLUTION % of.RELAX)
    of._file(folder, "constant/physicalProperties", f"viscosityModel constant;\nnu {NU};\n")
    of._file(folder, "constant/momentumTransport",
             "simulationType RAS;\nRAS { model kOmegaSST; turbulence on; }\n")  # fmt: skip
    (folder / "constant/flow").write_text(f"((0 {of._vec(u)}) (1e9 {of._vec(u)}))\n")
    of._file(folder, "system/controlDict", f"""
solver incompressibleFluid; startFrom latestTime; startTime 0; stopAt endTime; endTime {most};
deltaT 1; writeControl timeStep; writeInterval {most}; purgeWrite 1; writeFormat binary;
""")  # fmt: skip
    of._file(folder, "system/functions", """
forces { type forces; libs ("libforces.so"); patches ("body"); rho rhoInf; rhoInf 1;
    CofR (0.25 0 0); log no; writeControl timeStep; writeInterval 1; }
yPlus { type yPlus; libs ("libfieldFunctionObjects.so"); executeControl writeTime;
    writeControl writeTime; }
stop { type stopAtFile; libs ("libutilityFunctionObjects.so"); file "$FOAM_CASE/stop";
    action writeNow; }
""")  # fmt: skip
    data, q = folder / "postProcessing/forces/0/forces.dat", 0.5 * speed**2

    def forces():
        rows = [x.replace("(", " ").replace(")", " ").split() for x in
                data.read_text().splitlines() if x.endswith(")") and x[0] != "#"]  # fmt: skip
        h = np.array([x for x in rows if len(x) == 13], float).reshape(-1, 13)
        f = h[:, 1:4] + h[:, 4:7]  # pressure and friction
        lift = (f[:, 2] * np.cos(a) - f[:, 0] * np.sin(a)) / q
        return h, lift, (f[:, 0] * np.cos(a) + f[:, 2] * np.sin(a)) / q

    with open(folder / "log.run", "wb") as f:
        run = subprocess.Popen(["nice", "-n", "10", "foamRun"], cwd=folder, env=of.environment(),
                               stdout=f, stderr=subprocess.STDOUT)  # fmt: skip
        while run.poll() is None:
            time.sleep(2)
            if data.is_file():
                _, cl, cd = forces()
                if len(cl) > 500 and np.ptp(cl[-150:]) < 2e-3 and np.ptp(cd[-150:]) < 1e-4:
                    (folder / "stop").touch()
    if run.returncode:
        raise RuntimeError(f"{name}: {(folder / 'log.run').read_text()[-600:]}")
    h, cl, cd = forces()
    settled = len(cl) < most
    n = 150 if settled else most // 4
    out = {"airfoil": airfoil, "re": re, "alpha": alpha, "wall": wall, "CL": float(cl[-n:].mean()),
           "CD": float(cd[-n:].mean()), "friction": float(((h[-n:, 4:7] @ u) / speed).mean() / q),
           "spread": float(np.ptp(cl[-n:]) / 2), "settled": settled,
           "iterations": len(cl), "yplus": of._yplus(folder)}  # fmt: skip
    subprocess.run(["rm", "-rf", str(folder)], check=True)
    done.write_text(json.dumps(out))
    return out


def flows(workers: int, only: str | None):
    jobs = [(a, re, al, w) for a, res in FLOW_CASES.items() for re in res for al in FLOW_ALPHA
            for w in WALLS if only in (None, a)]  # fmt: skip
    with ThreadPoolExecutor(workers) as pool:
        jobs += [("sd7037", 200e3, 4.0, w, 512) for w in WALLS if only in (None, "sd7037")]
        for job, r in zip(jobs, pool.map(lambda j: _safe(*j), jobs), strict=True):
            print(*job, r, flush=True)


def _safe(*job):
    try:
        return flow(*job)
    except (RuntimeError, ValueError, IndexError) as e:
        return f"failed: {e}"


# --------------------------------------------------------------------------------- report
CLASSES = (60e3, 100e3, 200e3, 300e3)


def drag_ratio(run: dict, cl, cd) -> np.ndarray:
    """Measured over computed drag at the same lift, where the flow is attached."""
    up = slice(0, int(np.argmax(cl)) + 1)
    d = run["drag"]
    d = d[(d[:, 1] > max(0.1, cl[0])) & (d[:, 1] < min(0.95, np.max(cl)))]
    return d[:, 2] / np.interp(d[:, 1], cl[up], cd[up])


def compare() -> dict:
    """Per model and Reynolds number: mean and scatter of measured / computed, for the highest lift
    and for the drag. The scatter contains that between tests of the same airfoil."""
    from scipy.interpolate import PchipInterpolator

    alpha = np.arange(-4.0, 18.1, 0.5)
    done = [
        json.loads(p.read_text()) for w in WALLS for p in sorted(FLOWS.glob(f"*_{w}.json"))
    ]  # not the check of the grid, *_512
    done = [d for d in done if "CL" in d]
    lift, drag, slope = {}, {}, {}

    def add(model, re, run, cl, cd, most=True, offset=None):
        if most:
            lift.setdefault((model, re), []).append(run["lift"][:, 1].max() / np.max(cl))
        drag.setdefault((model, re), []).append(drag_ratio(run, cl, cd))
        if offset is not None:
            slope.setdefault((model, re), []).append(offset)

    for foil in TESTS:
        for state in ("clean", "tripped"):
            for run in runs(foil, state):
                re = min(CLASSES, key=lambda c: abs(c / run["re"] - 1))
                if abs(re / run["re"] - 1) > 0.1 or len(run["drag"]) < 4:
                    continue
                tag = "" if state == "clean" else "_tripped"
                free = neural(foil, run["re"], alpha)
                rough = neural(foil, run["re"], alpha, xtr_upper=0.0, xtr_lower=0.0)
                measured = np.interp([0, 2, 4, 6], *run["lift"].T)
                off = lambda x, m=measured: float(
                    np.mean(np.interp([0, 2, 4, 6], alpha, x["CL"]) - m)
                )
                add("neuralfoil" + tag, re, run, free["CL"], free["CD"], offset=off(free))
                add(
                    "neuralfoil_turbulent" + tag,
                    re,
                    run,
                    rough["CL"],
                    rough["CD"],
                    offset=off(rough),
                )
                for wall in WALLS:
                    mine = [
                        d for d in done if (d["airfoil"], d["re"], d["wall"]) == (foil, re, wall)
                    ]
                    p = sorted((d["alpha"], d["CL"], d["CD"]) for d in mine)
                    if len(p) < 4:
                        continue
                    a, cl, cd = np.array(p).T
                    fine = np.linspace(a[0], a[-1], 60)
                    c, dd = PchipInterpolator(a, cl)(fine), PchipInterpolator(a, cd)(fine)
                    add(f"openfoam_{wall}" + tag, re, run, c, dd)
                    # what ``estimate.laminar_change`` does, for one section
                    from aircraftsim.hangar import estimate as est

                    wide = est.POLAR_ALPHA
                    t = lambda x: np.stack([x[k] for k in ("CL", "CD", "CM")])
                    tab = [t(neural(foil, run["re"], wide, **k)) for k in ({}, est.TURBULENT)]
                    top = int(np.argmax(tab[0][0]))
                    at = np.radians(np.interp(c, tab[0][0][15 : top + 1], wide[15 : top + 1]))
                    change = est.laminar_change(tab[0][None], tab[1][None], at[:, None],
                                                np.zeros(1), np.ones(1))[:, 0]  # fmt: skip
                    add(f"openfoam_{wall}_laminar" + tag, re, run, c, dd + change)
    out = {}
    for (model, re), x in drag.items():
        d, m = np.concatenate(x), lift[model, re]
        row = {"re": re, "drag": [round(float(d.mean()), 3), round(float(d.std()), 3)],
               "lift": [round(float(np.mean(m)), 3), round(float(np.std(m)), 3)],
               "runs": len(m)}  # fmt: skip
        if s := slope.get((model, re)):
            row["lift_offset"] = round(float(np.mean(s)), 3)
        out.setdefault(model, []).append(row)
    return {k: sorted(v, key=lambda r: r["re"]) for k, v in sorted(out.items())}


def report():
    table = compare()
    for model, rows in table.items():
        for r in rows:
            print(f"{model:36} {r['re'] / 1e3:4.0f}k  "
                  f"drag {r['drag'][0]:.2f} ± {r['drag'][1]:.2f}  "
                  f"highest lift {r['lift'][0]:.2f} ± {r['lift'][1]:.2f}  "
                  f"lift 0-6° {r.get('lift_offset', '')}  ({r['runs']} runs)")  # fmt: skip
    names = {"estimate": "neuralfoil", "tunnel": "openfoam_tunnel",
             "tunnel_laminar": "openfoam_tunnel_laminar"}  # fmt: skip
    models = {k: {"reynolds": table[v]} for k, v in names.items() if v in table}
    text = {"about": "Measured / computed: [mean, scatter]. tools/airfoil_benchmark.py",
            "source": "UIUC low-speed airfoil tests, volumes 1 and 3 (Selig et al.)",
            "airfoils": sorted(TESTS), "models": models, "all": table}  # fmt: skip
    if len(models) == len(names):
        path = ROOT / "src/aircraftsim/hangar/benchmark.json"
        path.write_text(json.dumps(text, indent=1) + "\n")
        print("written:", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("what", choices=["fetch", "flow", "report"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", choices=list(TESTS))
    a = p.parse_args()
    if a.what == "fetch":
        fetch()
    elif a.what == "flow":
        flows(a.workers, a.only)
    else:
        report()


if __name__ == "__main__":
    main()
