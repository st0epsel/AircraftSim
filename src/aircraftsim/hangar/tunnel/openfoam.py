"""OpenFOAM behind the wind tunnel's interface: steady incompressible flow, k-omega SST with wall
functions, on a mesh that ``snappyHexMesh`` cuts out of a box of cubes.

Case axes: x downstream, y right, z up (the editor's axes turned half a turn about y). The flow
direction is read from ``constant/flow`` at the outer boundary, so one mesh serves all angles, and
every point starts from the previous solution. Needs OpenFOAM 14 (openfoam.org); its environment
is loaded for our processes only."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import signal
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..spec import Grid
from .base import NU, RHO, Flow, Progress, Result, Shape, SolverError
from .grid import GB_PER_MILLION, MESHES, TURN, Body, digest, domain, preset, refined
from .picture import Picture, patch, read_vtk, streamlines

FIRST, NEXT, LEAST = 700, 500, 120  # iterations: at most for the first and later points, at least
WINDOW = 60  # iterations that are averaged
LOOK = 40  # iterations from one picture of the flow to the next
CUTS = (0.0, 0.3, 0.55, 0.8)  # of the half span, where the flow is cut


# ----------------------------------------------------------------------------- environment
def find() -> Path | None:
    """The bashrc of the newest installed OpenFOAM (Foundation version)."""
    if own := os.environ.get("AIRCRAFTSIM_OPENFOAM"):
        return Path(own) / "etc/bashrc"
    found = [p for p in Path("/opt").glob("openfoam[0-9]*") if (p / "etc/bashrc").is_file()]
    number = lambda p: int(re.sub(r"\D", "", p.name) or 0)
    found = [p for p in found if number(p) < 100]  # openfoam2406 is the other branch
    return max(found, key=number) / "etc/bashrc" if found else None


@lru_cache(maxsize=1)
def environment() -> dict[str, str]:
    bashrc = find()
    if bashrc is None:
        raise SolverError("OpenFOAM isn't installed (see README, “Wind tunnel”)")
    # hwloc looks for a graphics card through OpenGL, which hangs under WSL.
    env = {**os.environ, "HWLOC_COMPONENTS": "-gl", "BASHRC": str(bashrc)}
    r = subprocess.run(
        ["bash", "-c", 'source "$BASHRC" && env -0'], env=env, capture_output=True, timeout=120
    )
    out = dict(x.split("=", 1) for x in r.stdout.decode().split("\0") if "=" in x)
    if "WM_PROJECT_DIR" not in out:
        raise SolverError(f"OpenFOAM doesn't start: {r.stderr.decode()[-300:]}")
    return out


def cores() -> int:
    """Real cores: a second thread per core doesn't make a flow solver faster."""
    try:
        text = Path("/proc/cpuinfo").read_text()
        ids = re.findall(r"physical id\s*:\s*(\d+)[\s\S]*?core id\s*:\s*(\d+)", text)
        return len(set(ids)) or os.cpu_count() or 1
    except OSError:
        return max(1, (os.cpu_count() or 2) // 2)


# ------------------------------------------------------------------------------ case files
def _file(folder: Path, name: str, text: str, kind: str = "dictionary"):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"FoamFile {{ format ascii; class {kind}; object {path.name}; }}\n"
    path.write_text(head + text)


def _vec(v) -> str:
    return "(" + " ".join(f"{x:.7g}" for x in v) + ")"


def write_stl(path: Path, tri: np.ndarray):
    n = len(tri)
    rec = np.zeros(n, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tri
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rec["n"] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * 80 + np.uint32(n).tobytes() + rec.tobytes())


# k and omega need "upwind": with limitedLinear omega undershot next to the wall, was cut off at
# almost zero, and the term with grad(omega)/omega then threw it to 1e24 and beyond.
SCHEMES = """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }
"""
# Without the relaxation of p, which SIMPLEC would allow, single cells at the leading edge blow up
# to several times the wind speed above 6 degrees, and the lift jumps about.
RELAX, CAREFUL = (0.7, 0.7, 0.5), (0.3, 0.5, 0.4)  # p, U, turbulence
SOLUTION = """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.05; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1;
        minIter 1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }
relaxationFactors { fields { p %s; } equations { U %s; "(k|omega)" %s; } }
cache { grad(U); }
"""
QUALITY = """#includeEtc "caseDicts/mesh/generation/meshQualityDict"
minFaceWeight 0.02; maxBoundarySkewness 4;
"""


def _strips(lines: np.ndarray, width: float) -> np.ndarray:
    """Lines (n, 2, 3) as narrow triangles: the mesher only measures the distance to surfaces."""
    a, b = lines[:, 0], lines[:, 1].copy()
    b[np.all(a == b, axis=1)] += [width, 0, 0]  # a single point
    along = np.abs(b - a)
    up = np.where((along[:, 2] > along[:, 1])[:, None], [0, width, 0], [0, 0, width])
    return np.stack([a, b, b + up], axis=1)


def thin_edges(tri: np.ndarray, near: float) -> np.ndarray:
    """Points of the surface where the opposite side is closer than ``near``: trailing edges. The
    mesher finds edges by their corners, but many models have them rounded, and an edge thinner
    than two cells comes out as a saw. Returns (n, 3)."""
    side1, side2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    normal = np.cross(side1, side2)
    area = np.linalg.norm(normal, axis=1) / 2
    good = area > 0
    tri, side1, side2, normal, area = (x[good] for x in (tri, side1, side2, normal, area))
    # points about a third of ``near`` apart, more or less evenly spread over each triangle
    want = area / (near / 3) ** 2
    count = np.floor(want + np.random.default_rng(0).random(len(want))).astype(int)
    k = np.repeat(np.arange(len(tri)), count)
    i = np.arange(len(k)) - np.repeat(np.cumsum(count) - count, count) + 0.5
    u, v = (i * 0.7548776662466927) % 1, (i * 0.5698402909980532) % 1
    u, v = np.where(u + v > 1, 1 - u, u)[:, None], np.where(u + v > 1, 1 - v, v)[:, None]
    p, n = tri[k, 0] + u * side1[k] + v * side2[k], (normal / (2 * area[:, None]))[k]
    a, b = cKDTree(p).query_pairs(near, output_type="ndarray").T
    facing = np.einsum("ij,ij->i", n[a], n[b]) < -0.5
    # outwards on both sides: the body is in between, not the air of a narrow gap
    facing &= np.einsum("ij,ij->i", p[b] - p[a], n[b] - n[a]) > 0
    return p[np.unique(np.concatenate([a[facing], b[facing]]))]


def write_case(shape: Shape, folder: Path, grid: Grid, n_proc: int) -> dict:
    """Everything the mesher and the solver read. Returns the sizes chosen."""
    tri, body = shape.triangles * TURN, Body(shape.triangles, shape.chord)
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    level, cube, cell = grid.steps, grid.base / 1000, grid.surface / 1000
    a, count = domain(grid, body, shape.half)
    b = a + count * cube
    x, y, z = zip(a, b, strict=True)
    corners = [(x[i], y[j], z[k]) for k in (0, 1) for j, i in ((0, 0), (0, 1), (1, 1), (1, 0))]
    side = "symmetryPlane" if shape.half else "patch"
    _file(folder, "system/blockMeshDict", f"""
vertices ({" ".join(_vec(c) for c in corners)});
blocks (hex (0 1 2 3 4 5 6 7) {_vec(count)} simpleGrading (1 1 1));
boundary
(
    far {{ type patch; faces ((0 4 7 3) (1 2 6 5) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
    middle {{ type {side}; faces ((0 1 5 4)); }}
);
""")  # fmt: skip
    _file(folder, "system/decomposeParDict", f"""
numberOfSubdomains {n_proc};
decomposer hierarchical;
distributor ptscotch;
hierarchical {{ n ({n_proc} 1 1); order xyz; }}
""")  # fmt: skip
    _file(folder, "system/surfaceFeaturesDict", 'surfaces ("body.stl");\nincludedAngle 150;\n')
    c, right = shape.chord, 0.0 if shape.half else -np.inf
    # Parts of the skin and lines on it with cells of their own. The mesher measures the distance
    # from the middle of a cell. So that no big cell is overlooked, every halving has its own
    # distance: nearly the size of the cells it has to catch.
    found = refined(grid, body)
    wanted = [(f"{n}{k}", found[f"{n}{k}"] * TURN, z.finer)
              for n, zone in (("front", grid.front), ("rear", grid.rear))
              for k, z in enumerate(sorted(zone, key=lambda z: z.angle))]  # fmt: skip
    if grid.trailing:
        lines = body.lines[1]
        lines = lines[lines[:, 1, 1] > right - cell] * TURN
        near = tri[tri[:, :, 1].max(1) > right]
        thin = thin_edges(near, 4 * cell / 2**grid.trailing)
        found["thin"] = (thin * TURN).astype(np.float32)
        both = np.concatenate([lines, np.stack([thin, thin], axis=1)])
        wanted.append(("trailing", _strips(both, 0.01 * cell), grid.trailing))
    np.savez_compressed(folder / "refined.npz", **found)
    names, fine = [], []
    for name, faces, halved in wanted:
        if halved and len(faces):
            write_stl(folder / f"constant/geometry/{name}.stl", faces)
            names.append(f'{name} {{ type triSurface; file "{name}.stl"; }}')
            steps = " ".join(f"({0.9 * cell / 2 ** (k - 1):.5g} {level + k})"
                             for k in range(halved, 0, -1))  # fmt: skip
            fine.append(f"{name} {{ mode distance; levels ({steps}); }}")
    names, fine = "\n    ".join(names), "\n        ".join(fine)
    shells = sorted((x for x in grid.shells if x.coarser < level), key=lambda x: x.distance)
    near = [f"({x.distance / 1000:.6g} {level - x.coarser})" for x in shells]
    near = f"body {{ mode distance; levels ({' '.join(near)}); }}" if near else ""
    wake = max(0, level - grid.wake)
    box_lo, box_hi = lo - [0.3 * c, 0.3 * c, 0.5 * c], hi + [grid.wake_length * c, 0.3 * c, 1.0 * c]
    boxed = grid.wake_length > 0 and wake > 0
    if boxed:
        names += f"\n    wake {{ type box; min {_vec(box_lo)}; max {_vec(box_hi)}; }}"
        fine += f"\n        wake {{ mode inside; level {wake}; }}"
    # The limit is for the whole aircraft. The wall layers still come on top of these cells.
    most = 12_000_000
    if grid.memory:
        most = int(grid.memory / GB_PER_MILLION * 1e6 / (2 if shape.half else 1) / 1.15)
    _file(folder, "system/snappyHexMeshDict", f"""
castellatedMesh true; snap true; addLayers {"true" if grid.layers else "false"};
geometry
{{
    body {{ type triSurface; file "body.stl"; }}
    {names}
}}
castellatedMeshControls
{{
    maxLocalCells 6000000; maxGlobalCells {most}; minRefinementCells 10;
    maxLoadUnbalance 0.1; nCellsBetweenLevels {grid.between};
    features ({{ file "body.eMesh"; level {level + grid.sharp}; }});
    refinementSurfaces
    {{
        body {{ level ({level} {level}); patchInfo {{ type wall; }} }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        {near}
        {fine}
    }}
    insidePoint {_vec(a + cube * np.array([0.371, 0.413, 0.357]))};
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5;
    nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes true; mergeFaces no;
    layers {{ "body.*" {{ nSurfaceLayers {grid.layers}; }} }}
    expansionRatio {grid.growth:g}; finalLayerThickness {grid.last:g}; minThickness 0.01; nGrow 0;
    featureAngle 130; slipFeatureAngle 30; nRelaxIter 5;
    nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
    maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedianAxisAngle 90;
    nBufferCellsNoExtrude 0; nLayerIter 50; nRelaxedIter 20;
}}
meshQualityControls
{{
    {QUALITY} relaxed {{ maxNonOrtho 75; }}
    nSmoothScale 4; errorReduction 0.75;
}}
writeFlags (); mergeTolerance 1e-6;
""")  # fmt: skip
    _file(folder, "system/fvSchemes", SCHEMES)
    _file(folder, "constant/physicalProperties", f"viscosityModel constant;\nnu {NU};\n")
    _file(folder, "constant/momentumTransport",
          "simulationType RAS;\nRAS { model kOmegaSST; turbulence on; }\n")  # fmt: skip
    _control(folder, 0, 1, shape)
    write_stl(folder / "constant/geometry/body.stl", tri)
    return {"cell": cell, "level": level}


def _turbulence(speed: float) -> tuple[float, float]:
    """k and omega of the wind: 0.3 % turbulence."""
    k = 1.5 * (0.003 * speed) ** 2
    return k, k / (2 * NU)


def _fields(folder: Path, u: np.ndarray):
    """Uniform start values. ``far`` lets air in with the wanted flow and out as it comes (which
    of both follows from the flow itself, so it can't start from rest)."""
    k, omega = _turbulence(np.linalg.norm(u))
    where = {
        "U": ("volVectorField", "[velocity]", _vec(u), "noSlip;", """uniformInletOutlet;
            uniformInletValue { type table; file "$FOAM_CASE/constant/flow"; format foam;
                outOfBounds clamp; }
            value $internalField;"""),
        "p": ("volScalarField", "[kinematicPressure]", "0", "zeroGradient;",
              "freestreamPressure; freestreamValue uniform 0;"),
        "k": ("volScalarField", "[turbulentKineticEnergy]", f"{k:.6g}",
              f"kqRWallFunction; value uniform {k:.6g};",
              f"inletOutlet; inletValue uniform {k:.6g}; value uniform {k:.6g};"),
        "omega": ("volScalarField", "[turbulentOmega]", f"{omega:.6g}",
                  f"omegaWallFunction; value uniform {omega:.6g};",
                  f"inletOutlet; inletValue uniform {omega:.6g}; value uniform {omega:.6g};"),
        "nut": ("volScalarField", "[turbulentViscosity]", f"{2 * NU:.6g}",
                "nutUSpaldingWallFunction; value uniform 0;", "calculated; value uniform 0;"),
    }  # fmt: skip
    for name, (kind, dim, start, wall, far) in where.items():
        _file(folder, f"0/{name}", f"""
dimensions {dim};
internalField uniform {start};
boundaryField
{{
    #includeEtc "caseDicts/setConstraintTypes"
    "body.*" {{ type {wall} }}
    "(far|middle)" {{ type {far} }}
}}
""", kind)  # fmt: skip


def _look(shape: Shape, u: np.ndarray) -> str:
    """Functions that record the flow while it is computed. That costs next to nothing."""
    tri = shape.triangles * TURN
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    half, c = max(-lo[1], hi[1]), shape.chord
    at = [k * half for k in CUTS]
    at = [max(at[0], 1e-3 * half), *at[1:]] if shape.half else sorted({*at, *(-y for y in at)})
    cut = "type cuttingPlane; planeType pointAndNormal; normal (0 1 0); interpolate true;"
    cuts = "\n".join(f"        cut{i} {{ {cut} point (0 {y:.6g} 0); }}" for i, y in enumerate(at))
    # Streamlines start close above and below the leading edges, or on a grid in front.
    ahead = u / np.linalg.norm(u)
    if len(shape.edges):
        above = np.array([0, 0, 1.0])
        seeds = []
        for e in shape.edges:
            line = np.asarray(e) * TURN
            if np.ptp(line[:, 1]) < np.ptp(line[:, 2]):
                continue  # fins: the wing's are enough
            y = np.linspace(line[:, 1].min(), line[:, 1].max(), 26 if shape.half else 44)[1:-1]
            order = np.argsort(line[:, 1])
            p = np.stack([np.interp(y, line[order, 1], v) for v in line[order].T], axis=1)
            seeds += [p - 0.05 * c * ahead + k * c * above for k in (-0.03, 0.03)]
        seeds = np.concatenate(seeds)
    else:
        size, mid = float((hi - lo).max()), (lo + hi) / 2
        side = np.cross(ahead, [0, 0, 1.0] if abs(ahead[2]) < 0.9 else [0, 1.0, 0])
        side /= np.linalg.norm(side)
        g = np.linspace(-0.5, 0.5, 9) * size
        a, b = (v.ravel()[:, None] for v in np.meshgrid(g, g))
        seeds = mid - 0.9 * size * ahead + a * side + b * np.cross(ahead, side)
    if shape.half:
        seeds = seeds[seeds[:, 1] > 1e-3 * half]
    when = f"executeControl timeStep; executeInterval {LOOK}; writeControl timeStep; "
    when += f"writeInterval {LOOK};"
    return f"""
look
{{
    type surfaces; libs ("libsampling.so"); {when}
    surfaceFormat vtk; interpolationScheme cellPoint; fields (p U);
    surfaces
    (
        skin {{ type patch; patches ("body.*"); interpolate true; }}
{cuts}
    );
}}
lines
{{
    type streamlines; libs ("libfieldFunctionObjects.so"); {when}
    setFormat vtk; U U; fields (p U); lifeTime 5000; nSubCycle 5; cloudName tracks;
    direction both;
    seedSampleSet {{ type points; axis xyz; ordered false; points ({" ".join(map(_vec, seeds))}); }}
}}
"""


def _picture(folder: Path, time: int, shape: Shape, flow: Flow) -> Picture | None:
    """Collect the files of one moment and delete them."""
    post, c = folder / "postProcessing", shape.chord
    here, tracks = post / f"look/{time}", post / f"lines/{time}"
    p = shape.triangles.reshape(-1, 3)
    box = np.array([p.min(0) - [2.0 * c, 0.2 * c, 0.9 * c], p.max(0) + [0.9 * c, 0.2 * c, 0.9 * c]])
    try:
        skin = patch(read_vtk(here / "skin.vtk"), TURN, flow.speed)
        cuts = [patch(read_vtk(f), TURN, flow.speed, box) for f in sorted(here.glob("cut*.vtk"))]
        lines = []
        for f in tracks.glob("*.vtk"):
            lines += streamlines(read_vtk(f), TURN, flow.speed, box, 2e-3 * c)
    except (OSError, ValueError, KeyError, IndexError):
        return None  # a missing picture is no reason to lose the point
    finally:
        shutil.rmtree(here, ignore_errors=True)
        shutil.rmtree(tracks, ignore_errors=True)
    return skin and Picture(time, shape.half, skin, [x for x in cuts if x], lines)


def _control(folder: Path, start: int, count: int, shape: Shape, relax=RELAX, look=""):
    _file(folder, "system/controlDict", f"""
solver incompressibleFluid;
startFrom latestTime; startTime 0; stopAt endTime; endTime {start + count}; deltaT 1;
writeControl timeStep; writeInterval {count}; purgeWrite 1;
writeFormat binary; writePrecision 8; timeFormat general; timePrecision 8;
runTimeModifiable false;
""")  # fmt: skip
    point = np.array(shape.point) * TURN
    _file(folder, "system/functions", f"""
forces
{{
    type forces; libs ("libforces.so"); patches ("body.*");
    rho rhoInf; rhoInf {RHO}; CofR {_vec(point)}; log no;
    writeControl timeStep; writeInterval 1;
}}
yPlus
{{
    type yPlus; libs ("libfieldFunctionObjects.so");
    executeControl writeTime; writeControl writeTime;
}}
stop
{{
    type stopAtFile; libs ("libutilityFunctionObjects.so");
    file "$FOAM_CASE/stop"; action writeNow;
}}
{look}""")  # fmt: skip
    _file(folder, "system/fvSolution", SOLUTION % relax)


# ---------------------------------------------------------------------------------- solver
class OpenFoam:
    name = "openfoam"

    def __init__(self, mesh: str | Grid = "medium", n_proc: int | None = None):
        if isinstance(mesh, str) and mesh not in MESHES:
            raise SolverError(f"unknown mesh size {mesh}")
        self.mesh, self.n_proc = mesh, max(1, n_proc or cores())
        self.running: subprocess.Popen | None = None

    # ------------------------------------------------------------------------- processes
    def _start(self, folder: Path, log: str, *cmd: str, parallel=False) -> subprocess.Popen:
        if parallel and self.n_proc > 1:
            spread = ["--oversubscribe", "--bind-to", "none"]
            cmd = ("mpirun", *spread, "-np", str(self.n_proc), *cmd, "-parallel")
        if guard := shutil.which("setpriv"):  # ends with us, even if we are killed
            cmd = (guard, "--pdeathsig", "TERM", "--", *cmd)
        with open(folder / f"log.{log}", "wb") as f:
            self.running = subprocess.Popen(
                cmd, cwd=folder, env=environment(), stdout=f, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )  # fmt: skip
        return self.running

    def _do(self, folder: Path, log: str, *cmd: str, parallel=False, during=None):
        p = self._start(folder, log, *cmd, parallel=parallel)
        while during and p.poll() is None:
            time.sleep(1.0)
            during()
        if p.wait():
            raise SolverError(f"{cmd[0]} failed: {_reason(folder / f'log.{log}')}")

    def stop(self):
        """Stop whatever is running, with all its parallel parts."""
        p = self.running
        if p is not None and p.poll() is None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                    p.wait(2)
                    return
                except ProcessLookupError:
                    return
                except subprocess.TimeoutExpired:
                    continue

    # ------------------------------------------------------------------------------ mesh
    def prepare(self, shape: Shape, folder: Path, progress: Progress) -> dict:
        ready, made_for = folder / "mesh.txt", folder / "shape.txt"
        # The mesh of another shape or size is of no use, nor one in another number of parts.
        mark = hashlib.sha1(shape.triangles.astype(np.float32).tobytes())
        mark.update(b"faces by angle")  # goes with the way write_case refines
        grid = self.mesh
        if not isinstance(grid, Grid):
            grid = preset(grid, Body(shape.triangles, shape.chord))
        only_mesh = grid.model_copy(update={"iterations": 700})  # doesn't change the mesh
        key = f"{mark.hexdigest()} {digest(only_mesh)} {shape.half} {self.n_proc}"
        if ready.is_file() and made_for.is_file() and made_for.read_text() == key:
            return _facts(ready.read_text())
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        progress(0.0, "mesh: preparing")
        write_case(shape, folder, grid, self.n_proc)
        self._do(folder, "features", "surfaceFeatures")
        self._do(folder, "block", "blockMesh")
        many = self.n_proc > 1
        if many:
            self._do(folder, "decompose", "decomposePar", "-noFields")
        progress(0.1, "mesh: cutting out the shape")
        said = lambda: progress(0.5, f"mesh: {_mesher_says(folder / 'log.snappy')}")
        self._do(folder, "snappy", "snappyHexMesh", "-overwrite", parallel=True, during=said)
        progress(0.9, "mesh: checking")
        self._do(folder, "check", "checkMesh", parallel=True)
        text = (folder / "log.check").read_text()
        if re.search(r"Number of regions: (?!1 )", text):
            # Single cells sealed off at a thin edge: nothing fixes the pressure in them, and the
            # solver dies in the first iteration.
            only = ("splitMeshRegions", "-disconnected", "-largest", "-noFields")
            self._do(folder, "pockets", *only, parallel=True)
            for part in self._parts(folder) if many else ():
                shutil.rmtree(part / "0", ignore_errors=True)
            self._do(folder, "check", "checkMesh", parallel=True)
            text = (folder / "log.check").read_text()
        cells = int((re.search(r"cells:\s+(\d+)", text) or [0, 0])[1])
        if cells < 1000:
            raise SolverError("the mesh came out empty: is the model closed?")
        layers = re.findall(
            r"^body\S*\s+\d+\s+\S+\s+\S+\s+(\S+)", (folder / "log.snappy").read_text(), re.M
        )
        out = {"cells": cells, "layers": float(layers[-1]) if layers else 0.0, "parts": self.n_proc}
        made_for.write_text(key)
        ready.write_text(" ".join(f"{k}={v:g}" for k, v in out.items()))
        return out

    # ------------------------------------------------------------------------------ flow
    def run(self, shape: Shape, folder: Path, flow: Flow, progress: Progress) -> Result:
        t0 = time.monotonic()
        try:
            return self._run(shape, folder, flow, progress, t0, RELAX)
        except SolverError:  # it blew up: again from rest, with smaller steps
            self._forget(folder)
            return self._run(shape, folder, flow, progress, t0, CAREFUL)

    def _parts(self, folder: Path) -> list[Path]:
        return sorted(folder.glob("processor[0-9]*")) if self.n_proc > 1 else [folder]

    def _latest(self, folder: Path) -> int:
        times = [int(p.name) for p in self._parts(folder)[0].iterdir() if p.name.isdigit()]
        return max(times, default=0)

    def _forget(self, folder: Path, keep: int | None = None):
        """Delete the stored flow fields, except the one the next point starts from."""
        for part in self._parts(folder):
            for p in part.iterdir():
                if p.name.isdigit() and p.name != str(keep):
                    shutil.rmtree(p)

    def _run(self, shape, folder, flow, progress, t0, relax) -> Result:
        u = -flow.speed * flow.motion * TURN
        (folder / "constant/flow").write_text(f"((0 {_vec(u)}) (1e9 {_vec(u)}))\n")
        (folder / "stop").unlink(missing_ok=True)
        start = self._latest(folder)
        self._forget(folder, keep=start or None)
        if start == 0:
            _fields(folder, u)
            if self.n_proc > 1:
                for part in self._parts(folder):
                    shutil.copytree(folder / "0", part / "0")
        first = self.mesh.iterations if isinstance(self.mesh, Grid) else FIRST
        most = first if start == 0 or relax != RELAX else min(NEXT, first)
        residuals = Residuals(folder / "log.run")
        _control(folder, start, most, shape, relax, _look(shape, u))
        shutil.rmtree(folder / "postProcessing", ignore_errors=True)
        p = self._start(folder, "run", "foamRun", parallel=True)
        data = folder / f"postProcessing/forces/{start}/forces.dat"
        done, calm, h, picture = False, False, np.zeros((0, 7)), None

        def look(finished=False):
            """The newest complete picture, if there is a new one."""
            times = [int(x.name) for x in (folder / "postProcessing/look").glob("[0-9]*")]
            times = [t for t in times if finished or len(h) and t < h[-1, 0]]
            return _picture(folder, max(times), shape, flow) if times else None

        while p.poll() is None:
            time.sleep(0.5)
            h = _history(data, shape)
            if len(h) and not done:
                new = look()
                picture = new or picture
                text = f"{len(h)} of at most {most} iterations"
                progress(
                    min(0.99, len(h) / most),
                    text,
                    history=h,
                    picture=new,
                    residuals=residuals.read(),
                )
                calm = _settled(h, shape, flow)
                if len(h) >= (3 * LEAST if start == 0 else LEAST) and (
                    calm or _steady_on_average(h, shape, flow)
                ):
                    done = True
                    (folder / "stop").touch()
        h = _history(data, shape)
        if p.returncode or not len(h) or not np.all(np.isfinite(h[-1])):
            raise SolverError(f"the flow solver stopped: {_reason(folder / 'log.run')}")
        self._check_turbulence(folder, flow)
        picture = look(finished=True) or picture
        n = min(WINDOW if done and calm else 4 * WINDOW, len(h))
        mean = h[-n:, 1:].mean(0)
        q = 0.5 * RHO * flow.speed**2 * shape.area
        lift = h[-n:, 1:4] @ np.array([0, 0, 1.0]) / q
        notes = {"yplus": _yplus(folder)}
        return Result(mean[:3], mean[3:], done, float(np.ptp(lift) / 2), len(h),
                      time.monotonic() - t0, picture, notes)  # fmt: skip

    def _check_turbulence(self, folder: Path, flow: Flow):
        """Lift and drag can look plausible although the turbulence model has run away. Then omega
        falls to almost nothing in some cells, while near a wall it can only be large."""
        time, least = self._latest(folder), 1e-3 * _turbulence(flow.speed)[1]
        omega = [_numbers(part / str(time) / "omega") for part in self._parts(folder)]
        if any(len(x) and not (np.all(np.isfinite(x)) and x.min() > least) for x in omega):
            raise SolverError("the turbulence model ran away")

    def clean(self, folder: Path):
        shutil.rmtree(folder, ignore_errors=True)


class Residuals:
    """How far each equation is from being solved, per iteration, read as the log grows."""

    NAMES = {"Ux": "speed", "p": "pressure", "k": "k", "omega": "omega"}

    def __init__(self, log: Path):
        self.log, self.at, self.rest = log, 0, ""
        self.values: dict[str, list[float]] = {n: [] for n in self.NAMES.values()}

    def read(self) -> dict[str, list[float]]:
        with contextlib.suppress(OSError), open(self.log, "rb") as f:
            f.seek(self.at)
            text = self.rest + f.read().decode(errors="replace")
            self.at = f.tell()
            *whole, self.rest = text.split("\n")
            for x in whole:
                m = re.search(r"Solving for (\w+), Initial residual = ([^,]+),", x)
                if m and m[1] in self.NAMES:
                    self.values[self.NAMES[m[1]]].append(float(m[2]))
        return self.values


def _mesher_says(log: Path) -> str:
    """What the mesher is doing, in a few words."""
    with contextlib.suppress(OSError):
        text = log.read_text(errors="replace")
        cells = re.findall(r"cells:(\d+)", text)
        many = f", {int(cells[-1]):,} cells so far" if cells else ""
        if "Extruding" in text or "layer addition phase" in text:
            return "adding the wall layers" + many
        if "Morphing phase" in text or "Snapped" in text:
            return "fitting the cells to the surface" + many
        return "cutting out the shape" + many
    return "cutting out the shape"


def _yplus(folder: Path) -> list[float] | None:
    """Smallest, largest and average y+ on the aircraft at the end."""
    for f in (folder / "postProcessing").glob("yPlus/*/yPlus.dat"):
        rows = [x.split() for x in f.read_text().splitlines() if not x.startswith("#")]
        if rows and len(rows[-1]) >= 5:
            return [round(float(x), 2) for x in rows[-1][-3:]]
    return None


def _reason(log: Path) -> str:
    text = log.read_text(errors="replace") if log.is_file() else ""
    m = re.search(r"FOAM FATAL (?:IO )?ERROR:?\s*(.*?)\n\s*\n", text, re.S)
    if m:
        return " ".join(m[1].split())[:300]
    if "Floating point exception" in text or "sigFpe" in text:
        return "the numbers grew without limit"
    lines = [x for x in text.splitlines() if x.strip()]
    return lines[-1][:300] if lines else "no message"


def _numbers(path: Path) -> np.ndarray:
    """The values in the cells of a scalar field, as the solver writes it (binary)."""
    raw = path.read_bytes() if path.is_file() else b""
    m = re.search(rb"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", raw)
    return np.frombuffer(raw, "<f8", int(m[1]), m.end()) if m else np.zeros(0)


def _facts(text: str) -> dict:
    return {k: float(v) for k, v in (x.split("=") for x in text.split())}


def _history(path: Path, shape: Shape) -> np.ndarray:
    """(iterations, 7): iteration, force and moment of the whole aircraft in editor axes."""
    rows = []
    try:
        for line in path.read_text().splitlines():
            if line.startswith("#"):
                continue
            x = [float(v) for v in re.sub(r"[()]", " ", line).split()]
            if len(x) >= 13:
                f = np.array(x[1:13]).reshape(4, 3)
                rows.append([x[0], *((f[0] + f[1]) * TURN), *((f[2] + f[3]) * TURN)])
    except (OSError, ValueError):  # not there yet, or a line half written
        pass
    h = np.array(rows).reshape(-1, 7)
    if shape.half:  # the other half is the mirror image
        h = h * np.array([1, 2, 0, 2, 0, 2, 0.0])
    return h


def _settled(h: np.ndarray, shape: Shape, flow: Flow) -> bool:
    """The averages of the last two windows agree, and there is little movement in the last."""
    q = 0.5 * RHO * flow.speed**2 * shape.area
    x = h[-2 * WINDOW :, 1:] / (q * np.array([1, 1, 1, shape.span, shape.chord, shape.span]))
    a, b = x[:WINDOW], x[WINDOW:]
    if len(b) < WINDOW:
        return False
    limit = np.array([4e-4, 1e-3, 2e-3, 3e-4, 8e-4, 3e-4])
    limit = np.maximum(limit, 0.004 * np.abs(b.mean(0)))
    return bool(np.all(np.abs(b.mean(0) - a.mean(0)) < limit) and np.all(np.ptp(b, 0) < 8 * limit))


def _steady_on_average(h: np.ndarray, shape: Shape, flow: Flow) -> bool:
    """Where the flow separates it never comes to rest. It is enough if it flutters a little
    around an average that has stopped changing: lift, drag and pitching moment over two long
    windows."""
    q = 0.5 * RHO * flow.speed**2 * shape.area
    n = 2 * WINDOW
    if len(h) < 2 * n + LEAST // 2:
        return False
    x = h[-2 * n :, [1, 3, 5]] / (q * np.array([1, 1, shape.chord]))
    a, b = x[:n].mean(0), x[n:].mean(0)
    same = np.abs(b - a) < np.array([0.0015, 0.006, 0.006]) + 0.004 * np.abs(b)
    return bool(np.all(same) and np.ptp(x[:, 1]) / 2 < 0.05 * max(abs(b[1]), 0.2))
