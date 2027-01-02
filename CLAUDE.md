# AircraftSim: notes for Claude

Differentiable JAX flight simulator (wings, multirotors and aircraft that are both) with a browser viewer and RC-transmitter input. It also has an aircraft editor (STL import, weights, components, aerodynamic estimate, OpenFOAM wind tunnel), worlds and races. Read these before changing code:

- [README.md](README.md): install, fly, test commands.
- [docs/software-outline.md](docs/software-outline.md): layers, repo layout, data flow, conventions, wire protocol, how to add a vehicle (§5), what each test file covers (§9).
- [docs/writing-controllers.md](docs/writing-controllers.md): the user's guide to own controllers (Python, JAX, C++, ArduPilot). Its code blocks are run by `tests/test_guide.py`.
- [docs/concepts/](docs/concepts/README.md): what the models compute. **These pages are the specification: when a concept changes, update the page first, then the code.** Each page ends with a Status table; keep it current.

## Commands

- `uv sync` (deps; uv lives in `~/.local/bin`). Extras: `--extra editor` (AeroSandbox, manifold3d: aerodynamic estimate, cutting control surfaces), `--extra tools` (AeroSandbox, matplotlib: aero generation, figures), `--extra cuda`. Name all wanted extras in one `uv sync`; it removes those left out. No GPU on this machine; OpenFOAM 14 is in `/opt/openfoam14`.
- `uv run pytest` runs the full suite: 20 to 30 min, CPU-only by default, so run it in the background. Tests that need the `editor` extra or OpenFOAM are skipped without them; report skips, don't count them as passes. During development, run the relevant file first, e.g. `uv run pytest tests/test_multirotor.py`.
- `uv run ruff check . && uv run ruff format --check .` (line length 100).
- `uv run aircraftsim fly [--vehicle NAME] [--world NAME] [--spawn gate|air|runway|ground|launch]` serves the viewer on :8000. Inside Claude's sandbox a server can't be reached from the browser, so the user runs it themselves.
- `uv run aircraftsim sitl [--vehicle NAME]` lets ArduPilot's real firmware fly the simulated aircraft (UDP 9002).
- `uv run aircraftsim list` shows all vehicles; `uv run aircraftsim tunnel NAME [--plan]` runs the wind tunnel (hours; `--plan` only shows how much there is to do).

## Core rules (`src/aircraftsim/fdm/`, enforced by tests)

- `step()` is a pure function of pytrees (`equinox.Module`); it must stay `jit`/`vmap`/`grad`-safe. JAX only, no NumPy inside the step.
- No Python control flow on traced values (`jnp.where`, `lax.scan`, `lax.switch`). Physics is smooth (sigmoid blends, softplus, `soft_clip`); gradients are NaN-safe (`fdm/smooth.py`).
- Physical parameters are array leaves (differentiable); shape- or code-path-changing config is static.
- Randomness only from explicit PRNG keys. Episode logic (resets, crashes, gates, races, worlds) lives outside the core (`sim/`).
- Frames: NED world, FRD body, quaternion `[w,x,y,z]` body→NED, SI units at every interface. NED↔three.js mapping only in `frames.py` and `viz/static/js/frames.js`.
- float32 by default; float64 validation via the `x64` fixture.
- New vehicles follow the pattern in `tests/test_fixed_wing.py` / `test_multirotor.py` (trim/hover, response signs, `check_grads`, edge-state NaN checks, `vmap`) and are added to `tests/test_crash.py`. Aircraft in the editor's format (`aircraft/shipped/`, each with a `SOURCES.md`) are covered by `tests/test_shipped.py`.
- `tests/test_docs.py` checks every relative link and anchor in README and docs, and that each concept page has a Status section, so keep links valid when editing docs.

## Editor and viewer

- `src/aircraftsim/hangar/` is offline code (NumPy and SciPy are fine); `hangar/build.py` turns a spec into an `Airframe` (`fdm/models/airframe.py`), the one model for all editor aircraft; there is no aeroplane/quad type, abilities (`hovers`, `glides`) follow from the parts. File formats: outline §5.1 (aircraft: format 6). Editor, flight, estimate and wind tunnel use the same shapes (`hangar/airflow.py`, `static/js/shapes.js`): a component counts by itself if it sticks out. `Spec.type` only chooses the key figures in the overview.
- Who turns sticks into outputs is a *control setup* (`hangar/setups.py`, `docs/concepts/control-setups.md`). Switching or tuning one must never compile again: it only exchanges the `Law` pytree. `FixedWing` and `Multirotor` remain for the Python-written aircraft and as references in tests.
- Every control setup is a block diagram (`control/diagram.py`, `docs/concepts/block-diagrams.md`; `Setup.diagram`). `ready/...` ones run the fast built-in paths, `own/...` are files in `controllers/diagrams/`. New sensor blocks start noisy. Only what changes `diagram.form()` compiles again: not constants, places, routes of lines, or settings of displays. The state filter (Kalman) is left to the user: only offer the template.
- `src/aircraftsim/control/` is flight code: `channels.py` and `cpp/flight_code.h` must have the same layout (tested); `loop.py` runs inside `jit`. The Python files `node.py` and `channels.py` start without JAX.
- All aircraft that fly are in the editor's format and on `Airframe`; no special treatment for those that come with the program (`aircraft/shipped/`). `spec.take()` makes a version in `hangar/` before the first change. `REGISTRY` (Python versions) is a reference for tests; run `tools/make_editable.py` again after changing one.
- Maps are JSON files (`sim/maps.py`, `docs/concepts/maps.md`): shipped ones in `src/aircraftsim/maps/`, the user's in `maps/`. The program writes to a user's map only on new, copy, revert and reset. After changing a model in `sim/maps.py`, write `maps.schema()` to `src/aircraftsim/maps/map.schema.json` (tested). Changing gates of a shipped map makes stored runs invalid.
- Landscapes (`maps/landscapes/<name>/`) are made by swissloader; the game only reads them, without the internet and without that package. Only the map maker calls swissloader, as a process of its own (`viz/swiss.py`). `viz/static/js/landscape/` draws them and may only need three.js, because swissloader's preview uses the same files. The format number is in `sim/landscapes.py` and in swissloader's `format.py`; change both together.
- The top-level folders `hangar/` (own aircraft), `controllers/` (own flight code) and `maps/` (own maps) are the user's and git-ignored, so git can't restore them. Don't delete or overwrite anything there unless asked.
- The viewer (`viz/static/`) is plain ES modules with no build step; three.js is vendored so it works offline. Messages and routes: outline §8.1; keep it in step with `viz/protocol.py`.

## Workflow

- The user is the only developer and works directly on `master`: no feature branches. The user commits and pushes; Claude has no push credentials. Edit files and leave them uncommitted; commit only when asked.
- The user edits the same working tree in VS Code; check `git status`/`git diff` before large edits to avoid overwriting their changes.
