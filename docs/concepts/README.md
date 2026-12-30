# Model concepts

These pages explain *what* the simulator models and *why*: the physics, the numerical choices, and the known gaps. [software-outline.md](../software-outline.md) covers how the code is organised. These pages cover what it computes.

| Page | Answers |
|---|---|
| [Vehicle dynamics](vehicle-dynamics.md) | Frames, equations of motion, how forces are built up in one step, the surface mixer, the rigid-body modes of each aircraft |
| [Aerodynamics](aerodynamics.md) | Lift, drag and moment models; stall and stall hysteresis; skin friction and induced drag; **ground effect** |
| [Atmosphere and turbulence](atmosphere-and-turbulence.md) | ISA, wind, the Dryden-type turbulence process and its spectrum |
| [Ground contact and crashes](ground-contact-and-crashes.md) | Spring–damper contact, wheel friction, brakes; the **crash flag** and why it uses sink rate first and load factor second |
| [Gates and approach aids](gates.md) | Fly-through gates: geometry, exact passage detection, the flag and the viewer; the shadow dot for landings |
| [Worlds and obstacles](worlds.md) | The selectable worlds, obstacle shapes, how a strike is detected, and what richer worlds mean for **differentiability** |
| [Map files](maps.md) | The format of a map, rules such as walls along the course, when a file is valid, which versions are kept. The guide: [Making maps](../making-maps.md) |
| [Races, ghosts and lines](races.md) | Courses from start gate to finish, the rules of a run, personal bests, ghosts and trajectory lines |
| [Integration](integration.md) | **Why RK4**, what the error actually is, whether an exact solution is possible, alternatives (implicit, adaptive, semi-implicit) |
| [Rotors and propellers](rotors-and-propellers.md) | Propeller C_T(J)/C_P(J), DC motor and piston engine, quad rotor thrust ∝ ω², the mixer and airmode, **designing the quad controller**, what is still linear or missing |
| [Electric power](electric-power.md) | Batteries, ESCs, brushless motors and their propellers; what a battery does to thrust; how to leave it out for training |
| [Aircraft editor](aircraft-editor.md) | From an STL model to an aircraft that flies: weights, control surfaces, the quick aerodynamic estimate, checks |
| [Wind tunnel](wind-tunnel.md) | The CFD sweep: which points, the method, how it corrects the estimate, how far to trust it |
| [Control setups](control-setups.md) | One kind of aircraft for wings, quads and both; outputs, setups (direct, stabilised, code), the built-in controller, transition, tilting motors |
| [Block diagrams](block-diagrams.md) | Drawing a controller: blocks and lines, order and time, noisy sensors, functions of your own, what is differentiable |
| [Signal channels and flight code](signal-channels.md) | Controllers of your own in Python, JAX or C++: what they can read, the three command levels, timing, who flies. The guide: [Writing controllers](../writing-controllers.md) |
| [JSBSim](jsbsim.md) | What JSBSim does each time step, its units (**can it run in SI?**), how we import and compare against it |

## These pages are the specification

Each page ends with a **Status** table: for every concept it says what the code does today, and the target where the two differ. The pages are normative:

- When we change a concept in discussion, we change the page first. The code then has to catch up. Until it does, the gap stays as an open row in the Status table.
- When the code changes, the page and its figures change in the same commit.
- Figures are generated from the current models by [tools/make_figures.py](../../tools/make_figures.py) into [media/](../../media/). Quoted numbers (mode table, drop-test loads, integrator errors) are written to [media/figures.json](../../media/figures.json). After a model change, re-run

  ```bash
  uv sync --extra tools                          # matplotlib, scipy (via AeroSandbox)
  uv run python tools/make_figures.py            # all figures, ~5 min on a laptop CPU
  uv run python tools/make_figures.py modes      # or a selection
  ```

  and check that the text still matches the plots.
- `tests/test_docs.py` checks that every relative link and image in `docs/` resolves.

Symbols follow Beard & McLain, *Small Unmanned Aircraft* (2012), and Stevens, Lewis & Johnson, *Aircraft Control and Simulation* (3rd ed., 2016), unless a page says otherwise.
