# Flying wing 1.24 m, elevons, pusher (CFD + VLM): where the data come from

Written by `tools/make_editable.py` from the same aircraft in Python, which stays the reference for tests.

| What | Source |
|---|---|
| Shape | `tools/make_flying_wing_stl.py`, from the design sheet of the built-in wing |
| Aerodynamics | the built-in wing's: its own CFD study for lift, drag and pitching moment, vortex lattice for the rest. The elevons' zero is, as there, their reflexed position |
| Weight, inertia, motor, propeller | the built-in wing |
| Battery | our choice, 3S 2200 mAh. The original has a constant voltage |

| | in Python | here |
|---|---|---|
| Weight [kg] | 0.85 | 0.85 |
| Inertia Jx [kg m²] | 0.05747 | 0.05747 |
| Inertia Jy [kg m²] | 0.01706 | 0.01706 |
| Inertia Jz [kg m²] | 0.07295 | 0.07295 |
| Angle of attack in level flight at 14 m/s [°] | 3.281 | 3.212 |
| Throttle at 14 m/s [%] | 55.59 | 55.43 |
| Angle of attack in level flight at 12 m/s [°] | 5.926 | 5.783 |
| Throttle at 12 m/s [%] | 52.69 | 52.31 |
| Angle of attack in level flight at 15 m/s [°] | 2.11 | 2.068 |
| Throttle at 15 m/s [%] | 58.84 | 58.75 |
