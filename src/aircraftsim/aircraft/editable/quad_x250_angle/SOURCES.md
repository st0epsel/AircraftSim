# 250-class quadrotor, Angle (self-level) only, editable: where the data come from

Written by `tools/make_editable.py`. The built-in aircraft is the reference; this is what a copy of it starts from.

| What | Source |
|---|---|
| Weight, balance, inertia, size | the built-in quad |
| Motors and propellers | fitted: they give the built-in quad's thrust, top speed and lag with a full battery. Choose real ones from the catalogue to see what those do |
| ESCs, battery, camera | real parts from the catalogue. The built-in quad's battery never runs empty; here the thrust falls as the battery empties |
| Drag | typical for the size, scaled with the length of the arms, as in the original |

| | built in | editable |
|---|---|---|
| Weight [kg] | 0.6 | 0.6 |
| Inertia Jx [kg m²] | 0.003 | 0.003 |
| Inertia Jy [kg m²] | 0.0032 | 0.0032 |
| Inertia Jz [kg m²] | 0.0055 | 0.0055 |
| Largest thrust / weight | 3.5 | 3.5 |
| Hover, share of the largest rotor speed [%] | 53.45 | 53.45 |
| Lag of the motors [ms] | 30 | 29.99 |
