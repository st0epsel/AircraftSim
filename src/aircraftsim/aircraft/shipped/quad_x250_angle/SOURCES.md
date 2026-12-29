# 250-class quadrotor, Angle (self-level) only: where the data come from

Written by `tools/make_editable.py` from the same aircraft in Python, which stays the reference for tests.

| What | Source |
|---|---|
| Weight, balance, inertia, size | the built-in quad |
| Motors and propellers | fitted: they give the built-in quad's thrust, top speed and lag with a full battery. Choose real ones from the catalogue to see what those do |
| ESCs, battery, camera | real parts from the catalogue. The built-in quad's battery never runs empty; here the thrust falls as the battery empties |
| Model | a simple frame with a canopy, no real product |
| Drag | typical for the size, as in the original: it doesn't follow from the model. As soon as the shape is changed, the silhouettes of the model give the drag |

| | in Python | here |
|---|---|---|
| Weight [kg] | 0.6 | 0.6 |
| Inertia Jx [kg m²] | 0.003 | 0.003 |
| Inertia Jy [kg m²] | 0.0032 | 0.0032 |
| Inertia Jz [kg m²] | 0.0055 | 0.0055 |
| Largest thrust / weight | 3.5 | 3.5 |
| Hover, share of the largest rotor speed [%] | 53.45 | 53.45 |
| Lag of the motors [ms] | 30 | 29.99 |
