# Cessna 172P (JSBSim aero tables): where the data come from

Written by `tools/make_editable.py` from the same aircraft in Python, which stays the reference for tests.

| What | Source |
|---|---|
| Aerodynamics, weight, inertia | the built-in Cessna: JSBSim's c172p (LGPL-2.1), sampled at 50 m/s and 500 m |
| Engine | **simplified**: a straight line in the throttle instead of the piston engine and propeller. Full throttle: 1807 N at any speed; the original has 1815 N at 0 m/s, 1747 N at 20 m/s, 1935 N at 40 m/s, 1767 N at 60 m/s. At part throttle the original gives less, so the same speed needs a higher setting there. No torque and no gyroscopic moment of the propeller, no loss of power with height |
| Left out | the stall's hysteresis (it stalls and recovers at the same angle) and the growing effect of flaps on the pitching moment near the stall |
| Slipstream | JSBSim lets it act on the whole elevator and rudder, the editor's model only on the part behind the propeller. With power they are 11 to 23 % weaker here; in a glide they are equal |
| Shape | drawn to span, wing area and wheel positions of the built-in one |

| | in Python | here |
|---|---|---|
| Weight [kg] | 852.8 | 852.8 |
| Inertia Jx [kg m²] | 2067 | 1824 |
| Inertia Jy [kg m²] | 1877 | 1931 |
| Inertia Jz [kg m²] | 3424 | 3223 |
| Angle of attack in level flight at 50 m/s [°] | 0.6989 | 0.6254 |
| Throttle at 50 m/s [%] | 62.25 | 48.81 |
| Angle of attack in level flight at 42 m/s [°] | 2.289 | 2.257 |
| Throttle at 42 m/s [%] | 51.81 | 41.23 |
| Angle of attack in level flight at 55 m/s [°] | -0.02361 | -0.1191 |
| Throttle at 55 m/s [%] | 71.34 | 57.52 |
