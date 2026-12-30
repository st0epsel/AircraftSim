# Aerosonde UAV (Beard & McLain): where the data come from

Written by `tools/make_editable.py` from the same aircraft in Python, which stays the reference for tests.

| What | Source |
|---|---|
| Aerodynamics, weight, inertia, motor and propeller | the built-in Aerosonde: Beard and McLain, Small Unmanned Aircraft (2012) |
| Shape | drawn to span, wing area and wheel positions of the built-in one. Not the real Aerosonde, which has a pusher propeller and a tail on two booms |
| Battery | our choice, 12S 10 Ah. The original has a constant voltage |

| | in Python | here |
|---|---|---|
| Weight [kg] | 11 | 11 |
| Inertia Jx [kg m²] | 0.8244 | 0.8132 |
| Inertia Jy [kg m²] | 1.135 | 1.114 |
| Inertia Jz [kg m²] | 1.759 | 1.811 |
| Angle of attack in level flight at 25 m/s [°] | 3.14 | 3.047 |
| Throttle at 25 m/s [%] | 78.09 | 78.09 |
| Angle of attack in level flight at 21 m/s [°] | 5.302 | 5.142 |
| Throttle at 21 m/s [%] | 67.5 | 67.59 |
| Angle of attack in level flight at 28 m/s [°] | 2.161 | 2.098 |
| Throttle at 28 m/s [%] | 85.39 | 85.32 |
