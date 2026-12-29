# Ultra Stick 25e: where the data come from

Written by `tools/make_small_planes.py`.

| What | Source |
|---|---|
| Weight 1.959 kg, centre of gravity, wing area, span, chord | University of Minnesota, UAV simulation, Ultrastick_config.m (2011) |
| Lift, drag, moments, damping, control surfaces | University of Minnesota, UAV simulation, Ultrastick_config.m (2011): identified from flights and wind-tunnel tests. Beyond 8° the shape of the stall is our own estimate |
| Propeller | University of Minnesota, UAV simulation, Ultrastick_config.m (2011): their own wind-tunnel test of an APC 12x6E |
| Motor | University of Minnesota, UAV simulation, Ultrastick_config.m (2011) measured 240 W at full throttle; the electrical data are typical |
| Moments of inertia | from the weights of the parts, compared below |
| Outline of fuselage and tail | drawn to fit the published dimensions, not measured |

Moments of inertia [kg m²], from our parts and as measured:

| | here | measured |
|---|---|---|
| Jx | 0.071 | 0.072 |
| Jy | 0.090 | 0.086 |
| Jz | 0.148 | 0.154 |

How good the quick estimate is, on an aircraft with published values (per radian, about the centre of gravity):

| | published | flown here | quick estimate alone |
|---|---|---|---|
| CLa | 4.580 | 4.579 | 4.783 |
| Cma | -0.641 | -0.656 | -1.044 |
| CYb | -0.489 | -0.487 | -0.269 |
| Clb | -0.054 | -0.054 | 0.008 |
| Cnb | 0.072 | 0.073 | 0.090 |
| CLq | 6.164 | 6.242 | 8.820 |
| Cmq | -13.566 | -14.082 | -12.098 |
| Clp | -0.450 | -0.455 | -0.408 |
| Cnp | 0.118 | 0.119 | -0.023 |
| Clr | 0.109 | 0.110 | 0.035 |
| Cnr | -0.183 | -0.186 | -0.125 |
| Cmde | -0.849 | -0.871 | -1.287 |
| Clda | 0.165 | 0.168 | 0.290 |
| Cndr | -0.181 | -0.180 | -0.088 |
