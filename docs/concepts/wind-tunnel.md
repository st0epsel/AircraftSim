# Virtual wind tunnel

The wind tunnel computes the flow around the imported shape and turns it into the static part of the [aerodynamic table](aircraft-editor.md#5-aerodynamics). It runs offline. In flight only the table is read, so flying stays fast and differentiable.

Code: [hangar/tunnel/](../../src/aircraftsim/hangar/tunnel/).

## 1. What a sweep can and cannot give

A sweep over the angle of attack α and the sideslip β measures the aircraft **held still** in the flow. It doesn't show what happens when the aircraft rolls, pitches or yaws, nor what the control surfaces do. Without that information an aircraft can't be flown. So the sweep is combined with a vortex lattice:

| Quantity | Source | Runs |
|---|---|---|
| Lift, drag, side force and moments over α and β | CFD | 21 |
| Damping in roll, pitch and yaw | vortex lattice, scaled with the CFD lift slope | 0 |
| Effect of each control surface | vortex lattice, corrected by CFD | 1 per kind |
| *Option:* full table per surface | CFD, 4 deflections × 3 α | 12 per kind, and 3 more without deflection |

The correction factors are the CFD effect divided by the lattice effect at the same deflection, one for the force and one for the moment. They catch what the lattice can't see: thick boundary layers at the hinge and small Reynolds numbers.

**Components are part of the shape.** Every servo, motor or camera that sticks out of the skin is given to the mesher as a closed solid that overlaps the airframe; only the outside is filled with cells, so both act as one body. What lies inside is left out, and so are turning propellers ([which ones count](aircraft-editor.md#3-weight-centre-of-gravity-inertia)). The button *What the wind tunnel gets* shows exactly these triangles, lists what is left out and why, and warns of components that are smaller than two cells of the surface mesh.

**Every deflection is a solid of its own**, with a mesh of its own. A surface with its own body is turned about its hinge line. A [drawn surface](aircraft-editor.md#4-control-surfaces) is cut out of the wing with flat ends and a gap beside them, turned, and joined to the wing at the closed hinge. The air therefore meets real edges and steps at the ends, where vortices form. The gap is there at neutral, too.

## 2. Which points are computed

A table of **experiments** says it (`experiments` in `aircraft.json`, step *Wind tunnel* in the editor). Each row has angles of attack, sideslips, speeds and a deflection per control surface, and every combination is one point. Rows can be switched off, and so can single points on the map. Lists can be written short: `0:2:12` means from 0 to 12 in steps of 2.

Without own rows the **default set** counts, all at cruise speed:

- α = −8, −4, 0, 2, 4, 6, 8, 10, 12, 14, 16 and 20° at β = 0. Symmetrical aircraft use half a model with a symmetry plane, which halves the time.
- β = 5°, 10° and 20° at α = 0, 6 and 12°, full model. Negative β follows from symmetry.
- One run per kind of surface, deflected by 10° at α = 4°. Left and right partners turn together, so an elevon pair is one run on the half model.

**An aircraft without a wing** (a quad) can be blown at from anywhere, so its default set goes all the way round, in steps of 45°: α from −180° to 180° at β = 0, and β up to 90°. Mirrored points are left out if the shape is even: 17 points on a full model instead of 37. *Full table* takes steps of 30°. Propellers are left out, as for every aircraft.

### Direction of flight

The thick arrow *front* in the editor is the **direction of flight**. It starts straight ahead, and *Flight direction* in the top bar turns it, by its circles or by numbers (roll, pitch, yaw). A quad flies fast with its nose down, for example by 30°. Seen from the quad it then moves forward and up, so the arrow belongs 30° up (pitch 30°).

- The wind blows against the arrow. The angles in the table of experiments and on the map count from it. α = 0 means: the wind comes exactly from where the arrow points.
- The mesh is finer in the wake behind the aircraft, so the arrow decides where that is.
- It turns **only the wind**. The aircraft's own axes, its weights and its sticks stay as they are.
- Every finished point is stored with its true direction relative to the body. So it stays valid when the arrow is turned, and is then shown at its new angles.

An aircraft whose points go all the way round gets a round domain and a mesh without a preferred wake, so that one mesh does for all of them.

### Tilting motors

The mounts of a tiltrotor stand at one angle per run. Without a number that is the angle of wing flight, and only those points go into the flown table. Another angle (field *Tilt mounts at*, or `--tilt 90`) gives points to look at: drag and lift in the middle of a transition.

That makes 22 points for a flying wing. An aircraft that isn't symmetrical needs both signs of β and the full model throughout. The number of points and the expected time are shown before the start, and corrected with every finished point.

**Fewer points.** Where lift, drag and moment of a finished point lie on the straight line between its neighbours, the map marks it. On a finer mesh or at another speed it could be left out. The user decides.

## 3. Method

- **Solver:** [OpenFOAM](https://openfoam.org) 14, steady incompressible Reynolds-averaged equations (`foamRun -solver incompressibleFluid`), turbulence model k-ω SST with wall functions.
- **Mesh:** `snappyHexMesh` cuts the shape out of a box of cubes and refines it towards the surface (section 4).
- **One mesh for all angles and speeds.** Direction and speed of the wind are set at the outer boundary, so α, β and the speed don't need new meshes. Only deflected surfaces do.
- **Turbulence equations** (k and ω) use the simple, damping `upwind` scheme. The more accurate `limitedLinear` made them run away (section 7).
- **Coupling of pressure and speed:** SIMPLEC with relaxation of the pressure (0.7), the speed (0.7) and the turbulence (0.5).
- **Check at the end of each point:** near a wall ω can only be large. If it has fallen to almost nothing anywhere, the turbulence model has run away and the point is refused.
- **Coefficients** come from the pressure and friction forces on the surface, averaged over the last iterations. A point is finished when it is calm, or when it flutters by less than 5 % around an average of lift, drag and moment that has stopped changing.
- **Settled** means: the averages of the last two windows of 60 iterations agree, and there is little movement in the last one. At the earliest after 180 iterations from rest, or 120 from an earlier flow.
- **Near the stall** the average itself keeps moving. Such points are averaged over the last 240 iterations and marked as uncertain, and the fit gives them less weight.
- If the numbers grow without limit, the point is tried once more from rest with smaller steps. If that fails too, it is left out. The map says so for both.

### Order of the points, and what each starts from

A point that starts from a similar flow needs fewer iterations. But a stall depends on how it came about, so not every start is allowed ([experiments.py](../../src/aircraftsim/hangar/tunnel/experiments.py)).

**Below about 10°** the air flows along the wing and has no memory. There the start is whatever is most similar:

- **Another speed.** For each shape and angle, speeds rise. The next one starts from the last flow, scaled with the ratio *r* of the speeds: speed × *r*, pressure and k × *r*², ω and ν_t × *r*. That is exact if friction and separation don't depend on the speed. What does change, the solver corrects.
- **Another angle**, from 4° upwards to 10° and then from 4° down to −8°.
- **Another shape**, so another mesh. Each new cell takes the values of the four nearest old ones, the closer the more. This also gives something sensible where the old elevon stood. Fluxes between cells are not carried over but computed anew. A whole model can start from a half one, mirrored.

**Beyond 10°** the way counts. A real aircraft gets there by raising the nose, so points do too: only from the angle just below, on the same mesh, at the same speed. The wind turns slowly, one degree in 15 iterations.

**On the way down.** With this option the angles from 6° to the largest one are computed once more, falling. If lift differs between both ways, that is the hysteresis of the stall. The map shows both, flying uses the rising one. A steady solver has no real time, so this finds a sensible branch and not the exact course of a stall.

The solver keeps a flow only as long as another point needs it. If the flow can't be used, the point starts from rest.

### Several points at once

One point is held up by the memory more than by the cores: twice the processes make it hardly faster. Two points side by side use the computer better. Measured on the pylon racer, coarse mesh, half model (566,000 cells), on 8 cores of a virtual machine:

| Points × processes each | Seconds per iteration | Iterations per minute, all together |
|---|---|---|
| 1 × 4 | 0.64 | 94 |
| 1 × 8 (as before) | 0.56 | 107 |
| 2 × 2 | 1.18 | 102 |
| **2 × 4** | 0.76 | **158** |
| 4 × 2 | 1.42 | 168 |

So a single point takes a third longer than on all cores, but two at once get up to 1.5 times as much done. *Automatic* takes 4 processes per point (more from 20 cores on) and as many points as there are threads for, 4 at most, if the memory lasts (2.2 GB per million cells of the whole aircraft, and 2 GB to spare). `--parallel N` or the field *Points at once* sets another number. 4 × 2 is a little faster on paper, but the points rarely allow it:

- The first point on a shape builds its mesh. The others on this shape wait.
- A point waits until the one it starts from is done. **Beyond 10° that holds without exception**, so the way into the stall stays the same.
- Below 10° the start only saves time. If nothing else is ready, a point there starts from another finished flow.

The results stay the same. On the pylon racer (medium mesh, 25 m/s), the seven settled points computed both ways differ by at most 0.002 in lift coefficient, 0.0001 in drag and 0.0015 in pitching moment. The two unsettled ones, at 10° and 12°, differ by less than they swing. The whole sweep of 24 points took 2 h 34 min, with 1.7 points running on average.

Points on the same mesh share its files. Each has its own settings, fields and log (`cfd/<shape>/lane1` and so on). The order of the points changes, so attached points can differ within the tolerance for settling.

### What it saves

Measured on the 1.24 m test shell, coarse mesh, half model (415,000 cells), 11.3 m/s, four parts:

| Point | Start | Iterations | Lift | Drag |
|---|---|---|---|---|
| 4°, 16 m/s | from rest | 226 | 0.6144 | 0.0410 |
| | from 11.3 m/s, scaled | 152 | 0.6145 | 0.0410 |
| Elevons −10°, 4° | from rest | 226 | 0.4774 | 0.0365 |
| | from the neutral shape | 189 | 0.4777 | 0.0365 |

Once more in detail, on the pylon racer (566,000 cells, base speed 25 m/s, from rest there and scaled to the speeds below):

| Angle | Speed | Iterations from rest | from the scaled flow | saved | Lift, rest / scaled | Drag, rest / scaled |
|---|---|---|---|---|---|---|
| 0° | 30 m/s | 182 | 122 | 33 % | 0.108 / 0.109 | 0.0242 / 0.0243 |
| 0° | 35 m/s | 182 | 122 | 33 % | 0.108 / 0.109 | 0.0240 / 0.0238 |
| 4° | 30 m/s | 234 | 122 | 48 % | 0.421 / 0.421 | 0.0360 / 0.0360 |
| 4° | 35 m/s | 235 | 122 | 48 % | 0.422 / 0.422 | 0.0356 / 0.0356 |
| 8° | 30 m/s | 436 | 302 | 31 % | 0.700 / 0.702 | 0.0673 / 0.0671 |
| 8° | 35 m/s | 447 | 302 | 32 % | 0.704 / 0.704 | 0.0670 / 0.0668 |

Together that is **36 % fewer iterations**, and the time falls with them. Lift and drag are the same within 1 %. The bigger step in speed costs no more than the smaller one. At 0 and 4° the scaled runs end at the earliest allowed moment (120 iterations). It is the default.

So another speed costs a third less, another deflection a sixth. Carrying a flow to another mesh takes a second. An iteration takes about 0.4 s here, a point 1 to 3 minutes and a mesh about one.

**The earliest end was too late.** From rest, a point used to run for at least 360 iterations. 180 are enough: both points above then stop at 226 with the same result. At 120, lift would be 0.5 % too low, because the averages agree by chance for a moment.

**Tried, and what became of it:**

| Idea | Measured at 4° | Used |
|---|---|---|
| Four parts instead of two | 0.38 instead of 0.48 s per iteration (three: 0.45) | yes, if there are four cores. The memory is the bottleneck: with `--cores 2` a run is only a quarter slower and leaves half the computer free |
| Start from potential flow | 272 iterations instead of 226 | no |
| Stronger relaxation (0.9, 0.9, 0.7) | 172 to 180 instead of 226, same lift, drag up to 0.5 % higher | no: at 10° it ends at another lift (0.753 instead of 0.793 after 330 iterations) |
| Cells renumbered | 5 % faster per iteration | no, hardly more than the scatter |
| Coarse mesh first, then the fine one | not run: by the numbers above, the coarse run costs as much as it saves for a single point | no |

At 10° from rest neither relaxation settled within 330 iterations, and they were 5 % apart. That is the history of a stall at work, and the reason why these points start from the angle below.

## 4. The mesh and its settings

A coarse **global mesh** fills a box of air. It is halved in **steps** until the surface, and further where the skin faces the wind or looks away from it. These settings are in the editor (*Wind tunnel → Settings of the mesh*). Changed values become the aircraft's own mesh, `grid` in `aircraft.json`.

| Setting | Default | What it does |
|---|---|---|
| Memory, at most | off | The global cell is made as small as fits, for the whole aircraft. A reserve of 13 % is kept, since the forecast isn't exact |
| Cell of the global mesh | coarse, medium, fine: 1/12, 1/16, 1/24 of the span | Everything else counts from here |
| Steps down to the surface | 4 | The surface's cells are 16 times smaller |
| Faces towards the wind | within 30°: 1/4 of the surface's cell, within 45°: 1/2 | Leading edges, noses |
| Faces away from the wind | within 45°: 1/4 | Blunt and rounded trailing edges |
| Trailing edges, thin places | 1/8 | Also sharp ones, see below |
| Ends of control surfaces | 1/16 | The side faces of drawn surfaces and of their recess. A gap needs at least two or three cells across, or the mesher closes it in places. The page says how many there are |
| Stall areas | off; if on: 1/2, from 30 % of the chord, up to 15 % of the chord above the skin | Where the flow may separate, see below |
| Other sharp edges | 1/2 | Where two faces meet at less than 150° |
| Shells | 12, 35, 100 % of the chord: 2, 4, 8 times | Up to this distance from the surface, cells are at most this big. SolidWorks Flow Simulation calls it equidistant refinement |
| Cells before the next size | 3 | How gradually sizes change |
| Wake | 8 times, 2.5 chords long | A box behind the aircraft |
| Box of air | 2 spans ahead, 4 behind, 1.5 to each side, above and below | Counted from the aircraft, rounded up to whole cells |
| Wall layers | 5, each 1.3 times as thick as the one below, the outermost 0.4 cells | Thin cells along the skin, where the air is slowed down |

**The angle** is measured between the outward normal of a face and the wind, 0° being squarely against it (or away from it). The wind is taken along the aircraft's axis, since one mesh serves all angles of attack. This treats wings, tails, fins and fuselages alike. Two things to know:

- On a swept leading edge even the foremost face is off by the sweep. An angle smaller than that finds nothing.
- The strongest suction is not at the front but shortly behind it, where the normal is 60° to 90° off. The fine cells reach there because they extend one cell of the surface around the chosen faces.

**Trailing edges** need a rule of their own. At a sharp one no face looks backwards. So the shape, as deflected, is also cut by planes across the span, 1/400 of the span apart. The rear end of each closed outline that is long and thin is a point of a trailing edge. Wing and tail give an outline each, in separate bodies as well as in one piece. In addition, every place counts where the opposite side of the body is closer than four of the small cells.

**Stall areas** are the parts of wings, tails and fins where the flow can separate. They are found from the shape, before anything is computed:

- The shape is cut by planes across the span, 1/150 of the span apart, as for the trailing edges. Outlines that follow each other with the same leading or trailing edge are one surface. So a wing with control surfaces cut out stays one surface, and wing and tail are told apart even when the model is one piece.
- Slices of a long fuselage look like wing sections, too. They are left out because they make a surface that is much longer than wide.
- The largest flat surface is the main wing. Its upper side counts, on request also the lower one. Of tails, V-tails, fins and winglets both sides count, since they push either way.
- From *start* to the trailing edge, cells get finer up to *height* above the skin. Both are measured in chords of that surface, so a tail gets a thinner zone than the wing. The corner between wing and fuselage is within that distance and gets them as well.

The detector says where separation is possible, not where it happens. That is for the flow to show.

**More steps are cheaper.** With the same cells on the surface, the medium mesh spends about a third of its cells on the global mesh with 4 steps, and under a tenth with 5.

**Half the air is enough** if shape, deflections and wind are the same on both sides. The middle is then a symmetry plane. Sideslip and unequal deflections compute everything.

**Looking at it.** *Show what gets refined* marks the chosen faces and edges at once, without a mesh. *Build the mesh* stops before the flow, for the neutral shape or any deflection of the experiments. The mesh is then shown on the skin and cut along three planes. Each plane has a handle to drag it with. On half models the other side is the mirror image. *Show all of the air* steps back until the whole box is in the picture, with its dimensions. The lines are the faces between the real cells, read from OpenFOAM's files. Below stand OpenFOAM's own verdict (`checkMesh`), the number of cells of each size and how much of the wall layers came out.

**Meshes are kept** until the shape or a setting changes, about 150 MB each. *Start* needs the mesh of the first shape: nothing is computed on a mesh that couldn't be looked at. The meshes of further shapes are built when their turn comes, and shown.

**Is it fine enough?** Compute the same point twice, the second time with a surface cell 1.5 times smaller. If lift and drag hardly change, the coarser mesh will do. Own meshes keep their results apart, so both stay on the map.

## 5. From points to a table

The [quick estimate](aircraft-editor.md#5-aerodynamics) already has the right shape almost everywhere. So the tunnel doesn't replace its table but corrects it. At every computed point the **difference** between CFD and estimate is taken, and the differences are spread smoothly over α and β:

- Over α, a curve through the differences with as little bending as possible. Uncertain points pull it with 30 % of the weight.
- Over β, linearly between the computed angles, starting from zero at β = 0.
- Beyond the last point the difference stays constant.

**Several speeds.** The speed with the most points is the main one, and the steps above use only its points. For every other speed the difference to the main one becomes a smooth curve over α, for lift, drag and moment without sideslip. In flight this change is read from a table over α and speed, constant beyond the computed range. With a single speed there is no such table and the model is exactly the one without.

This needs few points, and it keeps what the tunnel can't measure. Damping is multiplied by the ratio of the lift slopes, because it comes from the same lift.

### Laminar flow

The tunnel's boundary layer is turbulent from the leading edge. That of a small wing (Reynolds number about 200 000) is laminar for a good part of the chord, which has less friction. So the computed drag is too high, by up to a factor of two on a clean airfoil (section 7). A correction takes that off:

1. For each strip of the wings, tails and fins, NeuralFoil computes the drag of the section twice: with free transition, and with the boundary layer tripped at the leading edge.
2. The difference is taken **at the same lift**, at the strip's Reynolds number, and added up over all strips.
3. It fades out between 80 and 95 % of the section's highest lift. Where the flow separates, friction no longer matters.
4. It only ever takes drag off. Where NeuralFoil finds more drag with free transition, it sees a separation bubble or the start of the stall, and that is not a matter of friction.

The correction is a function of α only, about −0.005 to −0.01 in drag. It is stored apart (`laminar` in `aero_tunnel.json`) and never mixed into the computed values. The editor can switch it off (*Subtract the drag that laminar flow saves*), and the drag curve shows both. It is on by default because it brings all three measured airfoils closer to the measurements. Lift and moment are left alone. The quick estimate needs no correction, since it uses free transition from the start.

A rough or dirty leading edge trips the boundary layer. Then the uncorrected drag is the better number.

**Limits.** The stall angle is the least certain number. The propeller is not modelled.

### Without a wing

A quad's table covers every direction. Forces and moments over `½ρV²` are a smooth function on the sphere of wind directions, and the points are interpolated there with radial basis functions (thin plates with a linear part), then written as a table with steps of 15° in α and β. At the poles (β = ±90°) all α agree. It needs at least 6 points that don't lie in one plane; with fewer, only the three drag areas from front, side and top are used.

Checked with a body of known drag areas: the areas come back within 0.1 %, and at 60 directions between the points the largest error is 6 % of the largest force, with points every 45°. Damping in rotation stays an estimate from the shape.

## 6. Running it and looking at it

**Pictures of the flow.** Every 40 iterations the solver also writes the pressure on the skin, pressure and speed on cuts along the flow (in the middle and at 30, 55 and 80 % of the half span) and streamlines. That costs no noticeable time. The editor shows the newest one while a point is computed, and keeps the last one of every point.

- Pressure is shown as coefficient: 0 is undisturbed air, 1 a full stop, negative values are suction. Speed is relative to the wind.
- The scales are the same for all points, so that angles can be compared.
- The model is turned and the wind stays level, as in a real tunnel.
- A picture of a point that flutters is one moment of it, not the average.
- **Streamlines come in pairs.** At every station of the wing one starts just above the skin and one just below, a little behind the leading edge, and both are followed forwards and backwards. So one line is certain to pass above and one below, whatever the angle. Where they come together in front, the air divides. The upper ones are a little lighter, the lower ones darker.
- *Show all of the air* works here as well. The mesh, and with it the box, is fixed to the aircraft. A new angle turns the wind, not the box.

**Progress.** A map shows every point of the sweep with its state. With several running points, a click on one shows its picture and its curves. Single tests have rows of their own. A computed or running point can be clicked to see its flow. For the running point, lift and drag are drawn over the iterations: they have to become level.

**Single tests.** Any angle of attack, sideslip, speed and deflection can be computed on its own, for looking at the flow. Such points are kept apart (`cfd/tests.json`) and don't enter the aerodynamic table.

Each point is saved when it is done. A sweep can be stopped at any time and continues where it was, unless the shape, the control surfaces, the mesh size or the cruise speed (by more than 15 %) has changed. Changing the experiments keeps what is done. As soon as five angles of attack are done, there is a table to fly with; every further point improves it. The sweep runs as a separate process with low priority, so the simulator can be used meanwhile.

It can also run on another machine: copy `hangar/<name>/`, run `aircraftsim tunnel <name>` there, and copy the folder back.

## 7. How far to trust it

**In short:** on airfoils, the corrected drag is still 15 to 20 % too high and the highest lift is within 10 %. For a whole aircraft there is no comparison with a measurement yet.

### Against measured airfoils

Three airfoils of small aircraft, SD7037, E387 and SD7003, have been measured in the low-speed tunnel of the University of Illinois. [airfoil_benchmark.py](../../tools/airfoil_benchmark.py) computes them in two dimensions, with the turbulence model and the wall treatment of the tunnel, and once more with a wall mesh ten times finer. A number below 1 means that the computation says too much.

![Measured over computed drag and highest lift](../../media/airfoil_benchmark.png)

| Measured / computed | Re | Drag | Highest lift |
|---|---|---|---|
| Quick estimate (NeuralFoil, free transition) | 100,000 | 1.09 ± 0.17 | 0.93 ± 0.01 |
| | 200,000 | 1.06 ± 0.10 | 0.93 ± 0.03 |
| | 300,000 | 1.08 ± 0.07 | 0.95 ± 0.05 |
| Wind tunnel as computed (y⁺ ≈ 8) | 100,000 | 0.68 ± 0.14 | 1.08 ± 0.03 |
| | 200,000 | 0.60 ± 0.06 | 1.03 ± 0.03 |
| | 300,000 | 0.51 ± 0.06 | 0.97 ± 0.02 |
| **Wind tunnel with laminar correction** | 100,000 | 0.85 ± 0.17 | 1.08 ± 0.03 |
| | 200,000 | 0.85 ± 0.05 | 1.03 ± 0.03 |
| | 300,000 | 0.80 ± 0.04 | 0.97 ± 0.02 |
| Wall mesh y⁺ ≈ 1, no correction | 100,000 | 0.95 ± 0.09 | 0.98 ± 0.02 |
| | 200,000 | 0.79 ± 0.08 | 0.94 ± 0.03 |
| | 300,000 | 0.67 ± 0.07 | 0.90 ± 0.02 |

What it says:

- **Two errors add up in the tunnel's drag.** With y⁺ ≈ 8 instead of 1, drag at 0 to 7° is 22 to 33 % higher. Some of that is laminar flow, which the finer mesh partly keeps; the rest comes from the wall cells. Against NeuralFoil with a tripped boundary layer the tunnel is 6 to 20 % too high. The correction only takes care of the laminar part.
- **The turbulent part is right.** Against an SD7037 with a trip strip, whose boundary layer is turbulent in reality too, the uncorrected tunnel is at 0.77, 0.91 and 0.97.
- **The correction and a fine wall mesh don't go together.** At y⁺ ≈ 1 the turbulence model keeps part of the flow laminar by itself. The correction would count that twice (1.3).
- **Other wall functions change little:** 2 to 7 % less drag at Re 200,000. They stay as they are.
- **At 4° the grid is fine enough:** twice the cells change lift and drag by less than 2 %.
- **The quick estimate's lift is 0.08 too high** between 0 and 6°, which is most of a degree.

The mean and the scatter of these ratios are one source of the [uncertainty shown in the editor](aircraft-editor.md#how-uncertain-is-it). The scatter includes that between several tests of the same airfoil.

**What is missing.** This is about sections. How a whole wing stalls is not covered: papers with wings of aspect ratio 2 to 5 exist (Ananda, Sukumar and Selig, 2012 and 2015), but no tables to download were found. The measured flap deflections of the SD7037 haven't been used either.

The measurements are from the *Summary of Low-Speed Airfoil Data*, volumes 1 and 3 (Selig and others). They are under the GPL, so the script downloads them into `build/`, and the repository only holds the ratios (`hangar/benchmark.json`).

**Is the wing really an SD7037?** The sections of an STL can be compared with the airfoil they were drawn from. On the flying wing in the hangar they first seemed 0.35 % of the chord off and too thick. The cutting is not to blame, and neither is the shape: the trailing edge has been cut off at about 96 % of the chord, where it is 1.1 mm thick. Compared over its own chord, the section fits to 0.06 to 0.09 %. Whoever takes the shortened chord for the whole one finds a thicker airfoil.

### Whole aircraft

**Compare before you rely on it.** There is no valid comparison with SolidWorks or a measurement at the moment. The one that stood here was computed with the faults described below and has been removed. It has to be repeated.

What went wrong, and what it taught:

- **The turbulence model had run away in every earlier run that was still on disk.** ω, which sets how fast turbulence dies out, undershot to negative values next to the wall and was cut off at almost zero. A term with grad(ω)/ω then threw it to 10²⁴ and more, where 10⁵ to 10⁷ is right. After some 70 iterations both turbulence equations were frozen. The flow therefore had almost arbitrary friction and separated where it shouldn't.
- **Lift and drag didn't show it.** They looked plausible and even became level. The streamlines showed it: hooks and sharp bends on the upper side. The curve of the errors in each equation shows it as well, since a line that doesn't move at all is not a solved equation. That is why this curve is now visible while computing.
- **Trailing edges need at least two cells across their thickness.** The test shell's edge is 0.85 mm thick, the cells there were 3.3 mm. The edge became a saw with teeth of 2 to 3 mm.
- **The mesher finds edges by their corners.** The shell's trailing edge is slightly rounded, so it wasn't found and wasn't refined, however fine the setting for edges was. Now edges and thin places are searched for in the geometry itself. On a slice of this wing the edge is then off by 0.01 mm on average.
- **Merging faces across edges must be off** (`mergeFaces no`). It rounds thin edges and made the mesher fail on fine meshes.
- **Many wall layers are not better.** With eight layers asked for, 65 % of their thickness came out, with five 75 %. Where cells would get too flat, the mesher leaves layers out.

The same case before and after, the test shell at 8° with both elevons at −10° and 11.3 m/s:

| | Cells, half model | Lift | Drag | Trailing edge |
|---|---|---|---|---|
| With the faults, coarse | 222,000 | 0.670 ± 0.08, never settled | 0.088 | saw, up to 3 mm |
| Medium now | 637,000 | 0.738 ± 0.0001, settled after 492 iterations | 0.057 | straight |

This shows that the solver now works on its own terms. It doesn't show yet that the numbers are right: that takes a finer mesh for comparison, and a measurement.

The model treats the whole boundary layer as turbulent. At this size (Reynolds number around 160 000) part of it is laminar in reality, and laminar separation bubbles are possible. Drag and stall are therefore the least certain results, on any mesh. The [correction](#laminar-flow) covers the drag, not the bubbles.

**Close to the stall, the coarse mesh loses lift.** The Mini Talon at 16 m/s, every point started from the same flow at 4°. *Separated* is the part of the wing's upper side with reversed flow next to the skin, at the last iteration:

| Mesh | Cells, half model | Lift at 6° | Drag at 6° | Separated at 6° | Minutes at 6° | Lift at 8°, none settled |
|---|---|---|---|---|---|---|
| Coarse | 668,000 | 0.739 | 0.096 | 36 % | 5.5 | 0.722 ± 0.08 |
| Coarse, thinner wall layers | 704,000 | – | – | – | – | 0.712 ± 0.08 |
| Coarse, stall areas from 30 % of the chord | 933,000 | 0.794 | 0.090 | 27 % | 7.0 | 0.821 ± 0.09 |
| Coarse, stall areas from the leading edge | 1,010,000 | 0.792 | 0.090 | 31 % | 7.6 | 0.866 ± 0.10 |
| Medium | 1,051,000 | 0.798 | 0.091 | 21 % | 9.4 | 0.782 ± 0.09 |

- **Just before the stall, refining the stall areas pays off.** At 6° it gives the medium mesh's lift and drag with 11 % fewer cells and in three quarters of the time. Starting at 30 % of the chord is enough. At 6° the lift still swings by 0.02 to 0.04 around these averages, so differences below that mean nothing.
- **In the stall it doesn't.** At 8° no mesh settles, and the averages differ by no more than they swing. The flow has separated from the leading edge near the fuselage. This wing sits on the fuselage at about 3.4°, so it meets the air at more than 11° there.
- **The wall cells are probably not the cause.** The coarse mesh has y⁺ ≈ 8 on average, between the ranges turbulence models are made for (below 1 and above 30). With thinner layers, half of the cells were below 4 instead of 10, and the result stayed the same. Only a fifth got below 1, so this isn't the last word.
- **The detector's areas fit.** At 6°, 85 to 93 % of the separated skin on wing and tail lay inside them, at 8° about 80 %. The rest was in front of 30 % of the chord, for the most part.

This is one aircraft on meshes of similar size. It shows that they agree with each other, not that they are right.

**X-UAV Mini Talon, coarse mesh (668,000 cells), 16 m/s, against the quick estimate:**

| | Tunnel | Estimate |
|---|---|---|
| Lift at 0° | 0.392 | 0.456 |
| Lift at 4° | 0.691 | 0.780 |
| Drag at 4° | 0.065 | 0.056 |
| Lift at 8° | 0.722 ± 0.08, did not settle | 1.021 |
| Highest lift computed | 0.91 at 12°, did not settle | 1.14 at 10° |
| Pitching moment from ruddervators −10° | +0.058 | +0.062 |
| Lift from ailerons +10° (both down) | +0.113 | +0.126 |
| Side force at 10° sideslip | −0.087 | −0.037 |
| Yawing moment at 10° sideslip | 0.0096 | 0.0032 |

Up to 4° all points settle and the two agree to about 15 % in lift, and the control surfaces to about 10 %. From 8° on the flow has separated at the wing root beside the fuselage and no longer settles. In sideslip the estimate gives less than half the side force; it is too low for the Ultra Stick as well ([comparison](aircraft-editor.md#8-shipped-aircraft)). There is no measurement of this aircraft to tell which of the two is closer.

The built-in `flying_wing` keeps flying with the SolidWorks numbers ([aerodynamics](aerodynamics.md#3-drag-and-skin-friction)).

## 8. Adding another solver

[base.py](../../src/aircraftsim/hangar/tunnel/base.py) defines what a solver has to do: get ready for a shape, then take a speed, α and β and return force and moment with a note on convergence. Deflected surfaces are simply another shape. A solver can also report its convergence and hand over pictures of the flow ([picture.py](../../src/aircraftsim/hangar/tunnel/picture.py)). The sweep, the fit and the editor only know this interface. OpenFOAM is the first solver behind it. Our own can become the second.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Own experiments, stop and resume, fit into the table | done | — |
| Several points at once | done | a graphics card: OpenFOAM would need a different equation solver (PETSc or AmgX), and this computer has none |
| Laminar drag correction | done, checked on three airfoils | wall cells: another 15 to 20 % of drag |
| Comparison with measurements | done for airfoils | whole wings and their stall; flap deflections |
| Several speeds, starts from other flows, both ways through the stall | done | unsteady computation of a stall |
| OpenFOAM solver | done | wind-tunnel or flight data of a real aircraft to compare with |
| Full table per surface | done (option) | — |
| Drawn surfaces in the flow | done: cut as solids, gap at the ends, closed hinge | a slot along the hinge |
| Finer cells where the flow may separate | done (option) | following the separation that was computed |
| Pictures of the flow, live and per point; single tests | done | — |
| Aircraft without a wing: all directions, table on the sphere | done (tested with known forces) | comparison with a measured quad |
| Direction of flight, one tilt angle per run | done | transition as one sweep over the tilt |
| Propeller in the flow | not modelled | possible later as an actuator disc |
| Own solver | interface only | planned |
