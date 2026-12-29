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

A surface with a body of its own is turned about its hinge line. A [drawn surface](aircraft-editor.md#4-control-surfaces) is bent out of the wing: the skin behind the hinge line turns, over a strip as long as the wing is thick there, and beside the ends it is stretched over a narrow step. The skin stays closed, so there is no gap at the hinge as on a real aircraft.

## 2. Default sweep

- α = −8, −4, 0, 2, 4, 6, 8, 10, 12, 14, 16 and 20° at β = 0. Symmetrical aircraft use half a model with a symmetry plane, which halves the time.
- β = 5°, 10° and 20° at α = 0, 6 and 12°, full model. Negative β follows from symmetry.
- One run per kind of surface, deflected by 10° at α = 4°. Left and right partners turn together, so an elevon pair is one run on the half model.
- Quads: from the front, the side and the top, for the drag areas only. The propellers are left out.

That makes 22 points for a flying wing. An aircraft that isn't symmetrical needs both signs of β and the full model throughout. The number of points and the expected time are shown before the start. The time is corrected with every finished point.

## 3. Method

- **Solver:** [OpenFOAM](https://openfoam.org) 14, steady incompressible Reynolds-averaged equations (`foamRun -solver incompressibleFluid`), turbulence model k-ω SST with wall functions.
- **Mesh:** `snappyHexMesh` cuts the shape out of a box of cubes and refines it towards the surface (section 4).
- **One mesh for all angles.** The flow direction is set at the outer boundary, so α and β don't need new meshes. Only deflected surfaces do. Each point starts from the flow of the one before.
- **Turbulence equations** (k and ω) use the simple, damping `upwind` scheme. The more accurate `limitedLinear` made them run away (section 7).
- **Coupling of pressure and speed:** SIMPLEC with relaxation of the pressure (0.7), the speed (0.7) and the turbulence (0.5).
- **Check at the end of each point:** near a wall ω can only be large. If it has fallen to almost nothing anywhere, the turbulence model has run away and the point is refused.
- **Coefficients** come from the pressure and friction forces on the surface, averaged over the last iterations. A point is finished when it is calm, or when it flutters by less than 5 % around an average of lift, drag and moment that has stopped changing.
- **Near the stall** the average itself keeps moving. Such points are averaged over the last 240 iterations and marked as uncertain, and the fit gives them less weight.
- If the numbers grow without limit, the point is tried once more from rest with smaller steps. If that fails too, it is left out.

## 4. The mesh and its settings

A coarse **global mesh** fills a box of air. It is halved in **steps** until the surface, and further where the skin faces the wind or looks away from it. These settings are in the editor (*Aerodynamics → Mesh: look at it and change it*). Changed values become the aircraft's own mesh, `grid` in `aircraft.json`.

| Setting | Default | What it does |
|---|---|---|
| Memory, at most | off | The global cell is made as small as fits, for the whole aircraft. A reserve of 13 % is kept, since the forecast isn't exact |
| Cell of the global mesh | coarse, medium, fine: 1/12, 1/16, 1/24 of the span | Everything else counts from here |
| Steps down to the surface | 4 | The surface's cells are 16 times smaller |
| Faces towards the wind | within 30°: 1/4 of the surface's cell, within 45°: 1/2 | Leading edges, noses |
| Faces away from the wind | within 45°: 1/4 | Blunt and rounded trailing edges |
| Trailing edges, thin places | 1/8 | Also sharp ones, see below |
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

**More steps are cheaper.** With the same cells on the surface, the medium mesh spends about a third of its cells on the global mesh with 4 steps, and under a tenth with 5.

**Half the air is enough** if shape, deflections and wind are the same on both sides. The middle is then a symmetry plane. Sideslip and unequal deflections compute everything.

**Looking at it.** *Show what gets refined* marks the chosen faces and edges at once, without a mesh. *Build the mesh* stops before the flow. The mesh is then shown cut along three planes through the centre of gravity, which can be moved, and on the skin. The lines are the faces between the real cells, read from OpenFOAM's files. Below stand OpenFOAM's own verdict (`checkMesh`), the number of cells of each size and how much of the wall layers came out.

**Is it fine enough?** Compute the same point twice, the second time with a surface cell 1.5 times smaller. If lift and drag hardly change, the coarser mesh will do. Own meshes keep their results apart, so both stay on the map.

## 5. From points to a table

The [quick estimate](aircraft-editor.md#5-aerodynamics) already has the right shape almost everywhere. So the tunnel doesn't replace its table but corrects it. At every computed point the **difference** between CFD and estimate is taken, and the differences are spread smoothly over α and β:

- Over α, a curve through the differences with as little bending as possible. Uncertain points pull it with 30 % of the weight.
- Over β, linearly between the computed angles, starting from zero at β = 0.
- Beyond the last point the difference stays constant.

This needs few points, and it keeps what the tunnel can't measure. Damping is multiplied by the ratio of the lift slopes, because it comes from the same lift.

**Limits.** Wall functions assume a turbulent boundary layer from the leading edge. Small aircraft (Reynolds number about 200 000) have long laminar parts and separation bubbles. So drag tends to come out too high, and the stall angle is the least certain number. The propeller is not modelled.

## 6. Running it and looking at it

**Pictures of the flow.** Every 40 iterations the solver also writes the pressure on the skin, pressure and speed on cuts along the flow (in the middle and at 30, 55 and 80 % of the half span) and streamlines from the leading edge. That costs no noticeable time. The editor shows the newest one while a point is computed, and keeps the last one of every point.

- Pressure is shown as coefficient: 0 is undisturbed air, 1 a full stop, negative values are suction. Speed is relative to the wind.
- The scales are the same for all points, so that angles can be compared.
- The model is turned and the wind stays level, as in a real tunnel.
- A picture of a point that flutters is one moment of it, not the average.

**Progress.** A map shows every point of the sweep with its state. Single tests have rows of their own. A computed or running point can be clicked to see its flow. For the running point, lift and drag are drawn over the iterations: they have to become level.

**Single tests.** Any angle of attack, sideslip and deflection can be computed on its own, for looking at the flow. Such points are kept apart (`cfd/tests.json`) and don't enter the aerodynamic table.

Each point is saved when it is done. A sweep can be stopped at any time and continues where it was, unless the shape, the control surfaces, the mesh size or the speed (by more than 15 %) has changed. As soon as five angles of attack are done, there is a table to fly with; every further point improves it. The sweep runs as a separate process with low priority, so the simulator can be used meanwhile.

It can also run on another machine: copy `hangar/<name>/`, run `aircraftsim tunnel <name>` there, and copy the folder back.

## 7. How far to trust it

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

The model treats the whole boundary layer as turbulent. At this size (Reynolds number around 160 000) part of it is laminar in reality, and laminar separation bubbles are possible. Drag and stall are therefore the least certain results, on any mesh.

The built-in `flying_wing` keeps flying with the SolidWorks numbers ([aerodynamics](aerodynamics.md#3-drag-and-skin-friction)).

## 8. Adding another solver

[base.py](../../src/aircraftsim/hangar/tunnel/base.py) defines what a solver has to do: get ready for a shape, then take a speed, α and β and return force and moment with a note on convergence. Deflected surfaces are simply another shape. A solver can also report its convergence and hand over pictures of the flow ([picture.py](../../src/aircraftsim/hangar/tunnel/picture.py)). The sweep, the fit and the editor only know this interface. OpenFOAM is the first solver behind it. Our own can become the second.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Sweep, stop and resume, fit into the table | done | — |
| OpenFOAM solver | done | wind-tunnel or flight data of a real aircraft to compare with |
| Full table per surface | done (option) | — |
| Drawn surfaces in the flow | done, without the gap at the hinge | — |
| Pictures of the flow, live and per point; single tests | done | — |
| Propeller in the flow | not modelled | possible later as an actuator disc |
| Own solver | interface only | planned |
