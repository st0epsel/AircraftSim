# Aircraft editor

The editor turns a CAD model into an aircraft that flies. The user imports the shape, says what each body weighs, adds electronics and control surfaces, and gets aerodynamics from a quick estimate or from the [virtual wind tunnel](wind-tunnel.md). This page says what is computed from what, and where the limits are.

Code: [hangar/](../../src/aircraftsim/hangar/) (Python), [static/js/editor/](../../src/aircraftsim/viz/static/js/editor/) (browser), [assembled.py](../../src/aircraftsim/fdm/models/assembled.py) (flight model).

## 1. From file to flight

```
STL files ─► bodies ─► weights ─► centre of gravity, inertia ─┐
               │                                              ├─► vehicle ─► fly
               └─► wing sections ─► aerodynamics ─────────────┤
                    (estimate or wind tunnel)                 │
electronics ─► thrust, battery, weights ──────────────────────┘
```

Each aircraft is one folder, `hangar/<name>/`, with everything the user entered in `aircraft.json`. The folder is not under version control, so CAD models stay private.

## 2. Importing a shape

An STL file is a list of triangles. It has no units, no axes, no weights and no names. So the editor asks for the unit and for the directions "forward" and "up", suggests both from the dimensions, and shows the resulting size as a check.

- **Bodies.** Triangles that touch belong to one body. Several files can be dropped together; then the file names become the part names. SolidWorks writes an assembly that way if "save all components in a single file" is off.
- **Closed bodies.** Volume, and with it the centre of gravity, only exists for a closed surface. An open body is replaced by its convex hull for the weight calculation, with a warning.
- **Axes.** Inside the editor everything is in metres in the simulator's body axes: x forward, y right, z down. The origin is the foremost point, on the symmetry plane.

## 3. Weight, centre of gravity, inertia

Each body has a weight, a material, or both.

- **A weight that is typed in** is a measurement, and it always counts. It is spread evenly over the volume, or over the surface if the body is marked as hollow.
- **A weight from the material** is density times filled volume. A body can have a solid skin of a given thickness and be filled to a given share inside, as printed parts are. Its weight is ρ (A t + f (V − A t)) with skin area A, thickness t, volume V and filling f. Skin and filling also count separately for the inertia.
- **Both:** the editor then compares the weight with the solid body, which shows typing errors.

The densities in the catalogue are typical values. Foam and wood vary by a third, so weigh the part if you can.

With the volume integrals of a closed triangle mesh, volume, centre and inertia tensor are exact for the given shape. Electronics count as solid boxes of their catalogue size, turned as they are mounted. The total follows from the parallel-axis theorem.

## 4. Control surfaces

Three things describe a control surface: where it is, its hinge line, and what moves it.

- **A separate body** moves in the picture. The hinge line is suggested along its front edge, halfway up its thickness, and can be dragged. A thin round pin body placed on the axis gives the exact line.
- **A drawn surface** is for models without separate surfaces. The user draws the hinge line on the wing. Everything behind it, between its two ends, is the surface: the picture cuts this part out and turns it, the lattice moves the same part, and the wind tunnel bends the skin there. On a body with several fins only the fin at the line moves.

**Mixing.** Each surface has a share of roll, pitch, yaw and flap. An elevon has roll and pitch, a V-tail yaw and pitch, a flaperon roll and flap. The editor picks the signs so that right stick rolls right.

**Trying it.** In the steps "Control surfaces", "Controls" and "Check and fly" the aircraft in the picture follows the transmitter, the keys or the mouse. Surfaces move at the speed of their servos. Propellers turn in their real direction, faster with more throttle. For quads the picture shows which motors speed up at the first moment of a command; in flight the flight controller decides. Each function names its channel and what it moves.

**Channels.** Which channel moves what is normally the same for all aircraft (*Controls → Controller*). An aircraft can have its own channel for any function. That belongs to the transmitter and not to the aircraft, so it is kept in the browser and not in the aircraft's folder.

**Servo.** For now a servo is a weight at a position. It drives the hinge directly, with the speed and the time lag from its data sheet. Its torque is not checked.

**Lights and cameras** are parts like the others, with a place and a direction. A new aeroplane gets a red light at the left wing tip and a green one at the right.

- The **FPV camera** is on board and has a weight. The view "Cockpit" looks through it, with its direction and field of view. The horizon in the displays stays true to the picture, while the numbers show the attitude of the aircraft.
- The **following camera** isn't a real part. It is the place the view "Follow" looks from, relative to the centre of gravity: behind along the flight path (quads: along the heading), to the side and up. It looks at the aircraft, unless it is turned by hand.

Rotations are given as roll, pitch and yaw in the order of [vehicle dynamics](vehicle-dynamics.md): first yaw, then pitch, then roll. A motor has the direction of its thrust line instead.

## 5. Aerodynamics

The flight model reads a table (`aero_estimate.json` or `aero_tunnel.json`, both in the same format), which is about a point fixed in the model and not about the centre of gravity. The flow is evaluated at that point and the moments are carried over during flight. **Moving the battery therefore never needs new aerodynamics.**

| Part of the table | Quick estimate | Wind tunnel |
|---|---|---|
| Lift, drag, moments over α and β | vortex lattice + section data (NeuralFoil) | CFD |
| Roll, pitch and yaw damping | vortex lattice | vortex lattice |
| Control surfaces | vortex lattice × section flap effectiveness | the same, scaled by CFD runs with the surface deflected, or a full CFD table |
| Beyond the table | flat-plate body | flat-plate body |

**Vortex lattice.** Each wing, tail or fin is cut into sections. Their leading and trailing edge, twist and camber come from the mesh. The lattice solves the frictionless flow for all surfaces together, so the tail sits in the downwash of the wing. One factorisation serves every α, β, rate and deflection.

**Wing tips in one piece.** A tip that turns up steeply is a winglet. Cuts across the span would take it for an enormously thick section, so it is cut off and treated as a fin. A separate winglet body shares an edge with the wing tip: the small gap between two glued bodies must not let air through.

**Symmetry.** If left and right are alike within a few millimetres, both sides are averaged. Otherwise the small differences between two meshes act like a permanent sideslip.

**Section data.** The lattice knows neither friction nor stall. For each strip, NeuralFoil computes the real section at the local angle and Reynolds number. That gives the profile drag and limits the lift, so the stall starts where the wing reaches its limit first.

**Fuselage.** Slender-body theory: a nose-up moment that grows with the volume (Munk), cross-flow drag, and skin friction on the wetted area.

**Beyond the sweep** (steep angles, falling backwards) the model blends into a box of flat plates with the areas and centres of the real shape seen from the front, side and top. It is rough, but bounded and smooth, and the aircraft weathervanes the right way.

**Accuracy to expect:** 10 % on the lift slope, 5 % of the chord on the neutral point, 20–30 % on damping, control and drag. The stall comes later than in reality, because NeuralFoil's clean section holds on longer than a built wing. Keep a static margin that covers the uncertainty of the neutral point, or check it in the wind tunnel.

## 6. Checks before flying

The editor lists what is missing and warns when:

- the static margin is below 3 % or above 25 % of the mean chord. The **neutral point** is where the pitching moment doesn't change with α. The centre of gravity has to be ahead of it;
- there is no roll or pitch control, or it is too weak to trim;
- thrust is below a third of the weight;
- the battery cannot deliver the full-throttle current;
- a body has no weight.

## 7. Quads

A quad needs a frame, four motors with propellers, a battery and a flight controller. Exactly four rotors, all pointing up. It uses the existing [multirotor model](rotors-and-propellers.md#3-quad-rotors-thrust--ω²). The hover point, thrust limit and motor lag come from the parts, the body drag from the shape. The controller's own model (inertia, maximum thrust) is filled in from the build, and its gains are the ones of `quad_x250` until another [controller design](rotors-and-propellers.md#6-designing-the-controller) is chosen.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| STL import, bodies, weights, electronics | done | cutting tool for one-piece models |
| Weight from the material | done | parts of several materials |
| Separate and drawn control surfaces | done | servo torque and hinge moments |
| Channels per aircraft, trying the controls | done | — |
| Lights, FPV camera, following camera | done | several cameras of a kind |
| Quick estimate, wind tunnel table | done; how far to trust them: [wind tunnel](wind-tunnel.md#7-how-far-to-trust-it) | flight tests of a real aircraft |
| Quad controller designer | done ([rotors and propellers](rotors-and-propellers.md#6-designing-the-controller)) | — |
| Quads | exactly four rotors | six and eight |
| Self-written controllers, fixed-wing controller designer | not yet | planned |
