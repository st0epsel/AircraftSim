# Aircraft editor

The editor turns a CAD model into an aircraft that flies. The user imports the shape, says what each body weighs (step *Airframe*), adds components and control surfaces, and gets aerodynamics from a quick estimate or from the [virtual wind tunnel](wind-tunnel.md). This page says what is computed from what, and where the limits are.

Code: [hangar/](../../src/aircraftsim/hangar/) (Python), [static/js/editor/](../../src/aircraftsim/viz/static/js/editor/) (browser), [assembled.py](../../src/aircraftsim/fdm/models/assembled.py) (flight model).

## 1. From file to flight

```
STL files ─► bodies ─► weights ─► centre of gravity, inertia ─┐
               │                                              ├─► vehicle ─► fly
               └─► wing sections ─► aerodynamics ─────────────┤
                    (estimate or wind tunnel)                 │
components ─► thrust, battery, weights ───────────────────────┘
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

With the volume integrals of a closed triangle mesh, volume, centre and inertia tensor are exact for the given shape. Components count as solid boxes of their catalogue size, turned as they are mounted. The total follows from the parallel-axis theorem.

**One shape everywhere.** Editor, flight, quick estimate and wind tunnel use the same shapes: a box for a component, a cylinder for a motor or a thrust unit, a pin along its axis for a tilt mount. In flight all of them are drawn; the skin hides what sits inside.

**Blocks that make up weight**, such as structure, wiring or glue, are components like all others: an entry in the list, a weight that shifts the centre of gravity, and a box of their size. That size says how far the weight is spread, for the inertia. If the box sticks out, the air hits it; if it is completely inside, only its weight is left of it, in the simulation and in the picture in flight. Older files can have one block larger than the airframe that stands for the whole structure. Its airflow switch is on *No*: the editor shows it, but the air doesn't hit it and flight doesn't draw it.

**What counts.** For every body and every component you can say:

| Switch | What it does | Normally |
|---|---|---|
| Weight counts | total weight, centre of gravity and inertia. A propeller has its own switch | on |
| In the airflow | the shape takes part in the quick estimate and in the wind tunnel | on for bodies, *automatic* for components |

**Automatic** puts a component in the airflow if it sticks out: more than 5 % of its surface lies over 1 mm outside the bodies that are in the airflow. The editor shows the share. It is found with 400 points spread over the surface: a point is inside a body if a ray from it leaves the body more often than it enters, by the majority of three rays. A component and its mirror image on the other side are always decided alike. *In the airflow* and *not in the airflow* overrule this.

The quick estimate gives a component the drag of a blunt body, times the share that sticks out. The wind tunnel gets the whole component: overlapping closed bodies act as one there, because only the space outside is filled with cells. Turning propellers are left out. A single component beside the centre line makes the aircraft asymmetric, so the wind tunnel needs the whole aircraft instead of half, and about twice the time. **What the wind tunnel gets** (steps *Components* and *Wind tunnel*) shows exactly these shapes, and lists what is left out and why. Bodies that move as control surfaces are always in the airflow. Without weight a component still works: a motor pulls, a battery delivers.

**Motor and propeller** have places of their own. The position of a motor is the middle of its case. The propeller turns *in front of* or *behind* it on the thrust line, by default 6 mm beyond the end of the case; the distance can be typed in. Thrust, slipstream and the propeller's weight act at the propeller. In front means in the direction of the thrust, so a quad's propellers in front are on top. In older files both had the same centre. When such a file is read, the motor stays and the propeller moves along the thrust line: behind it if the motor sits in the rear half of an aeroplane, else in front.

**Simple thrust unit.** For early designs, when motor and battery aren't chosen yet: thrust is a straight line from one value at 0 % throttle to another at 100 %. If you enter the airspeed at which no thrust is left, it falls in a straight line up to there; otherwise it is the same at any speed. It needs no propeller, ESC or battery ([details](electric-power.md#simple-thrust)). An aeroplane has either motors or simple units, not both; quads need real motors.

**The list** can be sorted with the grips on the right. The order means nothing, with one exception: the first ESC feeds the first motor, the second the second, and the last one all that are left.

## 4. Control surfaces

Three things describe a control surface: where it is, its hinge line, and what moves it.

- **A separate body** moves in the picture. The hinge line is suggested along its front edge, halfway up its thickness, and can be dragged. A thin round pin body placed on the axis gives the exact line.
- **A drawn surface** is for models without separate surfaces. The user draws the hinge line on the wing. Everything behind it, between its two ends, is the surface. On a body with several fins only the fin at the line moves.

**How a drawn surface is cut** ([solids.py](../../src/aircraftsim/hangar/solids.py)). The wing is a closed solid, and the surface is really cut out of it. The picture, the flight and the wind tunnel use the same parts.

- **The ends are flat faces at right angles to the hinge.** They stay in their planes when the surface turns, so nothing rubs or overlaps, and the gap is the same at every deflection. Deflected, the ends stand out from the wing as sharp steps, as on a real aircraft.
- **The gap at both ends** is a value in mm (1 mm to start with). At 0 the faces touch when neutral.
- **The hinge is closed**, as with tape or a foam hinge: no air leaks through. What opens on one side is filled by the round shape that the cut face sweeps through.
- A surface that reaches the tip takes the leftover crumb of the tip along.
- The wing must be a closed body. If it isn't, the editor says so.

Surfaces that are bodies of their own are only turned. They keep the shape and the gaps from the CAD model.

**Mixing.** Each surface has a share of roll, pitch, yaw and flap. An elevon has roll and pitch, a V-tail yaw and pitch, a flaperon roll and flap. The two halves of a V-tail are two bodies marked as *tail*. The editor picks the signs so that right stick rolls right. This is where every [control setup](control-setups.md) starts from; a direct setup can change single cells.

**Trying it.** In the steps "Control surfaces", "Controls" and "Check and fly" the aircraft in the picture follows the transmitter, the keys or the mouse. Surfaces move at the speed of their servos. Propellers turn in their real direction, faster with more throttle. For quads the picture shows which motors speed up at the first moment of a command; in flight the flight controller decides. Each function names its channel and what it moves.

**Zero-points.** Where the surfaces stand with the sticks centred decides at which speed the aircraft flies level by itself. A stable aircraft that is faster than that raises its nose, a slower one lowers it. The editor has one field per surface for it (*Control surfaces → Zero-points*), trailing edge down positive:

- **Find optimal values** fills them in: the deflections for level flight at the *trim speed*, normally the cruise speed. They can be changed afterwards. A large angle means that the centre of gravity, the tail or the wing's angle doesn't suit the speed.
- **An angle typed in** counts as if the servo arm or the linkage were adjusted. Nothing is added to it, so the aircraft may need stick to fly level. The editor says at which speed it flies level hands off.
- **As long as neither has been done**, the angles are worked out before every flight and follow every change of the aircraft (`trim` = `auto` in `aircraft.json`).

Neutral angles count from the surface's position in the CAD model. They use up travel: with 10° up at neutral and 25° of travel, 15° up are left. They hold in the manual and in the stabilised mode. The trim keys act on top. A flight that begins in the air or at a gate begins at the trim speed.

**Channels.** Which channel moves what is normally the same for all aircraft (*Controls → Controller*). A [control setup](control-setups.md#4-channels-and-the-table) can have its own channel for any function, and names for the free ones. It is stored with the setup in the aircraft's folder.

**Servo.** For now a servo is a weight at a position. It drives the hinge directly, with the speed and the time lag from its data sheet. Its torque is not checked.

**Lights and cameras** are parts like the others, with a place and a direction. A new aeroplane gets a red light at the left wing tip and a green one at the right.

- The **FPV camera** is on board and has a weight. The view "Cockpit" looks through it, with its direction and field of view. The horizon in the displays stays true to the picture, while the numbers show the attitude of the aircraft. On a multirotor it is tilted 25° up at first: the aircraft leans forward to fly forward, and a camera along the body axis would show only the ground.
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

**Accuracy to expect:** 10 % on the lift slope, 5 to 10 % of the chord on the neutral point, 10–30 % on damping, 20–30 % on drag, and up to 75 % too much on control surfaces ([compared with published values](#8-shipped-aircraft)). The stall comes later than in reality, because NeuralFoil's clean section holds on longer than a built wing. Keep a static margin that covers the uncertainty of the neutral point, or check it in the wind tunnel.

### How uncertain is it?

Two numbers are uncertain enough to matter: the **highest lift**, which sets the stall, and the **drag of the sections**. Each has a range, given as factors on the table. Its sources ([ranges.py](../../src/aircraftsim/hangar/ranges.py)):

| Source | What it says |
|---|---|
| Measured airfoils | mean and scatter of measured / computed at the closest Reynolds number ([benchmark](wind-tunnel.md#against-measured-airfoils)) |
| Quick estimate (for the wind tunnel) | the truth may lie towards the other method |
| Another mesh | the same point in *Single tests*, on another mesh |
| Points that didn't settle | how far the lift still moved near its maximum |

The sources are independent, so their widths add like the sides of a right angle, separately upwards and downwards. A source that is missing is simply not listed. The editor shows the range as a shaded band in the curves, and as numbers beside the stall speed and the glide ratio.

**Fly as** *pessimistic*, *expected* or *optimistic* takes one end of both ranges: the earliest stall with the most drag, or the reverse. The lift curve is stretched about the angle of zero lift, C_L(α) → k · C_L(α₀ + (α − α₀)/k). That moves the stall and keeps the slope. The pitching moment is stretched with it. The drag factor applies to what is left after the induced drag C_L²/(π e Λ).

**For training**, `ranges.sample(vehicle, key, bound)` draws a random aircraft within the ranges. It is a pure JAX function and works under `vmap` over keys. A controller that has seen the whole range doesn't depend on one table being right.

What the ranges leave out: neutral point, damping and control surfaces, see the numbers above.

## 6. Checks before flying

The editor lists what is missing and warns when:

- the static margin is below 3 % or above 25 % of the mean chord. The **neutral point** is where the pitching moment doesn't change with α. The centre of gravity has to be ahead of it;
- there is no roll or pitch control, or it is too weak to trim;
- thrust is below a third of the weight;
- the battery cannot deliver the full-throttle current;
- a body has no weight.

## 7. Hovering, and both

There is no type to choose. An aircraft **glides** if a body is marked as wing, and it **hovers** if its lifting motors can carry it and control roll, pitch, yaw and climb ([control setups](control-setups.md#1-one-kind-of-aircraft)). *Check and fly* says which of them it can do, and why it can't hover if it has lifting motors. Any number and arrangement of motors works, as long as it controls all four. The hover point, thrust limits and motor lags come from the parts, the body drag from the shape or the [wind tunnel](wind-tunnel.md#without-a-wing).

**Tilt mount.** *Components → + Tilt mount* adds a mount with its servo; a selected motor becomes its child. You set the pivot, the axis, the two end angles (0° as drawn, 90° up for a normal mount) and the servo's speed. In the step *Components* the picture shows it moving. Another mount can follow the same servo. What is computed: [tilt mounts](control-setups.md#6-tilt-mounts).

**The steps are the same for every aircraft.** One that has nothing to do for an aircraft is grey and says why: *Control surfaces* and *Aerodynamics* without a wing, *Airframe* and *Wind tunnel* without a model. A quad needs no wing for the wind tunnel: its drag is measured from every side. An aircraft that hovers and has a wing also needs a motor that points ahead or tilts there; if it has none, the editor says so.

**Controls** is the step for the [control setups](control-setups.md): who turns the sticks into movements, with which values, and on which channels.

## 8. Shipped aircraft

All aircraft are in one list, have the same file format and fly on the same model. Those that come with the program are in [aircraft/shipped/](../../src/aircraftsim/aircraft/shipped/), each with a `SOURCES.md` that says where every number comes from. They can be changed like any other: the first change makes a version of the aircraft in your hangar folder, and that one flies from then on. *Reset* deletes it, and the original is back.

[make_small_planes.py](../../tools/make_small_planes.py) builds five of them:

| Aircraft | Aerodynamics |
|---|---|
| Ultra Stick 25e | published by the University of Minnesota, identified from flights and wind-tunnel tests. Beyond 8° the estimate's stall goes on from there |
| Winged quad 1.5 m | own design: a wing with four lifting motors and a pusher. The quick estimate |
| Tiltrotor 1.5 m | own design: two tilting motors in front of the wing, one lifting motor at the tail. The quick estimate |
| Racing wing | quick estimate. Beard and McLain print coefficients of a similar wing, but say themselves that there are problems with them |
| Pylon racer | quick estimate; dimensions from the rules of the class Quickie 500 |

**Aerosonde, flying wing, Cessna and the 250-class quads** also exist in Python (`aircraft/*.py`), as a reference for the tests. [make_editable.py](../../tools/make_editable.py) writes them in the editor's format, and that is what flies. Weight and inertia are the same: plain blocks inside the model stand for everything else on board, and their size and place are calculated for that. Replace them by real parts when you know them. The quads have a simple frame with a canopy, and parts that give the same thrust, hover point and motor lag. The aerodynamic tables of the others, and the drag of the quads, are the original's and **not computed from the shape**. Compute the estimate after you have changed the shape of an aeroplane; a quad's drag then follows from its silhouettes. The Cessna's piston engine becomes a simple thrust unit, and its slipstream acts on a part of the tail only: it needs less throttle and answers elevator and rudder 11 to 23 % more weakly under power than the version in Python. Each folder's `SOURCES.md` compares the two.

**What this says about the quick estimate.** The Ultra Stick is the first aircraft with published values that went through it. Per radian, about the centre of gravity:

| | Published | Estimate | |
|---|---|---|---|
| Lift slope | 4.58 | 4.78 | +4 % |
| Pitch damping | −13.6 | −12.1 | −11 % |
| Roll damping | −0.45 | −0.41 | −9 % |
| Pitch stiffness | −0.64 | −1.02 | neutral point 9 % of the chord further back |
| Yaw stiffness | 0.072 | 0.090 | +24 % |
| Yaw damping | −0.18 | −0.13 | −32 % |
| Side force with sideslip | −0.49 | −0.27 | −45 % |
| Elevator, aileron | −0.85, 0.165 | −1.29, 0.29 | half to three quarters too strong |
| Rudder | −0.18 | −0.09 | half as strong |

Part of this is the shape: outline of fuselage and tail are drawn from the published dimensions, not measured. Lift and damping can be trusted. Control effectiveness is overrated for elevator and ailerons, and stability too. For an aircraft of your own, keep a static margin of at least 10 % until the wind tunnel or a flight has confirmed it.

## 9. What the overview shows

Below its name an aircraft can have a **type**: *fixed-wing*, *hybrid*, *drone* or *custom*. It only decides which key figures the overview shows, and under which filter it is listed. What the aircraft can do follows from its parts, whatever the type says. *Automatic*, the default, takes the type that fits: hybrid if it has a wing and hovers, drone if it only hovers, else fixed-wing.

| Type | Key figures; the first three are on the start screen, too |
|---|---|
| Fixed-wing | weight, wing span, cruise speed, length, wing area, wing loading, aspect ratio, battery |
| Drone | weight, motor to motor, thrust / weight, rotors, battery |
| Hybrid | weight, wing span, thrust / weight, cruise speed, rotors, wing area, wing loading, length, aspect ratio, battery |
| Custom | your choice, in your order; listed under the type that fits its parts |

A figure that doesn't exist for an aircraft, such as the wing span of a quad, is left out. Thrust / weight is that of all motors at full throttle, standing still, with a full battery.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| STL import, bodies, weights, components | done | — |
| Switches for weight and airflow, propeller in front of or behind the motor, simple thrust unit, own ballast | done | propeller in the airflow |
| The same shapes in editor, flight, estimate and wind tunnel; components that stick out are found | done (tested) | shapes closer to the real parts than a box |
| Type that chooses the key figures in the overview | done (tested) | — |
| Zero-points: a field per surface, found for a speed or typed in | done | — |
| Weight from the material | done | parts of several materials |
| Separate and drawn control surfaces, cut as solids | done | a slot along the hinge; servo torque and hinge moments |
| Trying the controls; channels per [control setup](control-setups.md) | done | — |
| Lights, FPV camera, following camera | done | several cameras of a kind |
| All aircraft in one format, one list and on one model; the first change to a shipped one makes a version in the hangar | done (tested) | — |
| Quick estimate, wind tunnel table | done; how far to trust them: [wind tunnel](wind-tunnel.md#7-how-far-to-trust-it) | flight tests of a real aircraft |
| Quad controller designer | done ([rotors and propellers](rotors-and-propellers.md#6-designing-the-controller)) | — |
| Ranges for stall and drag, *Fly as*, random aircraft for training | done | neutral point, damping, control surfaces |
| Hovering with any number of motors, with or without a wing, tilt mounts | done | aircraft that stand on their tail |
| Self-written controllers | done ([control setups](control-setups.md)) | designer for wing flight |
