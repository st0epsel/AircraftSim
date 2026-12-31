# Gates and approach aids

Code: [sim/gates.py](../../src/aircraftsim/sim/gates.py) (gate geometry and passage detection, outside the differentiable core), [sim/worlds.py](../../src/aircraftsim/sim/worlds.py) (the course), [app/live.py](../../src/aircraftsim/app/live.py) (flag and event), [world.js](../../src/aircraftsim/viz/static/js/world.js) and [views/topview.js](../../src/aircraftsim/viz/static/js/views/topview.js) (drawing).

Gates are a game element: rectangles in the world to fly through. In a fixed order they make a [race course](races.md). Like the [crash flag](ground-contact-and-crashes.md#3-why-sink-rate-first-load-factor-second), they only *observe* the simulation and never change it. The physics stays the same with or without them, so they live outside the JAX core and need not be differentiable.

## 1. Geometry

A gate is a rectangle, upright or leaning:

| Field | Meaning |
|---|---|
| `center` | centre of the opening, NED [m] (z < 0 is above the ground) |
| `heading` | direction in which it is meant to be passed [rad]: 0 north, π/2 east; the gate's plane is perpendicular to it |
| `tilt` | angle by which the direction of passage climbs [rad], negative: falls; the gate leans back or forward with it. 0: upright |
| `width`, `height` | inner opening [m], in the gate's plane |
| `bar` | thickness of the frame [m], drawn and tested; 0 means 8 % of the smaller side |
| `role` | `start`, `gate` or `finish` ([races](races.md#1-the-course)) |

With the tilt `θ`, the plane normal is `n = (cos ψ cos θ, sin ψ cos θ, −sin θ)`, the lateral axis `u = (−sin ψ, cos ψ, 0)` and the axis downwards in the plane `v = (cos ψ sin θ, sin ψ sin θ, cos θ)`. A tilted gate lets the [course line](races.md#1-the-course) climb through it; an upright one makes it level there. With these, a point `p` is in front of the plane when `n·(p − c) < 0` and behind it when `> 0`.

## 2. Passage detection

Each frame (60 Hz in the live app), `GateDetector` takes the straight segment from the previous to the current vehicle position, here the CG:

```
s0 = n·(p0 − c),  s1 = n·(p1 − c)          signed distances to the plane
crossing  ⇔  s0 and s1 have opposite signs
f = s0 / (s0 − s1),   p = p0 + f (p1 − p0)   where the segment pierces the plane
inside    ⇔  |u·(p − c)| ≤ width/2  and  |v·(p − c)| ≤ height/2
direction = +1 if s1 > s0 (along heading), −1 otherwise ("wrong way")
```

This is exact for any speed. A test with a 2 km segment between two frames shows there is no tunnelling, which a check like "the CG is inside a box around the gate at some frame" would suffer from. Within one frame the path is taken as straight. At 60 Hz a 30 m/s aircraft moves 0.5 m per frame, so the error is far below the gate size. If several gates are pierced in one frame, their events come out in flight order (sorted by `f`).

What counts:
- **A passage** is a crossing inside the opening. Every passage gives an event `{"kind": "gate", "gate", "direction", "count", "t_cross", "msg"}`, where `t_cross` is the interpolated time of the crossing. On a course the [race rules](races.md#3-the-rules) decide what it means.
- **Correct passages** (direction +1) are counted; wrong-way ones are reported with "(wrong way)" and not counted.
- The aircraft's size does not matter for the passage: it counts when the CG goes through the opening.
- **Hitting the frame** is a strike: it raises the crash flag ([strike detection](worlds.md#3-strike-detection)). If the CG passes while a wing tip clips the frame, both are reported.

## 3. Where it shows

- **Simulation:** every frame carries `gates = {"passed": n, "last": event or null}`, the flag. It is reset with the vehicle. The `hello` message and the recording metadata contain the world with its gates, so logs keep the course.
- **Viewer:**
  - The gate is drawn with a thick striped frame, coloured by its role, and a translucent filling over the opening: red until the gate counts, green afterwards. The next gate pulses. The filling fades when the camera is close, so it never blinds the pilot.
  - A passage flashes the filling and shows a toast with the split time.
  - The pill at the top left of the flight view shows the race clock and the number of gates passed.
  - The FPV displays show the distance to the next gate; the light one also has a radar with the course.
  - The top view shows each gate as a line across the opening, with a heading tick and its name, and the course line.

**The course.** Gates belong to a [world](worlds.md#1-the-worlds), not to an aircraft. Every world except `flat` has a course.

## 4. Shadow dot (approach aid)

Height is hard to judge in a 3D view without shadows, especially in the flare. The viewer draws a dark disc on the ground straight below the CG, as if the sun were overhead:
- its radius is 0.3 × the vehicle size, at least 0.12 m
- it is drawn over the runway and the grass, but not hidden by them
- its opacity falls with height and stays visible up to about 40 spans

On approach the gap between the aircraft and its dot shows the height directly, and the dot marks the touchdown point if the descent stopped now. It is display only, with no lighting model; a real sun direction is a possible later extension.

## 5. Extensions (not built)

- **Own courses:** loaded from a JSON file or built in an editor.
- **Training use:** a gate reward needs a smooth surrogate, for example distance to the opening centre at the plane crossing, if it is ever used inside BPTT.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Gate geometry, exact segment–plane passage, direction, flight order | done (`sim/gates.py`, tested) | — |
| Flag in every frame, event and toast, pill, gates in hello and log metadata | done | — |
| Visual: striped frame, filling that turns from red to green, course line; top-view marker | done | — |
| Required order, split times, personal best | done, also over several laps ([races](races.md)) | — |
| Hitting the gate frame raises the crash flag | done (`sim/obstacles.py`) | physical collision: later |
| Shadow dot below the CG | done (viewer only) | sun direction, real shadows: optional |
