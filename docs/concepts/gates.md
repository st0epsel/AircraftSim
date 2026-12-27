# Gates and approach aids

Code: [sim/gates.py](../../src/aircraftsim/sim/gates.py) (gate geometry and passage detection, outside the differentiable core), the `gates` fields in [aircraft/\_\_init\_\_.py](../../src/aircraftsim/aircraft/__init__.py), [app/live.py](../../src/aircraftsim/app/live.py) (flag and event), [views/live.js](../../src/aircraftsim/viz/static/js/views/live.js) and [views/topview.js](../../src/aircraftsim/viz/static/js/views/topview.js) (drawing).

Gates are a game element: rectangles in the world to fly through. They are the first step towards scored courses. Like the [crash flag](ground-contact-and-crashes.md#3-why-sink-rate-first-load-factor-second), they only *observe* the simulation and never change it. The physics stays the same with or without them, so they live outside the JAX core and need not be differentiable.

## 1. Geometry

A gate is a vertical rectangle:

| Field | Meaning |
|---|---|
| `center` | centre of the opening, NED [m] (z < 0 is above the ground) |
| `heading` | direction in which it is meant to be passed [rad]: 0 north, π/2 east; the gate's plane is perpendicular to it |
| `width`, `height` | inner opening [m] |
| `bar` | visual thickness of the frame [m]; 0 means 8 % of the smaller side |

With the plane normal `n = (cos ψ, sin ψ, 0)` and the lateral axis `u = (−sin ψ, cos ψ, 0)`, a point `p` is in front of the plane when `n·(p − c) < 0` and behind it when `> 0`.

## 2. Passage detection

Each frame (60 Hz in the live app), `GateDetector` takes the straight segment from the previous to the current vehicle position, here the CG:

```
s0 = n·(p0 − c),  s1 = n·(p1 − c)          signed distances to the plane
crossing  ⇔  s0 and s1 have opposite signs
f = s0 / (s0 − s1),   p = p0 + f (p1 − p0)   where the segment pierces the plane
inside    ⇔  |u·(p − c)| ≤ width/2  and  |p_z − c_z| ≤ height/2
direction = +1 if s1 > s0 (along heading), −1 otherwise ("wrong way")
```

This is exact for any speed. A test with a 2 km segment between two frames shows there is no tunnelling, which a check like "the CG is inside a box around the gate at some frame" would suffer from. Within one frame the path is taken as straight. At 60 Hz a 30 m/s aircraft moves 0.5 m per frame, so the error is far below the gate size. If several gates are pierced in one frame, their events come out in flight order (sorted by `f`).

What counts:
- **A passage** is a crossing inside the opening. Every passage gives an event `{"kind": "gate", "gate", "direction", "count", "msg"}`.
- **Correct passages** (direction +1) are counted; wrong-way ones are reported with "(wrong way)" and not counted.
- The aircraft's size is ignored: a wing tip may hit the frame while the CG passes. There is no collision with the frame (section 4).

## 3. Where it shows

- **Simulation:** every frame carries `gates = {"passed": n, "last": event or null}`, the flag. It is reset with the vehicle. The `hello` message and the recording metadata list the gates, so logs keep the course.
- **Viewer:**
  - The gate is drawn with a thick red-and-white striped frame, and a light blue sheet at 14 % opacity over the opening.
  - On a passage the sheet flashes green and fades over 1.2 s, and a toast "✓ gate 1 passed" appears.
  - The header pill `gates n` counts correct passages.
  - The top view shows each gate as a red line across the opening, with a heading tick and its name.

**Default course.** Each vehicle has one gate on the runway axis, ahead of its air spawn, at its spawn altitude. Hands off from the air spawn, a trimmed aircraft flies straight through it; `tests/test_gates.py` checks this for the Aerosonde.

| Vehicle | Distance | Altitude | Opening (w × h) |
|---|---|---|---|
| Aerosonde | 300 m | 150 m | 16 × 10 m |
| Flying wing | 150 m | 60 m | 8 × 5 m |
| Quads (both presets) | 25 m | 10 m | 3 × 2 m |
| C172P (ours and JSBSim's) | 600 m | 300 m | 40 × 25 m |

## 4. Shadow dot (approach aid)

Height is hard to judge in a 3D view without shadows, especially in the flare. The viewer draws a dark disc on the ground straight below the CG, as if the sun were overhead:
- its radius is 0.3 × the vehicle size, at least 0.12 m
- it is drawn over the runway and the grass, but not hidden by them
- its opacity falls with height and stays visible up to about 40 spans

On approach the gap between the aircraft and its dot shows the height directly, and the dot marks the touchdown point if the descent stopped now. It is display only, with no lighting model; a real sun direction is a possible later extension.

## 5. Extensions (not built)

- **Courses:** ordered gate lists with a required sequence, lap times and a score. The `count` and `direction` fields already give what a scorer needs.
- **Frame collision:** treat the four bars as structure, using the aircraft's contact points or span against the bar boxes, and feed hits to the crash detector.
- **Per-vehicle or loaded courses:** a JSON course file next to the flight logs, selectable in the viewer.
- **Training use:** a gate reward needs a smooth surrogate, for example distance to the opening centre at the plane crossing, if it is ever used inside BPTT.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Gate geometry, exact segment–plane passage, direction, flight order | done (`sim/gates.py`, tested) | — |
| Flag in every frame, event and toast, pill, gate in hello and log metadata | done | — |
| Visual: striped frame, translucent sheet, green flash; top-view marker | done | — |
| One gate per vehicle ahead of the air spawn | done (registry `gates`) | user-defined courses: **open** |
| Scoring, lap times, required order | not built | later (game layer) |
| Collision with the gate frame | not built | later, via the crash detector |
| Shadow dot below the CG | done (viewer only) | sun direction, real shadows: optional |
