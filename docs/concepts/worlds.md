# Worlds and obstacles

Code: [sim/worlds.py](../../src/aircraftsim/sim/worlds.py) (what a world is), [sim/maps.py](../../src/aircraftsim/sim/maps.py) (the worlds, from [map files](maps.md)), [sim/obstacles.py](../../src/aircraftsim/sim/obstacles.py) (shapes and strike detection), [sim/gates.py](../../src/aircraftsim/sim/gates.py) (gates), [app/live.py](../../src/aircraftsim/app/live.py) (selection), [world.js](../../src/aircraftsim/viz/static/js/world.js) (drawing).

A **world** is what surrounds the aircraft: obstacles, [gates](gates.md), decoration and the place where the RC pilot stands. It belongs to the game layer. The physics core knows only the flat ground, the wind and the turbulence (`Environment`), so the same aircraft flies identically in every world.

## 1. The worlds

Every world is a [map file](maps.md) that you can change and copy, and you can make your own. These come with the program:

| World | Contents | Course made for |
|---|---|---|
| `flat` | grass field, 800 × 30 m runway, trees; a one-room building and a flagpole for scale | no gates |
| `gates` | the same field with a wide loop of gates; a good place to learn | small aeroplanes, quads |
| `canyon` | winding gorge of rock walls with three rock bridges to fly under and four rock needles to avoid | small aeroplanes, quads |
| `coast` | a loop of two laps. Out along the sea: cliffs on the right, rock stacks on the left, a natural arch to fly through, a lighthouse, a ship at anchor. Back on the terrace on top of these cliffs, 30 m up, with higher cliffs behind it | small aeroplanes, quads |
| `alpine` | river valley between mountains: pines, a viaduct and a cable car to fly under, a dam to climb over, a lake | small aeroplanes, quads |
| `city` | blocks of towers and houses, 40 m wide streets, a sky bridge, an arch behind the finish | small aeroplanes, quads |
| `hall` | open-roofed warehouse, 60 × 46 m, with shelves, pillars and roof beams | quads only |
| `airrace` | wide circuit between 130 m high pylons | C172P, Aerosonde |

- **Building:** 6 × 4 m, walls 3 m high and 0.2 m thick, flat roof. It stands right of the runway at N 60 / E 32. The door (0.9 × 2.1 m, facing the runway) and two windows (1.2 × 1.0 m) are open cut-outs, so a small quad can fly in.
- **Flagpole:** 8 m high, 10 cm thick, at N 50 / E 21, with a hanging 2 × 2 m Swiss flag. The flag is decoration and cannot be hit.
- **Trees** are decoration too.

*Small aeroplanes* are the Aerosonde, the flying wing and the three [shipped aircraft](aircraft-editor.md#8-shipped-aircraft): Ultra Stick, racing wing and pylon racer.

Every world except `flat` has a [race course](races.md): a start gate, intermediate gates and a finish gate. The coast is a closed loop: its start gate is also the finish. The place on the floor behind the start gate, where [multirotors start](races.md#2-the-start), is dry and free of obstacles in every world; in the alpine valley it is a gravel bank in the river.

| Course | Gates (with start and finish) | Opening [m] | Length [m] | Tightest turn [m] | Time of the computed line |
|---|---|---|---|---|---|
| `gates` | 6 | 8 × 5 | 966 | 131 | wing 69 s, Aerosonde 39 s, quad 81 s |
| `canyon` | 9 | 9 × 6 | 1105 | 110 | wing 79 s, Aerosonde 44 s, quad 92 s |
| `coast` | 17, no finish gate | 9 × 6 | 2 × 3146 | 121 | both laps: Aerosonde 252 s, Ultra Stick 370 s, racing wing 300 s, pylon racer 252 s |
| `alpine` | 9 | 9 × 6 | 1189 | 120 | Aerosonde 48 s, Ultra Stick 70 s, racing wing 57 s, pylon racer 48 s |
| `city` | 10 | 9 × 6 | 799 | 49 | wing 57 s, Aerosonde 32 s, quad 67 s |
| `hall` | 8 | 2.4 × 1.8 | 179 | 4 | quad 30 s |
| `airrace` | 7 | 45 × 28 | 4518 | 496 | C172P 90 s, Aerosonde 181 s |

- A turn of radius *r* at speed *V* needs a bank angle of atan(*V*²/(*g r*)). The tightest combination is the Aerosonde in the city: 25 m/s and 49 m need 53° of bank.
- **The canyon sets the measure** for the coast and the valley: bends of at least 110 m radius, climbs below 9°, gates of 9 × 6 m, at least 18 m of room beside the line. Only the coast is longer, because it is a loop. Single obstacles may stand closer, but not nearer than 5.5 m. A test checks this.
- The course line keeps at least 3 m from every obstacle. A test flies the computed line of every suited aircraft through every course without a strike.
- Any aircraft can be flown in any world. The start screen says when the course was not made for the chosen one.
- The positions are provisional, because a good course depends on the aircraft's type and power.

Rock walls, forest and city blocks are generated from a fixed random seed, so they are the same every time. In the canyon, the city and the hall, walls can block the view of the ground-pilot camera.

## 2. Obstacles

Obstacles are built from two **primitives**, given in NED metres:

| Shape | Fields |
|---|---|
| `Box` | centre, size (along, across, vertical), yaw about the vertical |
| `Cylinder` | centre of the base, radius, height; always vertical |

The building is a list of wall boxes with gaps for the door and the windows. A gate's frame is four boxes ([`Gate.bar_boxes`](../../src/aircraftsim/sim/gates.py)). The viewer draws exactly the shapes that are tested, so what you see is what you can hit. The exception are pines: they are tested as cylinders but drawn with a pointed top. Beach and river (`World.patches`) are colour on the flat ground, so water carries an aircraft like land does.

## 3. Strike detection

Touching an obstacle raises the [crash flag](ground-contact-and-crashes.md#2-the-crash-flag) with the reason `obstacle_strike`, for example *"right wing tip hit gate 2 frame"*. The physics knows nothing of it: the aircraft passes through the wall, and the flight [ends 5 s later](ground-contact-and-crashes.md#the-end-of-a-flight).

Each frame, `ObstacleDetector` takes the aircraft's contact points (wheels, wing tips, nose, tail, ...) at the previous and the current pose and makes two checks:
1. **Swept points.** The straight path of every point over the frame is tested against every shape. The segment tests are exact (slab test for boxes, distance to the axis for cylinders), so a point cannot jump through a thin wall, however fast it is.
2. **Airframe lines.** The lines from the CG to each point stand for wing and fuselage. They are tested at intermediate poses at most 5 cm apart (at most 200 per frame), so a flagpole that passes between fuselage and wing tip is caught as well.

Shapes that are out of reach of the aircraft in this frame are skipped first.

A gate **passage** and a frame **strike** are independent. The CG can pass through the opening while a wing tip clips the frame. Then both are reported.

## 4. Differentiability and richer worlds

More complex worlds do not endanger the differentiable core, provided each part goes to the right place:

| Part | Where | Differentiable? |
|---|---|---|
| **Terrain** (hills, slopes) | `Environment` in the core, as a height grid with bicubic interpolation | yes: height and slope are smooth, so the contact model works unchanged |
| **Obstacles for training** | smooth cost on the signed distance to the primitives | yes: boxes and cylinders have closed-form distances |
| **Obstacles that push back** | soft contacts on the same distances, in the core | in principle, but gradients through impacts are badly conditioned. Prefer costs or barriers |
| **Game logic** (gates, crash flag, score) | `sim/`, outside the core | not needed |

Two limits to keep in mind:
- The distance to a box has kinks at its edges and in its middle. A smooth minimum removes them.
- Detailed meshes have no cheap distance function. For physics and training they should be approximated by primitives, and the mesh should only be drawn.

## 5. Landscapes

Code: [sim/landscape.py](../../src/aircraftsim/sim/landscape.py), [views/land.js](../../src/aircraftsim/viz/static/js/views/land.js).

A map can lie in a **landscape**: 3 × 3 km of real terrain with trees and houses, and mountains out to 40 km. The map loader (*swissloader*, a program of its own) makes it as a folder, which is copied to `landscapes/` (not in git, about 70 MB each). The simulator only reads it.

This is a first step in the game layer. **The physics still knows only its flat ground**, so slopes can be seen and hit, but not landed on:

- **Lift.** The whole landscape is raised by a whole number of metres, so that its deepest point lies at least 10 m above the flat ground of the physics. That ground is never reached, and there is no ground effect. The air is that of the lifted height, not of the real altitude.
- **Height.** `height_agl` in the frames counts from the terrain below the CG.
- **Strikes** as in section 3, with the reason `obstacle_strike`: touching the *ground* anywhere is a crash, however gently. A *tree* is its trunk and the inner 60 % of its crown, from 20 to 95 % of its height, both as cylinders. A *house* is the triangles of its walls and roof. Boulders and bushes can't be hit.
- **Start** only in the start gate, also for multirotors.
- **Outside** the area the height of its edge goes on, which isn't what is drawn there.
- Flight code sees only the gates as obstacles ([signal channels](signal-channels.md)), not terrain, trees and houses.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Eight worlds, selectable in the viewer and with `--world` | done | — |
| Building, flagpole and gate frames raise the crash flag | done (`sim/obstacles.py`, tested) | physical collision: later |
| Seven race courses, checked with the computed line | done, provisional positions | — |
| Worlds and courses from files, own ones | done ([maps](maps.md)) | — |
| Trees | decoration only | could become cylinders |
| Landscapes: drawn, solid, heights above the terrain | done as a proof of concept (tested) | contact with slopes, landing, terrain for flight code: section 4 |
| Terrain heightfield in `Environment` | not built | section 4 |
| Signed distances as training costs | not built | section 4 |
