# Races, ghosts and lines

Code: [sim/race.py](../../src/aircraftsim/sim/race.py) (rules, clock, computed line), [viz/runs.py](../../src/aircraftsim/viz/runs.py) (stored runs), [app/live.py](../../src/aircraftsim/app/live.py) (wiring), [race.js](../../src/aircraftsim/viz/static/js/race.js) (choice of ghost and lines, result window), [ghosts.js](../../src/aircraftsim/viz/static/js/ghosts.js) (drawing).

A race is a timed flight through the [gates](gates.md) of a [world](worlds.md). Like everything in the game layer it only observes the simulation. Nothing here can change how the aircraft flies.

## 1. The course

A course is an ordered list of gates with three roles:

| Role | Frame | Meaning |
|---|---|---|
| `start` | blue and white | first gate of the course; the aircraft starts [in it or on the floor behind it](#2-the-start) |
| `gate` | red and white | intermediate gate; must be flown through in order |
| `finish` | black and white | stops the clock and ends the run |

**Laps.** A course can be a closed loop that is flown several times. It has no finish gate: the start gate ends every lap, and the last one ends the run. The coast is such a course, with two laps. The gates turn red again at the start of a lap, and the start gate turns red when it is the next one. The display shows the lap (*lap 1/2*), and every split belongs to a lap. The computed line and a ghost fly all laps.

A violet line connects the gates from start to finish, or once around the loop. It is a smooth curve that crosses every gate at a right angle (so it is level in upright gates and climbs or falls through [tilted](gates.md#1-geometry) ones), drawn a little below the gate centres so that it does not block the view through them. It shows where to go next. It is not the fastest line.

The filling of a gate is **red** until the gate counts and **green** afterwards. The next gate pulses.

## 2. The start

There are two start positions for a timed run:

| Start position | Offered to | The aircraft |
|---|---|---|
| **Floor behind the gate** | multirotors, as their default | rests on the ground behind the start gate, pointing at it. It stands as far back as the gate is high, but at least 3 m, so the way up to the gate rises by about 45°. |
| **Start gate** | all | is placed in the centre of the start gate, pointing along it: fixed-wing aircraft in trimmed flight at cruise speed, multirotors in hover |

A quad in Acro mode hardly stays in the opening of the gate while the pilot gets ready to fly, hence the floor. From there the start gate has to be flown through first, like every other gate. It gives no split time. A run without it fails.

The simulation is on HOLD until the pilot is ready. The 3 s countdown begins only when the pilot asks for it, in one of two ways:
- press the start key (**Enter**)
- **throttle gesture**: raise the throttle above 50 % and drop it back to zero (5 % or less). The throttle has to rise through 50 % while the start window is open, so a stick that is already up does not start anything.

The clock starts with the first simulated step after the countdown, from the floor as well as in the gate. The climb is therefore part of the time, and a longer run-up gives no advantage. These are **standing** runs and the only kind that can become a personal best. Runs from the floor and from the gate are ranked separately, because they fly different distances.

**Pause.** The pause key (**Esc**) freezes the simulation and the clock at once and opens the pause window. The start key or the throttle gesture continues the flight from the same point, again after the 3 s countdown. A run stays valid through a pause. The reset key (**Ctrl + R**) goes back to the start position instead, where the start window waits again.

Both are offered only if the opening is at least 1.2 × as wide as the aircraft's span. Otherwise, or if you choose another start position, the clock starts when you fly through the start gate. Such a run is timed as **practice** and is not stored, because it may enter the gate at any speed.

## 3. The rules

A run is **successful** when all gates were flown through in order, in the right direction, and nothing was hit.

| What happens | Effect |
|---|---|
| Next gate flown through | split time, filling turns green |
| Later gate flown through too early | message; it must be flown again when it is its turn |
| Next gates flown through before the start gate (start from the floor) | message; they must be flown again after it |
| Gate flown through backwards | message; does not count |
| Gate frame or obstacle hit, or any other [crash](ground-contact-and-crashes.md#2-the-crash-flag) | the run can no longer succeed. The flight [ends 5 s later](ground-contact-and-crashes.md#the-end-of-a-flight); reaching the finish within them ends the run as failed |
| Finish flown through with a gate missing | the run ends as failed |
| Start gate flown through with a gate of the lap missing | the next lap begins, but the run can no longer succeed |

Times are exact to well below a frame: the crossing time is interpolated between the two frames on either side of the gate.

The flight goes on for 5 s after the finish and then [stops](ground-contact-and-crashes.md#the-end-of-a-flight). Crashes after a successful finish don't count. A window then lists the split times and the total. Differences to your personal best are shown next to each split (negative is faster). A failed run lists the reasons instead of a rank.

## 4. Stored runs

Every successful standing run is stored as `logs/runs/<world>-<aircraft>-<date>.json` with 30 positions and attitudes per second, the splits and the aircraft's appearance. Nothing is deleted automatically.

The **personal best** is the fastest stored run with the same world, the same aircraft, the same start position and the same **course fingerprint**. Runs from before there was a start on the floor count as flown from the gate. Runs in which your own [flight code](signal-channels.md) flew, even for a moment, are ranked separately for each program. The fingerprint is a hash of all gate positions, sizes and roles, and of the number of laps if there are any. When a course is changed its old runs stay on disk but are no longer compared.

Runs are stored even with flight recording switched off.

**Flight logs on a course** (`logs/*.jsonl.gz`, for the Analyze page) begin when the aircraft passes the start gate, or at once in a standing run, and their time starts there. They end 5 s after a [crash or the finish](ground-contact-and-crashes.md#the-end-of-a-flight), or with the next reset. The stored run ends at the finish line. Without a course the whole flight is recorded, up to 5 s after a crash.

**Every version of a map and of an aircraft's description is stored once**, in `logs/maps/` and `logs/aircraft/`. A flight only names the versions it was flown with, and the Analyze page draws the map as it was then: that of the newest ticked flight. The name holds a fingerprint of the whole content. The [fingerprint of the course](#4-stored-runs) isn't enough for that, as it covers only gates and laps, not obstacles and scenery. When the program starts, it deletes the versions that no flight in `logs/` names any more. It never deletes a flight, except empty ones.

The drawback: **a flight file isn't complete by itself.** To pass one on, take the two folders along. Without them its track is still shown, on today's version of the map.

## 5. Ghosts

A ghost is a second, half-transparent aircraft that repeats a recorded flight. It has no hitbox and is never part of the simulation; only the viewer knows it.

- **Synchronised to the race clock.** Both start at zero, so the ghost's lead is the real time difference. In a world without a course it follows the time since the reset.
- **Transparency by distance.** Far away the ghost has an opacity of 50 %. Within 8 aircraft sizes it fades, and below 1.5 sizes only 4 % remain, so it never hides the view ahead. The size is that of the larger of the two aircraft.
- At the end of its recording it disappears.

Which ghost flies is chosen on the page **Ghost and lines** of the start screen, separately for each world:

| Choice | Meaning |
|---|---|
| Automatic (default) | your personal best with the current aircraft from the current start position; without one, the computed line |
| Computed line | the course line at the aircraft's cruise speed (see below) |
| A stored run | any run on this course, also with another aircraft |
| A recorded flight | one of the 10 latest flights in this world, finished or not |

**Include ghost** in the top bar switches it on and off.

**The computed line** follows the violet line at constant speed. A multirotor flies 12 m/s, or slower if the tightest turn would need more than 8 m/s² of sideways acceleration. The bank angle is that of a coordinated turn. If the start is on the floor, it begins there with a straight climb into the start gate. It is a guide to start with. It is computed from geometry, not flown, so it does not prove that an aircraft can follow it.

## 6. Lines

Any of the same trajectories can also be drawn as a coloured line through the world, for example to follow the path of a better run. Any number can be shown at once, with or without a ghost.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Course roles, order, clock, splits, result | done (`sim/race.py`, tested) | — |
| Start in the start gate, for multirotors also on the floor behind it; countdown on Enter or throttle gesture; pause | done (our models and JSBSim) | — |
| Stored runs, personal best per world, aircraft and course | done (`viz/runs.py`, tested) | managing runs (rename, delete) in the viewer: **open** |
| Compressed flight logs; maps and aircraft kept once per version, own map in the replay | done (tested) | — |
| Ghost with distance fading, lines, result window | done (viewer) | several ghosts at once: possible |
| Computed line | geometric, constant speed | time-optimal line from the differentiable model: **open** |
| Laps on a closed course | done (`World.laps`, tested) | — |
