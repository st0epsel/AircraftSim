# Map files

Code: [sim/maps.py](../../src/aircraftsim/sim/maps.py) (format, checks, versions), [viz/maps_api.py](../../src/aircraftsim/viz/maps_api.py) (routes, hints), [viz/static/js/maps.js](../../src/aircraftsim/viz/static/js/maps.js) (the page).

A **map** is a JSON file. From it comes a [world](worlds.md): gates, obstacles, ground, decoration. You edit the file in an editor of your choice; the program shows it, checks it and keeps the last valid version. The guide is [Making maps](../making-maps.md).

## 1. Where the files are

| Folder | Contents |
|---|---|
| `src/aircraftsim/maps/` | the maps that come with the program |
| `maps/` | yours, not in git. A map with the name of a shipped one takes its place |
| `maps/.versions/` | kept by the program: `<name>.json` last valid version, `<name>.opened.json` the one when the map page was opened, `<name>.replaced.json` the text that a revert replaced, `<name>.deleted.json` |

The file name is the name of the map: small letters, digits, `_` and `-`. All maps have the same format, and there is no other difference between yours and the shipped ones.

## 2. Coordinates

Positions are **metres north, east and up** from the origin; directions are **degrees** clockwise from north. Only the file is like this. Reading it gives NED and radians, as everywhere else in the program.

`at` is `[north, east]` or a **place on the course**:

`{"between": [2, 3], "share": 0.5, "right": 9, "ahead": 0}`

It is the point at this share of the course line between two gates, moved to the right of the direction of flight (negative: left) and ahead. Gates are counted from 0, the start gate. A `heading` is then measured from the direction of flight, not from north. Such an object moves with its gates.

## 3. The file

| Field | Meaning | If missing |
|---|---|---|
| `format` | 1 | required |
| `title`, `description` | texts of the menu | title required |
| `ground` | `grass`, `sand`, `concrete`, `water` | `grass` |
| `runway`, `trees` | 800 × 30 m runway north of the origin; scattered trees (decoration) | `true` |
| `landscape` | folder in `landscapes/` with [real terrain](worlds.md#5-landscapes) in place of the flat ground | flat ground |
| `gate_size` | opening of all gates, width and height | `[8, 5]` |
| `gates` | `at` (north, east, up: the middle of the opening), `heading`, `tilt` (degrees by which the way through it climbs, negative: falls; 0), `size` for one of another size | none: free flight |
| `laps` | > 0: a loop without a finish gate | 0 |
| `made_for` | names of aircraft | none |
| `objects` | section 4 | none |
| `areas` | other ground, only a colour: `outline` with at least three corners, or `strip` along the course | none |
| `pilot` | eyes of the RC pilot: north, east, up | `[60, -40, 1.7]`; in a landscape 25 m to the right of the start gate |
| `picture` | camera of the map's picture: `from` and `to` | behind the start gate |
| `tree_free` | no trees here: north from, to, east from, to | around everything on the map |

**In a landscape** all heights count from its origin, which lies somewhere on the terrain, so they can be negative. `runway`, `trees` and `ground` mean nothing there, and `objects` and `areas` aren't possible yet.

The first gate is the start and the last one the finish; with `laps`, start and finish are the same gate ([races](races.md)). Every entry may have a `note`, because JSON has no comments.

## 4. Objects

| `type` | Fields |
|---|---|
| `box` | `at`, `size` (along the heading, across, up), `heading`, `bottom` (height of the lower side, 0), `look` |
| `cylinder` | `at`, `radius`, `height`, `bottom`, `look`; always vertical |
| `flag` | `at`, `top`, `size`, `heading`; decoration |
| `building` | a hut with a door and two windows to fly through: `at`, `size`, `heading` |
| `walls` | pieces of wall beside the course |
| `forest` | pines on both sides of the course |
| `blocks` | blocks of a city |

The last four are **rules**: one entry, many obstacles. Random numbers come from the entry's `seed`, so the same file always gives the same map. With `L` the course line from gate `from` to gate `to` (all of it, if missing), sampled every metre:

- **`walls`:** `L` is made longer by `before` and `after` metres at its ends. Every `step` metres and on each of the `sides` stands a box of `thickness`, its near side `distance` + 0…3 m from the line, its height random within `heights`. Its length is `step · max(0.35, 1 ∓ κ·(offset + thickness/2)) + 5`, κ the curvature of the line, so pieces on the outside of a bend are longer.
- **`forest`:** every `spacing` metres and on each side a pine with probability `density`, at a random `distance` from the line and with a random height within `heights`. It ends `stop_before` metres before the end of `L`.
- **`keep_clear`** (both): leaves out everything nearer than this to the *whole* course at that height, that is, unless its top is at least 7 m below the line.
- **`blocks`:** `rows` × `columns` blocks, `spacing` metres apart, the first one at `at`. With probability `houses` a block has four houses, otherwise one tower.

What is drawn is exactly what can be hit ([obstacles](worlds.md#2-obstacles)).

## 5. Valid or not

A file is **valid** if all of this holds. Otherwise every error is shown with its line.

1. It is correct JSON, without a key that occurs twice.
2. All fields are known, all required ones are there, and values are within their limits.
3. Gate numbers exist; two gates that follow each other aren't in the same place; a course has at least two gates, with `laps` three.
4. No gate opening reaches below the ground.
5. At most 3000 obstacles, 200 gates and 2 MB.
6. The landscape is there. Its folder is looked for when the map is read: after adding one, start the program again.

The JSON schema `map.schema.json`, made from the same definitions, lets an editor check point 2 while you type. Points 3 to 6 only the program can check.

**Hints** never make a file invalid: the place on the floor behind the start gate isn't free; an obstacle is nearer than 3 m to the course line (or half a gate's width, if that is less); a bend needs more than 60° of bank from an aircraft of `made_for` at cruise speed; an aircraft of `made_for` doesn't fit through the start gate, or isn't there.

## 6. Versions

- **Every valid version** that is read is kept as the last valid one. A broken file never replaces it, and the map flies on in this version, also after a new start of the program.
- **Revert** writes the last valid version, or the one from when the page was opened, over the file. The text that was there goes to `<name>.replaced.json`.
- The program writes to a map file only when you ask for it: new, copy, revert, reset. Opening a shipped map puts a copy into `maps/`.
- If a file isn't correct JSON, it is read again after 0.1 s before this counts: the editor may be in the middle of saving.

**In flight** a new version waits for the next reset, so nothing changes around a flying aircraft. When gates change, the course has a new fingerprint, and earlier times don't count for it ([races](races.md)).

## Status

| Concept | Code today | Target / open |
|---|---|---|
| All maps as files, rules, checks with line numbers, schema | done (tested) | — |
| Last valid version, reverts | done (tested) | — |
| Page that follows the file, hints | done (tested) | — |
| Moving objects with the mouse | — | not wanted for now |
| Maps in a landscape | gates, laps, pilot (tested) | `objects`, `areas`; terrain on the map page and in the pictures |
| 3D models as obstacles | only houses of a landscape | open ([worlds](worlds.md#4-differentiability-and-richer-worlds)) |
