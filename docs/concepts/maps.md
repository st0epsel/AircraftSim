# Map files

Code: [sim/maps.py](../../src/aircraftsim/sim/maps.py) (format, checks, versions), [viz/maps_api.py](../../src/aircraftsim/viz/maps_api.py) (routes, hints), [viz/swiss.py](../../src/aircraftsim/viz/swiss.py) (the link to swissloader), [viz/static/js/maps.js](../../src/aircraftsim/viz/static/js/maps.js) (the page).

A **map** is a JSON file. From it comes a [world](worlds.md): gates, obstacles, ground, decoration. Gates are placed with the mouse on the map page; everything else you edit in the file, in an editor of your choice. The program shows it, checks it and keeps the last valid version. The guide is [Making maps](../making-maps.md).

## 1. Where the files are

| Folder | Contents |
|---|---|
| `src/aircraftsim/maps/` | the maps that come with the program |
| `maps/` | yours, not in git. A map with the name of a shipped one takes its place |
| `maps/<name>.jpg` | the map's picture in the start window, also of shipped maps (section 8) |
| `maps/landscapes/<name>/` | landscapes made by swissloader: previews and finished ones |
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
| `landscape` | name of a folder in `maps/landscapes/`: real ground, woods, houses and sky (section 7) | none: flat ground |
| `runway`, `trees` | 800 × 30 m runway north of the origin; scattered trees (decoration) | `true` |
| `gate_size` | opening of all gates, width and height | `[8, 5]` |
| `gates` | `at` (north, east, up: the middle of the opening), `heading`, `tilt` (degrees by which the way through climbs, negative: falls), `size` for one of another size | none: free flight |
| `laps` | > 0: a loop without a finish gate | 0 |
| `made_for` | names of aircraft | none |
| `objects` | section 4 | none |
| `areas` | other ground, only a colour: `outline` with at least three corners, or `strip` along the course | none |
| `pilot` | eyes of the RC pilot: north, east, up | `[60, -40, 1.7]` |
| `picture` | camera of the map's picture: `from` and `to` | behind the start gate |
| `tree_free` | no trees here: north from, to, east from, to | around everything on the map |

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
4. No gate opening reaches below flat ground. In a landscape this is only a hint, because its ground can be built anew.
5. At most 3000 obstacles, 200 gates and 2 MB.

The JSON schema `map.schema.json`, made from the same definitions, lets an editor check point 2 while you type. Points 3 to 5 only the program can check.

**Hints** never make a file invalid: the place on the floor behind the start gate isn't free; an obstacle is nearer than 3 m to the course line (or half a gate's width, if that is less); a bend needs more than 60° of bank from an aircraft of `made_for` at cruise speed; an aircraft of `made_for` doesn't fit through the start gate, or isn't there. In a landscape also: it is only a preview; a gate stands in the ground, a tree or a house; the course line runs through the ground, a tree, a house or a wire.

## 6. Versions

- **Every valid version** that is read is kept as the last valid one. A broken file never replaces it, and the map flies on in this version, also after a new start of the program.
- **Revert** writes the last valid version, or the one from when the page was opened, over the file. The text that was there goes to `<name>.replaced.json`.
- The program writes to a map file only when you ask for it: new, copy, revert, reset, and with every change of the gates on the page. That replaces only the values of `gates` and `laps`; all other lines stay as you wrote them. It is refused if the result isn't valid, or if the file was changed in the meantime. *Undo* goes back step by step until the page is closed; after that there is still the version from when it was opened. Opening a shipped map puts a copy into `maps/`.
- If a file isn't correct JSON, it is read again after 0.1 s before this counts: the editor may be in the middle of saving.

**In flight** a new version waits for the next reset, so nothing changes around a flying aircraft. When gates change, the course has a new fingerprint, and earlier times don't count for it ([races](races.md)).

## 7. Landscapes

A **landscape** is a folder with a square of real country: terrain, photo, woods, houses, power lines and sky. swissloader makes it (section 9); its `docs/format.md` describes the files. AircraftSim only reads it, draws it ([landscape/](../../src/aircraftsim/viz/static/js/landscape/index.js)) and makes it solid ([solid.py](../../src/aircraftsim/sim/solid.py)), so flying needs neither swissloader nor the internet. Several maps can share one.

- **Coordinates:** its middle is the origin of the map, its height 0 is the height of the ground there. Much of the ground therefore lies above or below 0.
- **With a landscape** `ground`, `areas`, `runway` and `trees` don't count. Gates and objects stay as they are.
- **Missing, or of another format:** the map page gives a hint, and the map flies over flat ground.
- **Solid:** you land on the ground that you see, on slopes as well. Trees, houses, wires, boulders, and towers and hubs of wind turbines end the flight ([worlds](worlds.md#2-obstacles)).
- **Wind turbines** turn so that the tips of the blades move with 60 m/s, all of them facing south-west. The graphics card turns them; each has its own rate, so that the wind at its place can set it later. The blades aren't solid. Outside the square the coarse mountains of the horizon are the ground.
- **Starts:** in the gate, and for multirotors on a level free place near it, if there is one. Without a course every start is at a level free place near the middle of the map, with a free way ahead.
- **Air density** is that of sea level, whatever the real height of the place.
- While it is drawn, the picture gets less sharp if the graphics card can't keep up with 60 pictures a second.
- The sources in `landscape.json` have to be shown; they are at the lower edge of the flight view.

**Depth.** All views that can show a landscape use the usual depth buffer with the limits `NEAR` (0.15 m) and `FAR` (60 km); distant mountains get a thin range of their own at its end. In the cockpit the own aircraft is nearer than that, so it is drawn afterwards, on top. A logarithmic buffer, as the aircraft editor has it, would have to compute the depth of every pixel of every leaf.

## 8. Pictures

Every map has one still picture, drawn by the same renderer as the flight, from the camera `picture`. The start window shows the file and doesn't have to load landscapes for it. A chosen landscape is loaded once the start window has been at rest for 3 s, or at once with *Fly*.

- **When it is made:** on closing the map page, if it is missing or older than the map's file or its landscape. Maps on flat ground also when they are first shown; landscapes when their map is chosen, once they are loaded.
- **Until then** a landscape shows its aerial photo.

## 9. Landscapes from swissloader

[swissloader](https://github.com/st0epsel/swissloader) is a program of its own and optional. It is found if it is installed in the same environment, in the folder next to this one, or in the folder that `SWISSLOADER` names. It runs as a separate process that takes one line of JSON and answers with lines about its progress.

1. **Preview:** a place (Swiss coordinates, or latitude and longitude) and a size of 1 to 5 km give a folder with terrain, aerial photo and the real trees, houses, masts and cables as simple shapes. That takes some seconds. It is solid like a finished landscape, so the hints are right, and it can be flown.
2. **Gates** are placed on it.
3. **Build:** the finished landscape with full detail near the course. It takes some minutes and up to 5 GB of memory, in the background.

- **The page keeps the simple view**, also after the build, because it runs on any computer. It then reads the finished landscape's terrain, photo, houses and measured trees, so heights are right. *Show built map (requires beefy PC)* draws it as in flight; the browser remembers the choice.
- **Gates stand on the ground at the lowest:** the page lifts a gate whose lower side would be in the ground anywhere along its width. A file may still say otherwise; from 0.5 m on there is a hint.
- **Nothing is lost:** the work happens beside the folder, and takes its place only when it is complete and valid. After an error, a cancel or the end of the program the one from before is still there.
- **Shared landscapes** aren't built over: the map gets a new one.
- **The format number** has to be the same in both programs. It is checked after the work and whenever a landscape is opened.
- **Another revision:** a landscape that was built again counts as a new version of its maps.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| All maps as files, rules, checks with line numbers, schema | done (tested) | — |
| Last valid version, reverts | done (tested) | — |
| Page that follows the file, hints | done (tested) | — |
| Gates: add, drag, turn, raise, tilt, delete, undo with the mouse or keys | done (file and routes tested) | — |
| Moving other objects with the mouse | — | not wanted for now |
| Landscapes from swissloader: preview, build, cancel | done (tested with a stand-in) | version pinned as an optional dependency, once swissloader has one |
| A picture for every map | done (tested) | — |
| Landscapes: drawn, file route, hint if missing | done (tested) | — |
| Landscapes: solid ground, trees, houses, wires | done (tested) | air density at the height of the place |
| Hills, 3D models as obstacles | — | open ([worlds](worlds.md#4-differentiability-and-richer-worlds)) |
