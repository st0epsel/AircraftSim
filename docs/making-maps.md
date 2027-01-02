# Making maps

A map is a text file. You place its gates with the mouse on the map page, and change everything else in VS Code; the program shows it and tells you when something is wrong. What every field means exactly is in [Map files](concepts/maps.md).

## 1. The first map

1. Start screen → *Map* → **New map** → **Manual** (or **Edit** or **Copy** on any other map). **Switzerland** is explained [below](#a-real-place-in-switzerland).
2. The page shows the map and, on the right, the path of its file in `maps/`. **Copy: open in VS Code** gives you a command for the terminal inside VS Code.
3. Change a number, save, and look at the picture: what changed lights up in yellow for a moment.

Switch on *File → Auto Save* in VS Code and the picture follows while you type.

**Gates.** Every change is written into the file at once, and **Undo** takes it back.

| | |
|---|---|
| add | **Add gates**, then click on the ground, once for each. They come after the chosen gate, or last, and look along the course. Esc ends it |
| move | drag the gate, or its arrows with **Move**; the height above the ground stays. A gate never goes into the ground: it stops standing on it |
| raise | the arrow that points up, drag the gate with Shift, or arrow up and down |
| turn | **Rotate** (`R` switches), then drag the level ring; or arrow left and right; with Shift in larger steps |
| tilt | **Rotate**, then drag the upright ring, so that the way through climbs or falls; or Page Up and Page Down, with Shift in larger steps. At most 80° |
| delete | `Del` |
| exact values, tilt, size, laps | on the right |

**Looking around:** turn with the left mouse button and move with the right one. What is under the pointer stays under it, near or far. The wheel goes to what is under the pointer, by the same share of the way with every notch. A double-click on a gate, or **Go there**, flies to it. *From above* shows everything. **Along the course** flies through all gates: Space pauses, the wheel changes the speed, the slider jumps; *Free* stops where you are, so that you can change the gate in front of you. The numbers at the bottom left are north and east under the pointer, for typing into the file. A click on something shows its line in the file.

## 2. A whole map

```json
{
  "$schema": "./map.schema.json",
  "format": 1,
  "title": "Two towers",
  "ground": "concrete",
  "runway": false,
  "trees": false,
  "gate_size": [6, 4],
  "gates": [
    {"at": [0, 0, 8], "heading": 0},
    {"at": [80, 10, 12], "heading": 20},
    {"at": [140, 70, 8], "heading": 80},
    {"at": [130, 160, 10], "heading": 110}
  ],
  "objects": [
    {"type": "box", "name": "tower", "at": [100, 55], "size": [14, 14, 40], "look": "tower"},
    {"type": "box", "name": "bridge", "at": {"between": [2, 3]}, "size": [5, 40, 3], "bottom": 16, "look": "bridge"},
    {"type": "cylinder", "at": {"between": [0, 1], "share": 0.6, "right": 9}, "radius": 1, "height": 20, "look": "pillar"}
  ]
}
```

- **Positions** are north, east, up in metres; **directions** are degrees from north, clockwise.
- **Gates** are in the order of flight, the first is the start and the last the finish. `at` is the middle of the opening. For a loop add `"laps": 2`; then the start gate is also the finish.
- **Objects** stand on the ground. `bottom` lifts them.
- `{"between": [2, 3]}` puts something on the way from gate 2 to gate 3. `share` says how far along, `right` how far beside the line. It moves along when you move the gates. Its `heading` counts from the direction of flight, so a bridge without a heading goes straight across.
- **Your notes** go into `"note": "..."`, in any entry. JSON has no comments.

## 3. Many at once

These entries make many obstacles each. Put them into `objects`:

```json
[
  {"type": "walls", "distance": 19, "thickness": 16, "heights": [34, 58], "look": "rock", "seed": 3},
  {"type": "forest", "from": 0, "to": 2, "distance": [12, 25], "density": 0.5},
  {"type": "blocks", "at": [-100, 250], "rows": 2, "columns": 3, "spacing": 100},
  {"type": "building", "at": [40, -30], "heading": 90}
]
```

Another `seed` gives another arrangement. If walls stand in the way where a course comes back past itself, add `"keep_clear": 15`: nothing is built nearer than that to any part of the course.

## 4. When the file has an error

The picture stays as it was, and the list on the right says what is wrong in which line. While the file has an error, the map still flies in its last valid version.

- **Back to the last valid version** overwrites the file with it.
- **Back to when I opened it** undoes everything since you opened the page.

In both cases the text that was in the file is kept as `maps/.versions/<name>.replaced.json`. For single steps back use *Undo* in VS Code.

VS Code itself underlines unknown fields and wrong values and suggests names while you type, because of the line with `$schema`. Leave that line and `map.schema.json` where they are.

**Hints** are no errors: something is very close to the course line, or a bend is tight for the aircraft in `made_for`. The map flies all the same.

## 5. Real country

### A real place in Switzerland

1. Start screen → *Map* → **New map** → **Switzerland**: type the coordinates of the middle, as Swiss coordinates or as latitude and longitude, and choose a size. This needs the program swissloader in the folder next to AircraftSim, and the internet.
2. After some seconds you see the preview: real terrain with its photo, trees, houses and power lines as simple shapes. Place the gates on it. Hints on the right name gates in the ground, a tree or a house, and where the course line runs into something.
3. **Build the landscape** makes the finished one, with full detail along the course. It takes some minutes and up to 5 GB of memory; you can leave the page or fly another map in the meantime, or cancel.
4. If you move the course far away later, **Build again**.

In the file, `"landscape": "buergenstock"` puts the map on a square of Switzerland, with its hills, woods, houses and sky. The folder of this name has to be in `maps/landscapes/`; by hand, swissloader makes it with:

```bash
uv run maploader --out ../AircraftSim/maps/landscapes piece buergenstock
```

Heights then count from the ground in the middle of the square, and hills can be much higher. Ground, trees, houses and wires are solid, and the map page warns when a gate or the course line touches them ([Map files, section 7](concepts/maps.md#7-landscapes)).

## 6. Flying it

**Fly this map**, or choose it on the page *Map*. If you save a change during a flight, it counts from the next reset. When you move gates, your earlier times don't count any more, because it is another course; when you only change obstacles, they do.

A map that comes with the program becomes a file of yours when you press **Edit**. **Reset** on the map page brings back the original.
