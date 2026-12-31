# Making maps

A map is a text file. You change it in VS Code; the program shows it next to it and tells you when something is wrong. What every field means exactly is in [Map files](concepts/maps.md).

## 1. The first map

1. Start screen → *Map* → **New map** (or **Edit** or **Copy** on any other one).
2. The page shows the map and, on the right, the path of its file in `maps/`. **Copy: open in VS Code** gives you a command for the terminal inside VS Code.
3. Change a number, save, and look at the picture: what changed lights up in yellow for a moment.

Switch on *File → Auto Save* in VS Code and the picture follows while you type.

**In the picture** you can only look: turn with the left mouse button, move with the right one, zoom with the wheel; *From above*; *Along the course* with the slider. The numbers at the bottom left are north and east under the pointer, for typing into the file. A click on something shows its line in the file.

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
- **Gates** are in the order of flight, the first is the start and the last the finish. `at` is the middle of the opening. `tilt` leans a gate for a climb (`"tilt": 6`) or a descent (`-6`), in degrees; without it the course line is level in the gate. For a loop add `"laps": 2`; then the start gate is also the finish.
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

## 5. Flying it

**Fly this map**, or choose it on the page *Map*. If you save a change during a flight, it counts from the next reset. When you move gates, your earlier times don't count any more, because it is another course; when you only change obstacles, they do.

A map that comes with the program becomes a file of yours when you press **Edit**. **Reset** on the map page brings back the original.
