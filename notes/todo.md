## Smaller flight recordings

Why: recordings take about 29 to 45 kB per second of flight. Each file is JSON text
and starts with a full copy of the map and the aircraft description.

- [ ] Store each map version once, e.g. in `logs/maps/`, named by a fingerprint of its
      whole content (gates, obstacles, scenery). Check whether the existing course
      fingerprint covers all of that.
- [ ] Recordings keep only the map's name and fingerprint. Replay uses that stored
      version, so editing a map later doesn't change old flights.
- [ ] Do the same for the aircraft description.
- [ ] Compress the recordings (e.g. gzip). Keep the current rate (60 Hz as far as
      known, check in `viz/recorder.py`).
- [ ] Old recordings with the map inside must still load.
- [ ] Delete stored map and aircraft versions that no recording uses any more.
- [ ] Measure before and after: share of map copy and of the lines per picture.
- [ ] Instead of gzip: keep writing `.jsonl` during the flight (survives a program
      crash), convert to `.npz` (binary, compressed) when the flight ends. Keep events
      and texts as a small JSON part. Measure against plain gzip first; if the
      difference is small, take gzip, because it stays readable as text.

Drawback: a recording is no longer complete on its own. To copy it to another
computer, its map and aircraft files have to go with it.

Open question: delete crashed or very short flights automatically? They were about
two thirds of the total size.