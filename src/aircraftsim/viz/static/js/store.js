// Loaded trajectories for the 3D cube and the top view: any number of logs, each with one or
// more episodes, and the position of the time scrubber.

export const PALETTE = ["#4ea1ff", "#f0883e", "#3fb950", "#d2a8ff", "#ff7b72", "#e3b341",
  "#79c0ff", "#56d364", "#ffa657", "#bc8cff", "#ffdcd7", "#a5d6ff"];

export class TrajStore {
  constructor() {
    this.logs = new Map(); // name -> {data, visible, color0}
    this.wanted = []; // names to draw, loaded or not
    this.scrub = 1.0; // fraction of the time span; 1 = the end
    this.version = 0;
    this._colorIdx = 0;
  }
  setLog(name, data, visible = true) {
    const prev = this.logs.get(name);
    const color0 = prev ? prev.color0 : (this._colorIdx++ % PALETTE.length);
    this.logs.set(name, { data, visible, color0 });
    this.version++;
  }
  // Draw these and no others.
  show(names) {
    this.wanted = names;
    for (const [name, l] of this.logs) l.visible = names.includes(name);
    this.version++;
  }
  color(name) { const l = this.logs.get(name); return l ? PALETTE[l.color0] : null; }

  episodes() {
    const out = [];
    for (const [name, l] of this.logs) {
      if (!l.visible) continue;
      const visual = ((l.data.meta || {}).info || {}).visual || {};
      l.data.episodes.forEach((ep, i) => {
        // end: number of points up to the crash. Older logs go on after it.
        const end = ep.crash ? ep.t.filter((t) => t <= ep.crash.t + 1e-3).length : ep.t.length;
        out.push({ name: `${name}#${i}`, color: PALETTE[(l.color0 + i) % PALETTE.length], visual, ...ep, end });
      });
    }
    return out;
  }

  // What happened, in a few words.
  static reason(crash) { return crash.msg.replace(/^CRASH:\s*/, "").replace(/\s*\(limit.*$/, ""); }

  timeSpan(eps = this.episodes()) {
    let t0 = Infinity, t1 = -Infinity;
    for (const e of eps) { if (e.t.length) { t0 = Math.min(t0, e.t[0]); t1 = Math.max(t1, e.t[e.t.length - 1]); } }
    return Number.isFinite(t0) ? [t0, t1] : [0, 0];
  }
  scrubTime(eps) {
    const [t0, t1] = this.timeSpan(eps);
    return t0 + this.scrub * (t1 - t0);
  }
}

// Index of the last sample with t <= time (binary search).
export function indexAt(ts, time) {
  let lo = 0, hi = ts.length - 1;
  if (hi < 0) return -1;
  if (time >= ts[hi]) return hi;
  if (time <= ts[0]) return 0;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= time) lo = m; else hi = m; }
  return lo;
}
