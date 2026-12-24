// Shared trajectory store for the 3D Cube and Top views: the current live flight
// plus any number of loaded logs (each with one or more episodes).

export const PALETTE = ["#4ea1ff", "#f0883e", "#3fb950", "#d2a8ff", "#ff7b72", "#e3b341",
  "#79c0ff", "#56d364", "#ffa657", "#bc8cff", "#ffdcd7", "#a5d6ff"];

export class TrajStore {
  constructor() {
    this.live = { t: [], pos: [], quat: [] };
    this.liveVisible = true;
    this.logs = new Map(); // name -> {data, visible, color0}
    this.scrub = 1.0; // fraction of the time span; 1 = latest
    this.version = 0;
    this._lastLiveT = -1e9;
    this._colorIdx = 1;
  }
  bump() { this.version++; }
  clearLive() { this.live = { t: [], pos: [], quat: [] }; this._lastLiveT = -1e9; this.bump(); }
  addLive(f) {
    if (f.t < this._lastLiveT) this.clearLive();
    if (f.t - this._lastLiveT < 1 / 30) return;
    this._lastLiveT = f.t;
    this.live.t.push(f.t); this.live.pos.push(f.pos); this.live.quat.push(f.quat);
    if (this.live.t.length > 40000) { for (const k of ["t", "pos", "quat"]) this.live[k].splice(0, 10000); }
    this.bump();
  }
  setLog(name, data, visible = true) {
    const prev = this.logs.get(name);
    const color0 = prev ? prev.color0 : (this._colorIdx++ % PALETTE.length);
    this.logs.set(name, { data, visible, color0 });
    this.bump();
  }
  setVisible(name, visible) { const l = this.logs.get(name); if (l) { l.visible = visible; this.bump(); } }

  episodes() {
    const out = [];
    if (this.liveVisible && this.live.t.length > 1) {
      out.push({ name: "live", color: "#ffffff", t: this.live.t, pos: this.live.pos, quat: this.live.quat, live: true });
    }
    for (const [name, l] of this.logs) {
      if (!l.visible || !l.data) continue;
      l.data.episodes.forEach((ep, i) => {
        out.push({ name: `${name}#${i}`, color: PALETTE[(l.color0 + i) % PALETTE.length], ...ep });
      });
    }
    return out;
  }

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
