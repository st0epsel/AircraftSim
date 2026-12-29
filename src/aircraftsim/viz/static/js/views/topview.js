// 2D top view (north up, east right): tracks, grid with metric labels, scale bar,
// start/end markers and the scrubbed position. Wheel = zoom, drag = pan, dbl-click = fit.
// Without an info element it is a plain small map without texts (start screen).
import { TrajStore, indexAt } from "../store.js";

function niceStep(span) {
  const raw = span / 8;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 5, 10]) if (raw <= m * p) return m * p;
  return 10 * p;
}

export class TopView {
  constructor(canvas, store, info) {
    this.canvas = canvas;
    this.store = store;
    this.info = info;
    this.view = null; // {cx (east), cy (north), scale px/m}
    this.drawnVersion = -1;
    this.drawnScrub = -1;
    this.dirty = true;
    this.share = 0.05; // length of the aircraft, as a share of the map
    this.gates = [];
    this.obstacles = [];
    this.line = [];
    this.runway = true;
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (!this.view) return;
      const f = Math.exp(-e.deltaY * 0.0015);
      const [wx, wy] = this.toWorld(e.offsetX, e.offsetY);
      this.view.scale *= f;
      this.view.cx = wx - (e.offsetX - this.w / 2) / this.view.scale;
      this.view.cy = wy + (e.offsetY - this.h / 2) / this.view.scale;
      this.dirty = true;
    }, { passive: false });
    let drag = null;
    canvas.addEventListener("mousedown", (e) => { drag = [e.offsetX, e.offsetY]; });
    addEventListener("mouseup", () => { drag = null; });
    canvas.addEventListener("mousemove", (e) => {
      if (!drag || !this.view) return;
      this.view.cx -= (e.offsetX - drag[0]) / this.view.scale;
      this.view.cy += (e.offsetY - drag[1]) / this.view.scale;
      drag = [e.offsetX, e.offsetY];
      this.dirty = true;
    });
    canvas.addEventListener("dblclick", () => { this.view = null; this.dirty = true; });
    new ResizeObserver(() => { this.dirty = true; }).observe(canvas);
  }

  setWorld(world) {
    this.gates = world.gates || [];
    this.obstacles = world.obstacles || [];
    this.line = world.line || [];
    this.runway = world.runway !== false;
    this.view = null; // fit again
    this.dirty = true;
  }

  setAircraftSize(share) { this.share = share; this.dirty = true; }

  toScreen(e, n) { return [this.w / 2 + (e - this.view.cx) * this.view.scale, this.h / 2 - (n - this.view.cy) * this.view.scale]; }
  toWorld(x, y) { return [this.view.cx + (x - this.w / 2) / this.view.scale, this.view.cy - (y - this.h / 2) / this.view.scale]; }

  fit(eps) {
    let e0 = Infinity, e1 = -Infinity, n0 = Infinity, n1 = -Infinity;
    for (const ep of eps) for (const p of ep.pos) {
      e0 = Math.min(e0, p[1]); e1 = Math.max(e1, p[1]); n0 = Math.min(n0, p[0]); n1 = Math.max(n1, p[0]);
    }
    for (const p of this.line) { // the whole course, however short the flight
      e0 = Math.min(e0, p[1]); e1 = Math.max(e1, p[1]); n0 = Math.min(n0, p[0]); n1 = Math.max(n1, p[0]);
    }
    if (!Number.isFinite(e0)) { e0 = -100; e1 = 100; n0 = -100; n1 = 100; }
    this.extent = Math.max(e1 - e0, n1 - n0, 20); // m, the largest side of the map
    const span = this.extent * 1.15;
    this.view = { cx: (e0 + e1) / 2, cy: (n0 + n1) / 2, scale: Math.min(this.w, this.h) / span };
  }

  render() {
    const c = this.canvas;
    const dpr = Math.min(devicePixelRatio, 2);
    const w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    const scrub = this.store.scrub;
    if (!this.dirty && this.drawnVersion === this.store.version && this.drawnScrub === scrub) return;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = w * dpr; c.height = h * dpr; }
    this.w = w; this.h = h;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const eps = this.store.episodes(), texts = !!this.info;
    if (!this.view) this.fit(eps);
    g.fillStyle = "#11151c"; g.fillRect(0, 0, w, h);

    // Grid
    const span = w / this.view.scale;
    const step = niceStep(span);
    const [we0, wn1] = this.toWorld(0, 0), [we1, wn0] = this.toWorld(w, h);
    g.strokeStyle = "#232b38"; g.lineWidth = 1; g.fillStyle = "#5c6a80"; g.font = "11px sans-serif";
    for (let e = Math.ceil(we0 / step) * step; e <= we1; e += step) {
      const [x] = this.toScreen(e, 0); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
      if (texts) g.fillText(`${e.toFixed(0)}`, x + 3, h - 6);
    }
    for (let n = Math.ceil(wn0 / step) * step; n <= wn1; n += step) {
      const [, y] = this.toScreen(0, n); g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke();
      if (texts) g.fillText(`${n.toFixed(0)}`, 4, y - 3);
    }
    // Runway outline at the origin (800 m x 30 m, heading north)
    const [rx0, ry0] = this.toScreen(-15, -60), [rx1, ry1] = this.toScreen(15, 740);
    if (this.runway) { g.fillStyle = "#2a2f36"; g.fillRect(rx0, ry1, rx1 - rx0, ry0 - ry1); }

    // Obstacles: outlines of the boxes, dots for poles
    g.fillStyle = "#6d7788";
    for (const o of this.obstacles) {
      if (o.type === "cylinder") {
        const [x, y] = this.toScreen(o.base[1], o.base[0]);
        g.beginPath(); g.arc(x, y, Math.max(2.5, o.r * this.view.scale), 0, Math.PI * 2); g.fill();
      } else {
        const [x, y] = this.toScreen(o.center[1], o.center[0]), k = this.view.scale;
        g.save(); g.translate(x, y); g.rotate(o.yaw);
        g.fillRect((-o.size[1] / 2) * k, (-o.size[0] / 2) * k, o.size[1] * k, o.size[0] * k);
        g.restore();
      }
    }

    // Course line, then the gates: a bar across the opening and a tick in the direction of passage
    if (this.line.length) {
      g.strokeStyle = "#a44dff"; g.lineWidth = 1.5; g.beginPath();
      this.line.forEach((p, i) => { const [x, y] = this.toScreen(p[1], p[0]); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
      g.stroke();
    }
    for (const gd of this.gates) {
      const [n, e] = gd.center, c = Math.cos(gd.heading), s = Math.sin(gd.heading), hw = gd.width / 2;
      const [x0, y0] = this.toScreen(e - c * hw, n + s * hw), [x1, y1] = this.toScreen(e + c * hw, n - s * hw);
      g.strokeStyle = { start: "#3f86ff", finish: "#ffffff" }[gd.role] || "#e23b3b"; g.lineWidth = 4; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      const [xm, ym] = this.toScreen(e, n), [xa, ya] = this.toScreen(e + s * gd.width * 0.4, n + c * gd.width * 0.4);
      g.strokeStyle = "#f4f4f4"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(xm, ym); g.lineTo(xa, ya); g.stroke();
      if (texts) { g.fillStyle = "#e6e9ef"; g.fillText(gd.name, x1 + 4, y1); }
    }

    // Tracks
    const time = this.store.scrubTime(eps);
    for (const ep of eps) {
      if (ep.pos.length < 2) continue;
      g.strokeStyle = ep.color; g.lineWidth = 1.8;
      const track = (from, to) => {
        g.beginPath();
        for (let i = from; i < to; i++) { const [x, y] = this.toScreen(ep.pos[i][1], ep.pos[i][0]); if (i > from) g.lineTo(x, y); else g.moveTo(x, y); }
        g.stroke();
      };
      track(0, ep.end);
      if (ep.end < ep.pos.length) { g.globalAlpha = 0.3; track(Math.max(0, ep.end - 1), ep.pos.length); g.globalAlpha = 1; }
      const [sx, sy] = this.toScreen(ep.pos[0][1], ep.pos[0][0]);
      g.fillStyle = ep.color; g.beginPath(); g.arc(sx, sy, 4, 0, Math.PI * 2); g.fill();
      const last = ep.pos[ep.pos.length - 1];
      const [ex, ey] = this.toScreen(last[1], last[0]);
      if (ep.end === ep.pos.length && !ep.crash) g.fillRect(ex - 3, ey - 3, 6, 6);
      if (ep.crash) {
        const [x, y] = this.toScreen(ep.crash.pos[1], ep.crash.pos[0]);
        for (const [color, width] of [["#11151c", 6], ["#ff3b30", 3]]) {
          g.strokeStyle = color; g.lineWidth = width; g.beginPath();
          g.moveTo(x - 6, y - 6); g.lineTo(x + 6, y + 6); g.moveTo(x + 6, y - 6); g.lineTo(x - 6, y + 6); g.stroke();
        }
        if (texts && eps.length < 9) {
          const text = TrajStore.reason(ep.crash);
          g.fillStyle = "#11151ccc"; g.fillRect(x + 9, y - 9, g.measureText(text).width + 8, 17);
          g.fillStyle = "#ff8a80"; g.fillText(text, x + 13, y + 4);
        }
      }
      // Scrubbed position: triangle pointing along the heading, equally large for every aircraft
      const i = indexAt(ep.t, time);
      if (i >= 0) {
        const p = ep.pos[i];
        let psi = 0;
        if (ep.quat) { const [qw, qx, qy, qz] = ep.quat[i]; psi = Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)); }
        else if (i > 0) { psi = Math.atan2(p[1] - ep.pos[i - 1][1], p[0] - ep.pos[i - 1][0]); }
        const [x, y] = this.toScreen(p[1], p[0]);
        const k = Math.max(6, this.share * this.extent * this.view.scale) / 16; // the triangle is 16 long
        g.save(); g.translate(x, y); g.rotate(psi); g.scale(k, k);
        g.fillStyle = "#fff"; g.beginPath(); g.moveTo(0, -9); g.lineTo(6, 7); g.lineTo(-6, 7); g.closePath(); g.fill();
        g.strokeStyle = ep.color; g.lineWidth = 2 / k; g.stroke(); // tells them apart where they overlap
        g.restore();
      }
    }
    this.drawnVersion = this.store.version; this.drawnScrub = scrub; this.dirty = false;
    if (!texts) return;
    // Scale bar + north arrow
    const barM = niceStep(span / 2), barPx = barM * this.view.scale;
    g.strokeStyle = "#e6e9ef"; g.lineWidth = 2; g.beginPath();
    g.moveTo(w - 20 - barPx, h - 20); g.lineTo(w - 20, h - 20); g.stroke();
    g.fillStyle = "#e6e9ef"; g.textAlign = "right"; g.fillText(`${barM} m`, w - 20, h - 26); g.textAlign = "left";
    g.beginPath(); g.moveTo(w - 30, 20); g.lineTo(w - 24, 36); g.lineTo(w - 36, 36); g.closePath(); g.fill();
    g.fillText("N", w - 34, 50);
    this.info.textContent = eps.length ? `Drag to move, wheel to zoom, double-click to fit · grid ${step} m`
                                       : "Nothing selected: tick a trajectory in the list.";
  }
}
