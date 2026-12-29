// FPV: the head-up display of a fighter, one full-screen canvas in green with magenta accents.
// The picture behind it is never darkened; a thin dark rim keeps the lines readable.
// The horizon, the ladder and the flight-path marker use the camera's focal length, so they
// lie exactly on the scene in the cockpit camera. In other cameras they are an instrument.
import { battery, heading, heading3, signed } from "./classic.js";

const GREEN = "#2dff55", MAGENTA = "#ff4df0", ALERT = "#ff5a4a";
const FONT = '"Roboto Condensed", "Bahnschrift", "DIN Alternate", "Arial Narrow", sans-serif';
const POINTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
const RAD = Math.PI / 180;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = (d) => ((d + 540) % 360) - 180;

export class FpvHud {
  constructor(canvas) {
    this.canvas = canvas;
    this.reset();
  }
  reset() { this.maxHeight = 0; this.accel = 0; this.last = null; this.home = null; }

  // Smoothed rate of change of the airspeed for the trend marker.
  _track(f) {
    if (this.last && f.t < this.last.t) this.reset();
    this.maxHeight = Math.max(this.maxHeight, f.height_agl);
    this.home = this.home || f.pos; // where the flight (or this display) started
    if (this.last && f.t > this.last.t) {
      const dt = f.t - this.last.t, a = 1 - Math.exp(-dt / 0.4);
      this.accel += ((f.airspeed - this.last.airspeed) / dt - this.accel) * a;
    }
    this.last = { t: f.t, airspeed: f.airspeed };
  }

  // Prepare the canvas: origin in the middle of the screen. Returns null while it has no size.
  begin(s) {
    const c = this.canvas, dpr = Math.min(devicePixelRatio, 2);
    const w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return null;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    this._track(s.f);
    const g = c.getContext("2d");
    this.g = g; this.w = w; this.h = h;
    this.k = clamp(Math.min(h / 860, w / 1200), 0.55, 1.6); // size of texts and symbols
    this.focal = h / 2 / Math.tan((s.fov / 2) * RAD); // pixels per unit tangent
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.translate(w / 2, h / 2);
    return g;
  }

  draw(s) {
    const g = this.begin(s);
    if (!g) return;
    g.shadowColor = "rgba(0,0,0,.9)"; g.shadowBlur = 4; // readable on a bright sky
    this._horizon(s.f);
    this._boresight(s);
    this._heading(s.f);
    this._speed(s.f);
    this._height(s.f);
    this._roll(s.f);
    this._status(s);
    g.shadowBlur = 0;
  }

  // ---------------------------------------------------------------- helpers
  pen(color = GREEN, width = 2, dash = []) {
    const g = this.g;
    g.strokeStyle = g.fillStyle = color; g.lineWidth = width * Math.max(0.8, this.k); g.setLineDash(dash.map((d) => d * this.k));
  }
  line(...pts) {
    const g = this.g;
    g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
  }
  text(str, x, y, size = 20, align = "center", weight = 500) {
    const g = this.g;
    g.font = `${weight} ${size * this.k}px ${FONT}`; g.textAlign = align; g.textBaseline = "middle";
    g.fillText(str, x, y);
  }
  triangle(x, y, size, angle = 0) { // open triangle, tip towards `angle` (0 = up)
    const g = this.g, s = size * this.k;
    g.save(); g.translate(x, y); g.rotate(angle);
    g.beginPath(); g.moveTo(0, -s * 0.6); g.lineTo(s * 0.6, s * 0.45); g.lineTo(-s * 0.6, s * 0.45); g.closePath(); g.stroke();
    g.restore();
  }

  // Is a point (screen axes from the centre) under the speed dial, the height tape, the pitch
  // text or the heading?
  _covered(x, y) {
    const { k } = this, [sx, sy] = this.speedAt(), [hx, hy] = this.heightAt();
    return Math.hypot(x - sx, y - sy) < 105 * k
      || (x > hx - 95 * k && x < hx + 175 * k && Math.abs(y - hy) < 170 * k)
      || (x < -150 * k && x > -290 * k && Math.abs(y) < 26 * k)
      || (Math.abs(x) < 90 * k && Math.abs(y - this.headingAt()) < 60 * k);
  }
  speedAt() { return [-Math.min(this.w * 0.3, 330 * this.k), -108 * this.k]; }
  headingAt() { return -Math.min(this.h * 0.36, 300 * this.k); }
  heightAt() { return [Math.min(this.w * 0.27, 300 * this.k), -108 * this.k]; }

  // Horizon with compass points and the pitch ladder, both rolled with the bank angle.
  _horizon(f) {
    const { g, k, focal } = this, [phi, theta, psi] = f.view || f.euler, R = Math.hypot(this.w, this.h);
    const y = (el) => -focal * Math.tan(el * RAD - theta); // elevation above the horizon [deg]
    g.save();
    g.rotate(-phi);
    const pitch = theta / RAD, inner = 78 * k, outer = 122 * k;
    if (Math.abs(pitch) < 60) {
      const y0 = y(0);
      this.pen(GREEN, 2);
      this.line([-R, y0], [-inner, y0]); this.line([inner, y0], [R, y0]);
      const hdg = heading(psi);
      POINTS.forEach((name, i) => {
        const d = wrap(i * 22.5 - hdg);
        if (Math.abs(d) > 65) return;
        const x = (focal * Math.tan(d * RAD)) / Math.cos(theta);
        this.line([x, y0], [x, y0 - 10 * k]);
        if (Math.abs(x) > inner * 0.6 || Math.abs(y0) > 60 * k) this.text(name, x, y0 - 24 * k, 17);
      });
    }
    for (let el = -90; el <= 90; el += 5) { // rungs within 25 degrees of the nose
      if (!el || Math.abs(el - pitch) > 25.5) continue;
      const ye = y(el), tick = (el > 0 ? 9 : -9) * k;
      if (Math.abs(ye) > this.h * 0.47) continue;
      this.pen(GREEN, 2, el < 0 ? [9, 6] : []);
      const cp = Math.cos(phi), sp = Math.sin(phi);
      for (const sx of [-1, 1]) {
        const xl = sx * (outer + 10 * k);
        if (this._covered(xl * cp + ye * sp, ye * cp - xl * sp)) continue;
        this.line([sx * inner, ye], [sx * outer, ye]);
        g.setLineDash([]);
        this.line([sx * outer, ye], [sx * outer, ye + tick]);
        g.setLineDash(el < 0 ? [9 * k, 6 * k] : []);
        this.text(`${el > 0 ? "+" : "−"}${Math.abs(el)}°`, sx * (outer + 27 * k), ye, 17);
      }
    }
    g.restore();
    g.setLineDash([]);
  }

  _boresight({ f, gate }) {
    const { g, k, focal } = this, r = 24 * k;
    this.pen(GREEN, 2.2);
    g.beginPath(); g.arc(0, 0, r, 0, 2 * Math.PI); g.stroke();
    for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) this.line([x * r, y * r], [x * r * 2.1, y * r * 2.1]);
    this.text(`Pitch ${(f.euler[1] / RAD).toFixed(0)} >`, -168 * k, 0, 21, "right");
    // Flight-path marker: where the aircraft is actually going.
    const v = toBody(f.look || f.quat, f.vel_ned);
    if (Math.hypot(...v) > 1.5 && v[0] > 0.2) {
      const lim = Math.min(this.w, this.h) * 0.42;
      const x = (focal * v[1]) / v[0], y = (focal * v[2]) / v[0], over = Math.max(1, Math.hypot(x, y) / lim);
      const px = x / over, py = y / over, s = 8 * k;
      this.pen(MAGENTA, 2, over > 1 ? [4, 4] : []);
      g.beginPath(); g.arc(px, py, s, 0, 2 * Math.PI); g.stroke();
      this.line([px - s, py], [px - 2.4 * s, py]); this.line([px + s, py], [px + 2.4 * s, py]); this.line([px, py - s], [px, py - 2 * s]);
      g.setLineDash([]);
    }
    if (gate) {
      this.pen(GREEN);
      this.text(`${gate.name}  ${gate.distance.toFixed(0)} m`, 0, 68 * k, 19);
    }
  }

  _heading(f) {
    const { k } = this, y = this.headingAt();
    this.pen(GREEN, 2.2);
    this.triangle(0, y - 26 * k, 26);
    this.text(`${heading3(f.euler[2])}°`, 0, y + 6 * k, 25);
  }

  _speed(f) {
    const { g, k } = this, [x, y] = this.speedAt(), r = 56 * k;
    this.pen(GREEN, 2);
    for (let i = 0; i < 24; i++) {
      const a = (i * 15 * Math.PI) / 180, r0 = i % 2 ? r - 5 * k : r - 9 * k;
      this.line([x + r0 * Math.cos(a), y + r0 * Math.sin(a)], [x + r * Math.cos(a), y + r * Math.sin(a)]);
    }
    this.text(f.airspeed.toFixed(1), x, y, 40);
    this.text("m/s", x, y + 29 * k, 14);
    // Trend: the marker leaves 3 o'clock by the speed change expected in 3 s (90 deg = 10 m/s).
    const a = -clamp((this.accel * 3) / 10, -1, 1) * (Math.PI / 2), rt = r + 13 * k;
    this.pen(MAGENTA, 2);
    this.triangle(x + rt * Math.cos(a), y + rt * Math.sin(a), 15, a - Math.PI / 2);
    g.setLineDash([]);
  }

  _height(f) {
    const { g, k } = this, [x, y] = this.heightAt(), half = 150 * k;
    const hgt = Math.max(0, f.height_agl), climb = -f.vel_ned[2];
    const step = hgt < 5 ? 1 : hgt < 25 ? 5 : hgt < 100 ? 10 : 50, px = (52 * k) / step; // pixels per metre
    this.pen(GREEN, 2, [2, 5]);
    const yOf = (m) => y - (m - hgt) * px;
    this.line([x, y - half], [x, Math.min(y + half, yOf(0))]);
    this.line([x - 26 * k, y - half], [x + 26 * k, y - half]);
    if (yOf(0) < y + half) this.line([x - 26 * k, yOf(0)], [x + 26 * k, yOf(0)]);
    else this.line([x - 26 * k, y + half], [x + 26 * k, y + half]);
    for (let m = Math.ceil((hgt - half / px) / step) * step; m <= hgt + half / px; m += step) {
      const ym = yOf(m);
      if (m < 0 || Math.abs(ym - y) < 38 * k || Math.abs(ym - y) > half - 8 * k) continue;
      this.text(`${m} m`, x - 12 * k, ym, 16, "right");
    }
    const bw = 158 * k, bh = 52 * k;
    g.strokeRect(x - 14 * k, y - bh / 2, bw, bh);
    g.setLineDash([]);
    this.text(`${hgt.toFixed(hgt < 100 ? 2 : 1)} m`, x - 14 * k + bw / 2, y, 34);
    this.text(`Max: ${this.maxHeight.toFixed(1)}`, x - 14 * k + bw, y - bh / 2 - 15 * k, 18, "right");
    // Trend: height expected in 3 s.
    const yt = clamp(yOf(hgt + 3 * climb), y - half, y + half);
    this.pen(MAGENTA, 2, [5, 5]);
    if (Math.abs(yt - y) > bh / 2) this.line([x + 7 * k, y + Math.sign(yt - y) * (bh / 2)], [x + 7 * k, yt]);
    g.setLineDash([]);
    this.triangle(x - 68 * k, yt, 15, climb < -0.05 ? Math.PI : 0); // left of the numbers
  }

  _roll(f) {
    const { k } = this, roll = f.euler[0] / RAD, r = Math.min(this.h * 0.31, 262 * k);
    const at = (d, rad) => [rad * Math.sin(d * RAD), rad * Math.cos(d * RAD)]; // from straight down
    this.pen(GREEN, 2);
    for (const d of [0, 10, 20, 30, 45, 60]) for (const s of d ? [-1, 1] : [1]) {
      this.line(at(s * d, r), at(s * d, r + (d % 30 ? 8 : 14) * k));
    }
    const p = clamp(roll, -66, 66);
    const [x, y] = at(p, r - 12 * k); // points at the ground: right bank moves it to the right
    this.pen(MAGENTA, 2.2);
    this.triangle(x, y, 20, Math.PI - p * RAD);
    this.pen(GREEN);
    this.text(`${Math.abs(roll).toFixed(0)}° Roll${Math.abs(roll) < 0.5 ? "" : roll > 0 ? " R" : " L"}`, 0, r + 32 * k, 21);
  }

  _status(s) {
    const { k } = this, { f } = s, x = Math.min(this.w * 0.41, 560 * k), y = Math.min(this.h * 0.37, 318 * k), dy = 27 * k;
    const crash = !!f.crash, lost = f.failsafe && !s.waiting; // nothing is sent before the start
    this.pen(crash || lost ? ALERT : GREEN);
    const state = crash ? "Crash" : s.waiting ? (f.paused ? "Paused" : "Ready") : f.hold ? "Hold" : lost ? "Failsafe" : "Systems Go";
    this.text(`${f.contact && f.contact.on_ground ? "On ground" : "Flying"}: ${state}`, -x, -y, 21, "left");
    this.pen(GREEN);
    this.text(`Mode: ${s.armed ? "" : "disarmed, "}${s.mode}`, -x, -y + dy, 19, "left");
    this.text(`VS: ${signed(-f.vel_ned[2])} m/s`, -x, -y + 2 * dy, 19, "left");
    this.text(`Camera: ${s.camera}`, x, -y, 19, "right");
    this.text(`Thr: ${(s.throttle * 100).toFixed(0)}%`, -x, y - dy, 26, "left", 700);
    const b = battery(f);
    if (b) {
      this.pen(b.level === "empty" ? ALERT : b.level === "low" ? "#ffd23e" : GREEN);
      this.text(`Bat: ${b.percent}`, -x, y - 2.2 * dy, 26, "left", 700);
      this.text(b.detail, -x + 118 * k, y - 2.2 * dy, 19, "left");
    }
    this.pen(lost ? ALERT : GREEN);
    this.text(`Link: ${lost ? "lost" : s.waiting ? "waiting" : "strong"}`, -x, y, 19, "left");
    this.pen(GREEN);
    this.text(s.title, x, y - dy, 19, "right");
    this.text(s.race || `t ${f.t.toFixed(1)} s`, x, y, 19, "right");
  }
}

// NED vector -> body axes (forward, right, down) for the quaternion [w, x, y, z] body -> NED.
function toBody([w, x, y, z], [n, e, d]) {
  return [
    (1 - 2 * (y * y + z * z)) * n + 2 * (x * y + w * z) * e + 2 * (x * z - w * y) * d,
    2 * (x * y - w * z) * n + (1 - 2 * (x * x + z * z)) * e + 2 * (y * z + w * x) * d,
    2 * (x * z + w * y) * n + 2 * (y * z - w * x) * e + (1 - 2 * (x * x + y * y)) * d,
  ];
}
