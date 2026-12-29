// FPV light: an open head-up display in soft green like the one of a camera drone, without
// darkening the picture. Bank scale on top, speed and height tapes, radar with the course at
// the bottom left, compass and throttle gauge at the bottom centre. SI units.
import { battery, heading, signed } from "./classic.js";
import { FpvHud } from "./fpv.js";

const SOFT = "#b4f5bd", WHITE = "#ffffff", RED = "#ff3b3b", PLATE = "rgba(24,52,44,.38)";
const FONT = '"Segoe UI", "Open Sans", system-ui, sans-serif';
const RAD = Math.PI / 180;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = (d) => ((d + 540) % 360) - 180;
const LETTERS = { 0: "N", 90: "E", 180: "S", 270: "W" };

export class LightHud extends FpvHud {
  draw(s) {
    const g = this.begin(s);
    if (!g) return;
    g.lineCap = "round";
    g.shadowColor = "rgba(0,30,18,.75)"; g.shadowBlur = 3; // a thin dark rim instead of a dark picture
    this._ladder(s.f);
    this._bank(s.f);
    this._speedTape(s.f);
    this._heightTape(s.f);
    this._compass(s.f);
    this._throttle(s);
    this._battery(s.f);
    this._radar(s);
    this._bar(s);
    g.shadowBlur = 0;
  }

  pen(color = SOFT, width = 1.8, dash = []) { super.pen(color, width, dash); }
  text(str, x, y, size = 18, align = "center", style = "italic 500") {
    const g = this.g;
    g.font = `${style} ${size * this.k}px ${FONT}`; g.textAlign = align; g.textBaseline = "middle";
    g.save();
    g.strokeStyle = "rgba(0,30,18,.5)"; g.lineWidth = 2.6 * this.k; g.lineJoin = "round"; g.setLineDash([]);
    g.strokeText(str, x, y);
    g.restore();
    g.fillText(str, x, y);
  }

  bankRadius() { return Math.min(this.h * 0.34, 292 * this.k); }

  // Pitch ladder and horizon on the scene, sight in the middle of the screen.
  _ladder(f) {
    const { g, k, focal } = this, [phi, theta] = f.view || f.euler, pitch = theta / RAD;
    g.save();
    g.rotate(-phi);
    this.pen();
    for (let el = -90; el <= 90; el += 5) {
      const y = -focal * Math.tan(el * RAD - theta);
      if (Math.abs(el - pitch) > 60 || y < 45 * k - this.bankRadius() || y > this.h * 0.24) continue;
      const half = !el ? 275 * k : (el % 10 ? 22 : 44) * k;
      if (!el && Math.abs(y) < 26 * k) { // the horizon leaves the sight free
        this.line([-half, y], [-28 * k, y]); this.line([28 * k, y], [half, y]);
      } else this.line([-half, y], [half, y]);
      if (el && el % 10 === 0) for (const sx of [-1, 1]) this.text(String(Math.abs(el)), sx * (half + 20 * k), y, 17);
    }
    g.restore();
    const r = 23 * k, c = 8 * k;
    this.pen(SOFT, 2.2);
    for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      g.beginPath(); g.moveTo(sx * r, sy * c); g.lineTo(sx * r, sy * (r - c / 2));
      g.quadraticCurveTo(sx * r, sy * r, sx * (r - c / 2), sy * r); g.lineTo(sx * c, sy * r); g.stroke();
    }
    g.beginPath(); g.arc(0, 0, 2.2 * k, 0, 2 * Math.PI); g.fill();
  }

  // Fixed scale; the pointer stays on the side of the sky.
  _bank(f) {
    const { g, k } = this, r = this.bankRadius(), roll = f.euler[0] / RAD;
    const at = (d, rad) => [rad * Math.sin(d * RAD), -rad * Math.cos(d * RAD)];
    this.pen(SOFT, 2.2);
    g.beginPath(); g.arc(0, 0, r, -150 * RAD, -30 * RAD); g.stroke();
    for (const d of [10, 20, 30, 45, 60]) for (const s of [-1, 1]) this.line(at(s * d, r), at(s * d, r + (d % 30 ? 14 : 26) * k));
    const p = clamp(-roll, -60, 60), [x, y] = at(p, r + 3 * k);
    g.save(); g.translate(x, y); g.rotate(p * RAD);
    this.pen(Math.abs(roll) > 60 ? RED : SOFT);
    g.beginPath(); g.moveTo(0, 0); g.lineTo(11 * k, -19 * k); g.lineTo(-11 * k, -19 * k); g.closePath(); g.fill();
    g.restore();
    if (Math.abs(roll) >= 1) { this.pen(); this.text(`${Math.abs(roll).toFixed(0)}°`, ...at(p, r + 38 * k), 16); }
  }

  tapeAt() { return Math.min(this.w * 0.285, 376 * this.k); }

  // Moving scale: `side` -1 left, +1 right; `px` pixels per unit, a tick every `step`.
  _tape(side, value, px, step, major, label, unit, digits, foot) {
    const { g, k } = this, x = side * this.tapeAt(), half = 150 * k;
    this.pen(SOFT, 1.8);
    for (let i = Math.ceil(Math.max(0, value - half / px) / step); i * step <= value + half / px; i++) {
      const y = (value - i * step) * px, big = i % major === 0;
      this.line([x, y], [x - side * (big ? 20 : 11) * k, y]);
      if (big && Math.abs(y) > 34 * k) this.text(String(+(i * step).toFixed(1)), x + side * 26 * k, y, 16);
    }
    const w = 128 * k, h = 23 * k, tip = 22 * k, x0 = x + side * 4 * k; // plate with its tip at the scale
    g.beginPath(); g.moveTo(x0, 0); g.lineTo(x0 + side * tip, -h); g.lineTo(x0 + side * (tip + w), -h);
    g.lineTo(x0 + side * (tip + w), h); g.lineTo(x0 + side * tip, h); g.closePath();
    const c = g.fillStyle; g.fillStyle = PLATE; g.fill(); g.fillStyle = c; g.stroke();
    const mid = x0 + side * (tip + w / 2), num = value.toFixed(digits);
    this.text(num, mid + 14 * k, 1, 28, "right");
    this.text(unit, mid + 19 * k, 4 * k, 17, "left");
    this.text(label, x + side * 40 * k, half + 26 * k, 17);
    if (foot) this.text(foot, x + side * 40 * k, half + 49 * k, 15);
  }
  _speedTape(f) { this._tape(-1, f.airspeed, 14 * this.k, 1, 5, "Airspeed", "m/s", 1); }
  _heightTape(f) {
    const v = Math.max(0, f.height_agl), step = v < 20 ? 0.5 : v < 100 ? 2 : 10;
    this._tape(1, v, (14 * this.k) / step, step, step === 0.5 ? 4 : 5, "Height", "m", 1, `max ${this.maxHeight.toFixed(1)}`);
    this.text(`${signed(-f.vel_ned[2])} m/s`, this.tapeAt() + 90 * this.k, 42 * this.k, 16); // climb rate
  }

  gaugeAt() { return this.h / 2 - 26 * this.k; }

  _compass(f) {
    const { g, k } = this, y0 = this.gaugeAt(), r = 132 * k, hdg = heading(f.euler[2]);
    const at = (d, rad) => [rad * Math.sin(d * RAD), y0 - rad * Math.cos(d * RAD)];
    for (let b = 0; b < 360; b += 10) {
      const d = wrap(b - hdg);
      if (Math.abs(d) > 88) continue;
      this.pen(SOFT, 1.6);
      this.line(at(d, r), at(d, r + (b % 30 ? 7 : 13) * k));
      if (b % 30) continue;
      g.fillStyle = LETTERS[b] ? SOFT : WHITE;
      const [x, y] = at(d, r - 15 * k);
      g.save(); g.translate(x, y); g.rotate(d * RAD);
      this.text(LETTERS[b] || String(b), 0, 0, LETTERS[b] ? 21 : 16);
      g.restore();
    }
    this.pen(RED);
    g.beginPath(); g.arc(0, y0 - r - 18 * k, 6 * k, 0, 2 * Math.PI); g.fill();
    this.pen();
    this.text(`${Math.round(hdg) % 360}°`, 3 * k, y0 - r - 43 * k, 22);
  }

  _throttle({ throttle, armed }) {
    const { g, k } = this, y0 = this.gaugeAt(), r = 78 * k, n = 15;
    g.save();
    g.lineCap = "butt"; g.lineWidth = 24 * k; g.shadowBlur = 0; g.setLineDash([]);
    for (let i = 0; i < n; i++) { // green to red, lit up to the throttle position
      const a = (180 + (i * 180) / n + 1.1) * RAD, b = (180 + ((i + 1) * 180) / n - 1.1) * RAD;
      const on = armed && throttle > (i + 0.5) / n;
      g.strokeStyle = on ? `hsl(${125 - (i / (n - 1)) * 122},72%,48%)` : "rgba(24,52,44,.42)";
      g.beginPath(); g.arc(0, y0, r, a, b); g.stroke();
    }
    g.restore();
    this.pen(armed ? SOFT : RED);
    this.text(armed ? `${(throttle * 100).toFixed(0)}%` : "OFF", 0, y0 - 16 * k, 24);
    this.pen(WHITE);
    this.text("THR", 0, y0 + 9 * k, 14);
  }

  // Beside the throttle: a battery that empties, with the figures below.
  _battery(f) {
    const b = battery(f);
    if (!b) return;
    const { g, k } = this, x = 172 * k, y = this.gaugeAt() - 44 * k, w = 58 * k, h = 26 * k;
    const color = b.level === "empty" ? RED : b.level === "low" ? "#ffd23e" : SOFT;
    this.pen(color, 2);
    g.beginPath(); g.roundRect(x, y, w, h, 5 * k); g.fillStyle = PLATE; g.fill(); g.stroke();
    g.fillStyle = color;
    g.fillRect(x + w + 2 * k, y + 8 * k, 4 * k, h - 16 * k);
    g.fillRect(x + 4 * k, y + 4 * k, (w - 8 * k) * (b.endless ? 1 : Math.max(0, b.charge)), h - 8 * k);
    this.text(b.percent, x + w + 14 * k, y + h / 2, 22, "left");
    this.text(b.detail, x, y + h + 17 * k, 16, "left");
  }

  // Map around the aircraft, heading up: course line, gates (next one large), start point.
  _radar({ f, world, next, passed, gate }) {
    const { g, k, w, h } = this, r = 96 * k, x0 = -w / 2 + r + 18 * k, y0 = h / 2 - r - 18 * k;
    const gates = (world && world.gates) || [], range = gates.length ? 25 * gates[0].width : 200;
    const psi = f.euler[2], c = Math.cos(psi), s = Math.sin(psi), px = r / range;
    const at = ([n, e]) => {
      const dn = n - f.pos[0], de = e - f.pos[1];
      return [(de * c - dn * s) * px, -(dn * c + de * s) * px];
    };
    g.save();
    g.translate(x0, y0);
    this.pen(SOFT, 1.4);
    g.beginPath(); g.arc(0, 0, r, 0, 2 * Math.PI);
    g.fillStyle = "rgba(18,24,28,.42)"; g.fill(); g.stroke();
    g.save();
    g.clip(); g.shadowBlur = 0;
    g.strokeStyle = "rgba(200,255,210,.22)"; g.lineWidth = k;
    this.line([-r, 0], [r, 0]); this.line([0, -r], [0, r]);
    g.beginPath(); g.arc(0, 0, r / 2, 0, 2 * Math.PI); g.stroke();
    const cone = g.createLinearGradient(0, 0, 0, -r * 0.8); // where the aircraft is looking
    cone.addColorStop(0, "rgba(160,255,180,.45)"); cone.addColorStop(1, "rgba(160,255,180,0)");
    g.fillStyle = cone;
    g.beginPath(); g.moveTo(0, 0); g.arc(0, 0, r * 0.8, -115 * RAD, -65 * RAD); g.closePath(); g.fill();
    if (world && world.line && world.line.length) {
      g.strokeStyle = "#c08bff"; g.lineWidth = 1.8 * k;
      this.line(...world.line.map(at));
    }
    gates.forEach((gd, i) => {
      const [x, y] = at(gd.center), a = gd.heading - psi, half = (i === next ? 8 : 5) * k;
      g.strokeStyle = i === next ? RED : passed.includes(i) ? "#5dff9b" : "#ffb0a8";
      g.lineWidth = (i === next ? 4 : 2.5) * k;
      this.line([x - half * Math.cos(a), y - half * Math.sin(a)], [x + half * Math.cos(a), y + half * Math.sin(a)]);
    });
    if (!gates.length && this.home) { this.pen(WHITE); this.text("H", ...at(this.home), 15); }
    g.restore();
    g.beginPath(); g.moveTo(0, -17 * k); g.lineTo(13 * k, 15 * k); g.lineTo(0, 7 * k); g.lineTo(-13 * k, 15 * k); g.closePath();
    g.fillStyle = "#35b8d6"; g.fill();
    const nx = -r * s, ny = -r * c; // north on the rim
    g.beginPath(); g.arc(nx, ny, 9 * k, 0, 2 * Math.PI); g.fillStyle = "rgba(18,24,28,.85)"; g.fill();
    g.fillStyle = WHITE; this.text("N", nx, ny, 12);
    g.restore();
    // Distance: to the next gate, or from the start.
    const d = gate ? gate.distance : this.home ? Math.hypot(...this.home.map((q, i) => q - f.pos[i])) : 0;
    const xt = x0 + r + 26 * k;
    this.pen();
    this.text("◂", xt - 8 * k, y0, 17);
    this.text(`${d.toFixed(d < 100 ? 1 : 0)} m`, xt, y0, 24, "left");
    this.text(gate ? `to ${gate.name}` : "from start", xt, y0 + 24 * k, 15, "left");
  }

  // Top bar and trim.
  _bar(s) {
    const { g, k, w, h } = this, { f } = s, y = -h / 2 + 34 * k;
    const lost = f.failsafe && !s.waiting;
    const [state, bad] = f.crash ? ["Crash", true] : s.waiting ? [f.paused ? "Paused" : "Ready", false]
      : f.hold ? ["Hold", true] : lost ? ["Failsafe", true] : [f.contact && f.contact.on_ground ? "On ground" : "Is flying", false];
    this.pen(bad ? RED : SOFT);
    this.text(`${state} (${s.mode})`, 0, y, 23, "center", "500");
    const x = w / 2 - 26 * k;
    this.pen(lost ? RED : WHITE); // transmitter with signal bars
    for (let i = 0; i < 4; i++) { const b = (5 + 5 * i) * k; g.globalAlpha = lost && i ? 0.35 : 1; g.fillRect(x - (34 - 9 * i) * k, y + 10 * k - b, 5 * k, b); }
    g.globalAlpha = 1;
    g.beginPath(); g.roundRect(x - 78 * k, y - 9 * k, 34 * k, 19 * k, 7 * k); g.fill();
    g.save(); g.globalCompositeOperation = "destination-out"; g.shadowBlur = 0;
    for (const dx of [-69, -53]) { g.beginPath(); g.arc(x + dx * k, y, 3.4 * k, 0, 2 * Math.PI); g.fill(); }
    g.restore();
    this.pen();
    this.text(s.title, x - 96 * k, y, 19, "right", "500");
    const tw = 142 * k, th = 40 * k, tx = w / 2 - tw - 26 * k, ty = h / 2 - th - 26 * k;
    g.beginPath(); g.roundRect(tx, ty, tw, th, th / 2); g.fillStyle = "rgba(60,64,66,.5)"; g.fill();
    this.pen(WHITE, 1.8); g.stroke();
    this.text(`Trim ${Math.abs(s.trim) < 0.005 ? "0.00" : (s.trim > 0 ? "+" : "−") + Math.abs(s.trim).toFixed(2)}`, tx + tw / 2, ty + th / 2, 19, "center", "500");
  }
}
