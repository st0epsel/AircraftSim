// Classic telemetry: artificial horizon, clock-face compass, and speed and height on rolling
// number drums like an old odometer.
const FONT = '"Bahnschrift", "DIN Alternate", "Roboto Condensed", "Arial Narrow", sans-serif';
const CARDINALS = { 0: "N", 90: "E", 180: "S", 270: "W" };
const deg = (r) => (r * 180) / Math.PI;
export const signed = (x) => (Math.abs(x) < 0.05 ? "0.0" : `${x > 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}`);
export const heading = (psi) => ((deg(psi) % 360) + 360) % 360;
export const heading3 = (psi) => String(Math.round(heading(psi)) % 360).padStart(3, "0");

function hidpi(canvas, w, h) {
  const r = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w * r)) {
    canvas.width = Math.round(w * r); canvas.height = Math.round(h * r);
    canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
  }
  const g = canvas.getContext("2d");
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  return g;
}

// Position of every drum (most significant first) for a value. The last drum turns
// continuously; each other one moves on only while all drums below it pass from 9 to 0.
export function drumPositions(value, digits, decimals) {
  const x = Math.max(0, value) * 10 ** decimals;
  const out = [];
  for (let i = digits + decimals - 1; i >= 0; i--) {
    const p = 10 ** i;
    out.push(i === 0 ? x % 10 : (Math.floor(x / p) % 10) + Math.max(0, (x % p) - (p - 1)));
  }
  return out;
}

export class Drums {
  constructor(canvas, digits, decimals) { Object.assign(this, { canvas, digits, decimals }); }
  draw(value) {
    const cw = 27, ch = 44, gap = 2, pad = 6;
    const n = this.digits + this.decimals;
    const w = 2 * pad + n * (cw + gap) - gap + (this.decimals ? 6 : 0), h = ch + 2 * pad;
    const g = hidpi(this.canvas, w, h);
    g.fillStyle = "#23262b"; g.beginPath(); g.roundRect(0, 0, w, h, 7); g.fill();
    g.strokeStyle = "#6d747e"; g.lineWidth = 1.5; g.beginPath(); g.roundRect(0.75, 0.75, w - 1.5, h - 1.5, 6.5); g.stroke();
    g.textAlign = "center"; g.textBaseline = "middle"; g.font = `600 33px ${FONT}`;
    drumPositions(value, this.digits, this.decimals).forEach((p, i) => {
      const frac = i >= this.digits; // decimals on white drums
      const x = pad + i * (cw + gap) + (frac ? 6 : 0);
      g.save();
      g.beginPath(); g.rect(x, pad, cw, ch); g.clip();
      g.fillStyle = frac ? "#ece7da" : "#0e0f11"; g.fillRect(x, pad, cw, ch);
      g.fillStyle = frac ? "#b3261e" : "#f3efe4";
      const base = Math.floor(p), f = p - base;
      for (let k = -1; k <= 2; k++) { // higher numbers follow from below
        g.fillText(String((base + k + 10) % 10), x + cw / 2, pad + ch / 2 + 1 + (k - f) * ch * 0.86);
      }
      const shade = g.createLinearGradient(0, pad, 0, pad + ch); // curvature of the drum
      shade.addColorStop(0, "rgba(0,0,0,.8)"); shade.addColorStop(0.28, "rgba(0,0,0,0)");
      shade.addColorStop(0.72, "rgba(0,0,0,0)"); shade.addColorStop(1, "rgba(0,0,0,.8)");
      g.fillStyle = shade; g.fillRect(x, pad, cw, ch);
      g.restore();
    });
    if (this.decimals) {
      g.fillStyle = "#f3efe4";
      g.beginPath(); g.arc(pad + this.digits * (cw + gap) + 2, pad + ch - 8, 2.4, 0, 2 * Math.PI); g.fill();
    }
  }
}

// Compass: a clock face that turns under a fixed pointer, heading in three digits below.
export function drawCompass(canvas, psi) {
  const s = 190, h = s + 40, c = s / 2, r = c - 4;
  const g = hidpi(canvas, s, h);
  const hdg = heading(psi);
  const bezel = g.createLinearGradient(0, 0, 0, s);
  bezel.addColorStop(0, "#8a9099"); bezel.addColorStop(1, "#33373d");
  g.fillStyle = bezel; g.beginPath(); g.arc(c, c, r + 3, 0, 2 * Math.PI); g.fill();
  const face = g.createRadialGradient(c, c * 0.8, 5, c, c, r);
  face.addColorStop(0, "#fbf7ea"); face.addColorStop(1, "#e2dac3");
  g.fillStyle = face; g.beginPath(); g.arc(c, c, r - 4, 0, 2 * Math.PI); g.fill();
  g.save();
  g.translate(c, c);
  g.textAlign = "center"; g.textBaseline = "middle";
  for (let d = 0; d < 360; d += 5) {
    g.save();
    g.rotate(((d - hdg) * Math.PI) / 180);
    const major = d % 30 === 0, ten = d % 10 === 0;
    g.strokeStyle = "#26282c"; g.lineWidth = major ? 3 : 1.2;
    g.beginPath(); g.moveTo(0, -(r - 8)); g.lineTo(0, -(r - (major ? 20 : ten ? 15 : 12))); g.stroke();
    if (major) {
      const card = CARDINALS[d];
      g.fillStyle = d === 0 ? "#c0261c" : "#1d1f23";
      g.font = card ? `700 23px ${FONT}` : `600 13px ${FONT}`;
      g.fillText(card || String(d), 0, -(r - (card ? 34 : 30)));
    }
    g.restore();
  }
  g.fillStyle = "#1f5fae"; // aircraft symbol, always pointing up
  g.beginPath();
  for (const [x, y] of [[0, -26], [4, -8], [24, 2], [24, 7], [4, 3], [3, 16], [10, 21], [10, 24], [0, 22]]) g.lineTo(x, y);
  for (const [x, y] of [[-10, 24], [-10, 21], [-3, 16], [-4, 3], [-24, 7], [-24, 2], [-4, -8]]) g.lineTo(x, y);
  g.closePath(); g.fill();
  g.restore();
  g.fillStyle = "#e8a200"; g.strokeStyle = "#5c4200"; g.lineWidth = 1; // fixed pointer
  g.beginPath(); g.moveTo(c, 21); g.lineTo(c - 7, 3); g.lineTo(c + 7, 3); g.closePath(); g.fill(); g.stroke();
  g.fillStyle = "#0e0f11"; g.strokeStyle = "#6d747e"; g.lineWidth = 1.5;
  g.beginPath(); g.roundRect(c - 34, s + 5, 68, 31, 6); g.fill(); g.stroke();
  g.fillStyle = "#f3efe4"; g.font = `600 24px ${FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(heading3(psi), c, s + 21.5);
}

// Battery of the aircraft, or null if it has none. level: "" | "low" (< 30 %) | "empty" (< 15 %)
export function battery(f) {
  const b = f.extra && f.extra.battery;
  if (!b) return null;
  const [charge, volts, amps] = b;
  return { charge, volts, amps, endless: !!f.extra.endless, level: f.extra.endless || charge >= 0.3 ? "" : charge >= 0.15 ? "low" : "empty",
    percent: f.extra.endless ? "∞" : `${Math.max(0, charge * 100).toFixed(0)} %`, detail: `${volts.toFixed(1)} V · ${amps.toFixed(amps < 9.95 ? 1 : 0)} A` };
}

export class ClassicHud {
  constructor(root) {
    this.root = root;
    const q = (s) => root.querySelector(s);
    this.speed = new Drums(q(".speed"), 3, 1);
    this.height = new Drums(q(".height"), 4, 1);
    this.compass = q(".compass");
    this.adi = q(".adi");
    this.left = q(".row-left");
    this.right = q(".row-right");
    this.battery = q(".hud-battery");
  }
  draw({ f }) {
    this.speed.draw(f.airspeed);
    this.height.draw(f.height_agl);
    this.left.textContent = `α ${signed(deg(f.alpha))}°  β ${signed(deg(f.beta))}°`;
    this.right.textContent = `climb ${signed(-f.vel_ned[2])} m/s`;
    const b = battery(f);
    this.battery.className = `hud-battery ${b ? b.level : "hidden"}`;
    if (b) {
      this.battery.querySelector("i").style.width = `${b.endless ? 100 : Math.max(0, 100 * b.charge)}%`;
      this.battery.querySelector("b").textContent = b.percent;
      this.battery.querySelector("small").textContent = b.detail;
    }
    drawCompass(this.compass, f.euler[2]);
    drawADI(this.adi, f.euler);
  }
}

export function drawADI(canvas, euler) {
  const g = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, r = w / 2 - 4;
  const [phi, theta, psi] = euler;
  const ppd = r / 35; // pixels per degree of pitch
  g.clearRect(0, 0, w, h);
  g.save();
  g.beginPath(); g.arc(w / 2, h / 2, r, 0, Math.PI * 2); g.clip();
  g.translate(w / 2, h / 2);
  g.rotate(-phi);
  const off = (theta * 180 / Math.PI) * ppd;
  g.fillStyle = "#3d7fd1"; g.fillRect(-w, -2 * h + off, 2 * w, 2 * h);
  g.fillStyle = "#8a5a2b"; g.fillRect(-w, off, 2 * w, 2 * h);
  g.strokeStyle = "#fff"; g.lineWidth = 2;
  g.beginPath(); g.moveTo(-w, off); g.lineTo(w, off); g.stroke();
  g.lineWidth = 1; g.font = "10px sans-serif"; g.fillStyle = "#fff"; g.textAlign = "left";
  for (let d = -60; d <= 60; d += 10) {
    if (!d) continue;
    const y = off - d * ppd, half = d % 20 ? 14 : 26;
    g.beginPath(); g.moveTo(-half, y); g.lineTo(half, y); g.stroke();
    g.fillText(String(d), half + 3, y + 3);
  }
  g.restore();
  g.strokeStyle = "#ffcc00"; g.lineWidth = 3;
  g.beginPath(); g.moveTo(w / 2 - 40, h / 2); g.lineTo(w / 2 - 12, h / 2); g.lineTo(w / 2, h / 2 + 8);
  g.lineTo(w / 2 + 12, h / 2); g.lineTo(w / 2 + 40, h / 2); g.stroke();
  g.strokeStyle = "rgba(255,255,255,.6)"; g.lineWidth = 2;
  g.beginPath(); g.arc(w / 2, h / 2, r, 0, Math.PI * 2); g.stroke();
  g.fillStyle = "#fff"; g.textAlign = "center"; g.font = "bold 13px sans-serif";
  const hdg = Math.round(((psi * 180 / Math.PI) % 360 + 360) % 360) % 360;
  g.fillText(`${hdg}°`, w / 2, 18);
}

export function drawSticks(canvas, sticks, modeLabel) {
  const g = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, s = h - 10;
  g.clearRect(0, 0, w, h);
  const boxes = [[5, 5], [w - s - 5, 5]];
  // Mode 2: left = yaw (x) / throttle (y); right = roll (x) / pitch (y; pull back = down).
  const [roll, pitch, yaw, thr] = sticks;
  const pts = [[yaw, 1 - 2 * thr], [roll, pitch]];
  boxes.forEach(([x, y], i) => {
    g.strokeStyle = "rgba(255,255,255,.7)"; g.lineWidth = 1; g.strokeRect(x, y, s, s);
    g.beginPath(); g.moveTo(x + s / 2, y); g.lineTo(x + s / 2, y + s); g.moveTo(x, y + s / 2); g.lineTo(x + s, y + s / 2);
    g.strokeStyle = "rgba(255,255,255,.25)"; g.stroke();
    const [px, py] = pts[i];
    g.fillStyle = "#ffcc00";
    g.beginPath(); g.arc(x + s / 2 + px * s / 2, y + s / 2 + py * s / 2, 5, 0, Math.PI * 2); g.fill();
  });
  g.fillStyle = "#fff"; g.font = "11px sans-serif"; g.textAlign = "center";
  g.fillText(`thr ${(thr * 100).toFixed(0)}%`, w / 2, h / 2);
  g.fillText(modeLabel, w / 2, h / 2 + 14);
}
