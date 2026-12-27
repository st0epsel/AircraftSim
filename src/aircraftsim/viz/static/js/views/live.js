// Live flying feed: world, vehicle, trail, cameras (chase / cockpit / RC-pilot / orbit).
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { nedToThree, nedToThreeArr, quatNedToThree } from "../frames.js";
import { buildVehicle } from "../models.js";

const CAMS = ["chase", "ground", "cockpit", "orbit"];
const GATE_SHEET = "#4fb3ff"; // gate opening tint
const GATE_FLASH = "#4cff7a"; // tint right after a passage

function stripeTexture() {
  const c = document.createElement("canvas");
  c.width = 64; c.height = 8;
  const g = c.getContext("2d");
  g.fillStyle = "#d42020"; g.fillRect(0, 0, 64, 8);
  g.fillStyle = "#f4f4f4"; g.fillRect(32, 0, 32, 8);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// One gate: red/white striped frame (four bars) around a faint translucent sheet.
// Authored in NED (centre, heading, width, height) and mapped with nedToThree.
function buildGate(gd, stripes) {
  const grp = new THREE.Group();
  const w = gd.width, h = gd.height, t = gd.bar || 0.08 * Math.min(w, h);
  const bar = (len, horizontal) => {
    const tex = stripes.clone();
    tex.needsUpdate = true;
    tex.repeat.set(Math.max(1, Math.round(len / (4 * t))), 1);
    const geo = new THREE.BoxGeometry(horizontal ? len : t, horizontal ? t : len, t);
    if (!horizontal) { // stripes run along the bar: rotate the UVs of the vertical bars
      const uv = geo.attributes.uv;
      for (let i = 0; i < uv.count; i++) { const u = uv.getX(i); uv.setXY(i, uv.getY(i), u); }
    }
    return new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ map: tex }));
  };
  // local frame: x = lateral (right of the passage direction), y = up, z = against passage
  const top = bar(w + 2 * t, true); top.position.y = h / 2 + t / 2;
  const bot = bar(w + 2 * t, true); bot.position.y = -h / 2 - t / 2;
  const left = bar(h, false); left.position.x = -w / 2 - t / 2;
  const right = bar(h, false); right.position.x = w / 2 + t / 2;
  grp.add(top, bot, left, right);
  const sheet = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
    new THREE.MeshBasicMaterial({ color: GATE_SHEET, transparent: true, opacity: 0.14,
      side: THREE.DoubleSide, depthWrite: false }));
  grp.add(sheet);
  grp.userData = { name: gd.name, sheet, flash: 0 };
  grp.position.copy(nedToThree(gd.center));
  // three.js: north = -z, east = +x. Passage heading psi -> the group's -z axis points along it.
  grp.rotation.y = -gd.heading;
  return grp;
}
const TRAIL_N = 3000;

function gridTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d");
  g.fillStyle = "#5f7d4a"; g.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 400; i++) { // speckle for motion cues
    g.fillStyle = `rgba(${40 + Math.random() * 40},${70 + Math.random() * 40},${30 + Math.random() * 20},0.5)`;
    g.fillRect(Math.random() * 256, Math.random() * 256, 3, 3);
  }
  g.strokeStyle = "rgba(255,255,255,0.18)"; g.lineWidth = 2;
  g.strokeRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class LiveView {
  constructor(canvas) {
    this.canvas = canvas;
    // Log depth: near 5 cm (cockpit) to 20 km (horizon) without z-fighting.
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#9ec9f0");
    this.scene.fog = new THREE.Fog("#9ec9f0", 800, 9000);
    this.camera = new THREE.PerspectiveCamera(60, 1, 0.05, 20000);
    this.camera.position.set(-10, 5, 10);
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#4a5a3a", 1.6));
    const sun = new THREE.DirectionalLight("#ffffff", 1.6);
    sun.position.set(300, 800, 200);
    this.scene.add(sun);

    const tex = gridTexture();
    tex.repeat.set(20000 / 50, 20000 / 50);
    // Ground and runway are flat layers drawn first without depth writes, so they never
    // z-fight each other (or hide the aircraft) however coarse the depth buffer is.
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(20000, 20000),
      new THREE.MeshLambertMaterial({ map: tex, depthWrite: false }));
    ground.rotation.x = -Math.PI / 2;
    ground.renderOrder = -3;
    this.scene.add(ground);
    this._buildRunway();
    this._buildProps();

    this.vehicle = new THREE.Group();
    this.scene.add(this.vehicle);
    this.size = 2;

    // Shadow dot: a dark disc straight below the vehicle (sun overhead) for judging height
    // and the touchdown point on approach. Drawn over ground and runway, under the aircraft.
    this.shadow = new THREE.Mesh(new THREE.CircleGeometry(1, 32),
      new THREE.MeshBasicMaterial({ color: "#000000", transparent: true, opacity: 0.5, depthWrite: false }));
    this.shadow.rotation.x = -Math.PI / 2;
    this.shadow.renderOrder = 0;
    this.scene.add(this.shadow);

    this.stripes = stripeTexture();
    this.gates = new THREE.Group();
    this.scene.add(this.gates);

    const tg = new THREE.BufferGeometry();
    this.trailPos = new Float32Array(TRAIL_N * 3);
    tg.setAttribute("position", new THREE.BufferAttribute(this.trailPos, 3));
    tg.setDrawRange(0, 0);
    this.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.7 }));
    this.trail.frustumCulled = false;
    this.scene.add(this.trail);
    this.trailN = 0;

    this.camMode = "chase";
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.enabled = false;
    this.frame = null;
    this.smoothPos = new THREE.Vector3();
    this.smoothFwd = new THREE.Vector3(0, 0, -1);
    this.pilotPos = nedToThree([60, -40, -1.7]); // RC pilot stands beside the runway
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  _buildRunway() {
    const len = 800, wid = 30;
    const rw = new THREE.Mesh(new THREE.PlaneGeometry(wid, len),
      new THREE.MeshLambertMaterial({ color: "#4a4d52", depthWrite: false }));
    rw.rotation.x = -Math.PI / 2;
    rw.renderOrder = -2;
    rw.position.copy(nedToThree([len / 2 - 60, 0, -0.01]));
    this.scene.add(rw);
    const m = new THREE.MeshBasicMaterial({ color: "#f2f2f2", depthWrite: false });
    const dash = new THREE.PlaneGeometry(0.6, 12);
    for (let n = -40; n < len - 80; n += 30) {
      const d = new THREE.Mesh(dash, m);
      d.rotation.x = -Math.PI / 2;
      d.renderOrder = -1; // markings over the asphalt
      d.position.copy(nedToThree([n + 6, 0, -0.02]));
      this.scene.add(d);
    }
  }

  _buildProps() {
    const geo = new THREE.ConeGeometry(3, 12, 6);
    const mat = new THREE.MeshLambertMaterial({ color: "#2f5d34" });
    const n = 600;
    const inst = new THREE.InstancedMesh(geo, mat, n);
    const m4 = new THREE.Matrix4();
    let k = 0, seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    while (k < n) {
      const N = (rnd() - 0.5) * 6000, E = (rnd() - 0.5) * 6000;
      if (Math.abs(E) < 80 && N > -150 && N < 900) continue; // keep the runway clear
      const s = 0.6 + rnd() * 1.2;
      m4.makeScale(s, s, s).setPosition(E, 6 * s, -N);
      inst.setMatrixAt(k++, m4);
    }
    this.scene.add(inst);
  }

  setVehicle(visual) {
    this.scene.remove(this.vehicle);
    this.vehicle = buildVehicle(visual || {});
    this.size = this.vehicle.userData.size || 2;
    this.isMultirotor = (visual || {}).type === "multirotor";
    this.scene.add(this.vehicle);
    this.clearTrail();
    this.smoothPos.set(0, 0, 0);
  }

  setGates(gates) {
    this.scene.remove(this.gates);
    this.gates.traverse((o) => { // the stripe texture is shared and kept
      if (o.geometry) o.geometry.dispose();
      if (o.material && o.material.map !== this.stripes) o.material.dispose();
    });
    this.gates = new THREE.Group();
    for (const gd of gates || []) this.gates.add(buildGate(gd, this.stripes));
    this.scene.add(this.gates);
  }

  flashGate(name) {
    for (const g of this.gates.children) if (g.userData.name === name) g.userData.flash = 1.0;
  }

  _updateGates(dt) {
    for (const g of this.gates.children) {
      const u = g.userData;
      if (u.flash <= 0) continue;
      u.flash = Math.max(0, u.flash - dt / 1.2);
      u.sheet.material.color.set(u.flash > 0 ? GATE_FLASH : GATE_SHEET);
      u.sheet.material.opacity = 0.14 + 0.4 * u.flash;
    }
  }

  clearTrail() { this.trailN = 0; this.trail.geometry.setDrawRange(0, 0); }

  update(frame) {
    if (this.frame && frame.t < this.frame.t) this.clearTrail();
    this.frame = frame;
    const p = nedToThree(frame.pos);
    this.vehicle.position.copy(p);
    this.vehicle.quaternion.copy(quatNedToThree(frame.quat));
    // Shadow dot: radius ~ a third of the span, fading with height (gone above ~40 spans).
    const hgt = Math.max(0, frame.height_agl ?? -frame.pos[2]);
    const r = Math.max(0.12, this.size * 0.3);
    this.shadow.scale.set(r, r, 1);
    this.shadow.position.set(p.x, p.y - hgt + 0.03, p.z);
    this.shadow.material.opacity = 0.55 * Math.max(0.15, 1 - hgt / (40 * this.size + 20));
    if (this.trailN >= TRAIL_N) {
      this.trailPos.copyWithin(0, 3 * 500);
      this.trailN -= 500;
    }
    nedToThreeArr(frame.pos, this.trailPos, 3 * this.trailN);
    this.trailN++;
    this.trail.geometry.attributes.position.needsUpdate = true;
    this.trail.geometry.setDrawRange(0, this.trailN);
  }

  cycleCamera() {
    this.camMode = CAMS[(CAMS.indexOf(this.camMode) + 1) % CAMS.length];
    this.orbit.enabled = this.camMode === "orbit";
    if (this.camMode === "orbit") {
      this.orbit.target.copy(this.vehicle.position);
      this.camera.position.copy(this.vehicle.position).add(new THREE.Vector3(this.size * 3, this.size, this.size * 3));
    }
    this.camera.fov = 60;
    this.camera.updateProjectionMatrix();
    return this.camMode;
  }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(dt) {
    this._updateGates(dt);
    const v = this.vehicle;
    const cam = this.camera;
    const a = 1 - Math.exp(-dt * 6);
    if (this.camMode === "chase") {
      // Aircraft: follow the flight path. Multirotors strafe and hover: follow the heading.
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(v.quaternion);
      if (this.isMultirotor) fwd.y = 0;
      else if (this.frame && Math.hypot(...this.frame.vel_ned) > 2) fwd.copy(nedToThree(this.frame.vel_ned)).normalize();
      if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1); // pointing straight up/down
      fwd.y *= 0.3; fwd.normalize();
      this.smoothFwd.lerp(fwd, a).normalize();
      const d = this.size * 3 + 3;
      const target = v.position.clone().addScaledVector(this.smoothFwd, -d).add(new THREE.Vector3(0, this.size * 0.8 + 1, 0));
      if (this.smoothPos.lengthSq() === 0 || this.smoothPos.distanceTo(target) > 500) this.smoothPos.copy(target);
      this.smoothPos.lerp(target, a);
      if (this.smoothPos.y < 0.5) this.smoothPos.y = 0.5;
      cam.position.copy(this.smoothPos);
      cam.up.set(0, 1, 0);
      cam.lookAt(v.position);
    } else if (this.camMode === "cockpit") {
      // Body forward (FRD x) maps to three.js -z in the model frame = camera look direction.
      const eye = new THREE.Vector3(0, this.size * 0.05, -this.size * 0.25).applyQuaternion(v.quaternion);
      cam.position.copy(v.position).add(eye);
      cam.quaternion.copy(v.quaternion);
    } else if (this.camMode === "ground") {
      cam.position.copy(this.pilotPos);
      cam.up.set(0, 1, 0);
      cam.lookAt(v.position);
      const dist = cam.position.distanceTo(v.position);
      const fov = THREE.MathUtils.clamp(2 * Math.atan((this.size * 5) / Math.max(dist, 1)) * 180 / Math.PI, 8, 65);
      cam.fov += (fov - cam.fov) * a;
      cam.updateProjectionMatrix();
    } else {
      this.orbit.target.lerp(v.position, a * 2);
      this.orbit.update();
    }
    this.renderer.render(this.scene, cam);
  }
}

// ---- HUD helpers -----------------------------------------------------------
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
