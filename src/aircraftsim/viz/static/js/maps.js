// The map page: gates are placed here with the mouse and written into the map's file by the
// server. Everything else is edited in the file, for example in VS Code; the page follows it. A
// Swiss landscape is built from here. Whether the file is valid is said by the server.
// Concept: docs/concepts/maps.md.
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { TransformControls } from "three/TransformControls";
import { api } from "./api.js";
import { button, h } from "./editor/forms.js";
import { nedToThree } from "./frames.js";
import { Sharpness } from "./landscape/sharp.js";
import { takePicture } from "./pictures.js";
import { extent, FAR, NEAR, WorldModel } from "./world.js";

const DEG = 180 / Math.PI;
const LIFT = 3; // [m] from the ground to the lower side of a new gate
const FULL = "aircraftsim.map.full"; // in this browser: show the finished landscape
const NOTCH = 0.82, CLOSEST = 1.5; // one notch of the wheel leaves this share of the way to what is under the pointer; [m]
const SPEEDS = [3, 80], BANK = 40 / DEG; // along the course [m/s]; the camera leans at most so much into a bend
const m = (v) => +Number(v).toFixed(2);
const turned = (deg) => +(((deg % 360) + 360) % 360).toFixed(1);
const lean = (g, deg) => { const v = m(Math.max(-80, Math.min(80, deg))); if (v) g.tilt = v; else delete g.tilt; }; // the limits of the file format
const angle = (rad) => m(((rad * DEG) % 360 + 360) % 360);
let page = null;

// While the page is open, keys belong to it and not to the flight (as in diagram.js).
addEventListener("keydown", (e) => {
  if (!page || !page.on) return;
  e.onCanvas = true;
  if (!page.box.contains(e.target)) e.stopImmediatePropagation();
  if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) && e.target.type !== "range") return;
  if (page.key(e)) e.preventDefault();
}, true);

export function openMap(name, actions) {
  page ||= new MapPage();
  return page.open(name, actions);
}

function sign(text, color = "#ffffff") {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  c.width = 128; c.height = 64;
  g.font = "bold 44px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.lineWidth = 8; g.strokeStyle = "#11151c"; g.strokeText(text, 64, 32);
  g.fillStyle = color; g.fillText(text, 64, 32);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, sizeAttenuation: false }));
  s.scale.set(0.07, 0.035, 1); s.renderOrder = 20;
  return s;
}

class MapPage {
  constructor() {
    this.canvas = h("canvas", { tabIndex: 0, id: "map-canvas" });
    this.stage = h("div", { class: "dg-canvas" }, this.canvas);
    this.title = h("b", {}); this.state = h("span", { class: "pill", role: "status" });
    this.under = h("span", { class: "mp-under" });
    this.course = h("input", { type: "range", min: 0, max: 1, step: "any", value: 0, "aria-label": "Along the course", oninput: () => { this.trip.goal = this.course.value * this.trip.length; }, onpointerdown: () => { this.trip.grabbed = true; }, onpointerup: () => { this.trip.grabbed = false; this.canvas.focus(); }, onpointercancel: () => { this.trip.grabbed = false; } });
    this.trip = { at: 0, goal: null, speed: 20, runs: false, length: 0, far: [0], lean: 0, fresh: true }; // the flight along the course
    this.runs = button("Pause", () => { this.run(!this.trip.runs); this.canvas.focus(); }, { title: "Space; the wheel changes the speed" });
    this.views = { free: button("Free", () => this.view("free")), above: button("From above", () => this.view("above")), course: button("Along the course", () => this.view("course")) };
    this.grid = h("input", { type: "checkbox", checked: true, onchange: () => { if (this.help) this.help.visible = this.grid.checked; } });
    this.adding = button("Add gates", () => this.add(!this.placing), { title: "Then click on the ground, once for each gate. Esc ends it" });
    this.tools = { translate: button("Move", () => this.setTool("translate"), { title: "Arrows on the chosen gate (R)" }), rotate: button("Rotate", () => this.setTool("rotate"), { title: "Rings on the chosen gate: turn and tilt it (R)" }) };
    this.undoButton = button("Undo", () => this.undo(), { title: "The last change of the gates (Ctrl+Z)" });
    this.flyButton = button("Fly this map", () => this.fly(), { class: "ed-button go" });
    this.side = h("div", { class: "dg-side ed-form" });
    this.box = h("div", { id: "map-page", class: "hidden" },
      h("div", { class: "dg-top" }, button("← Back", () => this.close()), this.title, this.state, this.adding, ...Object.values(this.tools), this.undoButton, h("span", { class: "dg-gap" }), ...Object.values(this.views), this.runs, this.course, h("label", { class: "mp-grid" }, this.grid, "Grid"), this.flyButton),
      this.stage, this.side);
    this.stage.append(this.under);
    document.body.append(this.box);
    this.box.addEventListener("keydown", (e) => e.stopPropagation());

    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true });
    this.sharp = new Sharpness(this.renderer, Math.min(devicePixelRatio, 1.5));
    this.scene = new THREE.Scene();
    this.model = new WorldModel(this.scene, { renderer: this.renderer, simple: !this.full, said: (text) => { this.land = text; this._side(); } });
    this.camera = new THREE.PerspectiveCamera(50, 1, NEAR, FAR);
    this.orbit = new OrbitControls(this.camera, this.canvas);
    this.orbit.maxPolarAngle = Math.PI / 2 - 0.01; this.orbit.enableZoom = false;
    this.near = null; // {point, left}: what the wheel goes to, and how many notches are still to go
    this.canvas.addEventListener("wheel", (e) => { e.preventDefault(); this._wheel(e); }, { passive: false });
    this.canvas.addEventListener("dblclick", (e) => { if (this.mode === "course" || this.placing) return; const { thing, point } = this._hit(e); if (thing) { this.select(thing); this.look(thing); } else if (point) this._glide(point, Math.max(20, 0.3 * this.camera.position.distanceTo(point))); });
    this.ray = new THREE.Raycaster();
    this.marks = []; // frames around what is new or chosen: {lines, until}
    let from = null;
    this.canvas.addEventListener("pointerdown", (e) => { from = [e.clientX, e.clientY]; this.glide = this.near = null; if (e.button === 0 && !this.placing) this._grab(e); if (!this.held && !this.handles.axis) this._hinge(e); }, true); // before the camera gets it
    this.canvas.addEventListener("pointerup", (e) => {
      const still = from && Math.hypot(e.clientX - from[0], e.clientY - from[1]) < 4; from = null;
      if (this.handles.dragging) return; // it ends the drag itself, after this
      if (this.held) this._drop(still); else if (still && e.button === 0) { if (this.placing) this._place(e); else this.select(this._hit(e).thing); }
    });
    this.canvas.addEventListener("pointercancel", () => { if (!this.held) return; this._giveUp(); this._show(this.world, this.lines); });
    this.canvas.addEventListener("pointermove", (e) => { this.pointer = e; if (this.handles.dragging) return; if (this.held && from && Math.hypot(e.clientX - from[0], e.clientY - from[1]) >= 4) this.held.moved = true; if (this.held && this.held.moved) this._pull(e); });
    this.canvas.addEventListener("pointerleave", () => { this.pointer = null; this.under.textContent = ""; });
    // The same arrows and rings as for the parts of an aircraft. They hold on to a point of their
    // own that only has the gate's heading: one ring turns about the vertical, one tilts.
    this.grip = new THREE.Object3D(); this.scene.add(this.grip);
    this.handles = new TransformControls(this.camera, this.canvas);
    this.handles.setTranslationSnap(0.1); this.handles.setRotationSnap(1 / DEG); this.handles.setSize(0.75);
    this.scene.add(this.handles.getHelper());
    this.handles.addEventListener("dragging-changed", (e) => {
      if (e.value) { this._hold("handles", this.chosen.i); this.orbit.enabled = false; } else if (this.held) this._drop(false);
    });
    this.handles.addEventListener("objectChange", () => { if (this.held) { this.held.moved = true; this._pulled(); } });
    this.setTool("translate");
    new ResizeObserver(() => this._size()).observe(this.stage);
  }
  get full() { try { return localStorage.getItem(FULL) === "1"; } catch { return false; } }
  set full(on) { try { localStorage.setItem(FULL, on ? "1" : "0"); } catch { /* no storage */ } this.model.setSimple(!on); }
  get on() { return !this.box.classList.contains("hidden"); }
  get path() { return `/maps/${encodeURIComponent(this.name)}`; }

  async open(name, { closed, fly }) {
    Object.assign(this, { name, closed, flies: fly, world: null, chosen: null, info: null, glide: null, near: null, sure: null, note: "", past: [], first: null, land: "", edited: false });
    this.add(false);
    const info = await api(`${this.path}/open`, { method: "POST", json: {} });
    this.box.classList.remove("hidden"); this.trip.at = 0;
    if (window.aircraftsim) window.aircraftsim.map = this; // for the console
    this._size();
    this._take(info);
    this.view("free"); this._fit(false);
    this.canvas.focus();
    clearInterval(this.timer);
    this.timer = setInterval(() => this._look(), 200);
    const draw = (now) => { if (!this.on) return; requestAnimationFrame(draw); if (!(now - this.before < 13)) this._draw(now); }; // at most 60 to 70 a second
    requestAnimationFrame(draw);
  }
  async close() {
    clearInterval(this.timer);
    clearTimeout(this.later);
    if (this.held) this._giveUp();
    // The picture for the start window, as long as everything is loaded.
    const { info, world, model } = this;
    if (world && info && info.valid && !info.picture && (!world.landscape || (model.land && (!model.simple || (this.place && this.place.preview))))) { // the simple view of a finished landscape isn't what it looks like
      this._unmark(() => true); if (this.help) this.help.visible = false; this._handle(null);
      await takePicture(this.renderer, this.scene, model).catch((e) => console.warn("picture failed", e));
      if (this.help) this.help.visible = this.grid.checked;
    }
    this.box.classList.add("hidden");
    this._unmark(() => true);
    this._handle(null);
    this.model.dispose();
    if (this.closed) this.closed();
  }
  async fly() { const { flies, name } = this; await this.close(); flies(name); }

  // ------------------------------------------------------------------ following the file
  async _look() {
    if (this.busy || this.held || document.hidden) return;
    this.busy = true;
    const { name } = this;
    try {
      const info = await api(`${this.path}?seen=${(this.world || {}).revision || ""}`);
      if (this.on && name === this.name && !this.held && !this.saving) this._take(info);
    } catch (e) { if (this.on) { this.state.textContent = e.message; this.state.className = "pill bad"; } }
    this.busy = false;
  }
  _take(info) {
    const key = JSON.stringify({ ...info, world: 0 });
    if (info.world) {
      if (!this.mine && this.world && JSON.stringify(info.gates) !== JSON.stringify(this.raw)) this.past = []; // somebody else changed them
      Object.assign(this, { raw: info.gates, laps: info.laps, size: info.gate_size, place: info.landscape || null });
      this._show(info.world, info.lines);
    }
    if (key === this.last && this.info) return;
    this.last = key; this.info = info;
    this.title.textContent = info.title || info.name;
    this.state.textContent = info.valid ? "follows the file" : `not valid: ${info.problems.length} error${info.problems.length > 1 ? "s" : ""}`;
    this.state.className = `pill ${info.valid ? "good" : "bad"}`;
    this.flyButton.disabled = !this.world;
    this.adding.disabled = !this._may(); this.undoButton.disabled = !this.past.length || !this._may();
    this.flyButton.title = info.valid ? "" : "Flies the last valid version, the one you see";
    const at = document.activeElement;
    if (this.mine || !(at && at.type === "number" && this.side.contains(at))) this._side(); // not while a number is typed
  }
  _show(world, lines) {
    const before = this.world, key = (o) => JSON.stringify(o);
    const known = before && new Set([...before.obstacles, ...before.gates].map(key));
    this.world = world; this.lines = lines;
    this._unmark(() => true);
    this.model.set(world);
    const has = !!world.course;
    this.views.course.disabled = this.course.disabled = !has;
    if (!has && this.mode === "course") this.view("free");
    this._help();
    if (known && !this.mine) { // what is new or different lights up
      const fresh = [];
      this.model.group.traverse((o) => { if (o.userData.thing && !known.has(key(this._data(o.userData.thing)))) fresh.push(o); });
      for (const o of fresh.slice(0, 300)) this._mark(o, "#ffe14d", performance.now() + 2500);
    }
    this._way();
    // The same place in the file may be another object now.
    if (this.chosen && this.mine) { if (this.chosen.gate && this.chosen.i >= world.gates.length) this.chosen = null; }
    else if (this.chosen && before && key(this._data(this.chosen)) !== key(this._data(this.chosen, before))) this.chosen = null;
    if (this.chosen) this.select(this.chosen); else this._handle(null);
  }
  _data(thing, world = this.world) { return (thing.gate ? world.gates : world.obstacles)[thing.i]; }

  // ------------------------------------------------------------------------- the picture
  _size() {
    const w = this.stage.clientWidth, t = this.stage.clientHeight;
    if (!w || !t) return;
    this.renderer.setSize(w, t, false);
    this.camera.aspect = w / t; this.camera.updateProjectionMatrix();
  }
  _help() { // grid, north, numbers of the gates
    if (this.help) { this.scene.remove(this.help); this.help.traverse((o) => { if (o.geometry && !o.isSprite) o.geometry.dispose(); if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); } }); }
    const g = (this.help = new THREE.Group()), [size, middle] = extent(this.world);
    const step = size > 700 ? 100 : 10, n = Math.ceil(size / step / 2) * 2, c = middle.map((v) => Math.round(v / step) * step);
    const grid = new THREE.GridHelper(n * step, n, "#ffffff", "#ffffff");
    grid.material.transparent = true; grid.material.opacity = 0.35; grid.material.depthWrite = false;
    grid.position.set(c[1], 0.05, -c[0]);
    this.gridStep = step;
    const half = (n * step) / 2, north = new THREE.ArrowHelper(new THREE.Vector3(0, 0, -1), new THREE.Vector3(c[1] - half, 0.1, -(c[0] + half * 0.8)), half * 0.2, "#ff5a4d", half * 0.05, half * 0.025);
    const N = sign("N", "#ff8a80"); N.position.set(c[1] - half, 0.1, -(c[0] + half * 1.05));
    if (this.world.landscape) grid.geometry.dispose(); else g.add(grid, north, N); // it would be inside the mountains
    this.world.gates.forEach((gate, i) => { const s = sign(String(i)); s.position.copy(nedToThree(gate.center)); s.position.y += gate.height / 2 + 0.25 * gate.height; g.add(s); });
    g.visible = this.grid.checked;
    this.scene.add(g);
  }
  _fit(above) {
    let [size, [n, e]] = extent(this.world);
    if (this.place && !this.world.gates.length) [size, n, e] = [0.7 * this.place.size, 0, 0];
    this.orbit.target.set(e, this.world.gates.length ? nedToThree(this.world.gates[0].center).y : 0, -n);
    this.camera.position.copy(this.orbit.target).add(above ? new THREE.Vector3(0, 1.12 * size, 0.001 * size) : new THREE.Vector3(-0.35 * size, 0.5 * size, 0.65 * size));
    this.orbit.update();
  }
  view(mode) {
    const before = this.mode;
    this.mode = mode;
    for (const [k, b] of Object.entries(this.views)) b.classList.toggle("active", k === mode);
    for (const b of [this.course, this.runs]) b.classList.toggle("hidden", mode !== "course");
    for (const b of [this.adding, ...Object.values(this.tools), this.undoButton]) b.classList.toggle("hidden", mode === "course"); // nothing is moved in flight
    if (mode === "course" && this.placing) this.add(false);
    this.orbit.enabled = mode !== "course"; this.glide = this.near = null;
    if (!this.world) return;
    this._handle(this.chosen && this.chosen.gate ? this.chosen.i : null);
    if (mode === "course") { this.trip.fresh = true; if (this.trip.length - this.trip.at < 1) this.trip.at = 0; this.run(true); this.canvas.focus(); }
    else if (before === "course" && mode === "free") { // stay there: this is where something is to be changed
      const ahead = this.camera.getWorldDirection(new THREE.Vector3()); ahead.y = Math.min(ahead.y, -0.02); this.camera.up.set(0, 1, 0);
      this.orbit.target.copy(this.camera.position).addScaledVector(ahead, 40); this.orbit.update(); this.under.textContent = "";
    } else if (mode === "above" || before !== "free") this._fit(mode === "above");
  }

  // ------------------------------------------------------------------- along the course
  _way() { // how far each point of the course line is from its start
    const { line } = this.world, trip = this.trip, share = trip.length ? trip.at / trip.length : 0;
    trip.points = line.map(nedToThree); trip.far = [0];
    for (let k = 1; k < line.length; k++) trip.far.push(trip.far[k - 1] + trip.points[k].distanceTo(trip.points[k - 1]));
    trip.length = trip.far.at(-1) || 0; trip.at = share * trip.length; trip.goal = null;
  }
  run(on) { this.trip.runs = on; this.runs.textContent = on ? "Pause" : "Fly on"; }
  _point(far) { // of the course line, so many metres from its start
    const { points, far: to, length } = this.trip, round = this.laps > 0;
    far = round ? ((far % length) + length) % length : Math.max(0, Math.min(length, far));
    let a = 0, b = to.length - 1;
    while (b - a > 1) { const c = (a + b) >> 1; if (to[c] <= far) a = c; else b = c; }
    return points[a].clone().lerp(points[b], (far - to[a]) / (to[b] - to[a] || 1));
  }
  _travel(dt) { // one picture further, like an aircraft: looks ahead and leans into the bends
    const trip = this.trip, cam = this.camera;
    if (trip.length < 2) return;
    if (trip.goal !== null) { trip.at += (trip.goal - trip.at) * (1 - Math.exp(-dt * 7)); if (Math.abs(trip.goal - trip.at) < 0.3) trip.goal = null; }
    else if (trip.runs && !trip.grabbed) {
      trip.at += trip.speed * dt;
      if (this.laps > 0) trip.at %= trip.length; else if (trip.at >= trip.length) { trip.at = trip.length; this.run(false); }
    }
    if (trip.goal === null && !trip.grabbed) this.course.value = trip.at / trip.length;
    const v = trip.speed, ahead = 10 + 0.6 * v, here = this._point(trip.at), flat = (a, b) => { const d = b.clone().sub(a); return Math.atan2(d.x, -d.z); };
    const open = this.laps > 0 ? trip.at : Math.min(trip.at, trip.length - 2 * ahead), p = [0, 1, 2].map((k) => this._point(open + k * ahead)); // at an open end it keeps looking ahead
    const turn = Math.atan2(Math.sin(flat(p[1], p[2]) - flat(p[0], p[1])), Math.cos(flat(p[1], p[2]) - flat(p[0], p[1]))) / ahead; // per metre
    const lean = Math.max(-BANK, Math.min(BANK, Math.atan(v * v * turn / 9.81))), way = p[1].sub(p[0]).normalize();
    const want = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(new THREE.Vector3(), way, new THREE.Vector3(0, 1, 0))), a = trip.fresh ? 1 : 1 - Math.exp(-dt * 5);
    trip.lean += (lean - trip.lean) * (trip.fresh ? 1 : 1 - Math.exp(-dt * 2.5));
    (trip.look ||= new THREE.Quaternion()).slerp(want, a);
    cam.position.copy(here); cam.quaternion.copy(trip.look).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -trip.lean));
    trip.fresh = false;
    this.under.textContent = `${Math.round(trip.at)} of ${Math.round(trip.length)} m  ·  ${Math.round(v)} m/s (wheel)`;
  }

  // -------------------------------------------------------------------- coming closer
  // The camera turns about, and moves with, what is under the pointer. So moving it follows the
  // mouse exactly, however close it is. The picture doesn't change by this.
  _hinge(e) {
    if (this.mode === "course") return;
    const { point } = this._hit(e), ahead = this.camera.getWorldDirection(new THREE.Vector3());
    if (!point) return;
    const deep = Math.max(1, point.sub(this.camera.position).dot(ahead));
    this.orbit.target.copy(this.camera.position).addScaledVector(ahead, deep);
  }
  _wheel(e) { // the same share of the way with every notch, towards the pointer
    const notches = Math.max(-3, Math.min(3, e.deltaY * (e.deltaMode ? 33 : 1) / 100));
    if (this.mode === "course") { this.trip.speed = Math.max(SPEEDS[0], Math.min(SPEEDS[1], this.trip.speed * 1.12 ** -notches)); return; }
    this.glide = null;
    const at = [e.clientX, e.clientY], old = this.near;
    if (old && old.left && Math.hypot(at[0] - old.at[0], at[1] - old.at[1]) < 6) { old.left += notches; return; }
    const { point } = this._hit(e);
    this.near = { at, left: notches, point: point || this.ray.ray.at(60, new THREE.Vector3()) };
  }
  _closer(dt) {
    const near = this.near, cam = this.camera;
    if (!near || !near.left) return;
    let part = near.left * (1 - Math.exp(-dt * 14));
    if (Math.abs(near.left) < 0.02) part = near.left;
    near.left -= part; if (!near.left) this.near = null;
    const way = near.point.clone().sub(cam.position), far = way.length(), to = Math.min(20000, Math.max(Math.min(far, CLOSEST), far * NOTCH ** -part)), ahead = cam.getWorldDirection(new THREE.Vector3());
    if (far < 1e-3) return;
    cam.position.addScaledVector(way.multiplyScalar(1 / far), far - to);
    this.orbit.target.copy(cam.position).addScaledVector(ahead, Math.max(1, near.point.clone().sub(cam.position).dot(ahead)));
  }
  look(thing) { // fly there: in front of the gate, a little above
    const o = this._data(thing), p = nedToThree(o.center || o.base), big = thing.gate ? Math.max(o.width, o.height) : Math.max(...(o.size || [2 * o.r, o.height]));
    const back = thing.gate ? new THREE.Vector3(-Math.sin(o.heading), 0, Math.cos(o.heading)).applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.5) : null;
    this._glide(p, 2.6 * big, back);
  }
  _glide(to, far, from = null) {
    const d = from || this.camera.position.clone().sub(to).setY(0); if (d.lengthSq() < 1e-6) d.set(0, 0, 1);
    const end = to.clone().addScaledVector(d.normalize(), far); end.y = Math.max(end.y + 0.45 * far, this.model.ground(end.x, end.z) + 2);
    this.near = null; this.glide = { t: 0, from: this.camera.position.clone(), aim: this.orbit.target.clone(), end, to: to.clone() };
  }
  _gliding(dt) {
    const g = this.glide;
    if (!g) return;
    g.t = Math.min(1, g.t + dt / 0.7); const a = g.t * g.t * (3 - 2 * g.t);
    this.camera.position.lerpVectors(g.from, g.end, a); this.orbit.target.lerpVectors(g.aim, g.to, a);
    if (g.t === 1) this.glide = null;
  }
  _draw(now) {
    const dt = Math.min(0.1, (now - (this.before || now)) / 1000);
    this.before = now;
    if (this.mode === "course") this._travel(dt); else { this._closer(dt); this._gliding(dt); if (this.orbit.enabled) this.orbit.update(); }
    const low = this.model.ground(this.camera.position.x, this.camera.position.z) + 0.5;
    if (this.camera.position.y < low) this.camera.position.y = low;
    this.model.update(dt, this.camera.position);
    this._unmark((k) => k.until && k.until < now);
    for (const k of this.marks) if (k.until) k.lines.material.opacity = Math.min(1, (k.until - now) / 1000);
    if (this.pointer && this.mode !== "course") { this._where(this.pointer); this.pointer = null; }
    this.model.prepare(this.camera, dt);
    this.sharp.frame(now);
    this.renderer.render(this.scene, this.camera);
  }

  // ------------------------------------------------------------- what is under the pointer
  _hit(e) {
    const r = this.canvas.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), this.camera);
    let thing = null, point = null;
    if (this.model.group) for (const hit of this.ray.intersectObject(this.model.group, true)) {
      let o = hit.object;
      while (o && !o.userData.thing) o = o.parent;
      if (o) { thing = o.userData.thing; point = hit.point; break; }
    }
    if (!thing || !thing.gate) { // from far away a gate is only a few pixels: near it is enough
      let near = 16;
      this.model.gates.forEach((g, i) => { const q = g.position.clone().project(this.camera), d = Math.hypot((q.x + 1) / 2 * r.width - (e.clientX - r.left), (1 - q.y) / 2 * r.height - (e.clientY - r.top)); if (q.z < 1 && d < near) { near = d; thing = { i, gate: true }; point = g.position.clone(); } });
      if (near < 16) return { thing, point };
    }
    const ground = this._ground();
    if (ground && (!point || (this.model.land && ground.distanceTo(this.ray.ray.origin) < point.distanceTo(this.ray.ray.origin) - 1))) { thing = null; point = ground; } // the thing is behind a hill
    return { thing, point };
  }
  // Where the ray of the last ``_hit`` or ``_aim`` comes to the ground, or so many metres above it.
  _ground(lift = 0) {
    const { origin: o, direction: d } = this.ray.ray, over = (t) => o.y + t * d.y - this.model.ground(o.x + t * d.x, o.z + t * d.z) - lift;
    if (!this.model.land) return this.ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -lift), new THREE.Vector3());
    for (let t = 0, before = 0, h; t < 12000; before = t, t += Math.min(150, Math.max(0.5, 0.4 * h))) {
      h = over(t);
      if (h > 0) continue;
      for (let k = 0, a = before, b = t; k < 14; k++) { const c = (a + b) / 2; if (over(c) > 0) a = c; else b = c; if (k === 13) return this.ray.ray.at(b, new THREE.Vector3()); }
    }
    return null;
  }
  _aim(e) { const r = this.canvas.getBoundingClientRect(); this.ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), this.camera); }

  // ------------------------------------------------------------------------------ gates
  _may() { return !!(this.world && this.info && this.info.valid && this.info.own); }
  _up(north, east) { return this.model.ground(east, -north); } // height of the ground
  // How high the middle of this gate has to be so that its lower side just stands on the ground.
  _floor(g) {
    const [wide, high] = g.size || this.size, a = g.heading / DEG, tilt = (g.tilt || 0) / DEG, [n, e] = [g.at[0] + 0.5 * high * Math.sin(tilt) * Math.cos(a), g.at[1] + 0.5 * high * Math.sin(tilt) * Math.sin(a)];
    let top = -Infinity;
    for (let k = -4; k <= 4; k++) top = Math.max(top, this._up(n - k / 8 * wide * Math.sin(a), e + k / 8 * wide * Math.cos(a)));
    return top + 0.5 * high * Math.cos(tilt);
  }
  _clear(g) { return m(Math.max(0, g.at[2] - this._floor(g))); } // from the ground to its lower side
  _raise(g, clear) { g.at[2] = Math.ceil(100 * (this._floor(g) + Math.max(0, clear)) - 1e-6) / 100; } // never into the ground
  _stand(g) { if (g.at[2] < this._floor(g)) this._raise(g, 0); }
  add(on) {
    this.placing = on; this.adding.classList.toggle("active", on); this.stage.classList.toggle("on-handle", on);
    if (!on && this.first) { this.first = null; this._mark0(null); }
    this._tell(on ? "Click on the ground where a gate goes. It comes after the chosen gate, or last." : "");
  }
  _tell(text) { this.note = text; if (this.info) this._side(); }
  _mark0(at) { // a course needs two gates: the first one is only a sign until the second is there
    if (this.sign0) { this.scene.remove(this.sign0); this.sign0.material.map.dispose(); this.sign0.material.dispose(); this.sign0 = null; }
    if (at) { this.sign0 = sign("0", "#7ee787"); this.sign0.position.copy(at); this.scene.add(this.sign0); }
  }
  _place(e) {
    const { point } = this._hit(e);
    if (!point || !this._may() || this.saving) return;
    const { raw } = this, north = m(-point.z), east = m(point.x), at = [north, east, m(this._up(north, east) + LIFT + this.size[1] / 2)];
    const towards = (a, b) => turned(Math.atan2(b[1] - a[1], b[0] - a[0]) * DEG);
    if (!raw.length && !this.first) { this.first = at; this._mark0(new THREE.Vector3(east, at[2], -north)); this._tell("This is the start. Now click where the next gate goes."); return; }
    const list = raw.length ? [...raw] : [{ at: this.first, heading: towards(this.first, at) }], k = this.chosen && this.chosen.gate ? this.chosen.i + 1 : list.length;
    this.first = null; this._mark0(null);
    const before = list[k - 1], after = list[k] || (this.laps ? list[0] : null); // in the middle of the course it looks from the gate before to the next one
    list.splice(k, 0, { at, heading: towards(before.at, after ? after.at : at) });
    for (const g of raw.length ? [list[k]] : list) this._raise(g, LIFT);
    this.chosen = { i: k, gate: true };
    this._save(list);
  }
  // Writes the gates into the file. What was there before goes to the steps of Undo.
  async _save(gates, laps = this.laps, step = true) {
    if (this.saving) return;
    const was = { gates: this.raw, laps: this.laps };
    this.saving = this.mine = true; this.handles.enabled = false;
    try {
      const info = await api(`${this.path}/gates`, { method: "PUT", json: { gates, laps, seen: this.world.revision } });
      if (step) this.past.push(was);
      this.note = ""; this.last = ""; this._take(info);
    } catch (e) { this.note = e.message; this._show(this.world, this.lines); this._side(); }
    this.saving = this.mine = false; this.handles.enabled = true;
  }
  undo() { const last = this.past.pop(); if (last) this._save(last.gates, last.laps, false); }
  change(i, fn) { const gates = structuredClone(this.raw); fn(gates[i]); this._stand(gates[i]); this._save(gates); }
  remove() { // the last two go together: one gate isn't a course
    if (!this.chosen || !this.chosen.gate || !this._may()) return;
    const gates = this.raw.filter((_, i) => i !== this.chosen.i);
    this.chosen = null; this._save(gates.length < 2 ? [] : gates);
  }
  key(e) {
    if (e.key === " " && this.mode === "course") { this.run(!this.trip.runs); return true; }
    if (e.key === "Escape") { if (this.placing) this.add(false); else this.select(null); return true; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { this.undo(); return true; }
    if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === "r") { if (!this.held) this.setTool(this.handles.mode === "rotate" ? "translate" : "rotate"); return true; }
    if (this.held || e.ctrlKey || e.metaKey || e.altKey || !this.chosen || !this.chosen.gate || !this._may()) return false;
    const { i } = this.chosen, far = e.shiftKey ? 5 : 1;
    if (e.key === "Delete") { this.remove(); return true; }
    const go = { ArrowLeft: (g) => { g.heading = turned(g.heading - 5 * far); }, ArrowRight: (g) => { g.heading = turned(g.heading + 5 * far); }, ArrowUp: (g) => { g.at[2] = m(g.at[2] + far); }, ArrowDown: (g) => { g.at[2] = m(g.at[2] - far); }, PageUp: (g) => lean(g, (g.tilt || 0) + 5 * far), PageDown: (g) => lean(g, (g.tilt || 0) - 5 * far) }[e.key];
    if (go) this.change(i, go);
    return !!go;
  }
  setTool(tool) { // "translate" or "rotate"
    this.handles.setMode(tool);
    for (const axis of ["Y", "Z"]) this.handles[`show${axis}`] = tool === "translate" || axis === "Y"; // a gate doesn't roll
    this.handles.setSpace(tool === "rotate" ? "local" : "world");
    for (const [k, b] of Object.entries(this.tools)) b.classList.toggle("active", k === tool);
  }
  // Dragging the gate itself: it keeps its height above the ground; with Shift it goes up and down.
  _grab(e) {
    if (!this._may() || this.saving || this.mode === "course" || this.handles.axis) return; // on an arrow or a ring
    this._aim(e);
    const { thing } = this._hit(e);
    if (!thing || !thing.gate) return;
    this._hold(e.shiftKey ? "raise" : "move", thing.i);
    this.orbit.enabled = false; this.canvas.setPointerCapture(e.pointerId);
    const g = this.held.gate, p = this.model.gates[this.held.i].position; // where it was taken, so that it doesn't jump
    const hit = this.held.how === "raise" ? this._upright(p) : this._ground(g.at[2] - this._up(...g.at));
    this.held.off = hit ? p.clone().sub(hit) : new THREE.Vector3();
  }
  _hold(how, i) { this.held = { how, i, gate: structuredClone(this.raw[i]), moved: false }; }
  _upright(p) { const d = this.camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize(); return this.ray.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(d, p), new THREE.Vector3()); }
  _pull(e) {
    const { how, i, gate, off } = this.held, mesh = this.model.gates[i], start = this.raw[i];
    this._aim(e);
    if (how === "move") {
      const p = this._ground(start.at[2] - this._up(...start.at));
      if (!p || p.distanceTo(mesh.position) > 2000) return;
      this._along(gate, start, -(p.z + off.z), p.x + off.x);
    } else { const p = this._upright(mesh.position); if (p) { gate.at[2] = m(p.y + off.y); this._stand(gate); } }
    this._moved();
  }
  _along(gate, start, north, east) { const clear = this._clear(start); gate.at = [m(north), m(east), start.at[2]]; this._raise(gate, clear); } // it keeps its height above the ground
  _pulled() { // by an arrow or a ring
    const { i, gate } = this.held, start = this.raw[i], { axis, mode, rotationAngle } = this.handles, p = this.grip.position;
    if (mode === "rotate") { if (axis === "X") lean(gate, (start.tilt || 0) + rotationAngle * DEG); else gate.heading = turned(start.heading - rotationAngle * DEG); }
    else if (axis.includes("Y")) gate.at = [m(-p.z), m(p.x), m(p.y)];
    else this._along(gate, start, -p.z, p.x);
    this._stand(gate);
    this._moved();
  }
  _moved() { // shows the gate that is held where it is now
    const { i, gate } = this.held, mesh = this.model.gates[i];
    mesh.position.set(gate.at[1], gate.at[2], -gate.at[0]); mesh.rotation.set((gate.tilt || 0) / DEG, -gate.heading / DEG, 0, "YXZ");
    this._unmark(() => true);
    if (this.held.how === "handles") this._put(gate); else this._handle(null);
    this.under.textContent = `gate ${i}: north ${gate.at[0]}, east ${gate.at[1]}, ${this._clear(gate)} above the ground, heading ${gate.heading}°, tilt ${gate.tilt || 0}°`;
  }
  _giveUp() { this.held.moved = false; if (this.handles.dragging) this.handles.pointerUp(null); else this._drop(true); } // nothing is saved
  _drop(still) {
    const { i, gate, moved } = this.held;
    this.held = null; this.orbit.enabled = this.mode !== "course";
    if (still || !moved) return this.select({ i, gate: true });
    const gates = structuredClone(this.raw); gates[i] = gate;
    this.chosen = { i, gate: true };
    this._save(gates);
  }
  _put(gate) { this.grip.position.set(gate.at[1], gate.at[2], -gate.at[0]); this.grip.rotation.set(0, -gate.heading / DEG, 0); }
  _handle(i) { // arrows or rings on the chosen gate
    if (i === null || !this._may() || !this.raw[i] || this.mode === "course") { this.handles.detach(); return; }
    this._put(this.raw[i]); this.handles.attach(this.grip);
  }

  _where(e) {
    const { thing, point } = this._hit(e);
    const o = thing && this._data(thing);
    this.under.textContent = point ? `north ${(-point.z).toFixed(1)}, east ${point.x.toFixed(1)}${thing ? `, up ${point.y.toFixed(1)}  ·  ${o.name}` : ""}` : "";
  }
  _mark(o, color, until = 0) {
    o.updateWorldMatrix(true, true);
    const box = new THREE.Box3(), inverse = o.matrixWorld.clone().invert(), one = new THREE.Box3();
    o.traverse((x) => { if (x.geometry) { x.geometry.computeBoundingBox(); box.union(one.copy(x.geometry.boundingBox).applyMatrix4(inverse.clone().multiply(x.matrixWorld))); } });
    const lines = new THREE.Box3Helper(box, color);
    lines.material.depthTest = false; lines.material.transparent = true; lines.renderOrder = 15;
    const holder = new THREE.Group();
    holder.applyMatrix4(o.matrixWorld);
    holder.add(lines);
    this.scene.add(holder);
    this.marks.push({ lines, holder, until });
  }
  _unmark(which) {
    this.marks = this.marks.filter((k) => {
      if (!which(k)) return true;
      this.scene.remove(k.holder); k.lines.geometry.dispose(); k.lines.material.dispose();
      return false;
    });
  }
  select(thing) {
    this.chosen = thing;
    this._unmark((k) => !k.until);
    if (thing && this.model.group) this.model.group.traverse((o) => { const t = o.userData.thing; if (t && t.i === thing.i && t.gate === thing.gate) this._mark(o, "#4da3ff"); });
    this._handle(thing && thing.gate ? thing.i : null);
    this._side();
  }

  // -------------------------------------------------------------------- right-hand side
  _number(label, unit, value, step, set, min = "") {
    const input = h("input", { type: "number", step, min, value: String(value), disabled: !this._may(), onchange: () => { const v = parseFloat(input.value); if (Number.isFinite(v)) set(v); else this._side(); } });
    return h("label", { class: "ed-row" }, h("span", { text: label }), input, h("small", { text: unit }));
  }
  _gate() { // the numbers of the chosen gate
    const { i } = this.chosen, g = this.raw[i], own = (fn) => (v) => this.change(i, (x) => fn(x, v)), size = g.size || this.size;
    return [
      this._number("North", "m", g.at[0], 1, own((x, v) => this._along(x, structuredClone(x), v, x.at[1]))), this._number("East", "m", g.at[1], 1, own((x, v) => this._along(x, structuredClone(x), x.at[0], v))),
      this._number("Above the ground", "m, lower side", this._clear(g), 0.5, own((x, v) => this._raise(x, v)), 0),
      this._number("Heading", "°", g.heading, 5, own((x, v) => { x.heading = turned(v); })), this._number("Tilt", "°, up: climbs", g.tilt || 0, 5, own(lean)),
      this._number("Width", "m", size[0], 0.5, own((x, v) => { x.size = [v, size[1]]; })), this._number("Height", "m", size[1], 0.5, own((x, v) => { x.size = [size[0], v]; })),
      h("div", { class: "btnrow" }, button("Go there", () => { if (this.mode !== "free") this.view("free"); this.look(this.chosen); }, { title: "Double-click on a gate does the same" }), button("Delete this gate", () => this.remove(), { disabled: !this._may(), class: "ed-button danger" })),
      h("p", { class: "hint", text: "Drag its arrows to move it, its rings to turn and tilt it (R switches), or the gate itself: with Shift that raises it. Arrow keys turn and raise it, Page Up and Page Down tilt it." }),
    ];
  }
  _swiss() { // the landscape and its build
    const { place: p, info: i } = this;
    if (!p) return [];
    const job = i.job, act = (method) => async () => { try { const info = await api(`${this.path}/build`, { method }); this.last = ""; this._take(info); } catch (e) { this._tell(e.message); } };
    const where = h("div", { class: "mp-fact" }, h("span", { text: "Middle, size" }), h("b", { text: `${Math.round(p.place.east)}, ${Math.round(p.place.north)} · ${p.size / 1000} km` }));
    const tick = h("label", { class: "mp-grid" }, h("input", { type: "checkbox", checked: this.full && !p.preview, disabled: !!p.preview, onchange: (e) => { this.full = e.target.checked; } }), "Show built map (requires beefy PC)");
    if (job && job.running) return [h("h4", { text: "Landscape" }), where, h("progress", { max: 1, value: job.share, class: "mp-bar" }), h("p", { class: "hint", text: `${Math.round(100 * job.share)} % ${job.text}` }), h("div", { class: "btnrow" }, button("Cancel", act("DELETE")))];
    const text = p.preview ? "This is a preview. Place the gates first: along the course the landscape gets its full detail." : "After moving the course far away from where it was, build again: full detail is only near the course.";
    return [h("h4", { text: "Landscape" }), where, job && job.error ? h("p", { class: "hint warn", text: `The build failed: ${job.error}. ${p.preview ? "" : "The landscape from before is still there."}` }) : null, job && job.cancelled ? h("p", { class: "hint", text: "The build was cancelled." }) : null,
      h("p", { class: "hint", text }), p.shared ? h("p", { class: "hint", text: "Other maps use this landscape, too: the build makes a new one for this map." }) : null,
      h("div", { class: "btnrow" }, button(p.preview ? "Build the landscape" : "Build again", act("POST"), { class: "ed-button go", disabled: !i.valid })), tick, h("p", { class: "hint", text: "Takes some minutes and up to 5 GB of memory. You can leave this page in the meantime, but not close the simulator." })];
  }
  _copy(text, label, title) {
    const b = button(label, async () => {
      try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; } catch { this.note = text; this._side(); return; }
      setTimeout(() => { b.textContent = label; }, 1500);
    }, { title });
    return b;
  }
  _line(n) { return h("button", { type: "button", class: "mp-line", title: "Copy a command for VS Code's terminal that opens this line", onclick: (e) => { const t = `code -g "${this.info.path}:${n}"`; navigator.clipboard.writeText(t).then(() => { e.target.textContent = "copied"; setTimeout(() => { e.target.textContent = `line ${n}`; }, 1200); }, () => { this.note = t; this._side(); }); } }, `line ${n}`); }
  _side() {
    const i = this.info, w = this.world;
    if (!i) return;
    const list = (items) => items.map((x) => h("div", { class: "mp-item" }, this._line(x.line), h("span", { text: x.text })));
    let length = 0;
    if (w) for (let k = 1; k < w.line.length; k++) length += Math.hypot(...w.line[k].map((x, a) => x - w.line[k - 1][a]));
    const revert = (to, label, title, off) => {
      const b = button(label, async () => {
        try { const info = await api(`${this.path}/revert`, { method: "POST", json: { to } }); this.last = ""; this._take(info); } catch (e) { this.note = e.message; this._side(); }
      }, { title, disabled: off });
      return b;
    };
    this.side.replaceChildren(...[
      this.land ? h("p", { class: "hint warn", text: this.land }) : null,
      this.note ? h("p", { class: "hint mp-path warn", text: this.note }) : null,
      ...this._thing(), ...this._swiss(),
      h("h2", { text: "The file" }), h("p", { class: "hint mp-path", text: i.path }),
      h("div", { class: "btnrow" }, this._copy(i.path, "Copy the path"), this._copy(`code "${i.path}"`, "Copy: open in VS Code", "A command for the terminal inside VS Code")),
      i.valid ? h("p", { class: "hint", text: "Gates are placed here, everything else is edited in the file. What you see changes with every save." }) : null,
      ...(i.valid ? [] : [h("h4", { text: w ? "Not valid. You see the last valid version" : "Not valid yet" }), ...list(i.problems)]),
      h("div", { class: "btnrow" },
        revert("valid", "Back to the last valid version", "Overwrites the file. The text that is there now is kept beside it in .versions", i.valid || !w),
        revert("opened", "Back to when I opened it", "Overwrites the file. The text that is there now is kept beside it in .versions", !i.opened)),
      ...(i.hints.length ? [h("h4", { text: "Hints" }), ...list(i.hints)] : []),
      ...(w ? [h("h4", { text: "The map" }), ...[["Gates after the start", Math.max(0, w.gates.length - 1)], ["Course", `${Math.round(length)} m${w.laps ? ` × ${w.laps} laps` : ""}`], ["Obstacles", w.obstacles.length], ...(w.landscape ? [] : [["Grid", `${this.gridStep} m`]])].map(([a, b]) => h("div", { class: "mp-fact" }, h("span", { text: a }), h("b", { text: String(b) }))), this._number("Laps", "0: one way", this.laps, 1, (v) => this._save(this.raw, Math.max(0, Math.round(v))))] : []),
    ].filter(Boolean));
  }
  _thing() {
    if (!this.chosen || !this.world) return [h("p", { class: "hint", text: "Click on something in the picture to choose it. “Add gates” places new ones." })];
    const t = this.chosen, o = this._data(t), p = o.center || o.base, up = o.size ? -p[2] - o.size[2] / 2 : -p[2];
    const rows = [["North, east", `${m(p[0])}, ${m(p[1])}`], ["Bottom", `${m(up)} m`]];
    if (t.gate) rows.length = 0;
    else if (o.size) rows.push(["Size", `${o.size.map(m).join(" × ")} m`], ["Heading", `${angle(o.yaw)}°`]);
    else rows.push(["Radius, height", `${m(o.r)}, ${m(o.height)} m`]);
    const n = (t.gate ? this.lines.gates : this.lines.obstacles)[t.i], many = !t.gate && this.lines.obstacles.filter((x) => x === n).length;
    return [h("h4", { text: "Chosen" }), h("div", { class: "mp-item" }, this._line(n), h("span", { text: `${o.name}${many > 1 ? ` (one of ${many} from this entry)` : ""}` })), ...rows.map(([a, b]) => h("div", { class: "mp-fact" }, h("span", { text: a }), h("b", { text: b }))), ...(t.gate ? this._gate() : [])];
  }
}
