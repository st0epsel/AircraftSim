// The 3D workshop: bodies, components, hinge lines, centre of gravity. Everything inside `model`
// is in editor axes (x forward, y right, z down, metres, origin at the foremost point).
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { TransformControls } from "three/TransformControls";
import { FRD_TO_THREE, aimAt, partQuat, partRot } from "../frames.js";
import { Hinged } from "../meshes.js";
import { propeller } from "../models.js";
import { FlowModel } from "./flow.js";
import { GridModel } from "./grid.js";

const KIND_COLOR = { battery: "#e8b13a", esc: "#3fa66b", motor: "#59626f", tilt: "#d6589a", thruster: "#e0703a", servo: "#4a7fd6", receiver: "#9b6fd0", ballast: "#a3a9b3", light: "#ffffff", camera: "#20242c", chase: "#7a5cff" };
const CAMERAS = ["camera", "chase"];
const ROLE_COLOR = { surface: "#e8622c", wheel: "#4a4f58", skid: "#4a4f58", pin: "#d0a53f" };
const SELECTED = new THREE.Color("#4ea1ff");
const VIEWS = { "3d": [0.75, 0.5, -1], front: [0, 0, -1], side: [1, 0, 0], top: [0, 1, 0.0001] };

export const thrustAxis = (p) => {
  const t = (p.tilt * Math.PI) / 180, y = (p.toe * Math.PI) / 180;
  return [Math.cos(t) * Math.cos(y), Math.cos(t) * Math.sin(y), -Math.sin(t)];
};
const PROP_GAP = 0.006; // as in hangar/spec.py
// Distance of the propeller from the middle of its motor, along the thrust: negative if behind.
export const propAt = (p) => (p.propeller.side === "behind" ? -1 : 1) * (p.propeller.offset ?? p.size[0] / 2 + PROP_GAP);
const DRIVES = ["motor", "thruster"];
const unit = (v) => { const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
// Where a tilt mount at an angle [deg] puts what it carries: turned about its axis.
function turnedBy(group, mount, deg) {
  const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(...unit(mount.turns)), (deg * Math.PI) / 180), at = new THREE.Vector3(...mount.pos);
  group.quaternion.copy(q);
  group.position.copy(at).sub(at.clone().applyQuaternion(q));
}
// Unit vector along a hinge: to the right for wings, up for fins (hangar/surfaces.py hinge_axis).
export function hingeAxis(a, b) {
  const d = b.map((v, i) => v - a[i]), n = Math.hypot(...d) || 1, u = d.map((v) => v / n);
  const flip = Math.abs(u[1]) > 0.3 ? u[1] < 0 : u[2] >= 0;
  return flip ? u.map((v) => -v) : u;
}

function sprite(draw, size = 64) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d"), size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, depthWrite: false, sizeAttenuation: false }));
  m.renderOrder = 20;
  return m;
}
const cgMark = () => sprite((g, n) => { // the usual sign for a centre of gravity
  const r = n / 2 - 3;
  for (let q = 0; q < 4; q++) {
    g.beginPath(); g.moveTo(n / 2, n / 2); g.arc(n / 2, n / 2, r, (q * Math.PI) / 2, ((q + 1) * Math.PI) / 2); g.closePath();
    g.fillStyle = q % 2 ? "#ffffff" : "#111418"; g.fill();
  }
  g.strokeStyle = "#f5c542"; g.lineWidth = 5; g.beginPath(); g.arc(n / 2, n / 2, r, 0, 7); g.stroke();
});
const npMark = () => sprite((g, n) => {
  g.fillStyle = "#338ced"; g.strokeStyle = "#ffffff"; g.lineWidth = 5;
  g.beginPath(); g.moveTo(n / 2, 5); g.lineTo(n - 5, n / 2); g.lineTo(n / 2, n - 5); g.lineTo(5, n / 2); g.closePath(); g.fill(); g.stroke();
});

export class EditorView {
  // on: {pick(selection), hover(text), move(selection, position), turn(selection, rotation),
  // head(roll, pitch, yaw of the flight direction), rings(shown), done()}
  constructor(canvas, on) {
    this.canvas = canvas; this.on = on;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#232b37");
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 1000);
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#5b6270", 2.0));
    const sun = new THREE.DirectionalLight("#ffffff", 1.8);
    sun.position.set(-2, 5, -3);
    this.scene.add(sun);
    this.model = new THREE.Group();
    this.model.matrixAutoUpdate = false;
    this.model.matrix.copy(FRD_TO_THREE);
    this.scene.add(this.model);
    this.bodies = new THREE.Group(); this.parts = new THREE.Group(); this.lines = new THREE.Group(); this.marks = new THREE.Group();
    this.model.add(this.bodies, this.parts, this.lines, this.marks);
    this.cg = cgMark(); this.np = npMark();
    this.cg.scale.setScalar(0.022); this.np.scale.setScalar(0.02);
    this.marks.add(this.np, this.cg);
    this.cg.visible = this.np.visible = false;
    this.flow = new FlowModel(this.model); // shown instead of the model
    this.grid = new GridModel(this.model); // so is the wind tunnel's mesh
    this.wind = null; this.tilt = [0, 0];
    this.ground = new THREE.Group();
    this.scene.add(this.ground);

    this.air = new THREE.Group(); // the box of air around it
    this.model.add(this.air);
    this.wide = false; this.tags = [];
    this._grips(canvas); // before the camera listens to the mouse
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.enableDamping = true; this.orbit.dampingFactor = 0.15;
    this.handles = new TransformControls(this.camera, canvas);
    this.handles.setTranslationSnap(0.0005);
    this.handles.setRotationSnap(Math.PI / 180);
    this.tool = "translate";
    this.handles.setSize(0.75);
    this.scene.add(this.handles.getHelper());
    this.heading = new THREE.Group(); // the thick arrow: which way the aircraft normally flies
    this.model.add(this.heading);
    this.rings = false; this.mounts = new Map();
    this.handles.addEventListener("dragging-changed", (e) => { this.orbit.enabled = !e.value; if (!e.value) { this.dragged = true; this.on.done(); } });
    this.handles.addEventListener("objectChange", () => {
      const o = this.handles.object;
      if (!o) return;
      if (o === this.heading) return this.on.head(partRot(o.quaternion));
      if (this.handles.mode === "translate") this.on.move(o.userData.sel, o.position.toArray().map((v) => +v.toFixed(5)));
      else if (o.userData.axis) this.on.turn(o.userData.sel, { axis: new THREE.Vector3(...o.userData.axis).applyQuaternion(o.quaternion).toArray() });
      else this.on.turn(o.userData.sel, { rot: partRot(o.quaternion) });
    });

    this.meshes = []; this.hinged = new Map(); this.props = new Map(); this.hosts = {}; this.xray = false; this.focus = "body"; this.sel = null; this.editable = true;
    this.box = new THREE.Box3(new THREE.Vector3(-0.3, -0.2, -0.05), new THREE.Vector3(0, 0.2, 0.05));
    let down = null;
    // The rings of the flight direction go away with a click anywhere else, on the page as well.
    addEventListener("pointerdown", (e) => {
      if (!this.rings || (e.target === canvas && this.handles.axis) || (e.target.closest && e.target.closest("#ed-heading, .ed-heading"))) return;
      this.showRings(false);
    }, true);
    canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; this.dragged = false; });
    canvas.addEventListener("pointerup", (e) => {
      if (!down || this.dragged || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      this.on.pick(this._hit(e));
    });
    canvas.addEventListener("pointermove", (e) => { if (e.buttons) return; this.on.hover(this._hit(e)); if (this._grip(e)) canvas.style.cursor = "grab"; });
    canvas.addEventListener("pointerleave", () => this.on.hover(null));
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  resize() {
    const w = this.canvas.clientWidth, hgt = this.canvas.clientHeight;
    if (!w || !hgt) return;
    this.renderer.setSize(w, hgt, false);
    this.camera.aspect = w / hgt;
    this.camera.updateProjectionMatrix();
    if (!this.placed) this.look("3d");
  }

  // list: what loadMesh returned, or []
  setMesh(list) { this.meshes = list; this.cut = new Map(); this.key = null; }
  // cut: what loadCut returned: the wings with recesses, and the surfaces taken out of them
  setCut(cut, version) { this.cut = cut; this.cutVersion = version; if (this.doc) this.setDoc(this.doc); }

  // Rebuild what the document describes. Cheap enough to do after every change.
  setDoc(doc) {
    this.doc = doc;
    const key = JSON.stringify([this.meshes.length, doc.color, doc.bodies.map((b) => b.role), doc.surfaces.map((s) => [s.id, s.body, s.body === null ? null : s.hinge, this._host(s)]), this.cutVersion, doc.bodies.map((b) => b.mount || null)]);
    if (key !== this.key) this._bodies(doc);
    this.key = key;
    this._parts(doc);
    this._lines(doc);
    this._size();
    this._heading();
    this.select(this.sel);
  }

  // Everything on a tilt mount is in a group of its own, which turns.
  _on(parent, doc, id) {
    const m = id && doc.parts.find((p) => p.id === id && p.kind === "tilt");
    if (!m) return parent;
    const g = new THREE.Group();
    g.userData.mount = id;
    turnedBy(g, m, (this.tilts || {})[id] || 0);
    parent.add(g);
    return g;
  }
  // angles: mount id -> degrees
  tiltTo(angles) {
    this.tilts = angles;
    if (this.handles.dragging || !this.doc) return;
    for (const group of [this.bodies, this.parts]) for (const g of group.children) if (g.userData.mount) { const m = this.doc.parts.find((p) => p.id === g.userData.mount); if (m) turnedBy(g, m, angles[m.id] || 0); }
  }

  // ---- the flight direction (docs/concepts/wind-tunnel.md, section 2)
  _heading() {
    if (this.handles.dragging && this.handles.object === this.heading) return;
    const c = this.box.getCenter(new THREE.Vector3()), e = this.extent;
    this.heading.quaternion.copy(partQuat(this.doc.flight_direction || [0, 0, 0]));
    this.heading.position.copy(c);
    // It starts just outside the aircraft, on whichever side it points to.
    const d = new THREE.Vector3(1, 0, 0).applyQuaternion(this.heading.quaternion).toArray().map(Math.abs), half = this.box.getSize(new THREE.Vector3()).toArray().map((v) => v / 2);
    const start = Math.min(...d.map((v, i) => (v > 0.02 ? half[i] / v : Infinity))) + 0.04 * e, key = `${e.toFixed(3)} ${start.toFixed(3)}`;
    if (key === this.headKey) return;
    this.headKey = key;
    dispose(this.heading); this.heading.clear();
    const mat = () => new THREE.MeshStandardMaterial({ color: "#7ee787", roughness: 0.5 });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.011 * e, 0.011 * e, 0.15 * e, 20), mat()), tip = new THREE.Mesh(new THREE.ConeGeometry(0.03 * e, 0.075 * e, 24), mat());
    for (const [m, x] of [[shaft, start + 0.075 * e], [tip, start + 0.187 * e]]) { m.rotation.z = -Math.PI / 2; m.position.x = x; m.userData.head = true; }
    const text = sprite((g, n) => { g.fillStyle = "#7ee787"; g.font = `600 ${n * 0.3}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("front", n / 2, n / 2); }, 128);
    text.scale.setScalar(0.09); text.position.x = start + 0.28 * e;
    this.heading.add(shaft, tip, text);
  }
  showRings(on) {
    if (this.rings === on) return;
    this.rings = on && this.editable;
    this.select(this.sel);
    this.on.rings(this.rings);
  }

  // The body a drawn surface is part of.
  _host(s) { return s.body !== null ? null : s.wing ?? this.hosts[s.id] ?? null; }

  _bodies(doc) {
    this.bodies.traverse((o) => { if (o.isMesh) o.material.dispose(); }); // the shapes stay in the cache
    this.bodies.clear(); this.hinged.clear();
    const surface = new Map(doc.surfaces.filter((s) => s.body !== null).map((s) => [s.body, s]));
    this.meshes.forEach(({ geometry }, i) => {
      const role = (doc.bodies[i] || {}).role;
      const make = (shape, color, more = {}) => {
        const m = new THREE.Mesh(shape, new THREE.MeshStandardMaterial({ color, roughness: 0.6, side: THREE.DoubleSide }));
        m.userData = { sel: { type: "body", id: i, ...more }, base: m.material.color.clone() };
        return m;
      };
      for (const s of doc.surfaces) { // drawn ones are cut out of their wing, by the server
        if (this._host(s) !== i || !this.cut.has(s.id)) continue;
        const hinge = new Hinged(make(this.cut.get(s.id), ROLE_COLOR.surface, { surface: s.id }), s.hinge[0], hingeAxis(...s.hinge));
        this.hinged.set(s.id, hinge);
        this._on(this.bodies, doc, (doc.bodies[i] || {}).mount).add(hinge.pivot);
      }
      const m = make(this.cut.get(`body ${i}`) || geometry, ROLE_COLOR[role] || doc.color);
      const s = surface.get(i);
      const place = this._on(this.bodies, doc, (doc.bodies[i] || {}).mount);
      if (!s) return place.add(m);
      const hinge = new Hinged(m, s.hinge[0], hingeAxis(...s.hinge));
      this.hinged.set(s.id, hinge);
      place.add(hinge.pivot);
    });
  }

  _parts(doc) {
    const dragging = this.handles.dragging && this.handles.object;
    if (dragging) return; // the dragged object is already where it belongs
    this.handles.detach();
    dispose(this.parts);
    this.parts.clear(); this.props.clear();
    for (const p of doc.parts) {
      const g = new THREE.Group(), color = p.color || KIND_COLOR[p.kind] || "#999";
      const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.5, ...(p.kind === "light" ? { emissive: color, emissiveIntensity: 0.8 } : {}) });
      let body;
      if (DRIVES.includes(p.kind)) {
        const axis = thrustAxis(p);
        g.userData.axis = axis;
        body = new THREE.Mesh(new THREE.CylinderGeometry(p.size[1] / 2, p.size[1] / 2, p.size[0], 24), mat);
        body.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...axis));
        if (p.propeller) { const prop = propeller(p.propeller.diameter, axis, "#9fc6ff"); prop.userData.show(0, 1, 0); prop.userData.sel = { type: "prop", id: p.id }; prop.position.set(...axis).multiplyScalar(propAt(p)); this.props.set(p.id, prop); g.add(prop); }
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(...axis), new THREE.Vector3(...axis).multiplyScalar(p.propeller ? propAt(p) : 0), Math.max(0.06, (p.propeller ? p.propeller.diameter : 0.1) * 0.6), "#7ee787", 0.02, 0.012);
        arrow.traverse((o) => { o.raycast = () => {}; });
        g.add(arrow);
      } else if (p.kind === "tilt") { // a pin along its axis
        const axis = unit(p.turns), long = Math.max(...p.size);
        body = new THREE.Mesh(new THREE.CylinderGeometry(0.22 * long, 0.22 * long, 1.6 * long, 20), mat);
        body.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...axis));
      } else body = new THREE.Mesh(new THREE.BoxGeometry(...p.size), mat);
      body.userData = { base: mat.color.clone(), glow: p.kind === "light" ? new THREE.Color(color) : null };
      g.add(body);
      if (CAMERAS.includes(p.kind)) g.add(sight(p));
      g.position.set(...p.pos);
      if (!DRIVES.includes(p.kind) && p.kind !== "tilt") g.quaternion.copy(partQuat(this._rot(p)));
      g.userData.turns = p.kind !== "tilt";
      g.userData.kind = p.kind;
      g.userData.sel = { type: "part", id: p.id };
      this._on(this.parts, doc, DRIVES.includes(p.kind) ? p.mount : null).add(g); // (the servo stays)
    }
  }
  // The groups of all components, also those on a mount.
  _each() { return this.parts.children.flatMap((g) => (g.userData.mount ? g.children : [g])); }

  // A camera that always looks at the aircraft turns with its place.
  _rot(p) { return p.data && p.data.aim ? aimAt(p.pos, this.cg.visible ? this.cg.position.toArray() : [0, 0, 0]) : p.rot || [0, 0, 0]; }

  _lines(doc) {
    if (this.handles.dragging) { // only the line follows
      for (const l of this.lines.children) if (l.isLine) { const s = doc.surfaces.find((x) => x.id === l.userData.id); if (s) l.geometry.setFromPoints(s.hinge.map((p) => new THREE.Vector3(...p))); }
      return;
    }
    dispose(this.lines);
    this.lines.clear();
    for (const s of doc.surfaces) {
      const on = this.sel && this.sel.type === "surface" && this.sel.id === s.id;
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(s.hinge.map((p) => new THREE.Vector3(...p))),
        new THREE.LineBasicMaterial({ color: on ? "#4ea1ff" : "#ffb02e", depthTest: false, transparent: true }));
      line.renderOrder = 15; line.userData.id = s.id;
      this.lines.add(line);
      if (!on) continue;
      s.hinge.forEach((p, i) => {
        const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ color: "#4ea1ff", depthTest: false, transparent: true }));
        ball.position.set(...p); ball.renderOrder = 16;
        ball.userData.sel = { type: "hinge", id: s.id, end: i };
        this.lines.add(ball);
      });
    }
  }

  // Extent, the ground grid below it and a scale that fits.
  _size() {
    const box = new THREE.Box3();
    for (const { geometry } of this.meshes) box.union(geometry.boundingBox);
    for (const p of this.doc.parts) {
      if (CAMERAS.includes(p.kind)) continue; // they look at it, or fly metres behind
      const r = p.kind === "motor" && p.propeller ? p.propeller.diameter / 2 : 0;
      const c = new THREE.Vector3(...p.pos);
      if (r) c.addScaledVector(new THREE.Vector3(...thrustAxis(p)), propAt(p));
      const half = new THREE.Vector3(...p.size).multiplyScalar(0.5).addScalar(r * 0.7);
      box.union(new THREE.Box3(c.clone().sub(half), c.clone().add(half)));
    }
    if (box.isEmpty()) box.set(new THREE.Vector3(-0.3, -0.2, -0.05), new THREE.Vector3(0, 0.2, 0.05));
    const before = this.extent;
    this.box = box;
    this.extent = box.getSize(new THREE.Vector3()).length();
    const cell = 10 ** Math.floor(Math.log10(this.extent)) / (this.extent / 10 ** Math.floor(Math.log10(this.extent)) > 4 ? 1 : 10), key = `${cell} ${box.max.z.toFixed(3)} ${box.max.x.toFixed(2)}`;
    if (key !== this.gridKey) {
      this.gridKey = key;
      this.cell = cell;
      dispose(this.ground); this.ground.clear();
      const n = 2 * Math.ceil((0.8 * this.extent) / cell), grid = new THREE.GridHelper(n * cell, n, "#5b6a80", "#364152");
      const mid = box.getCenter(new THREE.Vector3());
      this.ground.position.set(0, -box.max.z - 0.02 * this.extent, 0);
      grid.position.set(0, 0, -Math.round(mid.x / cell) * cell);
      this.ground.add(grid);
    }
    if (before && Math.abs(this.extent / before - 1) > 0.3 && !this.handles.dragging) this.look("3d");
  }

  // d: a picture from the wind tunnel (flow.js), or null to go back to the model.
  showFlow(d) {
    if (d) this.flow.show(d); else this.flow.clear();
    this.wind = d ? [d.head.alpha, d.head.beta] : null;
    for (const g of [this.bodies, this.parts, this.lines, this.ground, this.heading]) g.visible = !d;
    if (d) this.showRings(false);
    if (d && !this.arrow) {
      const e = this.extent, text = sprite((g, n) => { g.fillStyle = "#bfe0ff"; g.font = `600 ${n * 0.3}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("wind", n / 2, n / 2); }, 128);
      this.arrow = new THREE.Group();
      this.arrow.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, -0.42 * e), 0.2 * e, "#bfe0ff", 0.05 * e, 0.03 * e), text);
      text.scale.setScalar(0.08); text.position.set(0, 0, -0.47 * e);
      this.scene.add(this.arrow);
    }
    if (this.arrow) { this.arrow.visible = !!d; this.arrow.position.copy(this.box.getCenter(new THREE.Vector3()).applyMatrix4(FRD_TO_THREE)); }
  }

  showGrid(d) {
    if (d) this.grid.show(d); else this.grid.clear();
    for (const g of [this.bodies, this.parts, this.lines, this.ground]) g.visible = !d && !this.wind;
    this.heading.visible = !this.wind; // the mesh is finer where it faces this way
  }

  // The planes of the mesh are dragged by their grips.
  _grips(canvas) {
    let held = null;
    canvas.addEventListener("pointerdown", (e) => {
      const axis = !e.button && this._grip(e);
      if (!axis) return;
      e.stopImmediatePropagation(); // the camera stays where it is
      const g = this.grid.grips[axis], s = this._along(g, e);
      held = { axis, from: g.at, s, start: g.grip.getWorldPosition(new THREE.Vector3()), now: g.at };
      canvas.setPointerCapture(e.pointerId); canvas.style.cursor = "grabbing";
    }, { capture: true });
    canvas.addEventListener("pointermove", (e) => {
      if (!held) return;
      e.stopImmediatePropagation();
      const g = this.grid.grips[held.axis], s = g && held.s !== null ? this._along(g, e, held.start) : null;
      if (s !== null) { held.now = held.from + s - held.s; this.on.pull(held.axis, held.now, false); }
    }, { capture: true });
    for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, (e) => {
      if (!held) return;
      e.stopImmediatePropagation();
      canvas.style.cursor = "";
      if (this.grid.grips[held.axis] && held.now !== held.from) this.on.pull(held.axis, held.now, true);
      held = null;
    }, { capture: true });
  }
  _ray(e) {
    const r = this.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), this.camera);
    return ray;
  }
  _grip(e) {
    if (!this.grid.shown) return null;
    const hit = this._ray(e).intersectObjects(Object.values(this.grid.grips).filter((g) => g.group.visible).map((g) => g.reach))[0];
    return hit ? hit.object.userData.axis : null;
  }
  // How far along its axis the grip is under the mouse; null if one looks straight along the axis.
  _along(g, e, from = g.grip.getWorldPosition(new THREE.Vector3())) {
    const a = new THREE.Vector3().setComponent(g.i, 1).transformDirection(this.model.matrixWorld), { origin, direction: d } = this._ray(e).ray;
    const w = from.clone().sub(origin), b = a.dot(d), n = 1 - b * b;
    return n < 0.03 ? null : (b * d.dot(w) - a.dot(w)) / n;
  }

  // The box of air: [lowest, highest corner] or null. The mirrored half is drawn fainter. more:
  // labels that belong to something else, [{el, of: a grip}]
  setAir(box, half = false, more = []) {
    dispose(this.air); this.air.clear();
    for (const t of this.tags) t.el.remove();
    this.tags = [];
    this.airBox = null;
    if (!box) { if (this.wide) this.step(false); return; }
    const frame = (lo, hi, opacity) => { const b = new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi)), "#7ba4d8"); b.material.transparent = true; b.material.opacity = opacity; this.air.add(b); };
    const [lo, hi] = box, all = [half ? [lo[0], -hi[1], lo[2]] : lo, hi];
    frame(lo, hi, 0.9);
    if (half) frame([lo[0], -hi[1], lo[2]], [hi[0], lo[1], hi[2]], 0.3);
    this.airBox = new THREE.Box3(new THREE.Vector3(...all[0]), new THREE.Vector3(...all[1]));
    const mid = this.airBox.getCenter(new THREE.Vector3()), [a, b] = all, size = b.map((v, i) => `${(v - a[i]).toFixed(1)} m`), tag = (text, ...at) => { const p = new THREE.Vector3(...at); this.tags.push({ el: Object.assign(document.createElement("div"), { className: "st-tag air", textContent: text }), at: () => p, wide: true }); };
    tag(`${size[0]} long`, mid.x, b[1], b[2]); tag(half ? `${size[1]} wide, half of it computed` : `${size[1]} wide`, b[0], mid.y, b[2]); tag(`${size[2]} high`, b[0], b[1], mid.z);
    for (const { el, of } of more) this.tags.push({ el, at: () => of.grip.position.clone().add(of.group.position), on: () => of.group.visible, wide: false });
    const place = document.getElementById("ed-tags");
    for (const t of this.tags) place.append(t.el);
    if (this.wide) this.look("3d");
  }
  // Step back until the whole box of air is in the picture, or closer again.
  step(wide) { this.wide = wide && !!this.airBox; for (const id of ["fl-air", "gr-air"]) document.getElementById(id).textContent = this.wide ? "Back to the aircraft" : "Show all of the air"; this.look("3d"); }
  _labels() {
    const w = this.canvas.clientWidth, hgt = this.canvas.clientHeight, v = new THREE.Vector3();
    // Not under the panel at the lower edge.
    const panel = ["ed-grid", "ed-flow"].map((id) => document.getElementById(id)).find((e) => !e.classList.contains("hidden")), floor = panel ? panel.offsetTop : Infinity;
    for (const t of this.tags) {
      v.copy(t.at()).applyMatrix4(this.model.matrixWorld).project(this.camera);
      const seen = t.wide === this.wide && (!t.on || t.on()) && v.z < 1 && Math.abs(v.x) < 0.98 && Math.abs(v.y) < 0.98 && ((1 - v.y) / 2) * hgt < floor - 8;
      t.el.style.display = seen ? "" : "none";
      if (seen) t.el.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * hgt}px)`;
    }
  }

  // As in a wind tunnel: the wind stays level and comes from the front, the model is turned.
  _turn(dt) {
    const want = this.wind || [0, 0], k = 1 - Math.exp(-dt / 0.12);
    if (this.tilt.every((v, i) => v === want[i])) return;
    this.tilt = this.tilt.map((v, i) => (Math.abs(want[i] - v) < 0.02 ? want[i] : v + k * (want[i] - v)));
    const [a, b] = this.tilt.map((v) => (v * Math.PI) / 180), c = this.box.getCenter(new THREE.Vector3());
    const turn = new THREE.Matrix4().makeRotationZ(-b).multiply(new THREE.Matrix4().makeRotationY(a));
    this.model.matrix.copy(FRD_TO_THREE).multiply(new THREE.Matrix4().makeTranslation(c.x, c.y, c.z)).multiply(turn).multiply(new THREE.Matrix4().makeTranslation(-c.x, -c.y, -c.z));
    this.model.matrixWorldNeedsUpdate = true;
  }

  // cg, np: positions or null
  setMarks(cg, np) {
    this.cg.visible = !!cg; this.np.visible = !!np;
    if (cg) this.cg.position.set(...cg);
    if (this.doc && !this.handles.dragging && this.doc.parts.some((p) => p.data && p.data.aim)) { this._parts(this.doc); this.select(this.sel); }
    if (np) this.np.position.set(...np);
  }

  // focus: which kind of thing a click means; xray: see through the bodies
  setMode({ focus, xray }) {
    if (focus !== undefined) this.focus = focus;
    if (xray !== undefined) this.xray = xray;
    this.select(this.sel);
  }

  select(sel) {
    const change = JSON.stringify(sel) !== JSON.stringify(this.sel);
    this.sel = sel;
    if (change && this.doc) this._lines(this.doc);
    const same = (o) => sel && o && o.type === sel.type && o.id === sel.id;
    const surface = sel && sel.type === "surface" && this.doc && this.doc.surfaces.find((s) => s.id === sel.id);
    this.bodies.traverse((o) => {
      if (!o.isMesh) return;
      const on = same(o.userData.sel) || (surface && (surface.body === o.userData.sel.id || surface.id === o.userData.sel.surface));
      const m = o.material, faint = this.xray && !on;
      m.color.copy(o.userData.base); m.emissive.copy(SELECTED).multiplyScalar(on ? 0.35 : 0);
      if (m.transparent !== faint) { m.transparent = faint; m.needsUpdate = true; }
      m.opacity = faint ? 0.28 : 1; m.depthWrite = !faint;
    });
    let target = null;
    for (const g of this._each()) {
      const on = same(g.userData.sel);
      if (on) target = g;
      for (const o of g.children) if (o.userData.base) { const glow = o.userData.glow; o.material.emissive.copy(on ? SELECTED : glow || SELECTED).multiplyScalar(on ? 0.45 : glow ? 1 : 0); }
    }
    for (const [id, prop] of this.props) prop.children[0].material.color.set(sel && sel.type === "prop" && sel.id === id ? "#ffd166" : "#9fc6ff");
    // The following camera can be far away: step back until it is in the picture.
    if (change && target && target.userData.kind === "chase") this.look("3d", target.position);
    if (this.handles.dragging) return;
    if (this.rings) { this.handles.setMode("rotate"); if (this.handles.object !== this.heading) this.handles.attach(this.heading); return; }
    if (this.sel && this.sel.type === "surface" && this.end !== undefined) target = this.lines.children.find((o) => o.userData.sel && o.userData.sel.end === this.end) || null;
    this.handles.setMode(this.tool === "rotate" && target && target.userData.turns ? "rotate" : "translate");
    if (target && this.editable) { if (this.handles.object !== target) this.handles.attach(target); } else this.handles.detach();
  }
  // "translate" or "rotate"
  setTool(tool) { this.tool = tool; this.select(this.sel); }

  // Which end of the selected hinge line has the handles (undefined: none).
  selectEnd(end) { this.end = end; this.select(this.sel); }

  // angles: surface id -> degrees
  deflect(angles) { for (const [id, hinge] of this.hinged) hinge.turn(((angles[id] || 0) * Math.PI) / 180); }

  // speeds: motor id -> [share of full speed, sense of rotation]
  spin(speeds, dt) { for (const [id, prop] of this.props) prop.userData.show(...(speeds[id] || [0, 1]), dt); }

  _hit(e) {
    if (this.wind || this.grid.shown) return null; // the pictures have nothing to click on
    const ray = this._ray(e);
    const find = (group) => {
      for (const { object } of ray.intersectObjects(group.children, true)) for (let o = object; o; o = o.parent) if (o.userData.sel) return o.userData.sel;
      return null;
    };
    if (this.focus === "surface") return find(this.lines) || find(this.bodies);
    if (this.focus === "part") return find(this.parts); // the bodies are transparent then
    return find(this.bodies) || find(this.parts);
  }

  // also: a point that has to be in the picture, too
  look(name, also) {
    const dir = new THREE.Vector3(...VIEWS[name]).normalize(), box = (this.wide ? this.airBox : this.box).clone();
    if (also) box.expandByPoint(also);
    const mid = box.getCenter(new THREE.Vector3()).applyMatrix4(FRD_TO_THREE), size = box.getSize(new THREE.Vector3());
    const seen = name === "front" ? [size.y, size.z] : name === "side" ? [size.x, size.z] : name === "top" ? [size.y, size.x] : [0.95 * size.length(), 0.62 * size.length()];
    const t = Math.tan((this.camera.fov * Math.PI) / 360), d = (this.wind ? 0.78 : 0.62) * Math.max(seen[0] / (t * this.camera.aspect), seen[1] / t, 0.2 / t);
    this.camera.position.copy(mid).addScaledVector(dir, d + 0.5 * Math.min(size.x, size.y, size.z));
    this.camera.near = d / 100; this.camera.far = d * 100; this.camera.updateProjectionMatrix();
    if (this.wide) { // the panel covers the lower part of the picture
      const down = new THREE.Vector3(0, -0.22 * t * d, 0).applyQuaternion(this.camera.quaternion.setFromRotationMatrix(new THREE.Matrix4().lookAt(this.camera.position, mid, this.camera.up)));
      mid.add(down); this.camera.position.add(down).addScaledVector(dir, 0.25 * d);
    }
    this.orbit.target.copy(mid);
    this.orbit.update();
    this.placed = this.canvas.clientWidth > 0;
  }

  render(dt = 0) {
    this.orbit.update();
    this._turn(dt);
    this.flow.frame(dt);
    this.camera.updateMatrixWorld(); this.model.updateMatrixWorld();
    this.grid.frame(this.camera);
    this._labels();
    for (const o of this.lines.children) if (o.userData.sel) o.scale.setScalar(0.0055 * this.camera.position.distanceTo(o.getWorldPosition(new THREE.Vector3())));
    this.renderer.render(this.scene, this.camera);
    this._inset();
  }

  // What the selected camera sees, in a corner of the picture.
  _inset() {
    const g = this.sel && this.sel.type === "part" && this._each().find((o) => o.userData.sel.id === this.sel.id), p = g && this.doc.parts.find((x) => x.id === this.sel.id);
    const on = !!p && CAMERAS.includes(p.kind), frame = document.getElementById("ed-inset");
    frame.classList.toggle("hidden", !on);
    if (!on) return;
    const { offsetLeft: x, offsetTop: y, clientWidth: w, clientHeight: hgt } = frame, r = this.renderer;
    if (!w || !hgt) return;
    const cam = (this.eye ||= new THREE.PerspectiveCamera(60, 1, 0.005, 1000)), hide = [this.lines, this.marks, this.handles.getHelper(), g], were = hide.map((o) => o.visible);
    cam.fov = p.data.fov || 60; cam.aspect = w / hgt; cam.updateProjectionMatrix();
    // The camera looks along the part's x axis, with its -z axis up.
    g.updateWorldMatrix(true, false);
    cam.matrixAutoUpdate = false;
    cam.matrix.copy(g.matrixWorld).multiply(LOOK);
    cam.matrixWorldNeedsUpdate = true;
    hide.forEach((o) => { o.visible = false; });
    if (!this.outside) { // ground and sky, for the horizon
      this.outside = new THREE.Mesh(new THREE.CircleGeometry(900, 48), new THREE.MeshBasicMaterial({ color: "#5f7a55" }));
      this.outside.rotation.x = -Math.PI / 2;
      this.scene.add(this.outside);
    }
    const back = this.scene.background;
    this.outside.visible = true; this.outside.position.y = this.ground.position.y - 1.5;
    this.scene.background = SKY;
    const bottom = this.canvas.clientHeight - y - hgt;
    r.setScissorTest(true); r.setScissor(x, bottom, w, hgt); r.setViewport(x, bottom, w, hgt);
    r.render(this.scene, cam);
    r.setScissorTest(false); r.setViewport(0, 0, this.canvas.clientWidth, this.canvas.clientHeight);
    hide.forEach((o, i) => { o.visible = were[i]; });
    this.outside.visible = false; this.scene.background = back;
  }
}
// From the axes of a three.js camera (x right, y up, looking along -z) to those of a part.
const SKY = new THREE.Color("#a9cbe8");
const LOOK = new THREE.Matrix4().set(0, 0, -1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1);

// Lens and the edges of the picture of a camera.
function sight(p) {
  const g = new THREE.Group(), [x, y, z] = p.size, r = 0.35 * Math.min(y, z), far = Math.max(0.09, 4 * x), t = Math.tan(((p.data.fov || 60) * Math.PI) / 360) * far, w = 1.6 * t;
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 0.4 * x, 20), new THREE.MeshStandardMaterial({ color: "#8fb7e8", roughness: 0.2 }));
  lens.rotation.z = -Math.PI / 2; lens.position.x = 0.6 * x;
  const c = [[far, -w, -t], [far, w, -t], [far, w, t], [far, -w, t]], o = [0, 0, 0], up = [[far, -0.3 * w, -1.15 * t], [far, 0, -1.5 * t], [far, 0.3 * w, -1.15 * t]];
  const pts = [o, c[0], o, c[1], o, c[2], o, c[3], c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0], up[0], up[1], up[1], up[2]].map((v) => new THREE.Vector3(...v));
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: "#b9a6ff" }));
  lines.raycast = () => {};
  g.add(lens, lines);
  return g;
}

function dispose(group) {
  group.traverse((o) => { if (o.geometry) o.geometry.dispose(); for (const m of [o.material || []].flat()) { if (m.map) m.map.dispose(); m.dispose(); } });
}
