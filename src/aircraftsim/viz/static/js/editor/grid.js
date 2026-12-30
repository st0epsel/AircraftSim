// The mesh of the wind tunnel: its settings, and the finished mesh on the stage, cut along planes.
// Every line is a real face between two cells, read by the server from the solver's own files.
import * as THREE from "three";
import { api } from "../api.js";
import { unpack } from "./flow.js";
import { button, h } from "./forms.js";

const $ = (id) => document.getElementById(id);
// Name of each plane, how its position is told, and the sign of that.
const AXES = [["y", "Along", "Plane along the aircraft, seen from the side", "mm to the right", 1], ["x", "Across", "Plane across the aircraft, seen from the front", "mm behind the nose", -1], ["z", "Level", "Horizontal plane, seen from above", "mm above the nose", -1]];
// What is refined, and why: name in the file, text, colour
const FOUND = [["front0", "front, narrow angle", "#ff7a1a"], ["front1", "front, wide angle", "#ffc27a"], ["rear0", "rear", "#b07cff"], ["rear1", "rear, wide angle", "#d9c2ff"], ["trail", "trailing edges", "#3ddc84"], ["thin", "thin places", "#ffe14d"], ["ends", "ends of control surfaces", "#38d6e8"], ["stall", "where the flow may separate", "#ff5d8f"]];
const AIR = { skin: "#aeb6c2", parts: "#ffb02e" };
const PLANES = { x: "#ff8f6b", y: "#7ee787", z: "#8fb8ff" }; // outline and handle of each plane
// Where a plane is, in words: below zero it is on the other side.
const OTHER = { "to the right": "to the left", "behind the nose": "ahead of the nose", "above the nose": "below the nose" };
const place = (v, unit) => { const side = unit.slice(3); return `${Math.abs(v)} mm ${v < 0 ? OTHER[side] : side}`; };
const mm = (v) => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)} m` : `${v.toFixed(v >= 20 ? 0 : v >= 2 ? 1 : 2)} mm`);
const many = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : `${Math.round(n / 1000)},000`);

// One hue: bright for the finest cells, dark for the largest.
const FINE = new THREE.Color("#e3f1ff"), MID = new THREE.Color("#3f97f0"), WIDE = new THREE.Color("#2b4a72");
function shade(t, out) { return t < 0.5 ? out.copy(FINE).lerp(MID, 2 * t) : out.copy(MID).lerp(WIDE, Math.min(1, 2 * t - 1)); }

// Length, width and height of the box of air
const air = ([lo, hi], half) => `${(hi[0] - lo[0]).toFixed(1)} × ${((half ? 2 : 1) * (hi[1] - lo[1])).toFixed(1)} × ${(hi[2] - lo[2]).toFixed(1)} m`;

async function load(path) {
  const r = await fetch(`/api/hangar/${path}`);
  if (!r.ok) { let why; try { why = (await r.json()).detail; } catch { /* no JSON */ } throw new Error(typeof why === "string" ? why : "the picture of this mesh is missing"); }
  return unpack(await r.arrayBuffer());
}

export class GridModel {
  constructor(parent) { this.group = new THREE.Group(); parent.add(this.group); this.planes = {}; this.grips = {}; this.shown = null; }
  clear() {
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
    this.group.clear(); this.planes = {}; this.grips = {}; this.shown = null; this.skin = null;
  }
  show(d) {
    this.clear(); this.shown = d;
    if (d.head.air) return this._air(d);
    if (d.head.box) return this._sketch(d);
    const { get, head } = d, pos = get("skin.pos"), g = new THREE.BufferGeometry(), e = new THREE.BufferGeometry();
    this.finest = head.report.levels.length - 1;
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(get("skin.tri"), 1));
    e.setAttribute("position", new THREE.BufferAttribute(pos, 3)); e.setIndex(new THREE.BufferAttribute(get("skin.edge"), 1));
    this.skin = new THREE.Group();
    const body = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: "#aeb6c2", side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
    this.edges = new THREE.LineSegments(e, new THREE.LineBasicMaterial({ color: "#1d2635", transparent: true, opacity: 0.55 }));
    this.skin.add(body, this.edges);
    this.group.add(this.skin);
    if (head.half) { const m = this.skin.clone(); m.scale.y = -1; this.skinToo = m; this.group.add(m); }
    this._found(get, head.half);
    this.found.visible = false;
    for (const [axis] of AXES) this.plane(axis, get(`${axis}.pos`), get(`${axis}.level`));
    this._handles(pos, head);
  }
  // Around each plane an outline, and at its edge a grip to drag it with.
  _handles(pos, head) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < pos.length; i++) { const k = i % 3; if (pos[i] < lo[k]) lo[k] = pos[i]; if (pos[i] > hi[k]) hi[k] = pos[i]; }
    if (head.half) lo[1] = -hi[1];
    const room = 0.12 * Math.max(...hi.map((v, i) => v - lo[i]));
    this.lo = lo.map((v) => v - room); this.hi = hi.map((v) => v + room);
    const [a, b] = [this.lo, this.hi], mid = a.map((v, i) => (v + b[i]) / 2);
    const corners = { x: [[0, a[1], a[2]], [0, b[1], a[2]], [0, b[1], b[2]], [0, a[1], b[2]]], y: [[a[0], 0, a[2]], [b[0], 0, a[2]], [b[0], 0, b[2]], [a[0], 0, b[2]]], z: [[a[0], a[1], 0], [b[0], a[1], 0], [b[0], b[1], 0], [a[0], b[1], 0]] };
    const place = { x: [0, b[1], mid[2]], y: [mid[0], 0, a[2]], z: [a[0], mid[1], 0] };
    for (const [axis] of AXES) {
      const color = PLANES[axis], i = "xyz".indexOf(axis), g = new THREE.Group(), dir = new THREE.Vector3().setComponent(i, 1);
      g.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(corners[axis].map((p) => new THREE.Vector3(...p))), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.7 })));
      const grip = new THREE.Group(), mat = new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true });
      grip.add(new THREE.Mesh(new THREE.SphereGeometry(0.55, 16, 12), mat));
      for (const way of [1, -1]) {
        const cone = new THREE.Mesh(new THREE.ConeGeometry(0.62, 1.3, 16), mat);
        cone.position.copy(dir).multiplyScalar(1.55 * way);
        cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().multiplyScalar(way));
        grip.add(cone);
      }
      const reach = new THREE.Mesh(new THREE.SphereGeometry(2.6, 8, 6), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })); // easier to hit
      reach.userData.axis = axis;
      grip.add(reach); grip.traverse((o) => { o.renderOrder = 30; });
      grip.position.set(...place[axis]);
      g.add(grip);
      g.position.setComponent(i, head.at[axis]);
      g.visible = this.planes[axis].visible;
      this.grips[axis] = { group: g, grip, reach, i, at: head.at[axis] };
      this.group.add(g);
    }
  }
  // Move the outline; the cut itself follows when the server has made it.
  hold(axis, v) {
    const g = this.grips[axis];
    g.at = Math.max(this.lo[g.i], Math.min(this.hi[g.i], v));
    g.group.position.setComponent(g.i, g.at);
    return g.at;
  }
  see(axis, on) { this.planes[axis].visible = on; if (this.grips[axis]) this.grips[axis].group.visible = on; }
  fade(axis, on) { this.planes[axis].traverse((o) => { if (o.material) o.material.opacity = on ? 0.22 : 1; }); }
  // Grips are as large on the screen from near as from far.
  frame(camera) { for (const { grip } of Object.values(this.grips)) grip.scale.setScalar(0.0062 * camera.position.distanceTo(grip.getWorldPosition(new THREE.Vector3()))); }
  // What will be refined, on the skin: faces by their angle to the wind, and lines.
  _found(get, mirror) {
    this.found = new THREE.Group(); this.kinds = [];
    for (const [name, text, color] of FOUND) {
      const p = get(`found.${name}`);
      if (!p || !p.length) continue;
      this.kinds.push([text, color]);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(p, 3));
      const o = name === "thin" ? new THREE.Points(g, new THREE.PointsMaterial({ color, size: 2, sizeAttenuation: false }))
        : name === "trail" || name === "stall" ? new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, depthTest: name === "stall" }))
          : new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 }));
      o.renderOrder = name === "trail" ? 9 : 1;
      this.found.add(o);
      if (mirror && name === "thin") { const m = o.clone(); m.scale.y = -1; this.found.add(m); }
    }
    this.group.add(this.found);
  }
  // Without a mesh: the skin and what will be refined.
  _sketch({ get }) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(get("body"), 3)); g.computeVertexNormals();
    this.group.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color: "#aeb6c2", side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
    this._found(get, false);
  }
  // Exactly what the mesher gets. The skin lets the components inside of it shine through.
  _air({ get }) {
    for (const [name, color, opacity] of [["parts", AIR.parts, 1], ["skin", AIR.skin, 0.55]]) {
      const pos = get(name), g = new THREE.BufferGeometry();
      if (!pos.length) continue;
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.computeVertexNormals();
      this.group.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color, side: THREE.DoubleSide, transparent: opacity < 1, opacity, depthWrite: opacity === 1 })));
    }
  }
  plane(axis, pos, level) {
    const old = this.planes[axis], seen = old ? old.visible : axis === "y";
    if (old) { this.group.remove(old); old.children[0].geometry.dispose(); old.children[0].material.dispose(); }
    const col = new Float32Array(2 * pos.length / 2), c = new THREE.Color(), g = new THREE.BufferGeometry();
    for (let i = 0; i < level.length; i++) { shade((this.finest - level[i]) / 7, c); for (const k of [0, 3]) { col[6 * i + k] = c.r; col[6 * i + k + 1] = c.g; col[6 * i + k + 2] = c.b; } }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true })), group = new THREE.Group();
    group.add(lines);
    if (this.shown.head.half && axis !== "y") { const m = lines.clone(); m.scale.y = -1; group.add(m); }
    group.visible = seen; this.planes[axis] = group; this.group.add(group);
  }
}

export const airButton = (ed) => button("What the wind tunnel gets", () => ed.showGrid(ed.gridPanel.point === "air" ? null : "air"), { title: "Exactly the shapes that the mesher and the quick estimate get, and what is left out" });

// ------------------------------------------------------------------------- the mesh on the stage
export class GridPanel {
  constructor(ed) {
    this.ed = ed; this.wanted = 0;
    $("gr-close").addEventListener("click", () => ed.showGrid(null));
    $("gr-skin").addEventListener("change", (e) => { const m = ed.view.grid; for (const s of [m.skin, m.skinToo]) if (s) s.children[1].visible = e.target.checked; });
    $("gr-found").addEventListener("change", (e) => this._mark(e.target.checked));
    this.rows = {};
    $("gr-planes").replaceChildren(...AXES.map(([axis, name, title, unit, sign]) => {
      const on = h("input", { type: "checkbox", checked: axis === "y" }), at = h("input", { type: "number", step: 1, "aria-label": `${name}: position` }), key = h("i", {});
      key.style.background = PLANES[axis];
      on.addEventListener("change", () => ed.view.grid.see(axis, on.checked));
      at.addEventListener("change", () => { const v = parseFloat(at.value); if (Number.isFinite(v)) this.pull(axis, (sign * v) / 1000, true); });
      const tag = h("div", { class: "st-tag" });
      this.rows[axis] = { on, at, sign, unit, tag };
      return h("div", { class: "gr-plane", title: `${title}. Drag its handle in the picture, or type the position` }, h("label", { class: "chk" }, on, key, ` ${name}`), at, h("small", { text: unit }));
    }));
    $("gr-air").addEventListener("click", () => ed.view.step(!ed.view.wide));
  }
  // The user drags a plane (done: let go), or types where it should be.
  pull(axis, v, done) {
    const { grid } = this.ed.view, row = this.rows[axis];
    if (!grid.shown || !grid.grips[axis]) return;
    v = grid.hold(axis, v);
    row.on.checked = true; grid.see(axis, true); grid.fade(axis, true);
    this._write(axis, v);
    if (done) this._move(axis, v);
  }
  _write(axis, v) {
    const row = this.rows[axis], mm_ = Math.round(1000 * row.sign * v) || 0;
    row.at.value = mm_; row.tag.textContent = place(mm_, row.unit);
  }
  _mark(on) {
    const m = this.ed.view.grid;
    $("gr-found").checked = on;
    if (m.found) m.found.visible = on;
    $("gr-found-key").replaceChildren(...(on && m.kinds ? m.kinds : []).map(([text, color]) => { const i = h("i", {}); i.style.background = color; return h("span", {}, i, text); }));
  }
  // The settings on the skin, before there is a mesh.
  async sketch(deflect = []) {
    const { ed } = this, n = ++this.wanted;
    try {
      const d = await load(`${ed.name}/sketch?mesh=${ed.tunnel.mesh}&turn=${deflect.map(([i, v]) => `${i}=${v}`).join(",")}`), { box, base } = d.head;
      if (n !== this.wanted || !ed.doc) return;
      this.point = "sketch"; ed.view.showGrid(d); ed.view.setAir(box, false);
      $("ed-grid").classList.remove("hidden", "air"); $("ed-grid").classList.add("sketch");
      $("gr-title").textContent = "What will be refined";
      $("gr-values").textContent = `Not a mesh yet. Box of air ${air(box)}, global cells of ${mm(base)}`;
      this._mark(true);
    } catch (e) { if (n === this.wanted) ed._status(e.message, true); }
  }
  // What the wind tunnel gets, before any setting of the mesh.
  async air() {
    const { ed } = this, n = ++this.wanted;
    try {
      const d = await load(`${ed.name}/air?mesh=${ed.tunnel.mesh}`), { head } = d;
      if (n !== this.wanted || !ed.doc) return;
      this.point = "air"; ed.view.showGrid(d); ed.view.setAir(null);
      $("ed-grid").classList.remove("hidden", "sketch"); $("ed-grid").classList.add("air");
      $("gr-title").textContent = "What the wind tunnel gets";
      $("gr-values").textContent = head.half ? "Left and right are alike: half of it is computed" : "Left and right differ, so all of it has to be computed. That takes about twice as long";
      const key = (text, color) => { const i = h("i", {}); i.style.background = color; return h("span", {}, i, text); };
      $("gr-found-key").replaceChildren(key("bodies", AIR.skin), key("components", AIR.parts));
      const line = (title, items) => items.length ? h("div", { class: "gr-list" }, h("b", { text: title }), h("span", { text: items.join(" · ") })) : null;
      const why = new Map();
      for (const x of head.left_out) why.set(x.why, [...(why.get(x.why) || []), x.name]);
      const small = head.parts.filter((x) => x.small);
      $("gr-facts").replaceChildren(...[
        line("Components in it", head.parts.map((x) => `${x.name} (${Math.round(100 * x.share)} % sticks out)`)),
        ...[...why].map(([reason, names]) => line(`Left out, ${reason}`, names)),
        line("Bodies left out", head.bodies),
        small.length ? h("div", { class: "gr-list warn" }, h("b", { text: "Too small for this mesh" }), h("span", { text: `${small.map((x) => x.name).join(" · ")}: thinner than two cells of ${mm(1000 * head.cell)}, so only roughly there` })) : null,
      ].filter(Boolean));
    } catch (e) { if (n === this.wanted) ed._status(e.message, true); }
  }
  async _move(axis, v) {
    const { ed } = this, { grid } = ed.view, row = this.rows[axis], n = (row.n = (row.n || 0) + 1), point = this.point;
    const mirrored = axis === "y" && v < 0 && grid.shown.head.half; // the left half is the mirror image
    row.tag.textContent = "cutting …";
    try {
      const d = await load(`${ed.name}/plane/${point}/${axis}?at=${mirrored ? -v : v}`);
      if (n !== row.n || this.point !== point || !grid.shown) return;
      grid.plane(axis, d.get(`${axis}.pos`), d.get(`${axis}.level`));
      if (mirrored) grid.planes[axis].scale.y = -1;
      row.from = v;
    } catch (e) {
      if (n !== row.n || this.point !== point || !grid.shown) return;
      ed._status(e.message, true);
      grid.hold(axis, row.from); grid.fade(axis, false); // back to where the cut is
    }
    grid.see(axis, row.on.checked);
    this._write(axis, grid.grips[axis].at);
  }
  async show(point) {
    const { ed } = this, n = ++this.wanted;
    if (!point) { if (this.point) { ed.view.showGrid(null); ed.view.setAir(null); } this.point = null; $("ed-grid").classList.add("hidden"); return; }
    try {
      const d = await load(`${ed.name}/flow/${point}`);
      if (n !== this.wanted || !ed.doc) return;
      this.point = point;
      ed.view.showGrid(d);
      const { head } = d, r = head.report;
      for (const [axis] of AXES) { this.rows[axis].on.checked = axis === "y"; this.rows[axis].from = head.at[axis]; this._write(axis, head.at[axis]); }
      ed.view.setAir(r.domain, head.half, AXES.map(([axis]) => ({ el: this.rows[axis].tag, of: ed.view.grid.grips[axis] })));
      $("gr-skin").checked = true;
      $("ed-grid").classList.remove("hidden", "sketch", "air");
      this._mark(false);
      $("gr-title").textContent = `Mesh: ${head.mesh.startsWith("own") ? "your settings" : head.mesh}`;
      $("gr-values").textContent = [`${many(r.cells)} cells`, head.half && "half the aircraft, the other half is its mirror image", r.domain && `box of air ${air(r.domain, head.half)}`].filter(Boolean).join(" · ");
      const fact = (name, value, bad, hint) => h("span", { class: bad ? "warn" : "", title: hint }, h("small", { text: name }), h("b", { text: value }));
      $("gr-facts").replaceChildren(
        fact("Check", r.ok ? "passed" : r.complaints[0] || "failed", !r.ok, "OpenFOAM's checkMesh"),
        fact("Skewness", r.skewness.toFixed(1), r.skewness > 4, "Below 4 is good"), fact("Non-orthogonality", `${r.non_orthogonality.toFixed(0)}°`, r.non_orthogonality > 70, "Below 70° is good"),
        fact("Cells on the skin", many(r.faces || 0)), fact("Wall layers", `${(r.layers || 0).toFixed(1)} on average, ${(r.layers_share || 0).toFixed(0)} % of the thickness`, r.layers_share !== null && r.layers_share < 50, "The mesher leaves layers out where they would make bad cells"));
      const c = new THREE.Color(), finest = r.levels.length - 1;
      $("gr-legend").replaceChildren(...r.levels.map((cells, i) => [cells, i]).filter(([cells]) => cells).reverse().map(([cells, i]) => { const s = h("i", {}); s.style.background = shade((finest - i) / 7, c).getStyle(); return h("span", { title: `${cells.toLocaleString("en")} cells of this size` }, s, mm((1000 * r.cube) / 2 ** i)); }));
    } catch (e) { if (n === this.wanted) ed._status(e.message, true); }
  }
}

// ---------------------------------------------------------------------------------- settings
export function meshSettings(ed, f) {
  const now = () => (ed.tunnel.mesh === "own" && ed.doc.grid) || (ed.sweep && ed.sweep.grid && ed.sweep.grid.settings);
  const base = () => { const g = now(), s = ed.sweep && ed.sweep.grid; return g.memory && s ? s.settings.base : g.base; }; // with a limit the server chooses it
  const surface = () => base() / 2 ** now().steps;
  let later;
  const change = (key, fn) => {
    const from = now();
    if (!from || ed.readonly) return;
    const copy = JSON.parse(JSON.stringify(from));
    ed.edit(`grid ${key}`, (doc) => { fn(copy); doc.grid = copy; });
    ed.tunnel.mesh = "own"; ed.meshChosen = true; ed.form.refresh();
    clearTimeout(later); later = setTimeout(async () => { await ed.askTunnel(); if (ed.gridPanel.point === "sketch") ed.showGrid("sketch"); }, 600);
  };
  const input = (label, get, set, min, max, digits, key = label) => {
    const i = h("input", { type: "number", min, max, step: 10 ** -digits, disabled: ed.readonly, "aria-label": label });
    i.addEventListener("input", () => { const v = parseFloat(i.value), ok = v >= min && v <= max; i.classList.toggle("bad", !ok); if (ok) change(key, (g) => set(g, digits ? v : Math.round(v))); });
    f.live(() => { const g = now(); if (!g || document.activeElement === i) return; const v = get(g); i.value = v === null || v === undefined ? "" : +v.toFixed(digits); });
    return i;
  };
  const num = (label, key, unit, digits, min, max, hint) => f.row(label, input(label, (g) => g[key], (g, v) => { g[key] = v; }, min, max, digits), unit, hint);
  // Cell sizes are halvings or doublings of the surface's: offer them in mm.
  const size = (label, get, set, steps, key = label) => {
    const s = h("select", { disabled: ed.readonly, "aria-label": label });
    s.addEventListener("change", () => { const v = +s.value; s.blur(); change(key, (g) => set(g, v)); });
    f.live(() => {
      if (!now()) return;
      const list = steps.map((k) => [k, `${mm(surface() * 2 ** k)}${k ? `  (${k < 0 ? `1/${2 ** -k}` : `${2 ** k}×`})` : "  (as the surface)"}`]), text = JSON.stringify(list);
      if (s.dataset.list !== text) { s.dataset.list = text; s.replaceChildren(...list.map(([v, t]) => h("option", { value: v, text: t }))); }
      const v = get(now());
      if (document.activeElement !== s && v !== undefined) s.value = String(v);
    });
    return s;
  };
  const FINER = [0, -1, -2, -3, -4, -5];
  const sized = (label, key, steps, hint, sign = -1) => f.row(label, size(label, (g) => sign * g[key], (g, v) => { g[key] = sign * v; }, steps), "", hint);
  // Rows that can be added and removed: angles and shells.
  const rows = (key, most, fresh, row, more) => {
    const box = h("div", {}), add = button(more, () => change(`${key} more`, (g) => { g[key].push(fresh(g[key])); }));
    let n = -1;
    f.live(() => {
      const g = now(), want = g ? g[key].length : 0;
      add.disabled = ed.readonly || !g || want >= most; add.classList.toggle("hidden", want >= most);
      if (want === n) return;
      n = want;
      box.replaceChildren(...Array.from({ length: n }, (_, i) => h("div", { class: "gr-shell" }, ...row(i), h("button", { type: "button", class: "gr-less", title: "Remove", text: "✕", disabled: ed.readonly, onclick: () => change(`${key} less`, (q) => { q[key].splice(i, 1); }) }))));
    });
    return h("div", {}, box, h("div", { class: "btnrow" }, add));
  };
  const angles = (key, name) => rows(key, 2, (l) => (l.length ? { angle: Math.min(85, l[0].angle + 15), finer: Math.max(0, l[0].finer - 1) } : { angle: 45, finer: 2 }), (i) => [
    h("span", { text: "within" }), input(`${name} ${i + 1}: angle in degrees`, (g) => g[key][i] && g[key][i].angle, (g, v) => { g[key][i].angle = v; }, 0, 85, 0),
    h("small", { text: "°:" }), size(`${name} ${i + 1}: cell size`, (g) => g[key][i] && -g[key][i].finer, (g, v) => { g[key][i].finer = -v; }, FINER)], "+ Angle");
  const shells = rows("shells", 8, (l) => (l.length ? { distance: +(2.5 * l[l.length - 1].distance).toFixed(1), coarser: l[l.length - 1].coarser + 1 } : { distance: +(5 * surface()).toFixed(1), coarser: 1 }), (i) => [
    h("span", { text: "up to" }), input(`Shell ${i + 1}: distance in mm`, (g) => g.shells[i] && g.shells[i].distance, (g, v) => { g.shells[i].distance = v; }, 0.1, 20000, 1),
    h("small", { text: "mm:" }), size(`Shell ${i + 1}: cell size`, (g) => g.shells[i] && g.shells[i].coarser, (g, v) => { g.shells[i].coarser = v; }, [0, 1, 2, 3, 4, 5, 6, 7])], "+ Shell");

  // The limit: a number, or none. With one, the global cell follows from it.
  const limit = h("input", { type: "checkbox", disabled: ed.readonly }), gb = input("Memory limit in GB", (g) => g.memory, (g, v) => { g.memory = v; }, 0.2, 2000, 1), cell = input("Cell of the global mesh", () => base(), (g, v) => { g.base = v; }, 0.5, 20000, 1);
  limit.addEventListener("change", () => change("limit", (g) => { if (limit.checked) g.memory = Math.max(0.5, +(0.6 * ((ed.sweep && ed.sweep.memory) || 3)).toFixed(1)); else { g.base = base(); g.memory = null; } }));
  f.live(() => { const g = now(); limit.checked = !!(g && g.memory); gb.disabled = ed.readonly || !limit.checked; cell.disabled = ed.readonly || limit.checked; });
  const surfaceRow = f.output("Cell on the surface", () => (now() ? `${mm(surface())}` : null));

  // Stall areas: off, or with these three numbers and a choice of sides.
  const stall = h("input", { type: "checkbox", disabled: ed.readonly }), below = h("input", { type: "checkbox", disabled: ed.readonly }), zone = (g) => g.stall || {};
  const part = (label, key, max) => input(label, (g) => g.stall && 100 * g.stall[key], (g, v) => { if (g.stall) g.stall[key] = v / 100; }, key === "height" ? 1 : 0, max, 0);
  const stallRows = h("div", {},
    f.row("Cell there", size("Stall areas: cell size", (g) => (g.stall ? -g.stall.finer : undefined), (g, v) => { if (g.stall) g.stall.finer = -v; }, [0, -1, -2, -3]), ""),
    f.row("From", part("Stall areas: start in % of the chord", "start", 90), "% of the chord", "From here to the trailing edge. 0: from the leading edge"),
    f.row("Height above the skin", part("Stall areas: height in % of the chord", "height", 100), "% of the chord"),
    h("label", { class: "chk", title: "For negative angles of attack. Tails and fins always have both sides" }, below, " Also below the main wing"));
  stall.addEventListener("change", () => change("stall", (g) => { g.stall = stall.checked ? { finer: 1, start: 0.3, height: 0.15, below: false } : null; }));
  below.addEventListener("change", () => change("stall below", (g) => { if (g.stall) g.stall.below = below.checked; }));
  f.live(() => { const g = now(), s = g && zone(g); stall.disabled = below.disabled = ed.readonly || !g; stall.checked = !!(g && g.stall); below.checked = !!(s && s.below); stallRows.classList.toggle("hidden", !stall.checked); });

  const table = h("div", {}), split = h("div", { class: "gr-split" });
  let seen = "";
  f.live(() => {
    const s = ed.sweep, g = s && s.grid, key = JSON.stringify(g);
    if (key === seen || !g) return;
    seen = key;
    const parts = [["global", "global mesh"], ["near", "shells and wake"], ["surface", "surface and wall layers"], ["faces", "front and rear"], ["stall", "stall areas"], ["edges", "trailing edges"]].filter(([k]) => k in g.split);
    split.replaceChildren(...parts.map(([k, text]) => { const share = g.split[k] / g.split.whole, bar = h("i", {}); bar.style.width = `${Math.max(1, 100 * share)}%`; return h("div", {}, h("span", { text }), h("div", {}, bar), h("small", { text: `${Math.round(100 * share)} %` })); }));
    table.replaceChildren(h("table", { class: "gr-table" }, h("tr", {}, h("th", { text: "Where" }), h("th", { text: "Cell" }), h("th", { text: "Share of the span" })),
      ...g.zones.map((z) => h("tr", {}, h("td", {}, z.name, h("small", { text: z.where })), h("td", { text: mm(z.size) }), h("td", { text: z.share > 1 ? `1/${z.share}` : "1" })))));
  });
  const title = (text) => h("h4", { text });
  return h("details", { class: "ed-more", open: ed.gridOpen, ontoggle: (e) => { ed.gridOpen = e.target.open; } }, h("summary", { text: "Settings of the mesh" }),
    h("p", { class: "hint", text: "A coarse mesh fills the box of air. It is halved in steps until the surface, and further at the front and the rear. Change any value and it becomes your own mesh, saved with the aircraft." }),
    title("Global mesh"),
    h("label", { class: "ed-row", title: "The cells are made as small as the limit allows, for the whole aircraft" }, h("span", {}, limit, " Memory, at most"), gb, h("small", { text: "GB" })),
    f.row("Cell of the global mesh", cell, "mm"), num("Steps down to the surface", "steps", "", 0, 1, 9, "Each step halves the cells"), surfaceRow,
    title("Faces towards the wind"), h("p", { class: "hint", text: "0° looks straight into the wind. On a swept leading edge even the foremost face is off by the sweep." }), angles("front", "Front"),
    title("Faces away from the wind"), angles("rear", "Rear"),
    title("Edges"), sized("Trailing edges, thin places", "trailing", FINER, "Also sharp ones, where no face looks backwards"), sized("Other sharp edges", "sharp", FINER), sized("Ends of control surfaces", "ends", [0, -1, -2, -3, -4, -5, -6], "The side faces of drawn surfaces, and the gap beside them. It needs two or three cells across, or the mesher closes it"),
    title("Stall areas"), h("p", { class: "hint", text: "Finer cells where the flow may separate: the rear of the main wing's upper side, and both sides of tails and fins. They are found from the shape. Worth it from a few degrees below the stall on; “Show what gets refined” marks them." }),
    h("label", { class: "chk" }, stall, " Refine the stall areas"), stallRows,
    title("Shells around the surface"), h("p", { class: "hint", text: "Up to this distance from the surface, cells are at most this big (“equidistant refinement”)." }), shells,
    num("Cells before the next size", "between", "", 0, 1, 10, "1: sizes change at once. More: gradually"),
    title("Wake"), sized("Cell in the wake", "wake", [0, 1, 2, 3, 4, 5, 6], "", 1), num("Length behind", "wake_length", "chords", 1, 0, 40),
    title("Box of air, from the aircraft"), num("In front", "ahead", "spans", 1, 0.5, 50), num("Behind", "behind", "spans", 1, 0.5, 50), num("To each side", "beside", "spans", 1, 0.5, 50), num("Above", "above", "spans", 1, 0.5, 50), num("Below", "below", "spans", 1, 0.5, 50),
    title("Thin layers on the wall"), num("Number", "layers", "", 0, 0, 20), num("Growth from one to the next", "growth", "×", 2, 1, 2), num("Thickness of the outermost", "last", "cells", 2, 0.05, 1.5),
    title("What this leads to"), table, title("Where the cells go"), split,
    title("Computing"), num("Iterations, at most", "iterations", "", 0, 150, 10000));
}

// How large the mesh will be, and whether the gaps beside the control surfaces stay open in it.
export function meshForecast(ed, f) {
  const size = h("p", { class: "hint" }), gap = h("p", { class: "hint warn" });
  f.live(() => {
    const s = ed.sweep, g = s && s.grid, tight = g && s.memory && g.memory > 0.8 * s.memory, ends = g && g.zones.find((z) => z.name === "Ends of surfaces"), across = ends && /^([\d.]+) cells across/.exec(ends.where);
    size.className = `hint${tight ? " warn" : ""}`;
    size.textContent = g ? `Whole aircraft: roughly ${many(g.split.whole)} cells and ${g.memory.toFixed(1)} GB${s.memory ? ` (${s.memory.toFixed(1)} GB are free)` : ""}.${g.half ? " Without sideslip half of that is enough." : ""}${across && across[1] >= 2 ? ` ${across[1]} cells across the gap beside the control surfaces.` : ""}` : "";
    gap.textContent = across && across[1] < 2 ? `Only ${across[1]} cells across the gap beside the control surfaces: the mesher may close it in places. Make “Ends of control surfaces” finer, or the gap wider.` : "";
    gap.classList.toggle("hidden", !gap.textContent);
  });
  return h("div", {}, size, gap);
}

// ------------------------------------------------------------------------- the solver's own files
export function lookInside(ed, f) {
  const pick = h("select", { "aria-label": "File" }), text = h("pre", { class: "gr-file" }), where = h("p", { class: "hint" });
  let open = false, asked = 0;
  const read = async () => {
    if (!pick.value) { text.textContent = ""; return; }
    try { const d = await api(`/hangar/${ed.name}/case/${pick.value}`), end = text.scrollTop + text.clientHeight > text.scrollHeight - 30; if (text.textContent !== d.text) { text.textContent = d.text; if (d.name.includes("log.") && (end || d.cut)) text.scrollTop = text.scrollHeight; } } catch (e) { text.textContent = e.message; }
  };
  const list = async () => {
    asked = performance.now();
    try {
      const d = await api(`/hangar/${ed.name}/case`), had = pick.value, names = d.files.map((x) => x.name);
      where.textContent = names.length ? `In ${d.folder}. ParaView opens a case there, too.` : "No files yet. They appear with the first mesh.";
      if (names.join() !== [...pick.options].map((o) => o.value).join()) { pick.replaceChildren(...names.map((n) => h("option", { value: n, text: n }))); pick.value = names.includes(had) ? had : names.find((n) => n.endsWith("snappyHexMeshDict")) || names[0] || ""; }
      await read();
    } catch (e) { where.textContent = e.message; }
  };
  pick.addEventListener("change", () => { pick.blur(); read(); });
  f.live(() => { if (open && performance.now() - asked > 3000 && ed.job && ed.job.running) list(); });
  return h("details", { class: "ed-more", ontoggle: (e) => { open = e.target.open; if (open) list(); } }, h("summary", { text: "Look inside: the solver's files and logs" }),
    h("p", { class: "hint", text: "What OpenFOAM is told, word for word, and what it answers. Logs follow the running computation." }), pick, text, where);
}
