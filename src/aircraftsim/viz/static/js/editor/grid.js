// The mesh of the wind tunnel: its settings, and the finished mesh on the stage, cut along planes.
// Every line is a real face between two cells, read by the server from the solver's own files.
import * as THREE from "three";
import { api } from "../api.js";
import { unpack } from "./flow.js";
import { button, h } from "./forms.js";
import { turned } from "./tunnel.js";

const $ = (id) => document.getElementById(id);
const AXES = [["y", "Along", "Plane along the aircraft, seen from the side"], ["x", "Across", "Plane across the aircraft, seen from the front"], ["z", "Level", "Horizontal plane, seen from above"]];
// What is refined, and why: name in the file, text, colour
const FOUND = [["front0", "front, narrow angle", "#ff7a1a"], ["front1", "front, wide angle", "#ffc27a"], ["rear0", "rear", "#b07cff"], ["rear1", "rear, wide angle", "#d9c2ff"], ["trail", "trailing edges", "#3ddc84"], ["thin", "thin places", "#ffe14d"]];
const mm = (v) => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)} m` : `${v.toFixed(v >= 20 ? 0 : v >= 2 ? 1 : 2)} mm`);
const many = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : `${Math.round(n / 1000)},000`);

// One hue: bright for the finest cells, dark for the largest.
const FINE = new THREE.Color("#e3f1ff"), MID = new THREE.Color("#3f97f0"), WIDE = new THREE.Color("#2b4a72");
function shade(t, out) { return t < 0.5 ? out.copy(FINE).lerp(MID, 2 * t) : out.copy(MID).lerp(WIDE, Math.min(1, 2 * t - 1)); }

async function load(path) {
  const r = await fetch(`/api/hangar/${path}`);
  if (!r.ok) { let why; try { why = (await r.json()).detail; } catch { /* no JSON */ } throw new Error(typeof why === "string" ? why : "the picture of this mesh is missing"); }
  return unpack(await r.arrayBuffer());
}

export class GridModel {
  constructor(parent) { this.group = new THREE.Group(); parent.add(this.group); this.planes = {}; this.shown = null; }
  clear() {
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
    this.group.clear(); this.planes = {}; this.shown = null; this.skin = null;
  }
  show(d) {
    this.clear(); this.shown = d;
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
  }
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
        : name === "trail" ? new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, depthTest: false }))
          : new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 }));
      o.renderOrder = name === "trail" ? 9 : 1;
      this.found.add(o);
      if (mirror && name === "thin") { const m = o.clone(); m.scale.y = -1; this.found.add(m); }
    }
    this.group.add(this.found);
  }
  // Without a mesh: the skin, what will be refined, and the box of air.
  _sketch({ get, head }) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(get("body"), 3)); g.computeVertexNormals();
    this.group.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color: "#aeb6c2", side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
    const box = new THREE.Box3(new THREE.Vector3(...head.box[0]), new THREE.Vector3(...head.box[1]));
    this.group.add(new THREE.Box3Helper(box, "#5f86b8"));
    this._found(get, false);
  }
  plane(axis, pos, level) {
    const old = this.planes[axis], seen = old ? old.visible : axis === "y";
    if (old) { this.group.remove(old); old.children[0].geometry.dispose(); old.children[0].material.dispose(); }
    const col = new Float32Array(2 * pos.length / 2), c = new THREE.Color(), g = new THREE.BufferGeometry();
    for (let i = 0; i < level.length; i++) { shade((this.finest - level[i]) / 7, c); for (const k of [0, 3]) { col[6 * i + k] = c.r; col[6 * i + k + 1] = c.g; col[6 * i + k + 2] = c.b; } }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true })), group = new THREE.Group();
    group.add(lines);
    if (this.shown.head.half && axis !== "y") { const m = lines.clone(); m.scale.y = -1; group.add(m); }
    group.visible = seen; this.planes[axis] = group; this.group.add(group);
  }
}

// ------------------------------------------------------------------------- the mesh on the stage
export class GridPanel {
  constructor(ed) {
    this.ed = ed; this.wanted = 0;
    $("gr-close").addEventListener("click", () => ed.showGrid(null));
    $("gr-skin").addEventListener("change", (e) => { const m = ed.view.grid; for (const s of [m.skin, m.skinToo]) if (s) s.children[1].visible = e.target.checked; });
    $("gr-found").addEventListener("change", (e) => this._mark(e.target.checked));
    this.rows = {};
    $("gr-planes").replaceChildren(...AXES.map(([axis, name, title]) => {
      const on = h("input", { type: "checkbox", checked: axis === "y" }), at = h("input", { type: "range", step: 0.5, "aria-label": `${name}: position` }), value = h("small", {});
      on.addEventListener("change", () => { ed.view.grid.planes[axis].visible = on.checked; });
      at.addEventListener("input", () => { value.textContent = this._says(axis, +at.value); });
      at.addEventListener("change", () => this._move(axis, +at.value));
      this.rows[axis] = { on, at, value };
      return h("div", { class: "gr-plane", title }, h("label", { class: "chk" }, on, ` ${name}`), at, value);
    }));
  }
  _mark(on) {
    const m = this.ed.view.grid;
    $("gr-found").checked = on;
    if (m.found) m.found.visible = on;
    $("gr-found-key").replaceChildren(...(on && m.kinds ? m.kinds : []).map(([text, color]) => { const i = h("i", {}); i.style.background = color; return h("span", {}, i, text); }));
  }
  // The settings on the skin, before there is a mesh.
  async sketch() {
    const { ed } = this, n = ++this.wanted;
    try {
      const d = await load(`${ed.name}/sketch?mesh=${ed.tunnel.mesh}`), { box, base } = d.head;
      if (n !== this.wanted || !ed.doc) return;
      this.point = "sketch"; ed.view.showGrid(d);
      $("ed-grid").classList.remove("hidden"); $("ed-grid").classList.add("sketch");
      $("gr-title").textContent = "What will be refined";
      $("gr-values").textContent = `Not a mesh yet. Box of air: ${[0, 1, 2].map((i) => (box[1][i] - box[0][i]).toFixed(1)).join(" × ")} m, global cells of ${mm(base)}`;
      this._mark(true);
    } catch (e) { if (n === this.wanted) ed._status(e.message, true); }
  }
  _says(axis, v) { return axis === "x" ? `${Math.round(-v)} mm behind the nose` : axis === "y" ? (Math.abs(v) < 2 ? "middle" : `${Math.abs(Math.round(v))} mm ${v > 0 ? "right" : "left"}`) : `${Math.abs(Math.round(v))} mm ${v > 0 ? "below" : "above"} the nose`; }
  async _move(axis, v) {
    const { ed } = this, row = this.rows[axis], n = (row.n = (row.n || 0) + 1);
    row.value.textContent = "cutting …";
    try {
      const d = await load(`${ed.name}/plane/${this.point}/${axis}?at=${v / 1000}`);
      if (n !== row.n || !ed.view.grid.shown) return;
      ed.view.grid.plane(axis, d.get(`${axis}.pos`), d.get(`${axis}.level`));
      row.on.checked = true; ed.view.grid.planes[axis].visible = true;
      row.value.textContent = this._says(axis, v);
    } catch (e) { row.value.textContent = this._says(axis, v); ed._status(e.message, true); }
  }
  async show(point) {
    const { ed } = this, n = ++this.wanted;
    if (!point) { ed.view.showGrid(null); this.point = null; $("ed-grid").classList.add("hidden"); return; }
    try {
      const d = await load(`${ed.name}/flow/${point}`);
      if (n !== this.wanted || !ed.doc) return;
      this.point = point;
      ed.view.showGrid(d);
      const { head } = d, r = head.report, box = ed.view.box, lo = [box.min.x, box.min.y, box.min.z], hi = [box.max.x, box.max.y, box.max.z];
      for (const [i, axis] of ["x", "y", "z"].entries()) {
        const { on, at, value } = this.rows[axis], v = 1000 * head.at[axis], room = 0.15 * (hi[i] - lo[i]);
        at.min = Math.floor(1000 * (lo[i] - room)); at.max = Math.ceil(1000 * (hi[i] + room));
        if (head.half && axis === "y") at.min = 0;
        at.value = v; value.textContent = this._says(axis, v); on.checked = axis === "y";
      }
      $("gr-skin").checked = true;
      $("ed-grid").classList.remove("hidden", "sketch");
      this._mark(false);
      $("gr-title").textContent = `Mesh: ${head.mesh.startsWith("own") ? "your settings" : head.mesh}`;
      $("gr-values").textContent = [`${many(r.cells)} cells`, head.half && "half the aircraft, the other half is its mirror image", r.domain && `the air reaches ${[r.domain[1][0], -r.domain[0][0], r.domain[1][1]].map((x) => x.toFixed(1)).join(" / ")} m ahead / behind / to the side`].filter(Boolean).join(" · ");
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

// "grid_medium_half_s1m10_s2m10" -> ": Elevons −10°"
function shapeOf(ed, p) {
  const m = /_(half|full|quad)((?:_[a-z0-9]+?[pm]\d+)*)$/.exec(p), turn = m ? [...m[2].matchAll(/_([a-z0-9]+?)([pm])(\d+)(?=_|$)/g)].map(([, id, sign, d]) => [id, (sign === "m" ? -1 : 1) * d]) : [];
  return [turn.length ? `: ${turned(ed, turn)}` : "", m && m[1] === "full" ? (turn.length ? ", whole" : ": whole aircraft") : ""].join("");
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
    clearTimeout(later); later = setTimeout(async () => { await ed.askTunnel(); if (ed.gridPanel.point === "sketch") ed.gridPanel.sketch(); }, 600);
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

  const table = h("div", {}), forecast = h("p", { class: "hint" }), split = h("div", { class: "gr-split" }), show = h("div", { class: "btnrow" });
  const build = button("Build the mesh", () => { ed.showMesh = true; ed.startJob({ kind: "tunnel", mesh: ed.tunnel.mesh, only_mesh: true, test: { ...ed.wish } }); }, { class: "ed-button go" });
  const preview = button("Show what gets refined", () => ed.showGrid("sketch"));
  let seen = "";
  f.live(() => {
    const s = ed.sweep, busy = !!ed.job && ed.job.running;
    build.disabled = ed.readonly || busy || !s || !s.installed;
    preview.disabled = !s || !!s.error;
    const g = s && s.grid, key = JSON.stringify([g, s && s.memory]);
    if (key === seen || !g) return;
    seen = key;
    const tight = s.memory && g.memory > 0.8 * s.memory;
    forecast.className = `hint${tight ? " warn" : ""}`;
    forecast.textContent = `Whole aircraft: roughly ${many(g.split.whole)} cells and ${g.memory.toFixed(1)} GB${s.memory ? ` (${s.memory.toFixed(1)} GB are free)` : ""}.${g.half ? " Without sideslip half of that is enough." : ""} Building shows the true number.`;
    const parts = [["global", "global mesh"], ["near", "shells and wake"], ["surface", "surface and wall layers"], ["faces", "front and rear"], ["edges", "trailing edges"]];
    split.replaceChildren(...parts.map(([k, text]) => { const share = g.split[k] / g.split.whole, bar = h("i", {}); bar.style.width = `${Math.max(1, 100 * share)}%`; return h("div", {}, h("span", { text }), h("div", {}, bar), h("small", { text: `${Math.round(100 * share)} %` })); }));
    table.replaceChildren(h("table", { class: "gr-table" }, h("tr", {}, h("th", { text: "Where" }), h("th", { text: "Cell" }), h("th", { text: "Share of the span" })),
      ...g.zones.map((z) => h("tr", {}, h("td", {}, z.name, h("small", { text: z.where })), h("td", { text: mm(z.size) }), h("td", { text: z.share > 1 ? `1/${z.share}` : "1" })))));
    show.replaceChildren(...g.pictures.map((p) => button(`Show the mesh${shapeOf(ed, p)}`, () => ed.showGrid(p))));
  });
  const title = (text) => h("h4", { text });
  return h("details", { class: "ed-more", open: ed.gridOpen, ontoggle: (e) => { ed.gridOpen = e.target.open; } }, h("summary", { text: "Mesh: look at it and change it" }),
    h("p", { class: "hint", text: "A coarse mesh fills the box of air. It is halved in steps until the surface, and further at the front and the rear. Change any value and it becomes your own mesh, saved with the aircraft." }),
    title("Global mesh"),
    h("label", { class: "ed-row", title: "The cells are made as small as the limit allows, for the whole aircraft" }, h("span", {}, limit, " Memory, at most"), gb, h("small", { text: "GB" })),
    f.row("Cell of the global mesh", cell, "mm"), num("Steps down to the surface", "steps", "", 0, 1, 9, "Each step halves the cells"), surfaceRow,
    title("Faces towards the wind"), h("p", { class: "hint", text: "0° looks straight into the wind. On a swept leading edge even the foremost face is off by the sweep." }), angles("front", "Front"),
    title("Faces away from the wind"), angles("rear", "Rear"),
    title("Edges"), sized("Trailing edges, thin places", "trailing", FINER, "Also sharp ones, where no face looks backwards"), sized("Other sharp edges", "sharp", FINER),
    title("Shells around the surface"), h("p", { class: "hint", text: "Up to this distance from the surface, cells are at most this big (“equidistant refinement”)." }), shells,
    num("Cells before the next size", "between", "", 0, 1, 10, "1: sizes change at once. More: gradually"),
    title("Wake"), sized("Cell in the wake", "wake", [0, 1, 2, 3, 4, 5, 6], "", 1), num("Length behind", "wake_length", "chords", 1, 0, 40),
    title("Box of air, from the aircraft"), num("In front", "ahead", "spans", 1, 0.5, 50), num("Behind", "behind", "spans", 1, 0.5, 50), num("To each side", "beside", "spans", 1, 0.5, 50), num("Above", "above", "spans", 1, 0.5, 50), num("Below", "below", "spans", 1, 0.5, 50),
    title("Thin layers on the wall"), num("Number", "layers", "", 0, 0, 20), num("Growth from one to the next", "growth", "×", 2, 1, 2), num("Thickness of the outermost", "last", "cells", 2, 0.05, 1.5),
    title("What this leads to"), table, title("Where the cells go"), split, forecast, h("div", { class: "btnrow" }, preview, build), show,
    title("Computing"), num("Iterations, at most", "iterations", "", 0, 150, 10000));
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
