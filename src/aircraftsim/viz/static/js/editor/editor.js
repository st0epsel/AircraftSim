// Aircraft editor: holds the document (hangar/<name>/aircraft.json), saves every change by itself,
// undoes, and connects the steps (panels.js) with the 3D view (view.js).
import { api } from "../api.js";
import { loadCut, loadMesh } from "../meshes.js";
import { Form, h } from "./forms.js";
import { KINDS, STEPS, missing } from "./panels.js";
import { motorShare } from "./sticks.js";
import { SetupsPanel } from "../setups.js";
import { forgetFlows } from "./flow.js";
import { FlowPanel, isLive, watched } from "./tunnel.js";
import { GridPanel } from "./grid.js";
import { EditorView } from "./view.js";

const $ = (id) => document.getElementById(id);
const copy = (x) => JSON.parse(JSON.stringify(x));
const REST = { roll: 0, pitch: 0, yaw: 0, throttle: 0, flaps: 0, arm: 1, mode: 0, transition: 0 };
const WIND = ["tunnel"]; // the steps with the wind tunnel
const TRYING = ["surfaces", "controls", "check"]; // the steps where the aircraft follows the sticks
// What a new part starts as, if there is none of its kind yet: right for a 1 to 1.5 m aeroplane.
const FIRST = { battery: "3S 1300", esc: "30A", motor: "AT2308 KV1450" };

const MOUNT = { name: "Tilt mount", mass: 0.01, size: [0.02, 0.02, 0.02], data: {} };

export class Editor {
  // actions: close(name, changed), fly(name), controllers(name, setup), controls(), taken(name)
  constructor(input, actions) {
    this.input = input;
    this.actions = actions;
    this.view = null; // made when the page is opened for the first time
    this.doc = null;
    this.catalogue = null;
    this.control = new SetupsPanel(h("div", {}), input, { on: { designer: (_, setup) => this.design(setup) } });
    this.tunnel = { mesh: "medium" };
    this.wish = { alpha: 4, beta: 0, speed: null, deflect: {}, tilt: null }; // a test of one's own
    this.flow = null; // the picture on the stage: {point, head}
    this.follow = false; // show the point being computed
    this.flowPanel = new FlowPanel(this);
    this.gridPanel = new GridPanel(this);
    this.meshChosen = false; // by the user; else the one that has results
    // A sweep may also run outside, from the command line: look for new points now and then.
    setInterval(() => { if (this.doc && WIND.includes(this.step) && !(this.job && this.job.running) && !document.hidden) this.askTunnel(false); }, 20000);
    this.sweep = null;
    this.mouse = {}; // sticks held with the mouse: function -> {value, down, at}
    this.given = this.live = { ...REST }; // commands from transmitter and keys; with the mouse
    this.angles = {}; this.speeds = {}; // of the surfaces [deg] and motors [share, direction]
    this.tilts = {}; // of the tilt mounts [deg]
    $("ed-heading").addEventListener("click", (e) => { e.target.blur(); this.view.showRings(!this.view.rings); });
    $("ed-back").addEventListener("click", () => this.close());
    $("ed-undo").addEventListener("click", () => this.undo());
    $("ed-redo").addEventListener("click", () => this.redo());
    $("ed-xray").addEventListener("change", (e) => this.view.setMode({ xray: e.target.checked }));
    for (const b of document.querySelectorAll("#ed-tool button")) b.addEventListener("click", () => this.setTool(b.dataset.tool));
    for (const b of document.querySelectorAll("#ed-views button")) b.addEventListener("click", () => this.view.look(b.dataset.view));
    const stage = $("ed-stage");
    for (const t of ["dragover", "drop"]) stage.addEventListener(t, (e) => e.preventDefault());
    $("tab-editor").addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) this.importFiles([...e.dataTransfer.files]); });
    addEventListener("keydown", (e) => {
      if (!this.isOpen || document.querySelector("dialog[open]")) return;
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName) && document.activeElement.type !== "range";
      const key = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && !typing && (key === "z" || key === "y")) { e.preventDefault(); if (key === "y" || e.shiftKey) this.redo(); else this.undo(); }
      else if (!typing && (key === "delete" || key === "backspace") && this.sel) { if (this.sel.type === "part") this.removePart(this.sel.id); else if (this.sel.type === "surface") this.removeSurface(this.sel.id); else if (this.sel.type === "prop") this.removePropeller(this.sel.id); }
      else if (!typing && key === "escape") this.select(null);
      else if (!typing && key === "r" && this.step === "parts") this.setTool(this.view.tool === "rotate" ? "translate" : "rotate");
    });
    addEventListener("beforeunload", () => { if (this.isOpen && this.timer) this.save(true); });
  }

  get isOpen() { return !!this.doc; }

  // ------------------------------------------------------------------------- open and close
  async open(name, step, setup = null) {
    this.view ||= new EditorView($("ed-canvas"), {
      pick: (sel) => this._picked(sel), hover: (sel) => this._hover(sel), move: (sel, pos) => this._moved(sel, pos), turn: (sel, to) => this._turned(sel, to),
      head: (rot) => this.setHeading(rot), rings: (on) => this._heading(on),
      done: () => { this.view.setDoc(this.doc); this.render(); },
      pull: (axis, v, done) => this.gridPanel.pull(axis, v, done),
    });
    const [state] = await Promise.all([api(`/hangar/${name}`), this.catalogue || this.loadCatalogue()]);
    this.name = name;
    this.state = state;
    this.doc = copy(state.spec);
    this.readonly = !state.editable;
    this.view.editable = !this.readonly;
    this.view.showRings(false); this._heading(false);
    this.past = []; this.future = [];
    this.mouse = {}; this.angles = {}; this.speeds = {}; this.tilts = {};
    this.wish = { alpha: 4, beta: 0, speed: null, deflect: {}, tilt: null }; this.wishOpen = false; this.follow = false;
    this.tunnel = { mesh: "medium" }; this.meshChosen = false;
    forgetFlows(); this.showFlow(null); this.gridPanel.show(null); this.gridOpen = false;
    this.sel = null; this.changed = false; this.lastKey = null; this.sweep = null; this.shape = null; this.openRow = null;
    this.job = state.job;
    if (this.job && this.job.running) this._poll();
    await this._mesh();
    if (this.actions.taken) await this.actions.taken(name);
    this.control.open(name, setup);
    const first = STEPS.find((s) => !s.optional && !this.idle(s) && !s.done(this));
    this.go(step || (first || STEPS[STEPS.length - 1]).id);
    this.view.look("3d");
    this._status(this.readonly ? "View only: start “aircraftsim fly” to change aircraft." : "");
  }

  async close() {
    await this.flush();
    const { name, changed } = this;
    this._leave();
    clearTimeout(this.polling);
    this.actions.close(name, changed);
  }

  async fly() {
    await this.flush();
    if (!this.state.report.ready) return this.render();
    const name = this.name;
    this._leave();
    clearTimeout(this.polling);
    this.actions.fly(name);
  }

  // The hover designer edits a control setup of this aircraft. The way back leads here again.
  async design(setup) {
    await this.flush();
    const { name } = this;
    this._leave();
    this.actions.controllers(name, setup);
  }
  // The control setup that is shown in the step Controls: its channels count in the editor.
  setup() { const { control: c } = this; return c.aircraft === this.name && c.page ? c.setup : null; }
  // rot: roll, pitch, yaw [deg] of the flight direction, whole degrees while it is dragged
  setHeading(rot) { this.edit("heading", (d) => { d.flight_direction = rot.map((v) => +v.toFixed(1)); }); this._outdatedWind(); }
  _outdatedWind() { clearTimeout(this.windy); if (WIND.includes(this.step)) this.windy = setTimeout(() => { if (this.doc) { if (this.gridPanel.point === "sketch") this.showGrid("sketch"); this.askTunnel(); } }, 700); }
  _heading(on) {
    $("ed-heading").classList.toggle("active", on);
    const box = $("ed-heading-box");
    box.classList.toggle("hidden", !on);
    if (!on || !this.doc) return;
    const f = (this.headForm = new Form((...a) => { this.edit(...a); this._outdatedWind(); }, this.readonly)), at = () => this.doc.flight_direction || [0, 0, 0];
    const one = (label, i, hint) => f.number({ label, unit: "°", key: "heading", digits: 1, min: i === 1 ? -90 : -180, max: i === 1 ? 90 : 180, step: 5, hint, get: () => at()[i], set: (v, d) => { const r = [...at()]; r[i] = v; d.flight_direction = r; } });
    box.replaceChildren(one("Roll", 0, "About its own axis: where “up” is for the angle of attack"), one("Pitch", 1, "Up"), one("Yaw", 2, "To the right"),
      h("button", { type: "button", class: "ed-button", text: "Straight ahead", onclick: () => this.setHeading([0, 0, 0]) }));
  }

  _leave() {
    if (document.activeElement) document.activeElement.blur(); // a field shows its value again: while there is one
    this.doc = null;
    this.input.testing(false, "editor"); // the keys belong to the flight again
    this.flowPanel.play(false);
  }

  async loadCatalogue() { this.catalogue = await api("/parts"); }
  async _mesh() {
    let list = [];
    if (this.state.mesh) try { list = await loadMesh(this.name, this.state.mesh); } catch (e) { this._status(e.message, true); }
    this.view.setMesh(list);
    this.view.hosts = this.state.hosts || {};
    this.view.setDoc(this.doc);
    this._marks();
    await this._cut();
  }
  // The drawn control surfaces, cut out anew whenever the server has a new hinge line.
  async _cut() {
    const { name } = this, version = this.state.cut || "";
    if (this.view.cutVersion === `${name} ${version}` && this.view.cut.size) return;
    try {
      const cut = await loadCut(name, version);
      if (this.name === name && this.doc && (this.state.cut || "") === version) this.view.setCut(cut, `${name} ${version}`);
    } catch (e) { this._status(e.message, true); }
  }

  // ------------------------------------------------------------------------------ changes
  // Every change goes through here. key: changes with the same key in a row are one undo step.
  edit(key, fn, { render = false } = {}) {
    if (this.readonly || !this.doc) return;
    const now = performance.now();
    if (key !== this.lastKey || now - this.lastEdit > 1500) { this.past.push(JSON.stringify(this.doc)); if (this.past.length > 200) this.past.shift(); }
    this.future = [];
    this.lastKey = key; this.lastEdit = now;
    fn(this.doc);
    this._after(render);
  }
  undo() { this._step(this.past, this.future); }
  redo() { this._step(this.future, this.past); }
  _step(from, to) {
    if (!from.length || this.readonly) return;
    to.push(JSON.stringify(this.doc));
    this.doc = JSON.parse(from.pop());
    this.lastKey = null;
    if (this.sel && !this._exists(this.sel)) this.sel = null;
    this._after(true);
  }
  _exists(sel) {
    if (sel.type === "body") return sel.id < this.doc.bodies.length;
    if (sel.type === "prop") return this.doc.parts.some((x) => x.id === sel.id && x.propeller);
    return this.doc[sel.type === "part" ? "parts" : "surfaces"].some((x) => x.id === sel.id);
  }
  _after(render) {
    this.changed = true;
    this.view.setDoc(this.doc);
    if (render) this.render(); else this.form.refresh();
    if (this.view.rings && this.headForm) this.headForm.refresh();
    this._buttons();
    this._status("Saving …");
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.save(), 350);
  }

  // The answer brings everything that follows from the document: weights, checks, curves.
  async save(last = false) {
    clearTimeout(this.timer);
    this.timer = null;
    if (last) return void fetch(`/api/hangar/${this.name}`, { method: "PUT", keepalive: true, headers: { "X-AircraftSim": "1", "Content-Type": "application/json" }, body: JSON.stringify(this.doc) });
    const n = (this.saving = (this.saving || 0) + 1), name = this.name;
    try {
      const state = await api(`/hangar/${name}`, { method: "PUT", json: this.doc });
      if (n !== this.saving || this.name !== name || !this.doc) return;
      this._take(state);
      this._status("Saved");
    } catch (e) { if (n === this.saving) this._status(`Not saved: ${e.message}`, true); }
  }
  async flush() { if (this.timer) await this.save(); }

  _take(state) {
    const before = this._look;
    this.state = state;
    if (before !== undefined && JSON.stringify(state.outputs) !== this.outputs) this.control.open(this.name);
    this.outputs = JSON.stringify(state.outputs);
    // Weights that follow from a material.
    state.spec.bodies.forEach((b, i) => { const mine = this.doc.bodies[i]; if (b.computed && mine && mine.computed) mine.mass = b.mass; });
    this.view.hosts = state.hosts || {};
    this._marks();
    this._cut();
    if (this.gridPanel.point === "air") this.showGrid("air"); // with the change that was just made
    this._look = JSON.stringify([state.report.ready, state.report.problems]);
    if (this.form) this.form.refresh();
    this._steps();
    if (before !== this._look && this.step === "check") this.render();
  }
  _marks() {
    const r = this.state.report, cg = r.cg || null;
    this.view.setMarks(cg, cg && r.x_np !== undefined ? [r.x_np, cg[1], cg[2]] : null);
  }
  _status(text, bad = false) { $("ed-status").textContent = text; $("ed-status").classList.toggle("bad", bad); }
  _buttons() { $("ed-undo").disabled = !this.past.length; $("ed-redo").disabled = !this.future.length; }

  // -------------------------------------------------------------------------------- page
  // The step has nothing to do for this aircraft (yet).
  idle(s) { return !!(s.why && s.why(this)); }
  go(id) {
    this.step = id;
    const s = STEPS.find((x) => x.id === id), kinds = { body: ["body"], part: ["part", "prop"], surface: ["surface"] }[s.focus];
    if (this.sel && !kinds.includes(this.sel.type)) this.sel = null;
    if (!WIND.includes(id)) { this.showFlow(null); this.showGrid(null); }
    if (id === "bodies" && this.doc.bodies.length === 1) this.sel = { type: "body", id: 0 };
    this.view.selectEnd(undefined);
    $("ed-tool").classList.toggle("hidden", id !== "parts");
    this.setTool("translate");
    $("ed-xray").checked = !!s.xray && !!this.state.mesh;
    this.view.setMode({ focus: s.focus, xray: $("ed-xray").checked });
    this.render();
    $("ed-panel").scrollTop = 0;
  }
  render() {
    if (!this.doc) return;
    const s = STEPS.find((x) => x.id === this.step), panel = $("ed-panel"), top = panel.scrollTop;
    this.form = new Form((...a) => this.edit(...a), this.readonly);
    panel.replaceChildren(h("h2", { text: s.title }), ...(this.idle(s) ? missing(this, s) : s.build(this, this.form)).filter(Boolean));
    panel.scrollTop = top;
    this.view.select(this.sel);
    this._steps();
    this._buttons();
  }
  _steps() {
    $("ed-title").textContent = this.doc.title;
    $("ed-steps").replaceChildren(...STEPS.map((s, i) => {
      const idle = this.idle(s), done = !idle && s.done(this);
      return h("button", { type: "button", class: `ed-step${s.id === this.step ? " active" : ""}${done ? " done" : ""}${idle ? " idle" : ""}`, title: idle ? s.why(this)[0] : "", onclick: () => this.go(s.id) },
        h("i", { text: done ? "✓" : String(i + 1) }), h("span", { text: s.title }));
    }));
    const r = this.state.report;
    $("ed-notes").replaceChildren(...(r.problems.length ? [h("h3", { text: "Still missing" }), ...r.problems.map((t) => h("p", { text: t }))] : [h("h3", { class: "good", text: "Ready to fly" })]), ...(r.warnings.length ? [h("h3", { class: "warn", text: "Please check" }), ...r.warnings.map((t) => h("p", { text: t }))] : []));
  }

  // --------------------------------------------------------------------------- selection
  isSelected(type, id) { return !!this.sel && this.sel.type === type && this.sel.id === id; }
  part() { return this.sel && this.sel.type === "part" ? this.doc.parts.find((p) => p.id === this.sel.id) : null; }
  motorOfProp() { return this.sel && this.sel.type === "prop" ? this.doc.parts.find((p) => p.id === this.sel.id && p.propeller) : null; }
  surface() { return this.sel && this.sel.type === "surface" ? this.doc.surfaces.find((s) => s.id === this.sel.id) : null; }
  select(sel) {
    if (JSON.stringify(sel) === JSON.stringify(this.sel)) return;
    this.sel = sel;
    this.view.selectEnd(undefined);
    if (STEPS.find((x) => x.id === this.step).quiet) { this.view.select(sel); this.form.refresh(); } else this.render();
    const row = document.querySelector("#ed-panel .ed-item.active");
    if (row) row.scrollIntoView({ block: "nearest" });
  }
  _picked(sel) {
    if (sel && sel.type === "hinge") return this.moveEnd(sel.end);
    if (sel && sel.type === "body" && this.step === "surfaces") {
      const s = this.doc.surfaces.find((x) => (sel.surface ? x.id === sel.surface : x.body === sel.id));
      if (!s) return;
      sel = { type: "surface", id: s.id };
    }
    this.select(sel);
  }
  _hover(sel) {
    let text = "";
    if (sel && sel.surface) text = (this.doc.surfaces.find((s) => s.id === sel.surface) || {}).name;
    else if (sel && sel.type === "body") text = (this.doc.bodies[sel.id] || {}).name;
    else if (sel && sel.type === "part") text = (this.doc.parts.find((p) => p.id === sel.id) || {}).name;
    else if (sel && sel.type === "prop") text = ((this.doc.parts.find((p) => p.id === sel.id) || {}).propeller || {}).name;
    else if (sel && sel.type === "hinge") text = "End of the hinge line: click to move it";
    $("ed-hover").textContent = text || "";
    $("ed-canvas").style.cursor = text ? "pointer" : "";
  }
  _moved(sel, pos) {
    if (sel.type === "part") this.edit(`${sel.id} pos`, (d) => { const p = d.parts.find((x) => x.id === sel.id); if (p) p.pos = pos; });
    else if (sel.type === "hinge") this.edit(`${sel.id} hinge`, (d) => { const s = d.surfaces.find((x) => x.id === sel.id); if (s) s.hinge[sel.end] = pos; });
  }

  // to: {rot} or, for motors, {axis}: the new thrust line
  _turned(sel, { rot, axis }) {
    this.edit(`${sel.id} rot`, (d) => {
      const p = d.parts.find((x) => x.id === sel.id), deg = (v) => +((v * 180) / Math.PI).toFixed(1);
      if (!p) return;
      if (axis) { p.tilt = deg(Math.asin(Math.max(-1, Math.min(1, -axis[2])))); p.toe = Math.max(-90, Math.min(90, deg(Math.atan2(axis[1], axis[0])))); } else p.rot = rot;
      if (p.data.aim) p.data.aim = 0;
    });
  }
  setTool(tool) {
    this.view.setTool(tool);
    for (const b of document.querySelectorAll("#ed-tool button")) b.classList.toggle("active", b.dataset.tool === tool);
  }

  // ------------------------------------------------------------------------------ import
  size() {
    const b = this.state.bodies;
    if (!b.length) return null;
    return [0, 1, 2].map((i) => Math.max(...b.map((x) => x.max[i])) - Math.min(...b.map((x) => x.min[i])));
  }
  async importFiles(files) {
    if (this.readonly) return;
    const stl = files.filter((f) => /\.stl$/i.test(f.name));
    if (!stl.length) return this._status("Only STL files can be imported.", true);
    await this.flush();
    try {
      const names = [];
      for (const f of stl) {
        this._status(`Reading ${f.name} …`);
        names.push((await api(`/hangar/${this.name}/files/${encodeURIComponent(f.name)}`, { method: "PUT", body: f })).file);
      }
      this._status("Looking for unit and direction …");
      const axes = await api(`/hangar/${this.name}/suggest`, { method: "POST", json: { files: names } });
      await this.importAgain({ files: names, ...axes });
    } catch (e) { this._status(e.message, true); }
  }
  async importAgain(source) {
    await this.flush();
    this._status("Building the model …");
    try {
      this.state = await api(`/hangar/${this.name}/import`, { method: "POST", json: source });
      this.doc = copy(this.state.spec);
      this.past = []; this.future = []; this.sel = null; this.changed = true; // the bodies are new: no way back
      await this._mesh();
      this.go("import");
      this.view.look("3d");
      const n = this.doc.bodies.length;
      this._status(`${n} ${n === 1 ? "body" : "bodies"} found`);
    } catch (e) { this._status(e.message, true); this.render(); }
  }
  upright(i) { const b = this.state.bodies[i]; return !!b && b.max[2] - b.min[2] > b.max[1] - b.min[1]; }

  // -------------------------------------------------------------------------- components
  _id(prefix) { let k = 1; const used = new Set([...this.doc.parts, ...this.doc.surfaces].map((x) => x.id)); while (used.has(`${prefix}${k}`)) k++; return `${prefix}${k}`; }
  // entry: something that isn't the first choice of the catalogue
  addPart(kind, entry = null) {
    const there = this.doc.parts.find((p) => p.kind === kind);
    if (there && ["camera", "chase"].includes(kind)) return this.select({ type: "part", id: there.id }); // one of each
    const list = kind === "tilt" ? [MOUNT] : this.catalogue[KINDS[kind][1]].filter((e) => !e.kind || e.kind === kind), e = copy(entry || list.find((x) => x.name.includes(FIRST[kind])) || list[0]), size = this.size();
    const same = this.doc.parts.filter((p) => p.kind === kind), id = this._id(kind);
    if (same.length && !entry) Object.assign(e, copy({ name: same[0].name, mass: same[0].mass, size: same[0].size, data: same[0].data, color: same[0].color, source: same[0].source }));
    const p = { id, kind, name: e.name, mass: e.mass, size: e.size, data: e.data || {}, color: e.color || "", rot: [0, 0, 0], source: e.source || "", pos: [size && !["motor", "thruster"].includes(kind) ? -0.35 * size[0] : 0, 0, 0], propeller: null, tilt: 0, toe: 0, reverse: false, weighs: true, airflow: null };
    if (kind === "motor") { const q = same.length ? same[0].propeller : this.catalogue.propellers[1]; if (q) p.propeller = { name: q.name, diameter: q.diameter, pitch: q.pitch, mass: q.mass, CT: q.CT, CP: q.CP, source: q.source || "", side: q.side || "front", offset: q.offset ?? null, weighs: q.weighs ?? true }; }
    if (kind === "motor" && this.state.hovers && !this.state.glides) p.tilt = 90;
    if (kind === "motor" && same.length) Object.assign(p, { tilt: same[0].tilt, toe: same[0].toe });
    const carried = kind === "tilt" && this.part() && this.part().kind === "motor" ? this.part() : null, more = [];
    if (kind === "tilt") {
      Object.assign(p, { turns: [0, 1, 0], low: 0, high: 100, speed: 120, lag: 0.05, follows: null });
      const s = this.catalogue.servos[0]; // it comes with a servo, and takes the selected motor
      more.push({ ...copy(p), id: this._id("servo"), kind: "servo", name: s.name, mass: s.mass, size: s.size, data: s.data || {}, source: s.source || "", mount: id });
    }
    // The cameras start where the views look from without them.
    // On an aircraft that only hovers it looks up, because it leans forward to fly forward.
    if (kind === "camera" && this.state.hovers && !this.state.glides) p.rot = [0, 25, 0];
    if (kind === "camera") p.pos = size ? [-0.03 * size[0], 0, -0.03 * size[0]].map((v) => +v.toFixed(4)) : [0.05, 0, -0.02];
    if (kind === "chase") {
      const wide = size ? Math.max(size[0], size[1]) : 0.4, cg = this.state.report.cg || [0, 0, 0];
      p.pos = [cg[0] - 3 * wide - 3, 0, cg[2] - 0.8 * wide - 1].map((v) => +v.toFixed(3));
    }
    const tips = this.state.tips || [];
    if (kind === "light" && tips.length && same.length < 2) { // red on the left, green on the right
      const right = same.some((q) => q.pos[1] < 0), l = this.catalogue.other.find((x) => x.name === (right ? "Light, green" : "Light, red"));
      Object.assign(p, copy({ name: l.name, mass: l.mass, size: l.size, color: l.color }), { pos: tips[right ? 1 : 0] });
    } else if (same.length) p.pos = same[same.length - 1].pos.map((v, i) => +(v - (i ? 0 : 0.03)).toFixed(4));
    if (carried) { p.pos = [...carried.pos]; const side = Math.abs(p.pos[1]) < 0.01 ? "" : p.pos[1] < 0 ? " left" : " right"; if (side) p.name = `Tilt${side}`; }
    for (const q of more) q.pos = [...p.pos];
    this.sel = { type: "part", id };
    this.edit(`add ${id}`, (d) => { d.parts.push(p, ...more); if (carried) d.parts.find((x) => x.id === carried.id).mount = id; }, { render: true });
  }
  copyPart(id, change = (p) => { p.pos[0] = +(p.pos[0] - 0.03).toFixed(4); }) {
    const p = copy(this.doc.parts.find((x) => x.id === id));
    p.id = this._id(p.kind);
    change(p);
    this.sel = { type: "part", id: p.id };
    this.edit(`add ${p.id}`, (d) => d.parts.push(p), { render: true });
  }
  mirrorPart(id) { this.copyPart(id, (p) => { p.pos[1] = -p.pos[1]; p.toe = -p.toe; p.rot = [-p.rot[0], p.rot[1], -p.rot[2]]; p.reverse = p.kind === "motor" ? !p.reverse : p.reverse; if (p.kind === "tilt") p.name = this._swap(p.name); p.mount = this._otherMount(p.mount); }); }
  _swap(text) { return text.replace(/\b(left|right)\b/i, (w) => { const o = w.toLowerCase() === "left" ? "right" : "left"; return w[0] === w[0].toUpperCase() ? o[0].toUpperCase() + o.slice(1) : o; }); }
  // The tilt mount at the same place on the other side, or none.
  _otherMount(id) {
    const m = id && this.doc.parts.find((x) => x.id === id), there = m && this.doc.parts.find((x) => x.kind === "tilt" && Math.abs(x.pos[1] + m.pos[1]) < 0.01 && Math.abs(x.pos[0] - m.pos[0]) < 0.01);
    return there ? there.id : null;
  }
  // A thing with a shape, or only its weight.
  onlyWeight(id, on) {
    this.lastKey = null;
    this.edit(`kind ${id}`, (d) => { const p = d.parts.find((x) => x.id === id); p.kind = on ? "weight" : "ballast"; if (on) p.airflow = null; }, { render: true });
  }
  removePropeller(id) { this.sel = { type: "part", id }; this.edit(`remove ${id} prop`, (d) => { d.parts.find((p) => p.id === id).propeller = null; }, { render: true }); }
  // ids: all components in their new order
  orderParts(ids) {
    if (ids.join() === this.doc.parts.map((p) => p.id).join()) return;
    this.lastKey = null;
    this.edit("order", (d) => d.parts.sort((a, b) => ids.indexOf(a.id) - ids.indexOf(b.id)), { render: true });
    this.lastKey = null; // every move is an undo step of its own
  }
  async addBallast(name, mass, keep) {
    const e = await api("/parts/ballast", { method: "POST", json: { name, mass, keep } });
    if (keep) await this.loadCatalogue();
    this.customOpen = false;
    this.addPart("ballast", e);
  }
  // The deflections with centred sticks become the surfaces' own angles.
  async takeZero() {
    await this.flush();
    const { angles } = this.state.report.zero || {};
    if (!angles) return this._status("It can't fly level at this speed: no angles to take over.", true);
    this.edit("zero", (d) => { d.control.trim = "own"; for (const s of d.surfaces) s.neutral = +(angles[s.id] || 0).toFixed(1); }, { render: true });
  }
  // Where a surface stands with centred sticks [deg].
  neutral(s) { return this.doc.control.trim === "own" ? s.neutral || 0 : (((this.state.report.zero || {}).angles || {})[s.id] || 0); }
  // An angle typed in: from now on all surfaces keep the angles they have.
  setNeutral(d, id, angle) {
    if (d.control.trim !== "own") { for (const q of d.surfaces) q.neutral = +this.neutral(q).toFixed(1); d.control.trim = "own"; }
    d.surfaces.find((x) => x.id === id).neutral = angle;
  }
  removePart(id) {
    this.sel = null;
    this.edit(`remove ${id}`, (d) => {
      d.parts = d.parts.filter((p) => p.id !== id);
      for (const x of [...d.parts, ...d.bodies]) { if (x.mount === id) x.mount = null; if (x.follows === id) x.follows = null; }
    }, { render: true });
  }

  // --------------------------------------------------------------------- control surfaces
  async _suggest(json) {
    await this.flush();
    return api(`/hangar/${this.name}/surface`, { method: "POST", json });
  }
  async addSurface(body) {
    try {
      const s = await this._suggest({ body });
      this.sel = { type: "surface", id: s.id };
      this.edit(`add ${s.id}`, (d) => d.surfaces.push(s), { render: true });
    } catch (e) { this._status(e.message, true); }
  }
  async drawSurface(wing, sides) {
    try {
      for (const side of sides) {
        const s = await this._suggest({ wing, side });
        this.sel = { type: "surface", id: s.id };
        this.edit(`draw ${wing}`, (d) => d.surfaces.push(s), { render: true });
      }
    } catch (e) { this._status(e.message, true); }
  }
  async suggestHinge(id) {
    const s = this.doc.surfaces.find((x) => x.id === id);
    try {
      const { hinge } = await this._suggest({ body: s.body });
      this.edit(`${id} suggest`, (d) => { d.surfaces.find((x) => x.id === id).hinge = hinge; }, { render: true });
    } catch (e) { this._status(e.message, true); }
  }
  async mirrorSurface(id) {
    const s = copy(this.doc.surfaces.find((x) => x.id === id)), swap = (t) => t.replace(/\b(left|right)\b/i, (w) => (w.toLowerCase() === "left" ? "right" : "left"));
    s.id = this._id("s"); s.name = swap(s.name);
    for (const p of s.hinge) p[1] = -p[1];
    const [a, b] = s.hinge, gap = (p, q) => Math.hypot(...p.map((v, i) => v - q[i])), apart = (h) => Math.min(Math.max(gap(a, h[0]), gap(b, h[1])), Math.max(gap(a, h[1]), gap(b, h[0])));
    if (Math.abs(a[1] + b[1]) < 0.004) return this._status("It is in the middle: there is no other side.", true);
    if (this.doc.surfaces.some((x) => apart(x.hinge) < 0.02)) return this._status("There is a control surface on the other side already.", true);
    // A surface with a body of its own needs the matching body on the other side.
    if (s.body !== null) {
      const used = new Set(this.doc.surfaces.map((x) => x.body)), free = this.doc.bodies.map((_, i) => i).filter((i) => this.doc.bodies[i].role === "surface" && !used.has(i));
      let best = null;
      try {
        for (const i of free) { const q = await this._suggest({ body: i }), d = apart(q.hinge); if (d < 0.05 && (!best || d < best.d)) best = { d, i, wing: q.wing }; }
      } catch (e) { return this._status(e.message, true); }
      if (!best) return this._status("The model has no separate body for it on the other side. Draw one on the wing instead.", true);
      s.body = best.i; s.wing = best.wing; s.name = this.doc.bodies[best.i].name;
    }
    this.sel = { type: "surface", id: s.id };
    this.edit(`add ${s.id}`, (d) => d.surfaces.push(s), { render: true });
  }
  removeSurface(id) { this.sel = null; this.edit(`remove ${id}`, (d) => { d.surfaces = d.surfaces.filter((s) => s.id !== id); }, { render: true }); }
  moveEnd(end) { this.view.selectEnd(this.view.end === end ? undefined : end); }
  // Surface id -> degrees at the present commands. (The wind tunnel starts from the model.)
  deflect() {
    const out = {}, k = this.live, on = TRYING.includes(this.step);
    for (const s of this.doc.surfaces) {
      const m = this.state.moves[s.id];
      if (m) out[s.id] = Math.max(-s.up, Math.min(s.down, (on ? this.neutral(s) : 0) + m[0] * k.roll + m[1] * k.pitch + m[2] * k.yaw + m[3] * k.flaps));
    }
    return out;
  }
  // The commands of this moment, and how far servos and motors have got with them.
  _sticks(dt, c) {
    const on = TRYING.includes(this.step);
    this.input.testing(on, "editor"); // the keys belong to the aircraft
    if (!on) this.mouse = {};
    this.given = on && c ? { roll: c.sticks[0], pitch: c.sticks[1], yaw: c.sticks[2], throttle: c.sticks[3], flaps: c.aux[1], arm: c.aux[2], mode: c.mode, transition: c.aux[3] } : { ...REST };
    const live = { ...this.given };
    for (const [k, m] of Object.entries(this.mouse)) { if (!m.down && Math.abs(this.given[k] - m.at) > 0.03) delete this.mouse[k]; else live[k] = m.value; }
    this.live = live;
    const want = this.deflect();
    for (const s of this.doc.surfaces) {
      const now = this.angles[s.id] || 0, step = s.speed * dt;
      this.angles[s.id] = now + Math.max(-step, Math.min(step, (want[s.id] || 0) - now));
    }
    for (const m of this.state.motors || []) {
      const [now] = this.speeds[m.id] || [0], share = on ? motorShare(m, live, this.state) : 0;
      this.speeds[m.id] = [now + (share - now) * (1 - Math.exp(-dt / 0.12)), m.turn];
    }
    // Tilt mounts: from where they are in hover to where they are in wing flight.
    for (const [id, [hover, wing]] of Object.entries(this.state.tilts || {})) {
      const m = this.doc.parts.find((p) => p.id === id), lead = m && (this.doc.parts.find((p) => p.id === m.follows) || m);
      if (!lead) continue;
      const to = this.step === "parts" ? this.tried ?? 0 : this.state.hovers && on ? hover + live.transition * (wing - hover) : wing;
      const now = this.tilts[id] ?? to, step = lead.speed * dt;
      this.tilts[id] = now + Math.max(-step, Math.min(step, Math.max(lead.low, Math.min(lead.high, to)) - now));
    }
    this.view.tiltTo(this.tilts);
    this.view.deflect(this.angles);
    this.view.spin(this.speeds, dt);
  }

  // ------------------------------------------------------------------------- computations
  // point: the name of a picture from the wind tunnel, "live", or null for the model
  // point: a picture of a mesh ("grid_..."), or null
  showGrid(point) {
    this.showMesh = false;
    if (point) this.showFlow(null);
    const shapes = (this.sweep && this.sweep.shapes) || [], x = shapes.find((s) => s.shape === this.shape) || shapes.find((s) => s.left) || shapes[0];
    if (point === "air") return this.gridPanel.air();
    return point === "sketch" ? this.gridPanel.sketch(x ? x.deflect : []) : this.gridPanel.show(point);
  }
  showFlow(point, playing = false) {
    if (point && this.gridPanel.point) this.gridPanel.show(null);
    if (!playing) { this.follow = isLive(point); this.following = point; this.flowPanel.play(false); }
    return this.flowPanel.show(point).then(() => { if (this.doc && this.form) this.form.refresh(); });
  }
  // While computing: the newest picture, unless the user looks at something else.
  _live() {
    const now = watched(this, this.following);
    if (!now || !this.follow || !WIND.includes(this.step)) return;
    // A new shape: first its mesh, until there is something to see of the flow.
    if (now.grid && now.grid !== this.seenGrid && !now.picture) { this.seenGrid = now.grid; if (this.flow) this.flowPanel.show(null); this.gridPanel.show(now.grid); return; }
    const key = `${now.id} ${now.picture}`;
    if (now.picture && key !== this.seenLive) { this.seenLive = key; if (this.gridPanel.point) this.gridPanel.show(null); this.flowPanel.show(now.live || "live"); }
  }
  async startJob(options) {
    await this.flush();
    if (options.kind === "tunnel") { forgetFlows(); this.showFlow(null); this.gridPanel.show(null); this.follow = !options.only_mesh; this.seenLive = this.seenGrid = null; }
    try { this.job = await api(`/hangar/${this.name}/job`, { method: "POST", json: options }); this._poll(); } catch (e) { this.job = { kind: options.kind, error: e.message, progress: 0 }; }
    this.form.refresh();
  }
  // What a wind-tunnel sweep would take, and how much of it is done.
  async askTunnel(others = true) {
    const name = this.name;
    if (this.asking && !others) return;
    await this.flush();
    this.asking = true;
    const n = (this.asked = (this.asked || 0) + 1); // a late answer must not replace a newer one
    const ask = (mesh) => api(`/hangar/${name}/tunnel?mesh=${mesh}`);
    try {
      let sweep = await ask(this.tunnel.mesh);
      if (others && !this.meshChosen && !sweep.done) {
        for (const mesh of [...(this.doc.grid ? ["own"] : []), "coarse", "medium", "fine"].filter((m) => m !== this.tunnel.mesh)) {
          const other = await ask(mesh);
          if (other.done && !this.meshChosen) { this.tunnel.mesh = mesh; sweep = other; break; }
        }
      }
      if (this.name === name && n === this.asked) this.sweep = sweep;
    } catch (e) { if (others || !this.sweep) this.sweep = { error: e.message }; }
    if (n === this.asked) this.asking = false;
    if (this.doc && this.name === name) this.form.refresh();
  }
  async stopJob() { this.job = { ...this.job, text: "Stopping …" }; this.form.refresh(); try { this.job = await api(`/hangar/${this.name}/job`, { method: "DELETE" }); } catch (e) { this._status(e.message, true); } this.form.refresh(); }
  _poll() {
    clearTimeout(this.polling);
    const name = this.name;
    this.polling = setTimeout(async () => {
      try {
        const job = await api(`/hangar/${name}/job`);
        if (!this.doc || this.name !== name) return;
        const news = !job.running || job.points !== (this.job || {}).points;
        this.job = job;
        if (news) { this._take(await api(`/hangar/${name}`)); this.changed = true; if (job.kind === "tunnel") await this.askTunnel(); }
        this._live();
        this.form.refresh();
        if (!job.running) {
          if (this.showMesh && job.drawn) this.showGrid(job.drawn);
          this.showMesh = false;
          if (this.flow && isLive(this.flow.point)) { // the finished point instead
            const s = this.sweep || {}, p = [...(s.tests || []).slice().reverse(), ...(s.points || [])].find((q) => q.id === this.flow.head.id && q.flow);
            this.showFlow(p ? p.flow : null);
          }
          return this.render();
        }
      } catch { /* try again */ }
      if (this.doc && this.name === name) this._poll();
    }, 400);
  }

  // Once per picture. c: the commands from transmitter and keys.
  frame(dt, c) {
    if (!this.view) return;
    if (this.doc) { this._sticks(dt, c); for (const fn of this.form ? this.form.frames : []) fn(); }
    this.view.render(dt);
  }
}
