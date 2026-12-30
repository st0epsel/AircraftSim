// The canvas for block diagrams. LiteGraph (vendor/litegraph) draws and moves blocks and lines;
// what a block has for connectors, and whether the diagram makes sense, is said by the server, so
// that there is only one truth. Concept: docs/concepts/block-diagrams.md.
import { api } from "./api.js";
import { button, h } from "./editor/forms.js";
import { Lines, MOST } from "./lines.js";

const COLORS = { Inputs: "#24507a", Constants: "#6b5a1e", Math: "#3a4354", Time: "#4a3f6b", Signals: "#3a4354", Controllers: "#2c6148", "Your functions": "#7a3f5c", Outputs: "#7a4a24" };
const LANGUAGES = { jax: "JAX", python: "Python", cpp: "C++" };
const show = (v) => +Number(v).toPrecision(5);
const clone = (x) => JSON.parse(JSON.stringify(x));
const VENDOR = new URL("../vendor/litegraph/", import.meta.url).href;
let loading = null, editor = null;

// While the canvas is open, keys that are pressed belong to it: not to the flight, and not to the
// aircraft editor below. This listener is there before the others (app.js imports this file).
// Keys that are let go still reach the flight, so that none stays held.
addEventListener("keydown", (e) => {
  if (!editor || !editor.on) return;
  e.onCanvas = true;
  if (editor.box.contains(e.target)) return;
  e.stopImmediatePropagation(); editor.el.focus(); editor._key(e);
}, true);

function library() {
  loading ||= new Promise((ok, fail) => {
    document.head.append(h("link", { rel: "stylesheet", href: `${VENDOR}litegraph.css` }));
    const s = h("script", { src: `${VENDOR}litegraph.core.js`, onload: ok, onerror: () => { loading = null; fail(new Error("the canvas can't be loaded")); } });
    document.head.append(s);
  });
  return loading;
}
export async function openDiagram(aircraft, setup, closed) {
  await library();
  editor ||= new DiagramEditor();
  return editor.open(aircraft, setup, closed);
}

class DiagramEditor {
  constructor() {
    const L = (this.L = window.LiteGraph), me = this;
    L.release_link_on_empty_shows_menu = false; L.alt_drag_do_clone_nodes = true; L.search_hide_on_mouse_leave = false;
    // One kind of node for all blocks. ``properties`` is the block as it is in the file.
    class Block extends window.LGraphNode {
      constructor() { super("…"); this.properties = { id: "", type: "", title: "", set: {}, values: {} }; this.serialize_widgets = false; }
      onAdded() { // a pasted or cloned one needs a name of its own
        if (me.quiet) return;
        const from = this.properties.id;
        if (this.graph._nodes.some((n) => n !== this && n.properties.id === from)) { this.properties = { ...clone(this.properties), id: me._free(from) }; me.ports[this.properties.id] = me.ports[from]; }
        this.lost ||= { ins: [], outs: [] };
        me._dress(this); me._changed();
      }
      onDrawForeground(g) { me._face(this, g); }
      onPropertyChanged() { return false; }
    }
    L.registerNodeType("aircraft/block", Block);
    this.canvasBox = h("div", { class: "dg-canvas" });
    this.el = h("canvas", { tabIndex: 0, id: "dg-canvas" });
    this.canvasBox.append(this.el);
    this.find = h("input", { type: "search", placeholder: "Search a block …", oninput: () => this._list(), onkeydown: (e) => { if (e.key === "Enter") { const b = this.list.querySelector("button.dg-item"); if (b) b.click(); } } });
    this.list = h("div", { class: "dg-list" });
    this.side = h("div", { class: "dg-side ed-form" });
    this.name = h("b", {}); this.state = h("span", { class: "hint", role: "status" });
    this.mark = h("button", { type: "button", class: "pill", onclick: () => { this.canvas.deselectAllNodes(); this.lines.choose(null); } });
    this.saveButton = button("Save and fly it", () => this.save(), { class: "ed-button go", title: "Ctrl+S" });
    this.undoButton = button("↶", () => this._step(-1), { title: "Undo (Ctrl+Z)" }); this.redoButton = button("↷", () => this._step(1), { title: "Redo (Ctrl+Y)" });
    this.back = button("← Back", () => this.close());
    this.box = h("div", { id: "diagram", class: "hidden" },
      h("div", { class: "dg-top" }, this.back, this.name, this.state, h("span", { class: "dg-gap" }), this.mark, this.undoButton, this.redoButton, button("Show all", () => this._fit()), this.saveButton),
      h("div", { class: "dg-left" }, this.find, this.list), this.canvasBox, this.side);
    document.body.append(this.box);
    this.graph = new window.LGraph();
    const c = (this.canvas = new window.LGraphCanvas(this.el, this.graph, { autoresize: false }));
    c.background_image = null; c.clear_background_color = "#11151c"; c.render_canvas_border = false; c.show_info = false; c.render_link_tooltip = false; c.default_link_color = "#6d7f9c"; c.connections_width = 2; c.render_shadows = false; c.node_title_color = "#e6e9ef"; c.allow_reconnect_links = true;
    c.showSearchBox = (e) => { this.place = e ? c.convertEventToCanvasOffset(e) : null; this.find.focus(); this.find.select(); };
    c.showShowNodePanel = () => {}; c.onShowNodePanel = () => {};
    c.getMenuOptions = () => [{ content: "Add a block …", callback: (v, o, e) => c.showSearchBox(e) }, { content: "Show all", callback: () => this._fit() }];
    c.getNodeMenuOptions = (node) => [
      { content: "Copy", callback: () => { c.selectNode(node, true); c.copyToClipboard(); c.pasteFromClipboard(); this._changed(); } },
      { content: "Turn into the other reading", disabled: !(node.properties.type in this.models), callback: () => { this._set(node, "reading", node.properties.set.reading === "noisy" ? "true" : "noisy"); } },
      { content: "Remove", callback: () => { this.graph.remove(node); this._changed(); } }];
    c.onSelectionChange = (nodes) => { const n = Object.values(nodes || {}); if (n.length) this.lines.chosen = null; this._props(n.length === 1 ? n[0] : null); };
    // Several selected blocks can be dragged at any one of them; Shift or Ctrl isn't needed.
    const pick = c.processNodeSelected;
    c.processNodeSelected = function (n, e) { if (!(n && n.is_selected && !(e && (e.shiftKey || e.ctrlKey)) && Object.keys(this.selected_nodes).length > 1)) pick.call(this, n, e); };
    c.onNodeMoved = () => this._changed();
    c.onDrawForeground = (g) => this._numbers(g);
    this.graph.onAfterChange = () => this._changed();
    this.graph.onNodeConnectionChange = () => this._changed();
    this.graph.onNodeRemoved = () => this._changed();
    this.box.addEventListener("keydown", (e) => { this._key(e); e.stopPropagation(); });
    this.el.addEventListener("pointerdown", () => { if (document.activeElement !== this.el) this.el.focus(); }, true);
    this.canvasBox.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
    this.canvasBox.addEventListener("drop", (e) => { e.preventDefault(); const item = this.dragged; this.dragged = null; if (item) { const p = c.convertEventToCanvasOffset(e); this._add(item, [p[0] - 60, p[1] - 10]); } });
    this.lines = new Lines(this);
    new ResizeObserver(() => this._size()).observe(this.canvasBox);
  }
  get path() { return `/diagrams/${encodeURIComponent(this.aircraft)}/${this.setup}`; }
  get on() { return !this.box.classList.contains("hidden"); }

  async open(aircraft, setup, closed) {
    Object.assign(this, { aircraft, setup, closed, clear: [], past: [], at: -1, page: null, ports: {}, problems: [], marked: null, live: null });
    this.catalogue = await api("/diagrams");
    this.kinds = Object.fromEntries(this.catalogue.blocks.map((b) => [b.type, b]));
    this.models = Object.fromEntries(this.catalogue.blocks.filter((b) => b.sets.reading).map((b) => [b.type, b]));
    this._take(await api(this.path));
    this.box.classList.remove("hidden");
    this._size(); this._list(); this._fit(); this._props(null);
    this.el.focus();
    clearInterval(this.timer);
    this.timer = setInterval(() => this._look(), 250);
    this._gradients();
    return this;
  }
  _take(page) { // what the server has stored
    const { diagram, ...rest } = page;
    this.page = rest;
    Object.assign(this, { ports: rest.ports, problems: rest.problems, reasons: rest.reasons, clear: [] });
    this.meta = { title: diagram.title, rate: diagram.rate, seed: diagram.seed };
    this._load(diagram);
    this.stored = JSON.stringify(this.doc());
    this.past = [this.stored]; this.at = 0;
    this._top();
  }
  close() {
    if (this.dirty && !this.sure) {
      this.sure = true; this.back.textContent = "Leave without saving?";
      setTimeout(() => { this.sure = false; this.back.textContent = "← Back"; }, 4000);
      return;
    }
    this.sure = false; this.back.textContent = "← Back";
    clearInterval(this.timer);
    this.box.classList.add("hidden");
    if (this.closed) this.closed();
  }

  // ------------------------------------------------------------ between file and canvas
  _load(doc) {
    this.quiet = true;
    const chosen = Object.values(this.canvas.selected_nodes || {}).map((n) => n.properties.id);
    this.canvas.deselectAllNodes();
    this.graph.clear();
    const nodes = {};
    for (const b of doc.blocks) {
      const n = (nodes[b.id] = this.L.createNode("aircraft/block"));
      n.properties = clone({ id: b.id, type: b.type, title: b.title, set: b.set, values: b.values });
      n.pos = [...b.at];
      // A line to a connector that isn't there (any more) stays visible until it is removed.
      const p = this.ports[b.id] || { ins: [], outs: [] };
      n.lost = { ins: [...new Set(doc.lines.filter((l) => l[2] === b.id).map((l) => l[3]))].filter((x) => !p.ins.some((q) => q[0] === x)), outs: [...new Set(doc.lines.filter((l) => l[0] === b.id).map((l) => l[1]))].filter((x) => !p.outs.some((q) => q[0] === x)) };
      this._sockets(n, p);
      this.graph.add(n);
      this._dress(n);
    }
    for (const [a, o, b, i] of doc.lines) if (nodes[a] && nodes[b]) nodes[a].connect(nodes[a].findOutputSlot(o), nodes[b], nodes[b].findInputSlot(i));
    this.lines.load(doc.routes);
    const again = chosen.map((id) => nodes[id]).filter(Boolean);
    if (again.length) this.canvas.selectNodes(again);
    this.quiet = false;
    this.canvas.setDirty(true, true);
  }
  _sockets(n, p) {
    n.inputs = []; n.outputs = [];
    for (const [name, size] of p.ins) n.addInput(name, 0, { label: size > 1 ? `${name} [${size}]` : name });
    for (const name of n.lost.ins) n.addInput(name, 0, { label: `${name} ✕`, color_off: "#f85149", color_on: "#f85149" });
    for (const [name, size] of p.outs) n.addOutput(name, 0, { label: size > 1 ? `${name} [${size}]` : name });
    for (const name of n.lost.outs) n.addOutput(name, 0, { label: `${name} ✕`, color_off: "#f85149", color_on: "#f85149" });
  }
  doc() {
    const by = {}, blocks = this.graph._nodes.map((n) => { by[n.id] = n; const p = n.properties; return { id: p.id, type: p.type, title: p.title, at: n.pos ? [Math.round(n.pos[0]), Math.round(n.pos[1])] : [0, 0], set: p.set, values: p.values }; });
    blocks.sort((a, b) => (a.id < b.id ? -1 : 1)); // selecting a block changes LiteGraph's order
    const lines = Object.values(this.graph.links).filter((l) => l && by[l.origin_id] && by[l.target_id]).map((l) => [by[l.origin_id].properties.id, by[l.origin_id].outputs[l.origin_slot].name, by[l.target_id].properties.id, by[l.target_id].inputs[l.target_slot].name]);
    const routes = this.lines.routes();
    return clone({ format: 1, ...this.meta, blocks, lines: lines.sort((a, b) => (a.join() < b.join() ? -1 : 1)), ...(routes.length ? { routes } : {}) });
  }
  _free(base) {
    const stem = base.replace(/_\d+$/, "").slice(0, 32), taken = new Set(this.graph._nodes.map((n) => n.properties.id));
    for (let k = 1; ; k++) if (!taken.has(`${stem}_${k}`)) return `${stem}_${k}`;
  }

  // ------------------------------------------------------------------------- the looks
  _dress(n) {
    const p = n.properties, kind = this.kinds[p.type], port = this.ports[p.id] || {};
    n.title = p.title || port.title || (kind ? kind.title : p.set.name || p.set.file || p.type);
    const color = COLORS[p.type === "own" ? "Your functions" : p.type === "file" ? "Controllers" : kind ? kind.group : "Math"];
    n.color = color; n.bgcolor = "#1a202a"; n.boxcolor = port.real === false ? "#d29922" : "#8b95a7";
    n.has_errors = this.problems.some((x) => x.block === p.id);
    const wide = (s) => Math.max(0, ...(s || []).map((x) => (x.label || x.name).length));
    const rows = Math.max((n.inputs || []).length, (n.outputs || []).length, p.type === "constant" || !port.ins ? 1 : 0);
    n.size = [Math.max(110, 13 + n.title.length * 8 + 34, (wide(n.inputs) + wide(n.outputs)) * 7.2 + 44), rows * 20 + 6 + (this._line(n) ? 18 : 0)];
  }
  // The one line of text at the lower edge of a block.
  _line(n) {
    const p = n.properties, port = this.ports[p.id];
    if (!port) return "…";
    const v = (k) => show(this._now(p.id, k, p.values[k] ?? (port.values[k] || [])[2] ?? 0));
    if (p.type === "constant") return `${v("value")}`;
    if (p.type === "gain") return `× ${v("gain")}`;
    if (p.type === "pid") return `${v("kp")} · ${v("ki")} · ${v("kd")}`;
    if (p.type === "limit") return `${v("low")} … ${v("high")}`;
    if (p.type === "lowpass" || p.type === "derivative") return `${v("tau")} s`;
    if (p.type === "function") return p.set.name || "sin";
    if (p.type === "compare") return `a ${p.set.test || ">"} b`;
    if (p.type === "sum") return p.set.signs || "+-";
    if (p.type in this.models) return p.set.reading === "noisy" ? "noisy" : "true";
    if (p.type === "own" || p.type === "file") return LANGUAGES[port.where] || "";
    return "";
  }
  _now(block, name, value) { const k = `${block}.${name}`, own = this.page.values; return k in own && !this.clear.includes(k) ? own[k] : value; }
  _face(n, g) {
    const text = this._line(n);
    if (!text || n.flags.collapsed) return;
    g.font = "12px system-ui, sans-serif"; g.textAlign = "center";
    g.fillStyle = text === "noisy" ? "#7fdbca" : text === "true" && n.properties.type in this.models ? "#d29922" : "#aab4c5";
    g.fillText(text, n.size[0] / 2, n.size[1] - 7);
    g.textAlign = "left";
  }
  _numbers(g) { // on the lines, while it flies
    if (!this.live) return;
    g.save(); g.font = "11px ui-monospace, monospace"; g.textAlign = "center"; g.textBaseline = "middle";
    for (const l of Object.values(this.graph.links)) {
      const from = l && this.graph.getNodeById(l.origin_id), v = from && (this.live[from.properties.id] || {})[(from.outputs[l.origin_slot] || {}).name];
      if (!v) continue;
      const [x, y] = this.lines.middle(l); // above the handle, not on it
      const text = v.slice(0, 4).map((x) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(2))).join("  ") + (v.length > 4 ? " …" : ""), w = g.measureText(text).width + 8;
      g.fillStyle = "#11151ce0"; g.fillRect(x - w / 2, y - 23, w, 16);
      g.fillStyle = "#b9e6c4"; g.fillText(text, x, y - 14.5);
    }
    g.restore();
  }
  _size() {
    const { clientWidth: w, clientHeight: t } = this.canvasBox;
    if (w && t && (this.el.width !== w || this.el.height !== t)) this.canvas.resize(w, t);
  }
  _fit() {
    const all = this.graph._nodes;
    if (!all.length) return;
    const via = this.lines.routes().flatMap((r) => r[2]), least = (i, a) => Math.min(...a, ...via.map((p) => p[i])), most = (i, a) => Math.max(...a, ...via.map((p) => p[i]));
    const x0 = least(0, all.map((n) => n.pos[0])), y0 = least(1, all.map((n) => n.pos[1] - 30)), x1 = most(0, all.map((n) => n.pos[0] + n.size[0])), y1 = most(1, all.map((n) => n.pos[1] + n.size[1]));
    const s = Math.min(1.2, Math.max(0.15, Math.min((this.el.width - 60) / (x1 - x0), (this.el.height - 60) / (y1 - y0))));
    this.canvas.ds.scale = s;
    this.canvas.ds.offset = [this.el.width / 2 / s - (x0 + x1) / 2, this.el.height / 2 / s - (y0 + y1) / 2];
    this.canvas.setDirty(true, true);
  }

  // ------------------------------------------------------------------------ the blocks
  _list() {
    const words = this.find.value.toLowerCase().split(/\s+/).filter(Boolean), groups = new Map();
    const put = (group, item) => { if (words.every((w) => `${item.title} ${item.text} ${group}`.toLowerCase().includes(w))) groups.set(group, [...(groups.get(group) || []), item]); };
    for (const b of this.catalogue.blocks) put(b.group, { type: b.type, title: b.title, text: b.text, set: Object.fromEntries(Object.entries(b.sets).map(([k, v]) => [k, v[1]])) });
    for (const f of this.catalogue.files) put("Controllers", { type: "file", title: f.name, text: f.text, set: { file: f.id } });
    for (const f of this.catalogue.functions) for (const x of f.functions) put("Your functions", { type: "own", title: x.name, text: x.text || f.file, set: { file: f.file, name: x.name } });
    const order = ["Inputs", "Constants", "Math", "Time", "Signals", "Controllers", "Your functions", "Outputs"];
    const first = (x) => (!words.length ? 0 : x.title.toLowerCase().startsWith(words[0]) ? 0 : x.title.toLowerCase().includes(words[0]) ? 1 : 2), best = (g) => Math.min(9, ...(groups.get(g) || []).map(first));
    if (words.length) order.sort((a, b) => best(a) - best(b));
    this.list.replaceChildren(...order.flatMap((g) => {
      const items = (groups.get(g) || []).sort((a, b) => first(a) - first(b)).map((item) => h("button", { type: "button", class: "dg-item", draggable: true, title: item.text, style: `border-left-color:${COLORS[g]}`, ondragstart: (e) => { this.dragged = item; e.dataTransfer.setData("text/plain", item.title); }, onclick: () => this._add(item) }, item.title));
      if (g === "Your functions" && !words.length) items.push(...this._own());
      return items.length ? [h("h4", { text: g }), ...items] : [];
    }));
  }
  _own() {
    const wrong = this.catalogue.functions.filter((f) => f.error).map((f) => h("p", { class: "hint warn", text: `${f.file}: ${f.error}` }));
    const create = async (language) => { try { const { file } = await api("/blocks", { method: "POST", json: { language } }); await this._functions(); this._say(`Made ${file}. Open it in VS Code: ${this.catalogue.folder}`); } catch (e) { this._say(e.message, true); } };
    return [...wrong, h("p", { class: "hint", text: "Every function in a file here is a block:" }), h("p", { class: "hint dg-path", text: this.catalogue.folder }),
      h("div", { class: "btnrow" }, ...Object.entries(LANGUAGES).map(([k, t]) => button(`+ ${t}`, () => create(k), { title: `A new file with a template in ${t}` })), button("Look again", () => this._functions(), { title: "After changing a file" }))];
  }
  async _functions() { this.catalogue = await api("/diagrams"); this._list(); return this._check(); }
  _add(item, at) {
    const c = this.canvas, middle = [this.el.width / 2 / c.ds.scale - c.ds.offset[0] - 60, this.el.height / 2 / c.ds.scale - c.ds.offset[1]];
    let p = at || this.place || middle;
    this.place = null;
    const under = (q) => this.graph._nodes.some((n) => n.pos[0] < q[0] + 150 && n.pos[0] + n.size[0] > q[0] - 10 && n.pos[1] - 30 < q[1] + 60 && n.pos[1] + n.size[1] > q[1] - 40);
    while (under(p)) p = [p[0], p[1] + 20];
    const n = this.L.createNode("aircraft/block"), stem = (item.type === "own" ? item.set.name : item.type === "file" ? "code" : item.type).toLowerCase().replace(/[^a-z0-9_]/g, "_").replace(/^[^a-z]+/, "") || "block";
    n.properties = { id: this._free(stem), type: item.type, title: "", set: clone(item.set || {}), values: {} };
    n.pos = [...p]; n.lost = { ins: [], outs: [] };
    this.quiet = true; this.graph.add(n); this._dress(n); this.quiet = false;
    c.selectNodes([n]);
    this.el.focus();
    this._changed();
  }

  // ---------------------------------------------------------------- changes, undo, check
  _changed() {
    if (this.quiet || !this.page) return;
    clearTimeout(this.soon);
    this.soon = setTimeout(() => {
      const now = JSON.stringify(this.doc());
      if (now === this.past[this.at]) return;
      this.past = [...this.past.slice(Math.max(0, this.at - 99), this.at + 1), now]; this.at = this.past.length - 1;
      this._top(); this._check();
    }, 60);
  }
  _step(by) {
    if (!this.past[this.at + by]) return;
    clearTimeout(this.soon);
    this.at += by;
    const doc = JSON.parse(this.past[this.at]);
    this.meta = { title: doc.title, rate: doc.rate, seed: doc.seed };
    this._load(doc); this._top(); this._check(); this._props();
  }
  get dirty() { return !!this.page && (JSON.stringify(this.doc()) !== this.stored || this.clear.length > 0); }
  async _check() {
    const n = (this.asked = (this.asked || 0) + 1);
    if (!this.page.editable) return;
    try {
      const r = await api(`${this.path}/check`, { method: "POST", json: { diagram: this.doc() } });
      if (n !== this.asked || !this.on) return;
      this.failed = false;
      this._apply(r, n);
    } catch (e) { if (n === this.asked) this._say(e.message, true); }
  }
  _apply(r, n) {
    if (n !== this.asked) return;
    const c = this.canvas; // not while a line or a block is being drawn
    if (c.connecting_node || c.node_dragged || c.dragging_rectangle || this.lines.drag) { setTimeout(() => this._apply(r, n), 150); return; }
    const names = (p) => JSON.stringify(p ? [p.ins.map((x) => x.slice(0, 2)), p.outs] : null);
    const other = this.graph._nodes.some((b) => names(r.ports[b.properties.id]) !== names(this.ports[b.properties.id]) || !(b.inputs || b.outputs));
    // A block that can't be made keeps the connectors it had.
    const kept = Object.fromEntries(r.problems.filter((x) => x.block && !r.ports[x.block] && this.ports[x.block]).map((x) => [x.block, this.ports[x.block]]));
    this.ports = { ...r.ports, ...kept }; this.problems = r.problems; this.reasons = r.reasons;
    if (other) this._load(this.doc()); else for (const b of this.graph._nodes) this._dress(b);
    this.canvas.setDirty(true, true);
    this._top(); this._props();
  }
  async save() {
    if (this.busy || !this.page.editable) return;
    this.busy = true; this.saveButton.disabled = true; this._say("Saving and compiling …");
    try {
      const page = await api(this.path, { method: "PUT", json: { diagram: this.doc(), clear: this.clear } }), { past, at } = this;
      const same = JSON.stringify(this.doc());
      this.page = page; this.ports = page.ports; this.problems = page.problems; this.reasons = page.reasons; this.clear = [];
      this.meta = { ...this.meta, title: page.diagram.title };
      this.stored = JSON.stringify({ ...JSON.parse(same), title: page.diagram.title }); this.past = past; this.at = at; this.past[at] = this.stored;
      for (const b of this.graph._nodes) this._dress(b);
      this._say(page.error ? `It is saved, but doesn't fly: ${page.error}` : "Saved.", !!page.error);
      this._gradients();
    } catch (e) { this._say(e.message, true); }
    this.busy = false; this._top(); this._props();
  }
  async _gradients() {
    const mine = (this.marking = (this.marking || 0) + 1);
    this.marked = null; this._top();
    if (!this.page.editable) return;
    try { const m = await api(`${this.path}/gradients`, { method: "POST", json: {} }); if (mine === this.marking && this.on) { this.marked = m; this._top(); if (!this.shown) this._props(null); } } catch { /* no aircraft that flies yet */ }
  }
  async _look() {
    if (this.looking || !this.on || document.hidden) return;
    this.looking = true;
    try { const r = await api(`${this.path}/live`); const now = r.on && !this.dirty ? r.wires : null; if (now || this.live) { this.live = now; this.canvas.setDirty(true, true); if (this.lineValue) this.lineValue(); } } catch { this.live = null; }
    this.looking = false;
  }
  _say(text, bad = false) { this.failed = bad; this.state.textContent = text; this.state.classList.toggle("warn", bad); }
  _top() {
    const p = this.page, { dirty } = this;
    if (!p) return;
    this.name.textContent = `${p.title} · ${p.aircraft}`;
    this.name.title = p.ready ? "Ready-made. When you change it, it is saved as a diagram of your own." : p.ident;
    if (!this.failed && !this.busy) this._say(dirty ? (p.ready || !p.ident.startsWith("own/") ? "Changed. Saving makes it a diagram of your own." : "Changed, not saved yet") : p.ready ? "Ready-made" : p.ident.startsWith("example/") ? "Example" : `${p.ident.replace(/^own\//, "controllers/diagrams/")}.json`);
    this.saveButton.disabled = !p.editable || !dirty || !!this.busy;
    this.undoButton.disabled = this.at < 1; this.redoButton.disabled = this.at >= this.past.length - 1;
    const m = this.marked, now = (this.reasons || []).length ? false : m && !dirty ? m.yes : null;
    this.mark.textContent = this.problems.length ? `${this.problems.length} problem${this.problems.length > 1 ? "s" : ""}` : now === null || now === undefined ? (dirty ? "differentiable? after saving" : "differentiable? …") : now ? "differentiable" : "not differentiable";
    this.mark.classList.toggle("bad", this.problems.length > 0);
    this.mark.title = this.problems.length ? "Click to see them" : "For training with gradients through the simulation. For flying it makes no difference. Click for the reasons.";
  }
  _key(e) {
    const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName), k = e.key.toLowerCase();
    if (e.key === "Escape") { if (typing) this.el.focus(); else { this.canvas.deselectAllNodes(); this.lines.choose(null); } return; }
    if (!typing && (e.key === "Delete" || e.key === "Backspace") && this.lines.remove()) { e.preventDefault(); return; }
    if (!(e.ctrlKey || e.metaKey)) return;
    if (k === "s") { e.preventDefault(); if (typing) e.target.blur(); clearTimeout(this.soon); this.save(); }
    if (typing) return;
    if (k === "z" && !e.shiftKey) { e.preventDefault(); this._step(-1); }
    if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); this._step(1); }
    if (k === "v" || k === "x") setTimeout(() => this._changed(), 0);
  }

  // ---------------------------------------------------------------------- right-hand side
  _set(n, key, value) { n.properties.set = { ...n.properties.set, [key]: value }; this._dress(n); this._changed(); if (this.shown === n.properties.id) this._props(n); }
  _props(n) {
    if (n === undefined) { // again, with what is known now
      if (this.side.contains(document.activeElement) && /^(INPUT|SELECT)$/.test(document.activeElement.tagName)) return;
      n = this.graph._nodes.find((b) => b.properties.id === this.shown) || null;
    }
    this.shown = n ? n.properties.id : null;
    const top = this.side.scrollTop;
    this.lineValue = null;
    const line = n ? null : this.lines.link;
    this.side.replaceChildren(...(n ? this._block(n) : line ? this._linePage(line) : this._whole()).filter(Boolean));
    this.side.scrollTop = top;
    if (document.activeElement === document.body) this.el.focus(); // what had the focus is gone
  }
  _row(label, control, unit = "") { return h("label", { class: "ed-row" }, h("span", { text: label }), control, h("small", { text: unit })); }
  _text(value, put, props = {}) { const e = h("input", { type: "text", value: String(value ?? ""), disabled: !this.page.editable, ...props }); e.addEventListener("change", () => put(e.value)); e.addEventListener("keydown", (k) => { if (k.key === "Enter") e.blur(); }); return e; }
  _number(value, put, low, high) { const e = h("input", { type: "number", step: "any", value: show(value), disabled: !this.page.editable }); e.addEventListener("change", () => { const v = Math.min(high, Math.max(low, +e.value)); if (e.value === "" || !Number.isFinite(v)) { e.value = show(value); return; } e.value = show(v); put(v); }); e.addEventListener("keydown", (k) => { if (k.key === "Enter") e.blur(); }); return e; }
  _go(id) { const n = this.graph._nodes.find((b) => b.properties.id === id); if (n) { this.canvas.selectNodes([n]); this.canvas.centerOnNode(n); } }
  _whole() {
    const m = this.marked, list = (items) => items.map((x) => h("button", { type: "button", class: "dg-item", onclick: () => this._go(x.block) }, x.text));
    const reasons = (this.reasons || []).length ? this.reasons : m && !this.dirty ? m.reasons : [], notes = m && !this.dirty ? m.notes : [];
    const put = (k) => (v) => { this.meta = { ...this.meta, [k]: v }; this._changed(); this._top(); };
    return [h("h2", { text: "Diagram" }),
      this.problems.length ? h("h4", { text: "What keeps it from flying" }) : null, ...list(this.problems.map((p) => ({ ...p, text: `${p.block ? `${(this.ports[p.block] || {}).title || p.block}: ` : ""}${p.text}` }))),
      this._row("Rate, at most", this._number(this.meta.rate, put("rate"), 1, 10000), "Hz"),
      this._row("Seed of the noise", this._number(this.meta.seed, (v) => put("seed")(Math.round(v)), 0, 2 ** 31 - 1)),
      h("h4", { text: reasons.length ? "Not differentiable" : m && m.yes && !this.dirty ? "Differentiable" : "Differentiable?" }),
      h("p", { class: "hint", text: "It matters only for training with gradients through the simulation. For flying it makes no difference." }),
      ...list(reasons), ...list(notes),
      h("h4", { text: "How it works" }),
      h("p", { class: "hint", text: "Drag a block from the left, or double-click on the canvas to search. Pull a line from an output on the right side of a block to an input on the left side of another. Drag the dot in the middle of a line to lead it around something; a double-click on a dot takes it out again. Click on a line to select it. Delete removes what is selected, Ctrl+C and Ctrl+V copy it." }),
      h("p", { class: "hint", text: "A yellow mark in a block's corner: this doesn't exist on a real aircraft (true readings, course, obstacles)." })];
  }
  _linePage(l) {
    const [a, b] = [this.graph.getNodeById(l.origin_id), this.graph.getNodeById(l.target_id)], from = a.outputs[l.origin_slot].name, to = b.inputs[l.target_slot].name;
    const size = (((this.ports[a.properties.id] || {}).outs || []).find((x) => x[0] === from) || [])[1], used = (l.route || []).length;
    const row = (label, text) => this._row(label, h("output", { text }));
    const value = h("output", {});
    this.lineValue = () => { const v = this.live && (this.live[a.properties.id] || {})[from]; value.textContent = v ? v.map((x) => x.toFixed(3)).join("  ") : "–"; };
    this.lineValue();
    return [h("h2", { text: "Line" }), row("From", `${a.title} · ${from}`), row("To", `${b.title} · ${to}`), size ? row("Size", String(size)) : null, this._row("In flight", value),
      row("Handles", `${used} of ${MOST}`),
      this.page.editable ? h("p", { class: "hint", text: "Drag a dot to move the line. A double-click on a used one takes it out." }) : null,
      this.page.editable ? h("div", { class: "btnrow" }, button("Straighten", () => this.lines.straighten(), { disabled: !used, title: "Takes out all handles" }), button("Remove", () => this.lines.remove(), { class: "ed-button danger", title: "Del" })) : null];
  }
  _block(n) {
    const p = n.properties, kind = this.kinds[p.type], port = this.ports[p.id], here = this.problems.filter((x) => x.block === p.id), out = [];
    out.push(h("h2", { text: n.title }), ...here.map((x) => h("p", { class: "hint warn", text: x.text })));
    if (kind) out.push(h("p", { class: "hint", text: kind.text }));
    if (p.type === "own" || p.type === "file") {
      out.push(h("p", { class: "hint", text: p.type === "own" ? `${p.set.name} in ${this.catalogue.folder}/${p.set.file}` : p.set.file }));
      if (port && port.where) out.push(h("p", { class: "hint", text: port.reason ? `Runs in a program of its own. ${port.reason}` : "Runs inside the simulation step, in JAX." }));
      if (p.type === "file") out.push(h("p", { class: "hint", text: "An input without a line gets the simulator's exact value." }));
      if (p.type === "own") out.push(h("div", { class: "btnrow" }, button("Look at the file again", () => this._functions())));
    }
    if (["controller", "table"].includes(p.type)) out.push(h("p", { class: "hint", text: `Its values belong to this control setup: step Controls of the editor${p.type === "controller" ? ", or Constants in flight" : ""}.` }));
    out.push(this._row("Name", this._text(p.title, (v) => { p.title = v.trim().slice(0, 60); this._dress(n); this._changed(); }, { placeholder: (kind || {}).title || n.title, maxLength: 60 })));
    for (const [k, [title, start, choices, low = 1, high = 16]] of Object.entries((kind || {}).sets || {})) {
      const now = p.set[k] ?? start, put = (v) => this._set(n, k, typeof start === "number" ? Math.round(+v) : v);
      let e;
      if (choices) { e = h("select", { disabled: !this.page.editable, onchange: () => { put(e.value); } }, ...choices.map((c) => h("option", { value: c, text: c }))); e.value = now; } else e = typeof start === "number" ? this._number(now, put, low, high) : this._text(now, put);
      out.push(this._row(title, e));
    }
    const values = Object.entries((port || {}).values || {});
    if (values.length) out.push(h("h4", { text: "Constants" }), h("p", { class: "hint", text: "For every aircraft with this diagram. In flight you can change them for one aircraft, under Constants." }));
    for (const [k, [title, unit, start, low, high]] of values) {
      const key = `${p.id}.${k}`, own = key in this.page.values && !this.clear.includes(key);
      out.push(this._row(title, this._number(p.values[k] ?? start, (v) => { p.values = { ...p.values, [k]: v }; this._dress(n); this._changed(); }, low, high), unit));
      if (own) out.push(h("div", { class: "dg-own" }, h("span", { class: "hint", text: `This aircraft has its own value: ${show(this.page.values[key])}` }), button("Drop it", () => { this.clear.push(key); this._dress(n); this._top(); this._props(n); }), button("For all", () => { p.values = { ...p.values, [k]: this.page.values[key] }; this.clear.push(key); this._dress(n); this._changed(); this._top(); this._props(n); })));
    }
    if (port && port.real === false) out.push(h("p", { class: "hint", text: p.type in this.models && this.models[p.type].sets.reading && p.set.reading !== "noisy" ? "A real aircraft has no exact reading. For something you want to fly for real, take the noisy one." : "This doesn't exist on a real aircraft." }));
    if (this.page.editable) out.push(h("div", { class: "btnrow" }, button("Remove", () => { this.graph.remove(n); this._props(null); this._changed(); }, { class: "ed-button danger" })));
    return out;
  }
}
