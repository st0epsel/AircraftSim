// Control setups of an aircraft: who turns the sticks into outputs, with which values. The same
// panel is a step of the editor, a window for any aircraft, and (small) the constants of the setup
// that flies. Concept: docs/concepts/control-setups.md.
import { api } from "./api.js";
import { openDiagram } from "./diagram.js";
import { button, h, section } from "./editor/forms.js";
import { FUNCTIONS } from "./gamepad.js";

export const KINDS = {
  direct: ["Direct", "The sticks move the outputs."],
  stabilised: ["Stabilised", "The built-in controller flies, with your values."],
  code: ["Code", "A file of yours flies: Python, JAX or C++."],
  diagram: ["Own diagram", "A block diagram that you draw."],
};
const LANGUAGES = { python: "Python", jax: "JAX", cpp: "C++" };
const LEVELS = { sticks: "sticks (the built-in controller still flies)", torque: "torque and throttle (as ArduPilot's mixer)", actuators: "motors and surfaces directly" };
const MODES = { acro: [["switch", "Acro and Angle, by the switch"], ["acro", "Acro only"], ["angle", "Angle only"]], manual: [["switch", "Manual and Stabilised, by the switch"], ["angle", "Stabilised only"], ["acro", "Manual only"]] };
const ALWAYS = ["roll", "pitch", "yaw", "throttle"]; // columns of the table that are always there
export const fileName = (id) => (id || "").replace(/^(diagram\/)?\w+\//, "");
const same = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
const show = (v) => +Number(v).toPrecision(6);
// A number that counts when it is finished (Enter, or leaving the field): it may be flying.
function field(get, send, { low = -Infinity, high = Infinity, clear = false, ...props } = {}) {
  const e = h("input", { type: "number", step: "any", ...props });
  const put = () => { const v = get(); e.value = v === null || v === undefined ? "" : show(v); };
  e.addEventListener("change", () => {
    if (e.value === "") { if (clear) send(null); else put(); return; }
    send(Math.min(high, Math.max(low, +e.value)));
  });
  e.addEventListener("keydown", (k) => { if (k.key === "Enter") e.blur(); });
  put();
  return [e, () => { if (document.activeElement !== e) put(); }];
}
const picker = (options, value, pick, props = {}) => {
  const s = h("select", { onchange: () => { pick(s.value); s.blur(); }, ...props }, ...options.map(([v, text]) => h("option", { value: v, text })));
  s.value = value;
  return s;
};
const line = (label, control, hint) => h("label", { class: "ed-row", title: hint }, h("span", { text: label }), control, h("small"));

export class SetupsPanel {
  // box: where it goes. small: only the constants of the setup that flies. on: {shown(setup),
  // changed(), designer(aircraft, setup id), close()}
  constructor(box, input, { small = false, on = {} } = {}) {
    Object.assign(this, { box, input, small, on, page: null, id: null, live: [], fields: [] });
    this.status = h("p", { class: "hint warn", role: "status" });
  }
  get setup() { return this.page && (this.page.setups.find((s) => s.id === this.id) || this.page.setups[0]); }
  get locked() { return !this.page || !this.page.editable; }

  async open(aircraft, id = null) {
    const n = (this.asked = (this.asked || 0) + 1);
    if (aircraft !== this.aircraft) { this.page = null; this.box.replaceChildren(h("p", { class: "hint", text: "Loading …" })); }
    this.aircraft = aircraft;
    try {
      const page = await api(`/setups/${encodeURIComponent(aircraft)}`);
      if (n !== this.asked) return;
      this.page = page;
      this.id = id || (page.setups.some((s) => s.id === this.id) ? this.id : page.flies || page.default);
      this._say("");
      this.render();
    } catch (e) { if (n === this.asked) this.box.replaceChildren(h("p", { class: "hint warn", text: e.message })); }
  }
  choose(id) { this.id = id; this._say(""); this.render(); }
  _say(text) { this.status.textContent = text; }

  // One change at a time, in the order they were made. render: the page looks different afterwards.
  _send(path, { method = "PUT", json, render = false, note = "" } = {}) {
    const { aircraft } = this;
    this._say(note);
    this.queue = (this.queue || Promise.resolve()).then(async () => {
      try {
        const page = await api(`/setups/${encodeURIComponent(aircraft)}${path}`, { method, json });
        if (aircraft !== this.aircraft) return;
        if (page.new) this.id = page.new;
        this.page = page;
        this._say("");
        if (render) this.render(); else this._refresh();
        if (this.on.changed) this.on.changed();
      } catch (e) { if (aircraft === this.aircraft) { this._refresh(); this._say(e.message); } }
    });
    return this.queue;
  }
  _put(json, render = false) { return this._send(`/${this.setup.id}`, { json, render }); }
  _value(name, value) { return this._send(`/${this.setup.id}/value`, { method: "POST", json: { name, value } }); }

  _refresh() { for (const f of this.fields) f(); if (this.on.shown) this.on.shown(this.setup); }
  frame() { for (const f of this.live) f(); }

  render() {
    const { page: p, setup: s } = this;
    this.fields = []; this.live = [];
    const top = this.box.scrollTop;
    this.box.replaceChildren(...(this.small ? [
      h("div", { class: "ct-dock-head" }, h("h2", { text: `Constants · ${s.title}` }), button("✕", () => this.on.close(), { title: "Close" })),
      this.status, ...this._state(s), this._constants(s),
    ] : [this._list(p), this.status, this._head(p, s), ...this._state(s), this._constants(s), this._table(p, s), this._channels(p, s), this._interface(p)]).filter(Boolean));
    this.box.scrollTop = top;
    if (this.on.shown) this.on.shown(s);
  }

  // ---------------------------------------------------------------------------- the list
  _list(p) {
    const add = (kind) => {
      if (kind === "code" || kind === "diagram") { this.choosing = this.choosing === kind ? null : kind; return this.render(); }
      return this._send("", { method: "POST", json: { title: KINDS[kind][0], kind }, render: true });
    };
    const file = (f) => h("button", { type: "button", class: "ct-design", onclick: () => { this.choosing = null; this._send("", { method: "POST", json: { title: f.name.replace(/\.\w+$/, ""), kind: "code", controller: f.id }, render: true, note: "Loading and compiling …" }); } },
      h("b", { text: `${f.name} · ${LANGUAGES[f.kind]}` }), h("small", { text: f.text }));
    return section(null,
      h("p", { class: "hint", text: "Who turns the sticks into movements of this aircraft. In flight you change between them in the bar at the top, or with a switch of the transmitter." }),
      h("div", { class: "ed-list" }, ...p.setups.map((s) => h("div", { class: `ed-item part${s.id === this.setup.id ? " active" : ""}`, onclick: () => this.choose(s.id) },
        h("b", { text: s.title }), h("span", { text: [KINDS[s.kind][0], s.id === p.default && "default", this._mark(s)].filter(Boolean).join(" · ") })))),
      h("div", { class: "ed-adds" }, ...Object.entries(KINDS).map(([k, [name, text]]) => button(`+ ${name}`, () => add(k), { title: text, disabled: this.locked }))),
      this.choosing === "diagram" ? h("div", { class: "su-files" }, ...[{ id: "new", title: "New one", text: "It starts as the built-in controller. Change it on the canvas." }, ...p.diagrams.map((d) => ({ ...d, text: d.own ? "Yours. All setups with it share one file." : "Example" }))].map((d) => h("button", { type: "button", class: "ct-design", onclick: () => { this.choosing = null; this._send("", { method: "POST", json: { title: d.id === "new" ? "My diagram" : d.title, diagram: d.id }, render: true, note: "Loading and compiling …" }); } }, h("b", { text: d.title }), h("small", { text: d.text })))) : null,
      this.choosing === "code" ? h("div", { class: "su-files" }, h("p", { class: "hint", text: `Files in ${p.folder}. Write them in VS Code or PyCharm. They run with all your rights on the simulator's computer: read code from others before you choose it.` }),
        ...[[true, "Yours"], [false, "Examples"]].flatMap(([own, title]) => { const l = p.files.filter((f) => f.own === own); return l.length ? [h("h4", { text: title }), ...l.map(file)] : []; })) : null);
  }

  // The canvas. Afterwards the setup may have another diagram and other constants.
  _canvas(s) { openDiagram(this.aircraft, s.id, () => { this.marks = null; if (this.aircraft) this.open(this.aircraft, s.id); if (this.on.changed) this.on.changed(); }); }
  // "differentiable" or not. The simulator tries it out, one setup after the other.
  _mark(s) {
    const { aircraft } = this;
    if (this.locked || this.page.problem) return "";
    if (!this.marks || this.marks.aircraft !== aircraft) {
      const marks = (this.marks = { aircraft });
      (async () => {
        for (const { id } of this.page.setups) {
          try { marks[id] = await api(`/diagrams/${encodeURIComponent(aircraft)}/${id}/gradients`, { method: "POST", json: {} }); } catch { marks[id] = { yes: null }; }
          if (this.marks !== marks) return;
          if (this.box.isConnected && !this.box.contains(document.activeElement)) this.render();
        }
      })();
    }
    const m = this.marks[s.id];
    return !m || m.yes === null ? "" : m.yes ? "differentiable" : "not differentiable";
  }

  // ------------------------------------------------------------------------ one of them
  _head(p, s) {
    const name = h("input", { type: "text", maxLength: 60, value: s.title, disabled: this.locked });
    name.addEventListener("change", () => { if (name.value.trim()) this._put({ title: name.value.trim() }, true); else name.value = s.title; });
    const only = p.setups.length < 2, erase = button("Delete", () => {
      if (erase.dataset.sure) return this._send(`/${s.id}`, { method: "DELETE", render: true });
      erase.dataset.sure = "1"; erase.textContent = "Delete for good?";
      setTimeout(() => { delete erase.dataset.sure; erase.textContent = "Delete"; }, 4000);
    }, { class: "ed-button danger", disabled: this.locked || only, title: only ? "An aircraft needs at least one" : "" });
    const files = p.files.map((f) => [f.id, `${f.name} (${f.own ? LANGUAGES[f.kind] : "example"})`]);
    if (s.kind === "code" && !p.files.some((f) => f.id === s.controller)) files.unshift([s.controller, `${fileName(s.controller)} (gone)`]);
    return section(s.title, line("Name", name), h("p", { class: "hint", text: KINDS[s.kind][1] }),
      h("div", { class: "btnrow" }, button("Open the diagram", () => this._canvas(s), { class: "ed-button go", title: "Blocks and lines: see how it works, and change it" })),
      s.kind === "code" ? line("File", picker(files, s.controller, (v) => this._send(`/${s.id}`, { json: { controller: v }, render: true, note: "Loading and compiling …" }), { disabled: this.locked })) : null,
      (s.kind === "stabilised" || s.kind === "diagram" && s.table_used === "surfaces") && p.hovers ? line("Starts from", picker([["", "Standard values"], ...p.designs.map((d) => [d.name, d.title])], s.controller, (v) => this._put({ controller: v }, true), { disabled: this.locked }), "Values that several aircraft share. Below you change them for this aircraft only") : null,
      s.kind === "stabilised" || s.kind === "diagram" && s.table_used === "surfaces" ? line("Flies in", picker([["", "as the values say"], ...MODES[p.hovers ? "acro" : "manual"]].slice(p.hovers ? 0 : 1), s.mode || (p.hovers ? "" : "switch"), (v) => this._put({ mode: v || null }, true), { disabled: this.locked })) : null,
      h("div", { class: "btnrow" },
        s.id === p.default ? null : button("Use as default", () => this._send(`/${s.id}/default`, { method: "POST", json: {}, render: true }), { disabled: this.locked }),
        button("Copy", () => this._send("", { method: "POST", json: { from: s.id }, render: true }), { disabled: this.locked }), erase,
        s.kind === "stabilised" && p.hovers && this.on.designer ? button("Designer with curves", () => this.on.designer(this.aircraft, s.id), { disabled: !!p.problem, title: p.problem || "What the hover values do, as step responses" }) : null));
  }
  // What the file says about itself, and what went wrong.
  _state(s) {
    if (s.kind !== "code" && s.kind !== "diagram") return [];
    if (this.small) return [h("div", { class: "btnrow" }, button("Open the diagram", () => this._canvas(s))), ...this._report(s)];
    return this._report(s);
  }
  _report(s) {
    const a = s.about, out = [];
    if (!this.small) {
      const file = this.page.files.find((f) => f.id === s.controller);
      out.push(h("div", { class: "btnrow" }, button("Load again", () => this._send(`/${s.id}/reload`, { method: "POST", json: {}, render: true, note: "Loading and compiling …" }), { disabled: this.locked, title: "After a change of the file. A reset does it as well" }),
        file && !file.own ? button("Copy to your files", async () => {
          try { const { id } = await api("/code/copy", { method: "POST", json: { id: s.controller } }); await this._send(`/${s.id}`, { json: { controller: id }, render: true, note: "Loading …" }); } catch (e) { this._say(e.message); }
        }, { disabled: this.locked, title: "Examples can't be changed: change your copy" }) : null));
    }
    if (!a) return out;
    if (a.error) out.push(h("p", { class: "hint warn", text: "It doesn't fly:" }), h("pre", { class: "code-text", text: a.error }));
    if (a.level) out.push(h("p", { class: "hint", text: `Commands ${LEVELS[a.level]}, ${a.rates.map((r, i) => (Math.abs(r - a.wanted[i]) > 0.5 ? `${r.toFixed(0)} Hz (asked for ${a.wanted[i]})` : `${r.toFixed(0)} Hz`)).join(", ")}.` }));
    if (a.notes) out.push(h("h4", { text: "Compiler" }), h("pre", { class: "code-text", text: a.notes }));
    if (a.log) out.push(h("h4", { text: "Printed" }), h("pre", { class: "code-text", text: a.log }));
    return out;
  }

  // --------------------------------------------------------------------------- constants
  _constants(s) {
    if (s.kind === "direct") return this.small ? h("p", { class: "hint", text: "A direct setup has no constants: the sticks move the outputs." }) : null;
    const now = (name) => this.setup.constants.find((c) => c.name === name) || { now: 0, value: 0 };
    const input = (c, label) => {
      const [e, put] = field(() => now(c.name).now, (v) => this._value(c.name, v), { low: c.low, high: c.high, clear: true, disabled: this.locked, "aria-label": label, title: `${show(c.low)} to ${show(c.high)}. The controller's own value: ${show(c.value)}. Empty the field to go back to it.` });
      this.fields.push(() => { put(); e.classList.toggle("own", !same(now(c.name).now, now(c.name).value)); });
      return e;
    };
    const parts = [], done = new Set();
    let group = null;
    for (const c of s.constants) {
      if (done.has(c.name)) continue;
      if (c.group !== group) { group = c.group; if (group) parts.push(h("h4", { text: group })); }
      const three = c.name.match(/^(.*)_roll$/) && ["roll", "pitch", "yaw"].map((a) => s.constants.find((x) => x.name === c.name.replace(/roll$/, a)));
      if (three && three.every(Boolean) && c.group === "Hover") {
        if (c.name === "p_roll") parts.push(h("div", { class: "su-three head" }, h("span"), ...["Roll", "Pitch", "Yaw"].map((t) => h("small", { text: t })), h("small")));
        const title = c.title.replace(/, roll$/, "");
        parts.push(h("div", { class: "su-three" }, h("span", { text: title }), ...three.map((x) => { done.add(x.name); return input(x, x.title); }), h("small", { text: c.unit })));
      } else parts.push(h("label", { class: "ed-row" }, h("span", { text: c.title }), input(c, c.title), h("small", { text: c.unit })));
    }
    if (!parts.length) return s.about && s.about.error ? null : h("p", { class: "hint", text: s.kind === "diagram" ? "The diagram has no constants." : s.kind === "code" ? "The file declares no constants. In the code: gain = param(\"gain\", 1.0, low=0, high=5)." : this.page.problem });
    for (const f of this.fields) f();
    return section("Constants", h("p", { class: "hint", text: "For this aircraft only. A change flies at once. Bold: different from the controller's own value." }), ...parts);
  }

  // ------------------------------------------------------------------------------- table
  _named(f) { return (this.setup.names || {})[f] || (FUNCTIONS[f] || ["", f])[1]; }
  _table(p, s) {
    if (!s.table_used) return null;
    const surfaces = s.table_used === "surfaces", rows = p.outputs.filter((o) => !surfaces || o.kind === "surface");
    if (!rows.length) return null;
    const own = (o, f) => ((this.setup.table || {})[o.id] || {})[f], usual = (o, f) => (this.page.table[o.id] || {})[f] || 0;
    const used = (f) => ALWAYS.includes(f) || rows.some((o) => own(o, f) !== undefined || usual(o, f)) || (this.more || []).includes(f);
    const columns = p.functions.filter((f) => used(f) && !(surfaces && f === "throttle" && !rows.some((o) => usual(o, f) || own(o, f)))), others = p.functions.filter((f) => !columns.includes(f));
    const cell = (o, f) => {
      const most = o.kind === "motor" ? 1 : 180;
      const [e, put] = field(() => { const v = own(o, f) ?? usual(o, f); return v || own(o, f) !== undefined ? v : null; }, (v) => {
        const table = JSON.parse(JSON.stringify(this.setup.table || {})), row = (table[o.id] ||= {});
        if (v === null || same(v, usual(o, f))) delete row[f]; else row[f] = v;
        if (!Object.keys(row).length) delete table[o.id];
        this._put({ table });
      }, { low: -most, high: most, clear: true, placeholder: "·", disabled: this.locked, "aria-label": `${o.title}, ${this._named(f)}`, title: `${o.title} at full ${this._named(f).toLowerCase()}. From the aircraft's parts: ${show(usual(o, f))}` });
      this.fields.push(() => { put(); e.classList.toggle("own", own(o, f) !== undefined); });
      return h("td", {}, e);
    };
    const grid = h("table", { class: "su-table" }, h("tr", {}, h("th"), ...columns.map((f) => h("th", { text: this._named(f) })), h("th")),
      ...rows.map((o) => h("tr", {}, h("th", { text: o.title, title: o.name }), ...columns.map((f) => cell(o, f)), h("td", {}, h("small", { text: o.unit || "0..1" })))));
    for (const f of this.fields) f();
    return section("Sticks to outputs",
      h("p", { class: "hint", text: `${surfaces ? "The controller moves the surfaces as if it held the sticks. " : ""}How far each output goes at full stick: degrees for surfaces and tilts, a share for motors. A minus turns the direction around. Bold: yours; empty the field to go back.` }),
      h("div", { class: "su-scroll" }, grid),
      others.length ? picker([["", "+ another function …"], ...others.map((f) => [f, this._named(f)])], "", (f) => { this.more = [...(this.more || []), f]; this.render(); }, { disabled: this.locked }) : null);
  }

  // ------------------------------------------------------------------------- transmitter
  _channels(p, s) {
    const { input } = this, rows = [], set = (f, m) => { const channels = { ...this.setup.channels }; if (m) channels[f] = m; else delete channels[f]; return this._put({ channels }); };
    for (const [f, [group]] of Object.entries(FUNCTIONS)) {
      if (group === "shortcuts" || (f === "transition" && !(p.hovers && p.glides) && s.kind !== "direct") || (f === "code" && s.kind !== "code" && s.kind !== "diagram")) continue;
      const free = group === "free", own = () => this.setup.channels[f], bar = h("i", {});
      const title = free ? h("input", { type: "text", maxLength: 30, placeholder: this._named(f), value: (s.names || {})[f] || "", list: "aux-names", disabled: this.locked, "aria-label": `Name of ${FUNCTIONS[f][1]}`, onchange: () => { const names = { ...this.setup.names }; if (title.value.trim()) names[f] = title.value.trim(); else delete names[f]; this._put({ names }, true); } }) : h("span", { text: FUNCTIONS[f][1] });
      const select = h("select", { disabled: this.locked, "aria-label": `Channel of ${this._named(f)}` }), reverse = h("input", { type: "checkbox", disabled: this.locked, "aria-label": "Reverse" });
      const usual = () => input.profile.map[f], route = () => own() || usual();
      select.addEventListener("change", () => { set(f, select.value === "all" ? null : { axis: +select.value, invert: route().invert }); select.blur(); });
      reverse.addEventListener("change", () => { set(f, { axis: route().axis, invert: reverse.checked }); reverse.blur(); });
      const detect = button("Detect", () => { const again = input.learning && input.learning.name === f; input.learning = null; if (!again && input.pad) input.learn(f, () => {}, (m) => set(f, m)); }, { title: FUNCTIONS[f][2] });
      let shown = "";
      const put = () => {
        const n = Math.max(input.raw.length, 8), m = route(), now = JSON.stringify([n, m, usual(), !!own(), !!input.pad]);
        const learning = !!input.learning && input.learning.name === f;
        detect.textContent = learning ? "Cancel" : "Detect"; detect.disabled = this.locked || !input.pad;
        if (learning) this._say(FUNCTIONS[f][2]); else if (this.status.textContent === FUNCTIONS[f][2]) this._say("");
        const v = input.fn(f, m), stick = ["roll", "pitch", "yaw"].includes(f);
        bar.style.width = `${v === null ? 0 : 100 * (f === "throttle" ? v : (v + 1) / 2)}%`; bar.parentElement && bar.parentElement.classList.toggle("mid", stick);
        if (now === shown || document.activeElement === select) return;
        shown = now;
        select.replaceChildren(h("option", { value: "all", text: `usual: ${input.channelName(usual().axis).toLowerCase().replace("channel", "ch.")}` }), h("option", { value: "-1", text: "not used" }), ...Array.from({ length: Math.max(n, m.axis + 1) }, (_, i) => h("option", { value: String(i), text: input.channelName(i) })));
        select.value = own() ? String(m.axis) : "all";
        select.classList.toggle("own", !!own());
        reverse.checked = m.invert;
      };
      rows.push(h("div", { class: "su-chan" }, title, select, detect, h("label", { class: "chk", title: "Reverse" }, reverse, " Rev."), h("div", { class: "su-bar" }, bar)));
      this.live.push(put);
    }
    return section("Transmitter channels", h("p", { class: "hint", text: "For this setup only. “Usual” is what you chose for all aircraft under Controls. The free ones are there for your code (rc.aux) and for extra outputs in the table: give them a name." }),
      h("datalist", { id: "aux-names" }, ...p.aux_names.map((n) => h("option", { value: n }))), ...rows);
  }

  // What the aircraft offers to a controller.
  _interface(p) {
    const row = (...cells) => h("tr", {}, ...cells.map((c) => h("td", { text: c })));
    return section(null, h("details", { open: !!this.unfolded, ontoggle: (e) => { this.unfolded = e.target.open; } }, h("summary", { text: "What this aircraft publishes and accepts" }),
      h("p", { class: "hint", text: "The names your code uses. The guide “Writing controllers” explains them." }),
      h("h4", { text: "Publishes" }), h("table", { class: "su-names" }, ...p.channels.map((c) => row(c.name, c.unit, c.text))),
      h("h4", { text: "Accepts" }), h("table", { class: "su-names" }, ...p.outputs.map((o) => row(o.name, o.unit ? `${show(o.low)}..${show(o.high)}${o.unit}` : "0..1", o.title)))));
  }
}

const SPAN = 6; // [s] shown
const COLORS = ["#4ea1ff", "#ffb02e", "#5fd38d", "#ff6b6b", "#c792ea", "#7fdbca"];
// The state of the code as a mark, and the last seconds of its /debug values as curves.
export class CodeWatch {
  constructor() { this.canvas = document.getElementById("code-watch"); this.clear(); }
  clear() { this.data = []; }
  update(f) {
    const c = f.code, pill = document.getElementById("st-code");
    pill.classList.toggle("hidden", !c);
    const names = c ? Object.keys(c.debug) : [];
    this.canvas.classList.toggle("hidden", !names.length);
    if (!c) return;
    pill.textContent = c.state === "on" ? `${fileName(c.id)} flies · ${Math.round(100 * c.load)} % of the time` : c.state === "failed" ? `${fileName(c.id)} failed · you fly` : f.t === 0 ? `${fileName(c.id)} is ready` : "you fly";
    pill.className = `pill${c.state === "failed" ? " bad" : c.state === "on" ? " good" : ""}`;
    pill.title = c.msg || "";
    if (!names.length) return;
    const last = this.data[this.data.length - 1];
    if (last && f.t < last[0]) this.clear();
    if (!last || f.t > last[0]) this.data.push([f.t, ...names.map((n) => c.debug[n])]);
    while (this.data.length && this.data[0][0] < f.t - SPAN) this.data.shift();
    this._draw(names, f.t);
  }
  _draw(names, t) {
    const cv = this.canvas, dpr = Math.min(devicePixelRatio, 2), w = 260, row = 44, h = row * names.length;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    }
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.font = "11px system-ui, sans-serif";
    names.forEach((name, i) => {
      const y0 = row * i, v = this.data.map((d) => d[i + 1]), low = Math.min(...v), high = Math.max(...v), range = high - low || 1;
      g.strokeStyle = COLORS[i % COLORS.length]; g.lineWidth = 1.5;
      g.beginPath();
      this.data.forEach((d, k) => g.lineTo(w - ((t - d[0]) / SPAN) * w, y0 + row - 4 - ((v[k] - low) / range) * (row - 20)));
      g.stroke();
      g.fillStyle = "#e6e9ef";
      g.fillText(`${name}  ${v.length ? v[v.length - 1].toPrecision(3) : ""}`, 4, y0 + 12);
      g.fillStyle = "#8b95a7"; g.textAlign = "right";
      g.fillText(`${low.toPrecision(2)} … ${high.toPrecision(2)}`, w - 4, y0 + 12);
      g.textAlign = "left";
    });
  }
}
