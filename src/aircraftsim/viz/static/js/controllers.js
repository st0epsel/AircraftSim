// Designer for the hover controller: values on the right, what they do on an aircraft in the
// middle. It edits one control setup of that aircraft, or values that several aircraft share.
// Concept: docs/concepts/rotors-and-propellers.md, section 6.
import { api } from "./api.js";
import { COLORS, legend, lineChart, table } from "./editor/chart.js";
import { Form, button, h, section } from "./editor/forms.js";

const $ = (id) => document.getElementById(id);
const copy = (x) => JSON.parse(JSON.stringify(x));
const AXES = ["roll", "pitch", "yaw"];
const MODES = [["switch", "Acro and Angle, switchable"], ["acro", "Acro only"], ["angle", "Angle only"]];
const VALUES = [
  ["p", "P", 1, 2000, "1/s", "How hard a rate error is corrected. More is quicker, too much rings."],
  ["i", "I", 1, 20000, "1/s²", "Removes a lasting error, for example from an off-centre battery."],
  ["d", "D", 3, 20, "", "Brakes a fast rotation. Allows more P, but amplifies noise on a real quad."],
];

export class Controllers {
  // actions: close(), fly(aircraft), changed() after a setup was changed
  constructor(actions) {
    this.actions = actions;
    this.doc = null;
    this.list = []; this.quads = [];
    this.size = "small"; this.compare = "last"; this.quick = 0.5;
    $("ct-back").addEventListener("click", () => this.close());
    $("ct-new").addEventListener("click", () => this.copyDesign());
    $("ct-undo").addEventListener("click", () => this.undo());
    $("ct-redo").addEventListener("click", () => this.redo());
    $("ct-quad").addEventListener("change", (e) => { e.target.blur(); this._try(() => this.on(e.target.value)); });
    $("ct-compare").addEventListener("change", (e) => { this.compare = e.target.value; e.target.blur(); this.analyse(); });
    for (const b of document.querySelectorAll("#ct-size button")) b.addEventListener("click", () => { this.size = b.dataset.size; this.draw(); });
    addEventListener("keydown", (e) => {
      const key = e.key.toLowerCase(), field = document.activeElement;
      if (!this.visible() || document.querySelector("dialog[open]")) return;
      if ((e.ctrlKey || e.metaKey) && (key === "z" || key === "y") && !(field.tagName === "INPUT" && field.type === "text")) {
        e.preventDefault(); field.blur();
        if (key === "y" || e.shiftKey) this.redo(); else this.undo();
      } else if (key === "enter" && $("ct-panel").contains(field) && field.tagName === "INPUT") field.blur(); // back to flying
    });
    addEventListener("beforeunload", () => { if (this.timer) this.save(true); });
  }
  visible() { return !!this.doc && $("ct-panel").offsetParent !== null; }
  get own() { return !!this.setup; } // a control setup of the aircraft, not shared values

  // ------------------------------------------------------------------------- open and close
  // quads: aircraft that hover, as {name, title}. quad: the one it is shown on. setup: id of the
  // setup of this aircraft that is edited; else its first stabilised one
  async open(quads, quad, setup = null) {
    this.quads = quads; this.quad = quad;
    if (!quad) throw new Error("there is no aircraft that can hover");
    await this.load();
    const first = this.setups.find((s) => s.id === setup) || this.setups[0];
    if (first) this.edits(first); else this.select(this.list[0].name);
  }
  async load() {
    const [a, p] = await Promise.all([api("/controllers"), api(`/setups/${encodeURIComponent(this.quad)}`)]);
    this.list = a.controllers; this.readonly = !a.editable;
    this.setups = p.setups.filter((s) => s.kind === "stabilised" && s.design);
  }
  async close() { await this.flush(); this.actions.close(); }
  // Another aircraft: its own setup, or the same shared values on it.
  async on(quad) {
    await this.flush();
    this.quad = quad;
    await this.load();
    if (this.own && this.setups.length) return this.edits(this.setups[0]);
    if (this.own) return this.select(this.list[0].name);
    this.render(); this.analyse(true);
  }

  edits(s) { this._begin(s.design, s); }
  select(name) { const d = this.list.find((x) => x.name === name && !x.damaged) || this.list[0]; this._begin(d, null); }
  _begin(d, setup) {
    if (this.timer) this.save();
    this.setup = setup;
    this.builtIn = !setup && !!d.built_in;
    this.doc = copy(d); delete this.doc.built_in; delete this.doc.used_by;
    this.opened = copy(this.doc);
    this.past = []; this.future = []; this.lastKey = null; this.result = this.before = null;
    this.status("");
    this.render();
    this.analyse(true);
  }
  get locked() { return this.readonly || this.builtIn; }

  // ------------------------------------------------------------------------------ changes
  edit(key, fn, { render = false } = {}) {
    if (this.locked) return;
    const now = performance.now();
    if (key !== this.lastKey || now - this.lastEdit > 1500) this.past.push(copy(this.doc));
    this.future = [];
    this.lastKey = key; this.lastEdit = now;
    fn(this.doc);
    this._after(render);
  }
  undo() { this._step(this.past, this.future); }
  redo() { this._step(this.future, this.past); }
  _step(from, to) {
    if (!from.length || this.locked) return;
    to.push(this.doc);
    this.doc = from.pop();
    this.lastKey = null;
    this._after(true);
  }
  _after(render) {
    if (this.doc.linked) for (const k of ["p", "i", "d", "rate_center", "rate_max"]) this.doc[k][1] = this.doc[k][0];
    if (render) this.render(); else this.form.refresh();
    this._buttons();
    this.status("Saving …");
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.save(), 250);
    clearTimeout(this.waiting);
    this.waiting = setTimeout(() => this.analyse(), 120);
  }
  async save(last = false) {
    clearTimeout(this.timer);
    this.timer = null;
    const doc = copy(this.doc), { setup } = this, [path, json] = setup ? [`/setups/${encodeURIComponent(this.quad)}/${setup.id}/design`, { design: doc }] : [`/controllers/${doc.name}`, doc];
    if (last) return void fetch(`/api${path}`, { method: "PUT", keepalive: true, headers: { "X-AircraftSim": "1", "Content-Type": "application/json" }, body: JSON.stringify(json) });
    const n = (this.saving = (this.saving || 0) + 1);
    try {
      await api(path, { method: "PUT", json });
      const row = setup ? null : this.list.find((x) => x.name === doc.name);
      if (row) Object.assign(row, doc);
      if (setup) setup.design = doc;
      if (n === this.saving) { this.status("Saved"); this._rows(); }
    } catch (e) { if (n === this.saving) this.status(`Not saved: ${e.message}`, true); }
  }
  async flush() { if (this.timer) await this.save(); }

  async _try(fn) { try { await fn(); } catch (e) { this.status(e.message, true); } }
  // The values shown become shared values with a name of their own.
  copyDesign() {
    return this._try(async () => {
      await this.flush();
      const title = this.builtIn ? "My values" : this.own ? `${this._title(this.quad)}: ${this.setup.title}`.slice(0, 80) : `${this.doc.title} (copy)`;
      const d = await api("/controllers", { method: "POST", json: { title, design: this.doc } });
      await this.load();
      this.select(d.name);
      const field = document.querySelector("#ct-panel input[type=text]");
      if (field) { field.focus(); field.select(); }
    });
  }
  _title(name) { return ((this.quads.find((q) => q.name === name) || {}).title || name).replace(/\s*\(.*$/, ""); }
  remove() {
    return this._try(async () => {
      clearTimeout(this.timer); this.timer = null;
      await api(`/controllers/${this.doc.name}`, { method: "DELETE" });
      await this.load();
      if (this.setups.length) this.edits(this.setups[0]); else this.select(this.list[0].name);
    });
  }
  use(fly = false) {
    return this._try(async () => {
      await this.flush();
      if (!this.own) { // shared values: its first stabilised setup starts from them
        const s = this.setups[0], path = `/setups/${encodeURIComponent(this.quad)}`;
        if (!s) throw new Error("this aircraft has no stabilised setup");
        await api(`${path}/${s.id}`, { method: "PUT", json: { controller: this.doc.name } });
        await api(`${path}/${s.id}/design`, { method: "PUT", json: { design: this.doc } });
        this.actions.changed();
        await this.load();
        this.edits(this.setups.find((x) => x.id === s.id));
      }
      if (fly) this.actions.fly(this.quad);
    });
  }
  suggest() {
    return this._try(async () => {
      const d = await api("/controllers/suggest", { method: "POST", json: { aircraft: this.quad, design: this.doc, quickness: this.quick } });
      this.edit("suggest", (doc) => { for (const k of ["p", "i", "d", "level"]) doc[k] = d[k]; }, { render: true });
      this.lastKey = null;
    });
  }

  // ----------------------------------------------------------------------------- analysis
  _reference() {
    if (this.compare === "last") return this.past[this.past.length - 1] || null;
    if (this.compare === "opened") return this.past.length ? this.opened : null;
    if (this.compare === "none") return null;
    return this.list.find((x) => x.name === this.compare) || null;
  }
  // One request at a time; changes that arrive meanwhile are computed together afterwards.
  async analyse(slow = false) {
    if (this.busy) { this.again = true; return; }
    this.busy = true;
    if (slow) $("ct-stage").classList.add("busy");
    do {
      this.again = false;
      const doc = this.doc, quad = this.quad, ref = this._reference();
      const run = (d) => { const design = copy(d); delete design.built_in; delete design.used_by; return api("/controllers/analyse", { method: "POST", json: { aircraft: quad, design } }); };
      try {
        const key = JSON.stringify([quad, ref]);
        const [now, before] = await Promise.all([run(doc), !ref ? null : key === this.refKey ? this.before : run(ref)]);
        this.result = now; this.before = before; this.refKey = key; this.failed = null;
      } catch (e) { this.failed = e.message; }
    } while (this.again);
    this.busy = false;
    $("ct-stage").classList.remove("busy");
    this.draw();
  }

  // --------------------------------------------------------------------------------- page
  status(text, bad = false) { for (const e of document.querySelectorAll(".ct-status")) { e.textContent = text; e.classList.toggle("bad", bad); } }
  _buttons() { $("ct-undo").disabled = !this.past.length; $("ct-redo").disabled = !this.future.length; }
  _rows() {
    const mine = this.setups.map((s) => h("button", { type: "button", class: `ct-design${this.own && s.id === this.setup.id ? " active" : ""}`, onclick: () => this.edits(s) }, h("b", { text: s.title }), h("small", { text: "control setup of this aircraft" })));
    $("ct-list").replaceChildren(h("h3", { text: this._title(this.quad) }), ...mine, h("h3", { text: "Shared values" }), ...this.list.map((d) => h("button", { type: "button", class: `ct-design${!this.own && d.name === this.doc.name ? " active" : ""}`, disabled: !!d.damaged, title: d.damaged ? `The file can't be read: ${d.damaged}` : "", onclick: () => this.select(d.name) },
      h("b", { text: !this.own && d.name === this.doc.name ? this.doc.title : d.title }), h("small", { text: d.damaged ? "damaged file" : d.used_by.length ? `used by ${d.used_by.length === 1 ? d.used_by[0].replace(/\s*\(.*$/, "") : `${d.used_by.length} aircraft`}` : d.built_in ? "template" : "not in use" }))));
    const fill = (sel, options, value) => { sel.replaceChildren(...options.map(([v, text]) => h("option", { value: v, text }))); sel.value = value; };
    fill($("ct-quad"), this.quads.map((q) => [q.name, q.title]), this.quad);
    if (!["last", "opened", "none"].includes(this.compare) && ((!this.own && this.compare === this.doc.name) || !this.list.some((d) => d.name === this.compare))) this.compare = "last";
    fill($("ct-compare"), [["last", "before the last change"], ["opened", "as it was opened"], ...this.list.filter((d) => (this.own || d.name !== this.doc.name) && !d.damaged).map((d) => [d.name, d.title]), ["none", "nothing"]], this.compare);
  }

  render() {
    if (!this.doc) return;
    this._rows();
    this._buttons();
    const f = (this.form = new Form((...a) => this.edit(...a), this.locked)), panel = $("ct-panel"), top = panel.scrollTop;
    const cell = (key, k, scale, dig, max, min = 0) => f.number({ label: AXES[k], key: `${key} ${k}`, digits: dig, min, max, scale, get: () => this.doc[key][k], set: (v, d) => { d[key][k] = v; } });
    const axes = this.doc.linked ? [0, 2] : [0, 1, 2];
    const grid = (rows) => h("div", { class: `ct-grid n${axes.length}` }, h("span"), ...axes.map((k) => h("b", { text: this.doc.linked && k === 0 ? "Roll and pitch" : ["Roll", "Pitch", "Yaw"][k] })), h("span"),
      ...rows.flatMap(([key, label, dig, max, unit, hint, min]) => [h("span", { text: label, title: hint }), ...axes.map((k) => cell(key, k, 1, dig, max, min)), h("small", { text: unit })]));

    const quick = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: this.quick, disabled: this.locked, title: "From gentle to quick" });
    quick.addEventListener("input", () => { this.quick = +quick.value; });
    const erase = button("Delete", () => { if (erase.dataset.sure) return this.remove(); erase.dataset.sure = "1"; erase.textContent = "Delete for good?"; setTimeout(() => { delete erase.dataset.sure; erase.textContent = "Delete"; }, 4000); }, { class: "ed-button danger" });

    panel.replaceChildren(...[
      section(null,
        this.own ? h("h3", { text: `${this._title(this.quad)}: ${this.setup.title}` }) : this.builtIn ? h("h3", { text: this.doc.title }) : f.text({ label: "Name", key: "title", get: () => this.doc.title, set: (v, d) => { d.title = v; } }),
        this.own ? h("p", { class: "hint", text: "These values belong to this aircraft's control setup. Others don't change with them." }) : null,
        this.builtIn && !this.readonly ? h("p", { class: "hint", text: "Built-in values can't be changed. Make a copy and change that." }) : null,
        this.readonly ? h("p", { class: "hint", text: "View only: start “aircraftsim fly” to change designs." }) : null,
        this.builtIn && !this.readonly ? button("Copy and change", () => this.copyDesign(), { class: "ed-button go" }) : null,
        h("div", { class: "btnrow" },
          this.own ? null : button(`Use for ${this._title(this.quad)}`, () => this.use(), { disabled: this.readonly || !this.setups.length, title: "Its stabilised setup starts from these values then" }),
          button("▶ Fly", () => this.use(true), { disabled: this.readonly }))),
      section("Rate controller", grid(VALUES.map(([k, label, dig, max, unit, hint]) => [k, label, dig, max, unit, hint])),
        f.check({ label: "Same values for roll and pitch", key: "linked", get: () => this.doc.linked, set: (v, d) => { d.linked = v; setTimeout(() => this.render()); } })),
      section("Suggest values", h("p", { class: "hint", text: "P, I, D and the angle strength from the motor delay of the aircraft shown, with 60° of phase margin. Nothing changes until you press the button." }),
        h("div", { class: "ct-quick" }, h("span", { text: "gentle" }), quick, h("span", { text: "quick" }), button("Suggest", () => this.suggest(), { disabled: this.locked }))),
      section("Angle mode",
        f.number({ label: "Angle strength", unit: "1/s", key: "level", digits: 1, min: 0, max: 100, hint: "How quickly a tilt error is corrected", get: () => this.doc.level, set: (v, d) => { d.level = v; } }),
        f.number({ label: "Largest tilt", unit: "°", key: "tilt", digits: 0, min: 1, max: 85, get: () => this.doc.tilt, set: (v, d) => { d.tilt = v; } })),
      section("Stick rates", grid([
        ["rate_center", "Centre", 0, 3000, "°/s", "Rotation per full stick, as felt around the centre", 1],
        ["rate_max", "Full stick", 0, 3000, "°/s", "Rotation at full stick", 1]])),
      section("Mode", f.select({ label: "Flies in", key: "mode", options: MODES, get: () => this.doc.mode, set: (v, d) => { d.mode = v; } }),
        f.number({ label: "Low-pass of D", unit: "ms", key: "d_tau", digits: 1, min: 1, max: 100, scale: 1000, hint: "Smooths the measured rate before D", get: () => this.doc.d_tau, set: (v, d) => { d.d_tau = v; } })),
      this.builtIn || this.own ? null : section(null, h("div", { class: "btnrow" }, erase)),
    ].filter(Boolean));
    panel.scrollTop = top;
    this.draw();
  }

  // Numbers, warnings and curves.
  draw() {
    const box = $("ct-charts"), r = this.result, old = this.before;
    for (const b of document.querySelectorAll("#ct-size button")) b.classList.toggle("active", b.dataset.size === this.size);
    if (this.failed) { box.replaceChildren(h("p", { class: "note bad", text: this.failed })); return; }
    if (!r) return;
    const cols = [...(this.doc.linked ? ["roll"] : ["roll", "pitch"]), "yaw", "tilt"];
    const name = (k) => ({ roll: this.doc.linked ? "Roll and pitch" : "Roll", pitch: "Pitch", yaw: "Yaw", tilt: "Angle mode" })[k];
    const both = (label, hint, get, n, unit = "") => h("tr", {}, h("th", { text: label, title: hint }), ...cols.map((k) => {
      const a = get(r, k), b = old && get(old, k), show = (v) => (v === undefined ? "" : v === null ? "–" : `${v.toFixed(n)}${unit}`);
      return h("td", {}, h("b", { text: show(a) }), old && show(b) !== show(a) ? h("small", { text: `was ${show(b)}` }) : null);
    }));
    const resp = (q, k) => q.responses[this.size][k], loop = (q, k) => q.loops[k] || {};
    const figures = h("table", { class: "ct-figures" }, h("tr", {}, h("th"), ...cols.map((k) => h("th", { text: name(k) }))),
      both("Rise time", "From 10 to 90 % of the step", (q, k) => resp(q, k).rise && 1000 * resp(q, k).rise, 0, " ms"),
      both("Overshoot", "How far it swings past the goal", (q, k) => resp(q, k).overshoot, 0, " %"),
      both("Phase margin", "About 60° settles without swinging, below 35° it rings", (q, k) => loop(q, k).phase, 0, "°"),
      both("Gain margin", "P, I and D could all be raised by this factor before it oscillates", (q, k) => loop(q, k).gain, 1, "×"),
      both("Damping", "Of the least damped oscillation: 1 doesn't swing, 0 never stops", (q, k) => (k === "tilt" ? q.closed.angle.damping : k === "roll" ? q.closed.acro.damping : undefined), 2),
      both("Motor at its limit", "For how long a motor has nothing left during the step", (q, k) => 1000 * resp(q, k).at_limit, 0, " ms"));
    const curves = (k) => {
      const a = resp(r, k), b = old && resp(old, k), deg = k === "tilt" ? "Tilt [°]" : `${name(k)} rate [°/s]`;
      const pct = (x) => x.map((v) => 100 * v), now = { name: "now", color: COLORS.now }, was = { name: "before", color: COLORS.before, faint: true };
      const same = b && b.goal === a.goal;
      return h("div", {},
        lineChart({ title: deg, xLabel: "Time [s]", digits: 1, zero: true, height: 190, limits: [{ y: a.goal, name: "goal" }], series: [...(same ? [{ ...was, x: b.t, y: b.y }] : []), { ...now, x: a.t, y: a.y }] }),
        lineChart({ title: "Strongest and weakest motor [%]", xLabel: "Time [s]", digits: 0, zero: true, height: 150, series: [
          ...(same ? [{ ...was, name: "strongest before", x: b.t, y: pct(b.high) }, { ...was, name: "weakest before", x: b.t, y: pct(b.low) }] : []),
          { ...now, name: "strongest", x: a.t, y: pct(a.high) }, { ...now, name: "weakest", x: a.t, y: pct(a.low) }] }),
        table(["Time [s]", deg, "strongest [%]", "weakest [%]"], a.t.map((t, i) => [t.toFixed(3), a.y[i].toFixed(1), (100 * a.high[i]).toFixed(0), (100 * a.low[i]).toFixed(0)])));
    };
    box.replaceChildren(h("div", { class: "ct-top" }, figures, h("div", { class: "ct-notes" }, ...r.warnings.map((t) => h("p", { class: "note warn", text: t })))), ...[old && cols.some((k) => resp(old, k).goal === resp(r, k).goal) ? legend([{ name: "now", color: COLORS.now }, { name: "before", color: COLORS.before, faint: true }]) : null].filter(Boolean),
      h("div", { class: `ct-curves n${cols.length}` }, ...cols.map(curves)),
      h("p", { class: "hint", text: `Motors in % of their full thrust. The curves are flights of the simulation model from hover, ${r.hover ? `${(100 * r.hover).toFixed(0)} % throttle, ` : ""}motor delay ${(1000 * r.motor_lag).toFixed(0)} ms. The simulated gyro has no noise, so a large D looks better here than it is.` }));
  }
}
