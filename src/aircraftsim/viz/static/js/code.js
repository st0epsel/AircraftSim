// Own code: the window to choose a controller of one's own and to change its parameters, and the
// small display of its /debug values in flight. See docs/concepts/signal-channels.md.
import { api } from "./api.js";

const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const KINDS = { python: "Python", jax: "JAX", cpp: "C++" };
const LEVELS = { sticks: "sticks (the built-in controller still flies)", torque: "torque and throttle (as ArduPilot's mixer)", actuators: "motors and surfaces directly" };
export const fileName = (id) => (id || "").replace(/^\w+\//, "");

export class CodeWindow {
  constructor(keys) { this.keys = keys; this.aircraft = null; this.busy = false; }

  async open(aircraft, title) {
    this.aircraft = aircraft;
    $("code-title").textContent = title;
    $("code-list").replaceChildren(); $("code-about").replaceChildren();
    if (!$("code").open) $("code").showModal();
    await this._do(() => api(`/code?aircraft=${encodeURIComponent(aircraft)}`));
  }
  // Ask the server, then show what it answers. note: shown meanwhile.
  async _do(ask, note = "Loading …") {
    if (this.busy) return;
    this.busy = true;
    $("code-about").replaceChildren(el("p", "hint", note));
    try { this.page = await ask(); this._show(); } catch (e) { $("code-about").replaceChildren(el("p", "warn", e.message)); }
    this.busy = false;
  }
  _post(what, json, note) { return this._do(() => api(`/code/${what}`, { method: "POST", json: { aircraft: this.aircraft, ...json } }), note); }

  _show() {
    const p = this.page;
    $("code-folder").textContent = p.folder;
    const choice = (id, name, text) => {
      const b = el("button", `choice${p.chosen === id ? " active" : ""}`);
      b.append(el("b", "", name), el("span", "", text));
      b.addEventListener("click", () => this._post("choose", { id }, "Loading and compiling …"));
      return b;
    };
    const parts = [choice(null, "You", "With the built-in controller of the aircraft.")];
    for (const [own, title] of [[true, "Your files"], [false, "Examples"]]) {
      const files = p.files.filter((f) => f.own === own);
      if (files.length) parts.push(el("h3", "", title));
      for (const f of files) parts.push(choice(f.id, `${f.name} · ${KINDS[f.kind]}`, f.text));
    }
    $("code-list").replaceChildren(...parts);
    this._about(p);
  }

  _about({ about: a, chosen, changed }) {
    const box = $("code-about");
    if (!chosen) return box.replaceChildren(el("h3", "", "You fly"), el("p", "hint", "Choose a file on the left. Start with an example: copy it, then change your copy."));
    if (!a) return box.replaceChildren(el("p", "hint", "It is loaded together with the aircraft."));
    const row = el("div", "btnrow"), reload = el("button", "", "Load again"), copy = el("button", "", "Copy to your files");
    reload.addEventListener("click", () => this._post("reload", {}, "Loading and compiling …"));
    copy.addEventListener("click", () => this._do(async () => {
      const { id } = await api("/code/copy", { method: "POST", json: { id: chosen } });
      return api("/code/choose", { method: "POST", json: { aircraft: this.aircraft, id } });
    }, "Copying and loading …"));
    row.append(reload, copy);
    const parts = [el("h3", "", `${fileName(chosen)} · ${KINDS[a.kind] || ""}`), row];
    if (a.error) parts.push(el("p", "warn", "It doesn't fly:"), el("pre", "code-text", a.error));
    if (a.level) {
      const rate = a.rates.map((r, i) => (Math.abs(r - a.wanted[i]) > 0.5 ? `${r.toFixed(0)} Hz (asked for ${a.wanted[i]})` : `${r.toFixed(0)} Hz`)).join(", ");
      parts.push(el("p", "", `Commands ${LEVELS[a.level]}, ${rate}.`));
    }
    if (a.params.length) {
      parts.push(el("h3", "", "Parameters"));
      for (const q of a.params) {
        const line = el("label", "code-param"), input = el("input"), now = changed[q.name] ?? q.value, back = el("button", "small", "↺");
        Object.assign(input, { type: "number", step: "any", min: q.low, max: q.high, value: +now.toPrecision(6) });
        input.addEventListener("change", () => { if (input.value !== "") this._param(q, Number(input.value), input, back); });
        back.title = `Back to ${+q.value.toPrecision(6)}, the value in the file`;
        back.style.visibility = q.name in changed ? "visible" : "hidden";
        back.addEventListener("click", (e) => { e.preventDefault(); this._param(q, null, input, back); });
        line.append(el("span", "", q.name), input, el("small", "", `${+q.low.toPrecision(4)} … ${+q.high.toPrecision(4)}`), back);
        parts.push(line);
      }
    }
    if (a.notes) parts.push(el("h3", "", "Compiler"), el("pre", "code-text", a.notes));
    if (a.log) parts.push(el("h3", "", "Printed"), el("pre", "code-text", a.log));
    box.replaceChildren(...parts);
  }
  // One value, without building the page again: the next field keeps the focus.
  async _param(q, value, input, back) {
    if (value !== null) value = Math.min(q.high, Math.max(q.low, value));
    try {
      this.page = await api("/code/param", { method: "POST", json: { aircraft: this.aircraft, name: q.name, value } });
      input.value = +(value ?? q.value).toPrecision(6);
      back.style.visibility = value === null ? "hidden" : "visible";
    } catch (e) { $("code-about").append(el("p", "warn", e.message)); }
  }
}

const SPAN = 6; // [s] shown
const COLORS = ["#4ea1ff", "#ffb02e", "#5fd38d", "#ff6b6b", "#c792ea", "#7fdbca"];
// The state of the code as a mark, and the last seconds of its /debug values as curves.
export class CodeWatch {
  constructor() { this.canvas = $("code-watch"); this.clear(); }
  clear() { this.data = []; }
  update(f) {
    const c = f.code, pill = $("st-code");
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
