// The board at the left in flight: what the display blocks of the flying diagram show. Order and
// curves belong to the control setup of the aircraft and are saved there; whether the board is
// folded away stays in this browser. Concept: docs/concepts/block-diagrams.md, section "Displays".
import { api } from "./api.js";
import { h } from "./editor/forms.js";
import { grip } from "./sorting.js";

const SPAN = 10, EVERY = 0.1; // seconds: length of a curve; between two changes of the numbers
const SHUT = "aircraftsim.board.shut";
const COLORS = ["#4ea1ff", "#f0883e", "#56d364", "#d2a8ff", "#ffd33d", "#ff7b9c"];
const NS = "http://www.w3.org/2000/svg";

function curveIcon() {
  const s = document.createElementNS(NS, "svg"), p = document.createElementNS(NS, "path");
  for (const [k, v] of Object.entries({ viewBox: "0 0 18 14", width: 18, height: 14, "aria-hidden": "true" })) s.setAttribute(k, v);
  for (const [k, v] of Object.entries({ d: "M1 10 C4 10 4 3 7 3 S10 11 13 11 S15 6 17 6", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round" })) p.setAttribute(k, v);
  s.append(p);
  return s;
}
const number = (v, n) => { const s = v.toFixed(n); return +s === 0 ? s.replace("-", "") : s.replace("-", "\u2212"); };
const read = () => { try { return localStorage.getItem(SHUT) === "1"; } catch { return false; } };

export class Board {
  // tab: the flight view, which gets narrower. recording(): whether flights are recorded.
  constructor(tab, { recording }) {
    Object.assign(this, { tab, recording, shut: read(), items: [], key: "", drawn: -1 });
    this.el = document.getElementById("board");
    this.fold = h("button", { type: "button", class: "bd-fold", onclick: (e) => { e.currentTarget.blur(); this._fold(!this.shut); } });
    this.list = h("div", { class: "bd-list" });
    this.note = h("p", { class: "hint bd-note", role: "status" });
    this.el.append(h("div", { class: "bd-head" }, h("b", { text: "Displays" }), this.fold), this.note, this.list);
    this._fold(this.shut);
  }
  _fold(shut) {
    this.shut = shut;
    try { localStorage.setItem(SHUT, shut ? "1" : "0"); } catch { /* no storage */ }
    this.tab.classList.toggle("board-shut", shut);
    this.fold.textContent = shut ? "\u203a" : "\u2039";
    this.fold.title = shut ? "Show the displays" : "Fold away to the left";
    this.fold.setAttribute("aria-label", this.fold.title); this.fold.setAttribute("aria-expanded", String(!shut));
  }
  // m: the message about control setups (aircraft, setup, displays, board).
  show(m) {
    const shown = m.displays || [], there = shown.length > 0;
    this.el.classList.toggle("hidden", !there);
    this.tab.classList.toggle("board", there);
    const now = JSON.stringify([m.aircraft, m.setup, shown]), board = m.board || {};
    this.where = { aircraft: m.aircraft, setup: m.setup };
    if (now === this.key || this.list.querySelector(".held")) return; // else only our own saving came back
    this.key = now;
    this.plots = new Set(board.plots || []);
    const order = board.order || [], place = (d) => { const i = order.indexOf(d.block); return i < 0 ? order.length : i; };
    this.items = shown.map((d) => this._item(d)).sort((a, b) => place(a.d) - place(b.d)); // the rest stays as drawn
    this.list.replaceChildren(...this.items.map((x) => x.el));
    this.drawn = -1;
    this._note();
  }
  _item(d) {
    const x = { d, data: [], cells: [] }, one = d.n <= 1 && !d.names.length;
    const values = h("div", { class: `bd-values${one ? " one" : ""}` });
    for (let i = 0; i < Math.max(1, d.n); i++) {
      const cell = h("b", { text: "\u2013" });
      if (!one) values.append(h("small", { text: d.names[i] || String(i + 1), style: `color:${COLORS[i % COLORS.length]}` }));
      values.append(cell); x.cells.push(cell);
    }
    x.canvas = h("canvas", { class: this.plots.has(d.block) ? "" : "hidden" });
    x.button = h("button", { type: "button", class: "bd-plot", title: `Curve of the last ${SPAN} s, which is also recorded`, "aria-label": `Curve of ${d.title}`, onclick: (e) => { e.currentTarget.blur(); this._plot(x); } }, curveIcon());
    x.button.setAttribute("aria-pressed", String(this.plots.has(d.block)));
    x.el = h("div", { class: "bd-item" });
    x.el.dataset.block = d.block;
    x.el.append(h("div", { class: "bd-title" }, h("span", { text: d.title, title: d.title }), d.unit ? h("small", { text: d.unit }) : null, x.button,
      grip(this.list, x.el, () => { this.items = [...this.list.children].map((e) => this.items.find((y) => y.el === e)); this._save(); })), values, x.canvas);
    return x;
  }
  _plot(x) {
    const on = !this.plots.has(x.d.block);
    if (on) this.plots.add(x.d.block); else this.plots.delete(x.d.block);
    x.button.setAttribute("aria-pressed", String(on));
    x.canvas.classList.toggle("hidden", !on);
    this.drawn = -1;
    this._note(); this._save();
  }
  _note(text = "") {
    const silent = this.plots && this.plots.size && !this.recording();
    this.note.textContent = text || (silent ? "Recording is off: the curves are not saved." : "");
    this.note.classList.toggle("hidden", !this.note.textContent);
  }
  _save() {
    clearTimeout(this.soon);
    const { aircraft, setup } = this.where, order = this.items.map((x) => x.d.block), there = new Set(order);
    const board = { order, plots: [...this.plots].filter((b) => there.has(b)) };
    this.soon = setTimeout(async () => {
      try { await api(`/setups/${encodeURIComponent(aircraft)}/${setup}`, { method: "PUT", json: { board } }); this._note(); } catch (e) { this._note(`Not saved: ${e.message}`); }
    }, 300);
  }
  clear() { for (const x of this.items) x.data = []; this.drawn = -1; }
  update(f) { // for every frame
    if (!this.items.length || this.el.classList.contains("hidden")) return;
    const show = (f.code && f.code.show) || {};
    if (f.t < this.last) this.clear();
    if (f.t !== this.last) {
      for (const x of this.items) {
        x.data.push([f.t, show[x.d.block] || null]);
        while (x.data.length && x.data[0][0] < f.t - SPAN) x.data.shift();
      }
    }
    this.last = f.t;
    if (this.shut) return;
    if (this.drawn < 0 || f.t - this.drawn >= EVERY - 1e-6 || f.t < this.drawn) {
      this.drawn = f.t;
      for (const x of this.items) {
        const v = show[x.d.block];
        x.cells.forEach((c, i) => { const y = v ? v[i] : null; c.textContent = y === null || y === undefined ? "\u2013" : number(y, x.d.decimals); });
      }
      this._note();
    }
    for (const x of this.items) if (this.plots.has(x.d.block)) this._draw(x, f.t);
  }
  _draw(x, t) {
    const cv = x.canvas, dpr = Math.min(devicePixelRatio, 2), w = cv.clientWidth, high = cv.clientHeight;
    if (!w) return;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(high * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(high * dpr); }
    const g = cv.getContext("2d"), all = x.data.flatMap((d) => (d[1] || []).filter((v) => v !== null));
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, high);
    if (!all.length) return;
    let lo = all.reduce((a, b) => Math.min(a, b)), hi = all.reduce((a, b) => Math.max(a, b));
    const least = 2 * 10 ** -x.d.decimals; // don't blow up what the numbers don't even show
    if (hi - lo < least) { const m = (hi + lo) / 2; lo = m - least / 2; hi = m + least / 2; }
    const X = (s) => w - ((t - s) / SPAN) * w, Y = (v) => high - 4 - ((v - lo) / (hi - lo)) * (high - 8);
    if (lo < 0 && hi > 0) { g.strokeStyle = "#ffffff30"; g.lineWidth = 1; g.beginPath(); g.moveTo(0, Y(0)); g.lineTo(w, Y(0)); g.stroke(); }
    g.lineWidth = 1.5; g.lineJoin = "round";
    for (let i = 0; i < x.d.n; i++) {
      g.strokeStyle = COLORS[i % COLORS.length]; g.beginPath();
      let pen = false;
      for (const [s, v] of x.data) {
        if (!v || v[i] === null) { pen = false; continue; }
        if (pen) g.lineTo(X(s), Y(v[i])); else g.moveTo(X(s), Y(v[i]));
        pen = true;
      }
      g.stroke();
    }
    g.font = "10px system-ui, sans-serif"; g.fillStyle = "#8b95a7";
    g.textBaseline = "top"; g.fillText(hi.toFixed(x.d.decimals), 2, 1);
    g.textBaseline = "bottom"; g.fillText(lo.toFixed(x.d.decimals), 2, high - 1);
  }
}
