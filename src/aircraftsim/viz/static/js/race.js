// Race extras of the viewer: which ghost flies and which lines are drawn (kept in the
// browser, per world), the page to choose them, and the result window.
// Rules and stored runs: sim/race.py and viz/runs.py. See docs/concepts/races.md.
import { PALETTE } from "./store.js";
import { ThrottleBar } from "./start.js";

const $ = (id) => document.getElementById(id);
const STORE_KEY = "aircraftsim.ghosts.v1";
export const AUTO = "auto";

export function formatTime(s) {
  if (s === null || s === undefined) return "–";
  const m = Math.floor(s / 60 + 1e-9);
  return m ? `${m}:${(s - 60 * m).toFixed(2).padStart(5, "0")}` : `${s.toFixed(2)} s`;
}
const formatDelta = (d) => (d === null || d === undefined ? "" : `${d < 0 ? "−" : "+"}${Math.abs(d).toFixed(2)}`);
export const formatDate = (s) => { // 20261228-093012
  const m = /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)/.exec(s || "");
  return m ? `${m[3]}.${m[2]}.${m[1]} ${m[4]}:${m[5]}` : "";
};
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export const shortName = (e) => (e.title || e.vehicle).replace(/\s*[(,].*$/, "");

// Runs from the floor and from the start gate are ranked separately.
export const startOf = (spawn) => (spawn === "floor" ? "floor" : "gate");

export class Ghosts {
  // layer: GhostLayer of the live view
  constructor(layer) {
    this.layer = layer;
    this.world = this.vehicle = null;
    this.start = "gate";
    this.code = null; // the flight code that flies; its runs are ranked separately
    this.list = []; // everything the server offers for this world
    this.active = null; // entry of the ghost that is loaded
    this.stale = false; // a new run was stored: look again at the next start
    this.saved = { on: true, choice: {}, lines: {} };
    this.cache = new Map();
    this.listeners = [];
    this._turn = 0;
    try { Object.assign(this.saved, JSON.parse(localStorage.getItem(STORE_KEY))); } catch { /* ignore */ }
  }

  onChange(fn) { this.listeners.push(fn); fn(); }
  _changed() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(this.saved)); } catch { /* ignore */ }
    this.listeners.forEach((fn) => fn());
  }

  get on() { return this.saved.on; }
  setOn(on) { this.saved.on = !!on; this._changed(); return this._apply(); }
  get choice() { return this.saved.choice[this.world] || AUTO; }
  choose(id) { this.saved.choice[this.world] = id; this._changed(); return this._apply(); }
  get lines() { return this.saved.lines[this.world] || []; }
  toggleLine(id) {
    const l = this.lines;
    this.saved.lines[this.world] = l.includes(id) ? l.filter((x) => x !== id) : [...l, id];
    this._changed();
    return this._apply();
  }

  // The runs are sorted by time, so the first one of an aircraft is its personal best.
  best() { return this.list.find((e) => e.kind === "run" && e.vehicle === this.vehicle && e.start === this.start && (e.code || null) === this.code); }
  // The entry the current choice stands for; a run that is gone falls back to automatic.
  resolve() {
    return this.list.find((e) => e.id === this.choice) || this.best() || this.list.find((e) => e.kind === "guide") || null;
  }
  color(id) { return PALETTE[Math.max(0, this.list.findIndex((e) => e.id === id)) % PALETTE.length]; }

  async refresh(world = this.world, vehicle = this.vehicle, spawn = this.start) {
    const turn = ++this._turn, start = startOf(spawn);
    this.stale = false;
    const q = new URLSearchParams({ world, vehicle, start });
    let list = [];
    try { list = await (await fetch(`/api/trajectories?${q}`)).json(); } catch { /* offline: no ghosts */ }
    if (turn !== this._turn) return; // world or aircraft changed meanwhile
    Object.assign(this, { world, vehicle, start, list });
    this._changed();
    await this._apply();
  }

  async _load(id) {
    const q = new URLSearchParams({ id, world: this.world, vehicle: this.vehicle, start: this.start });
    const key = q.toString();
    if (!this.cache.has(key)) {
      const r = await fetch(`/api/trajectory?${q}`);
      const data = r.ok ? await r.json() : null;
      if (!data || !data.t || data.t.length < 2) return null;
      if (this.cache.size > 30) this.cache.clear();
      this.cache.set(key, data);
    }
    return this.cache.get(key);
  }

  async _apply() {
    const turn = ++this._turn, entry = this.on ? this.resolve() : null;
    const ids = this.lines.filter((id) => this.list.some((e) => e.id === id));
    const load = (id) => this._load(id).catch(() => null);
    const [ghost, ...lines] = await Promise.all([entry ? load(entry.id) : null, ...ids.map(load)]);
    if (turn !== this._turn) return;
    this.active = ghost ? entry : null;
    if (this.layer.data !== ghost) this.layer.setGhost(ghost);
    this.layer.setLines(lines.map((d, i) => d && { pos: d.pos, color: this.color(ids[i]) }).filter(Boolean));
  }

  label(e) {
    if (!e) return "none";
    const plain = shortName(e);
    if (e.kind === "guide") return `computed line, ${formatTime(e.time)}`;
    if (e.kind === "flight") return `${plain}, flight of ${formatDate(e.created)}`;
    return `${e === this.best() ? "personal best" : plain}, ${formatTime(e.time)}`;
  }
  summary() { return this.on ? this.label(this.resolve()) : "off"; }
}

// ------------------------------------------------------------ page "Ghost and lines"
export function buildGhostPage(ghosts, body) {
  const row = (id, name, what, aircraft, time, date) => {
    const tr = el("tr", ghosts.choice === id ? "active" : "");
    const radio = el("input"), first = el("td"), last = el("td"), title = el("td", "", name);
    Object.assign(radio, { type: "radio", name: "ghost", checked: ghosts.choice === id });
    radio.addEventListener("change", () => ghosts.choose(id));
    first.append(radio);
    if (what) title.append(el("small", "", what));
    tr.append(first, title, el("td", "", aircraft), el("td", "num", time), el("td", "", date), last);
    tr.addEventListener("click", (e) => { if (e.target.tagName !== "INPUT") ghosts.choose(id); });
    if (id !== AUTO) {
      const line = el("input"), sw = el("i", "swatch");
      Object.assign(line, { type: "checkbox", checked: ghosts.lines.includes(id), title: "Draw this trajectory as a line" });
      line.addEventListener("change", () => ghosts.toggleLine(id));
      sw.style.background = ghosts.color(id);
      last.append(line, sw);
    }
    return tr;
  };
  const head = el("tr");
  head.append(...["Ghost", "Trajectory", "Aircraft", "Time", "Date", "Line"].map((t) => el("th", "", t)));
  const name = (e) => ({ guide: "Computed line", run: "Finished run", flight: "Recorded flight" })[e.kind];
  const what = (e) => (e.kind === "guide" ? "The violet line at cruise speed" : [e === ghosts.best() ? "Personal best" : "", e.start === "floor" ? "from the floor" : "", e.code ? `flown by ${e.code.replace(/^\w+\//, "")}` : ""].filter(Boolean).join(", "));
  const best = ghosts.best() || ghosts.list.find((e) => e.kind === "guide");
  body.replaceChildren(head,
    row(AUTO, "Automatic", "Personal best with the current aircraft, else the computed line", "", best ? formatTime(best.time) : "–", ""),
    ...ghosts.list.map((e) => row(e.id, name(e), what(e), shortName(e), formatTime(e.time), formatDate(e.created))));
}

// ------------------------------------------------------------------ result window
export class ResultWindow {
  // actions: again() = the next flight with its countdown, reset(), menu()
  constructor(actions) {
    this.actions = actions;
    this.bar = new ThrottleBar($("result").querySelector(".start-throttle"));
    $("result-reset").addEventListener("click", () => actions.reset());
    $("result-menu").addEventListener("click", () => actions.menu());
  }
  get open() { return !$("result").classList.contains("hidden"); }
  hide() { $("result").classList.add("hidden"); }
  // Once per frame while the window is in front.
  update(throttle) { if (this.bar.update(throttle)) this.actions.again(); }

  // The flight has ended: the result of a race, or the reason of the crash.
  show(race, crash) {
    this.bar.reset();
    const reason = crash ? crash.msg.replace(/^CRASH:\s*/, "") : null;
    const r = (race && race.result) || { ok: false, time: race ? race.clock : null, problems: [], best: null, crash: true };
    const problems = [...r.problems];
    if (reason && !problems.includes(reason)) problems.push(reason);
    $("result").className = r.ok ? "good" : "bad";
    $("result-title").textContent = r.crash ? "CRASH" : !r.ok ? "RUN FAILED" : r.new_best ? "NEW PERSONAL BEST" : r.practice ? "PRACTICE RUN" : "FINISH";
    $("result-time").textContent = r.time === null ? "" : formatTime(r.time);
    $("result-note").textContent = r.practice ? "Not stored: only runs that begin at the start of the course count."
      : r.best === null ? "" : `Personal best before: ${formatTime(r.best)}`;
    $("result-problems").replaceChildren(...problems.map((p) => el("li", "", p)));
    let lap = null;
    $("result-splits").replaceChildren(...((race && race.splits) || []).flatMap((s) => {
      const tr = el("tr"), head = el("tr"), faster = s.delta !== null && s.delta < 0;
      tr.append(el("td", "", s.gate), el("td", "num", formatTime(s.time)), el("td", `num ${faster ? "faster" : "slower"}`, formatDelta(s.delta)));
      if (!s.lap || s.lap === lap) return [tr];
      lap = s.lap;
      head.append(el("th", "", `Lap ${lap}`));
      return [head, tr];
    }));
  }
}
