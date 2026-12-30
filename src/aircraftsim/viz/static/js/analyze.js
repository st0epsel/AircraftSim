// The Analyze page: recorded flights of one map in the 3D cube and the top view, chosen in a
// list that is grouped by aircraft. Also draws the small map on the start screen.
import { TrajStore } from "./store.js";
import { formatTime, formatDate, shortName } from "./race.js";
import { CubeView } from "./views/cube.js";
import { TopView } from "./views/topview.js";

const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const MAP_KEY = "aircraftsim.review.map"; // how opaque the map is in the 3D view, in %
const SIZE_KEY = "aircraftsim.review.size"; // largest dimension of the aircraft, in % of the map
const VIEWS = ["both", "cube", "top"];
const OUTCOME = { finished: "finished", failed: "run failed", crashed: "crashed" };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

export class Analyze {
  constructor() {
    this.store = new TrajStore();
    this.cube = new CubeView($("cube-canvas"), this.store, $("cube-info"));
    this.top = new TopView($("top-canvas"), this.store, $("top-info"));
    this.mini = new TopView($("analyze-canvas"), new TrajStore(), null); // on the start screen
    this.list = []; // all recordings, newest first
    this.worlds = [];
    this.world = null; // name of the map on display
    this.aircraft = new Set(); // ticked, as names
    this.ticked = new Set(); // ticked trajectories; those of another map or aircraft are not drawn
    this.loading = 0;
    this.playing = false;
    this._turn = 0;

    $("an-map").addEventListener("change", (e) => { this.setWorld(e.target.value); e.target.blur(); });
    $("an-aircraft-all").addEventListener("click", () => this._setAircraft(this._aircraft().map((a) => a.vehicle)));
    $("an-aircraft-none").addEventListener("click", () => this._setAircraft([]));
    $("an-all").addEventListener("click", () => this._tick(this._shown(), true));
    $("an-none").addEventListener("click", () => this._tick(this._shown(), false));
    $("an-finished").addEventListener("click", () => { // these and no others
      const shown = this._shown();
      for (const e of shown) this.ticked.delete(e.name);
      this._tick(shown.filter((e) => e.result === "finished"), true);
    });
    const map = $("an-opacity"), show = () => this.cube.setMap(map.value / 100);
    try { map.value = localStorage.getItem(MAP_KEY) ?? 50; } catch { /* no storage */ }
    map.addEventListener("input", () => { show(); try { localStorage.setItem(MAP_KEY, map.value); } catch { /* no storage */ } });
    show();
    const size = $("an-size"), resize = () => {
      for (const view of [this.cube, this.top, this.mini]) view.setAircraftSize(size.value / 100);
      $("an-size-value").textContent = `${size.value} %`;
    };
    try { size.value = localStorage.getItem(SIZE_KEY) ?? 5; } catch { /* no storage */ }
    size.addEventListener("input", () => { resize(); try { localStorage.setItem(SIZE_KEY, size.value); } catch { /* no storage */ } });
    resize();
    // The aircraft menu closes with a click anywhere else.
    addEventListener("pointerdown", (e) => { if (!$("an-aircraft").contains(e.target)) $("an-aircraft").open = false; });
    document.querySelectorAll("#an-views button").forEach((b) => b.addEventListener("click", () => this.setView(b.dataset.view)));
    $("scrub").addEventListener("input", (e) => { this.store.scrub = e.target.value / 1000; this._play(false); });
    $("btn-play").addEventListener("click", () => {
      if (!this.playing && this.store.scrub >= 0.999) this.store.scrub = 0;
      this._play(!this.playing);
    });
    this.setView("both");
  }

  setView(view) {
    $("an-split").className = VIEWS.includes(view) ? view : "both";
    document.querySelectorAll("#an-views button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    this.cube.resize();
    this.cube.fitted = false; this.cube.builtVersion = -1; this.top.view = null; // fit to the new size
    this.top.dirty = true;
  }

  // ---------------------------------------------------------------- data
  async refresh() {
    try { this.list = await (await fetch("/api/logs")).json(); } catch { return; }
    if (this.world) this._build();
  }
  // Open the page: `world` and `vehicle` are what is selected on the start screen.
  async open(world, vehicle) {
    await this.refresh();
    if (this.world && this.list.some((e) => e.world === this.world)) return this._build();
    const has = (w) => this.list.some((e) => e.world === w);
    this.setWorld(has(world) || !this.list.length ? world || "flat" : this.list[0].world, vehicle);
  }
  setWorld(name, vehicle) {
    this.world = name;
    const here = this._aircraft().map((a) => a.vehicle);
    this.aircraft = new Set(here.includes(vehicle) ? [vehicle] : here);
    this.top.setWorld(this._geometry(name));
    this.cube.setWorld(this._geometry(name));
    this._drawn = `now ${name}`;
    this.cube.fitted = false;
    this._build();
    const shown = this._shown(); // never an empty picture: begin with the latest flight
    if (shown.length && !shown.some((e) => this.ticked.has(e.name))) this._tick([shown[0]], true);
    else this._load();
  }
  _geometry(name) { return this.worlds.find((w) => w.name === name) || { gates: [], obstacles: [], line: [] }; }

  // The map as it was in the newest of the ticked flights; today's if none of them kept it.
  _drawMap(wanted) {
    const own = wanted.map((e) => this.store.logs.get(e.name)?.data.meta?.world).find((w) => w && w.gates && w.obstacles);
    const now = this._geometry(this.world), key = own ? own.version || JSON.stringify(own) : `now ${this.world}`;
    if (key === this._drawn) return;
    this._drawn = key;
    const w = own ? { ...now, ...own } : now;
    this.top.setWorld(w);
    this.cube.setWorld(w);
  }

  // Aircraft with recordings on this map, those flown last first.
  _aircraft() {
    const out = new Map();
    for (const e of this.list) {
      if (e.world !== this.world) continue;
      if (!out.has(e.vehicle)) out.set(e.vehicle, { vehicle: e.vehicle, title: shortName(e), items: [] });
      out.get(e.vehicle).items.push(e);
    }
    return [...out.values()];
  }
  _shown() { return this.list.filter((e) => e.world === this.world && this.aircraft.has(e.vehicle)); }
  _setAircraft(names) { this.aircraft = new Set(names); this._build(); this._load(); }
  _tick(entries, on) {
    for (const e of entries) { if (on) this.ticked.add(e.name); else this.ticked.delete(e.name); }
    this._build();
    this._load();
  }

  // Load what is ticked and not here yet, a few at a time, and draw exactly the ticked ones.
  async _load() {
    const turn = ++this._turn, wanted = this._shown().filter((e) => this.ticked.has(e.name));
    this.store.show(wanted.map((e) => e.name));
    this._drawMap(wanted);
    const missing = wanted.filter((e) => !this.store.logs.has(e.name));
    this.loading = missing.length;
    this._status();
    const worker = async () => {
      while (missing.length && turn === this._turn) {
        const e = missing.shift();
        try {
          const r = await fetch(`/api/logs/${e.name.split("/").map(encodeURIComponent).join("/")}`);
          if (r.ok) this.store.setLog(e.name, await r.json(), turn === this._turn);
        } catch { /* the server is gone: the row stays without a colour */ }
        if (turn !== this._turn) return;
        this.loading -= 1;
        this._drawMap(wanted);
        this.cube.fitted = false; this.top.view = null; // fit the picture to what is new
        this._swatches();
        this._status();
      }
    };
    await Promise.all([worker(), worker(), worker()]);
  }

  // ---------------------------------------------------------------- panel
  _build() {
    const names = [...new Set([...this.worlds.map((w) => w.name), ...this.list.map((e) => e.world)])];
    $("an-map").replaceChildren(...names.map((n) => {
      const mine = this.list.filter((e) => e.world === n), known = this.worlds.find((w) => w.name === n);
      const title = known ? known.title : mine[0].world_title;
      return Object.assign(el("option", "", `${title} (${mine.length})`), { value: n, disabled: !mine.length && n !== this.world });
    }));
    $("an-map").value = this.world;

    const all = this._aircraft(), on = all.filter((a) => this.aircraft.has(a.vehicle));
    $("an-aircraft-label").textContent = !all.length ? "none on this map" : !on.length ? "none"
      : on.length === 1 ? on[0].title : on.length === all.length ? `all ${all.length}` : `${on.length} of ${all.length}`;
    $("an-aircraft-list").replaceChildren(...all.map((a) => {
      const row = el("label", "chk"), box = el("input");
      Object.assign(box, { type: "checkbox", checked: this.aircraft.has(a.vehicle) });
      box.addEventListener("change", () => {
        const next = new Set(this.aircraft);
        if (box.checked) next.add(a.vehicle); else next.delete(a.vehicle);
        this._setAircraft(next);
      });
      row.append(box, `${a.title} (${a.items.length})`);
      return row;
    }));

    this.rows = new Map();
    $("an-finished").disabled = !this._shown().some((e) => e.result === "finished");
    $("an-list").replaceChildren(...on.flatMap((a) => [el("h4", "", `${a.title} (${a.items.length})`), ...a.items.map((e) => this._row(e))]));
    if (!on.length) $("an-list").append(el("p", "hint", all.length ? "Choose an aircraft above." : "No recorded flights on this map yet."));
    this._swatches();
    this._status();
  }
  _row(e) {
    const row = el("label", "traj"), box = el("input"), sw = el("span", "swatch");
    Object.assign(box, { type: "checkbox", checked: this.ticked.has(e.name) });
    box.addEventListener("change", () => this._tick([e], box.checked));
    const when = formatDate(e.created) || e.name;
    const how = e.time ? formatTime(e.time) : e.duration !== undefined ? `${e.duration.toFixed(0)} s` : "";
    row.title = e.name;
    row.append(box, sw, el("span", "when", when), el("span", "num", how), el("span", `how ${e.result || ""}`, OUTCOME[e.result] || ""));
    if (e.crash) row.append(el("span", "why", e.crash.replace(/\s*\(limit.*$/, "")));
    this.rows.set(e.name, sw);
    return row;
  }
  _swatches() { for (const [name, sw] of this.rows || []) sw.style.background = this.store.color(name) || "#444"; }
  _status() {
    const shown = this._shown(), n = shown.filter((e) => this.ticked.has(e.name)).length;
    $("an-status").textContent = this.loading ? `Loading ${plural(this.loading, "trajectory").replace("trajectorys", "trajectories")}…` : `${n} of ${shown.length} shown`;
  }

  // ---------------------------------------------------------------- start screen card
  // The latest flights on the map that is selected there.
  async card(world) {
    if (!world) return;
    await this.refresh();
    const mine = this.list.filter((e) => e.world === world.name), store = this.mini.store;
    const planes = new Set(mine.map((e) => e.vehicle)).size;
    $("analyze-name").textContent = mine.length ? plural(mine.length, "recorded flight") : "No flights here yet";
    $("analyze-facts").textContent = mine.length ? `${world.title}, ${planes} aircraft. Compare them in 3D and from above.`
      : `Nothing was recorded on this map (${world.title}).`;
    this.mini.setWorld(world);
    const latest = mine.slice(0, 5).map((e) => e.name);
    store.show(latest);
    for (const name of latest) {
      if (store.logs.has(name)) continue;
      try {
        const r = await fetch(`/api/logs/${name.split("/").map(encodeURIComponent).join("/")}?max_points=300`);
        if (r.ok) store.setLog(name, await r.json(), store.wanted.includes(name));
      } catch { return; }
      this.mini.view = null;
    }
  }

  // ---------------------------------------------------------------- once per frame
  _play(on) { this.playing = on; $("btn-play").textContent = on ? "❚❚" : "▶"; }
  render(dt) {
    const { store } = this;
    if (this.playing) {
      store.scrub = Math.min(1, store.scrub + dt * 0.05);
      if (store.scrub >= 1) this._play(false);
    }
    $("scrub").value = String(Math.round(store.scrub * 1000));
    const eps = store.episodes();
    $("scrub-t").textContent = eps.length ? `t = ${store.scrubTime(eps).toFixed(1)} s` : "t = –";
    this.cube.render();
    this.top.render();
  }
}
