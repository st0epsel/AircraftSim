// Start screen: four cards (aircraft, map, fly, analyze) and the pages behind the first two.
import { api } from "./api.js";
import { TYPES, facts, group } from "./figures.js";
import { openMap } from "./maps.js";
import { aircraftPicture, worldPicture } from "./pictures.js";

const $ = (id) => document.getElementById(id);
const TYPE_KEY = "aircraftsim.menu.type";
export const SPAWNS = {
  air: ["In the air", "Trimmed level flight above the runway."],
  runway: ["Runway", "Standing at the start of the runway."],
  launch: ["Hand launch", "Thrown at head height."],
  ground: ["On the ground", "Resting on the ground."],
  floor: ["Floor behind the gate", "Resting on the ground, facing the start gate. The clock starts after the countdown."],
  gate: ["Start gate", "Already flying, in the start gate. The clock starts at zero."],
};
export const spawnName = (s) => (SPAWNS[s] || [s])[0];

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function fillFacts(box, list) {
  box.replaceChildren(...list.map(([k, v]) => { const f = el("span", "fact"); f.append(el("small", "", k), el("b", "", v)); return f; }));
}
function courseLength(w) {
  let d = 0;
  for (let i = 1; i < w.line.length; i++) d += Math.hypot(...w.line[i].map((x, k) => x - w.line[i - 1][k]));
  return d < 1000 ? d.toFixed(0) : (Math.round(d / 10) * 10).toFixed(0);
}
// Rendering a picture takes a moment: do them one after the other, not all in one go.
const queue = [];
function picture(img, make) {
  if (queue.push([img, make]) === 1) setTimeout(drain, 0);
}
async function drain() {
  const [img, make] = queue[0];
  try { img.src = await make(); } catch (e) { console.warn("picture failed", e); }
  queue.shift();
  if (queue.length) setTimeout(drain, 0);
}

function loadingNote() {
  const n = el("span", "loading-note");
  n.append(el("span", "spinner"), el("b", "", "Loading…"));
  return n;
}

export class Menu {
  // actions: aircraft(name), world(name), spawn(name), fly(), settings(), controls(), ghosts(), analyze(), edit(name), controllers()
  constructor(actions) {
    this.actions = actions;
    this.hello = null;
    this.loading = null; // name of the aircraft being loaded
    this.list = []; // all aircraft in the editor's format, finished or not
    document.querySelectorAll("#new-aircraft [data-start]").forEach((b) => b.addEventListener("click", () => this._create(b.dataset.start)));
    $("card-aircraft").addEventListener("click", () => this.show("aircraft"));
    $("card-map").addEventListener("click", () => this.show("map"));
    document.addEventListener("map-picture", (e) => this._pictured(e.detail));
    $("new-map-plain").addEventListener("click", () => this._newMap($("new-map-name").value.trim() || "My map"));
    $("new-map-swiss").addEventListener("submit", (e) => { e.preventDefault(); this._newSwiss(); });
    $("card-fly").addEventListener("click", () => actions.fly());
    $("card-analyze").addEventListener("click", () => actions.analyze());
    $("menu-controllers").addEventListener("click", () => actions.controllers());
    $("menu-ghosts").addEventListener("click", () => this.show("ghosts"));
    $("menu-settings").addEventListener("click", () => actions.settings());
    const quit = $("menu-quit");
    const calm = () => { delete quit.dataset.sure; quit.textContent = "Quit"; quit.classList.remove("danger"); };
    const ask = (step, text) => { quit.dataset.sure = step; quit.textContent = text; quit.classList.add("danger"); clearTimeout(this.quitting); this.quitting = setTimeout(calm, 5000); };
    quit.addEventListener("click", async () => {
      if (!quit.dataset.sure) return ask("1", "Close AircraftSim?");
      try {
        const r = await api(`/quit?sure=${quit.dataset.sure === "2"}`, { method: "POST" });
        if (r.closing) return actions.closed();
        ask("2", `Stop the computation for ${r.running.join(", ")}, too?`);
      } catch (e) { calm(); this.message(e.message); }
    });
    $("menu-controls").addEventListener("click", () => actions.controls());
    let later = null; // the card's picture has the shape of the card
    new ResizeObserver(() => { clearTimeout(later); later = setTimeout(() => this.shown && $("aircraft-img").parentElement.clientWidth && this._aircraftCard(this.shown), 250); })
      .observe($("aircraft-img").parentElement);
    document.querySelectorAll("#tab-home .back").forEach((b) => b.addEventListener("click", () => this.show("start")));
  }

  show(page) {
    for (const p of ["start", "aircraft", "map", "ghosts"]) $(p === "ghosts" ? "menu-ghosts-page" : `menu-${p}`).classList.toggle("hidden", p !== page);
    if (this.hello && page === "aircraft") this._aircraftPage();
    if (this.hello && page === "map") this._mapPage();
    if (this.hello && page === "ghosts") this.actions.ghosts();
  }

  setSetup(setup) { this.setup = setup; if (this.hello && this.hello.world) this.setSpawn(this.spawn); }
  setGhost(text) { this.ghost = text; if (this.hello) this.setSpawn(this.spawn); }

  // Who the course was made for, as short names.
  _suits(world) {
    const names = world.suits.map((s) => (this.hello.vehicles.find((v) => v.name === s) || { title: s }).title.replace(/\s*([(,:]|\d[\d.]* m\b).*$/, ""));
    return [...new Set(names)].join(", ");
  }

  // The cards of the start window have their pictures, or none are to be had.
  pictured() { return !!this.hello && !queue.length; }

  // While an aircraft is being loaded: a small note on its picture, on the card (which already
  // shows the new one) and on its tile. Nothing has to wait for it: Fly has its own screen.
  setLoading(vehicle) {
    this.loading = vehicle ? vehicle.name : null;
    $("menu-loading").classList.toggle("hidden", !vehicle);
    if (vehicle) this._aircraftCard(vehicle);
    else if (this.hello) { const v = this.hello.vehicles.find((x) => x.name === this.hello.current); if (v) this._aircraftCard(v); }
    this._marks();
  }
  // The tiles of the aircraft page: which one flies, which one is on its way.
  _marks() {
    for (const tile of document.querySelectorAll("#menu-aircraft [data-aircraft]")) {
      const name = tile.dataset.aircraft, pic = tile.querySelector(".picture"), note = pic.querySelector(".loading-note");
      tile.classList.toggle("active", name === (this.loading || (this.hello || {}).current));
      if (name !== this.loading) { if (note) note.remove(); } else if (!note) pic.append(loadingNote());
    }
  }
  _aircraftCard(v) {
    $("aircraft-name").textContent = v.title;
    fillFacts($("aircraft-facts"), facts(v).slice(0, 3));
    this.shown = v;
    const box = $("aircraft-img").parentElement;
    if (v.visual) picture($("aircraft-img"), () => aircraftPicture(v.visual, box.clientHeight ? box.clientWidth / box.clientHeight : 1));
  }

  // Take over what the server says is selected.
  update(hello, spawn) {
    this.hello = hello;
    this.spawn = spawn;
    const v = hello.vehicles.find((x) => x.name === hello.current), w = hello.world;
    if (!w) return;
    if (!this.loading && v) this._aircraftCard(v);
    $("map-name").textContent = w.title;
    $("map-facts").replaceChildren(el("span", "wide", w.description));
    picture($("map-img"), () => worldPicture(w));
    this.setSpawn(spawn);
    if (!$("menu-aircraft").classList.contains("hidden")) this._aircraftPage();
    if (!$("menu-map").classList.contains("hidden")) this._mapPage();
  }

  setSpawn(spawn) {
    this.spawn = spawn;
    $("fly-name").textContent = !spawn ? "–" : spawn === "gate" ? "Start gate" : `Start: ${spawnName(spawn)}`;
    const w = this.hello.world, course = !!w.course, lines = [];
    if (course && w.suits.length && !w.suits.includes(this.hello.current)) lines.push(["wide warn", `This course was made for: ${this._suits(w)}.`]);
    lines.push(["wide", course ? `Race with ${w.gates.length - 1} gates${w.laps ? `, ${w.laps} laps` : ""}. Ghost: ${this.ghost || "none"}.` : "Free flight, no race."]);
    if (this.setup) lines.push(["wide", `Control: ${this.setup.title}${["code", "diagram"].includes(this.setup.kind) ? ` (${this.setup.controller.replace(/^(diagram\/)?\w+\//, "")})` : ""}.`]);
    $("fly-facts").replaceChildren(...lines.map(([cls, text]) => el("span", cls, text)));
    document.querySelectorAll("#spawn-row .choice").forEach((b) => b.classList.toggle("active", b.dataset.value === spawn));
  }

  _option(active, img, title, text, list, pick) {
    const b = el("button", `option${active ? " active" : ""}`), pic = el("span", "picture"), i = el("img");
    i.alt = "";
    pic.append(i);
    b.append(pic, el("span", "card-name", title), el("p", "", text));
    if (list) { const f = el("span", "facts"); fillFacts(f, list); b.append(f); }
    picture(i, img);
    b.addEventListener("click", pick);
    return b;
  }

  // All aircraft, also those that can't fly yet. They all have the same buttons: the first change
  // to one that comes with the program makes a version of it in the hangar.
  async _aircraftPage() {
    try { this.list = (await api("/hangar")).aircraft; } catch (e) { return this.message(e.message); }
    const h = this.hello, add = el("button", "option new"), known = new Set(this.list.map((a) => a.name));
    add.append(el("span", "plus", "+"), el("span", "card-name", "New aircraft"), el("p", "", "From your own model, or from a quad."));
    add.addEventListener("click", () => { $("new-name").value = ""; $("new-message").textContent = ""; $("new-aircraft").showModal(); });
    this._groups();
    const sorted = [...this.list].sort((a, b) => a.title.localeCompare(b.title, undefined, { numeric: true }));
    // One that was just deleted has nothing to edit.
    const others = h.vehicles.filter((v) => !known.has(v.name)).map((v) => {
      const b = this._option(false, () => aircraftPicture(v.visual), v.title, v.description || "", facts(v), () => this._choose(v.name));
      b.dataset.aircraft = v.name;
      return this._filed(b, v);
    });
    $("aircraft-grid").replaceChildren(add, ...sorted.map((a) => this._tile(a)), ...others);
    this._marks();
  }
  // Only fixed-wing aircraft, hybrids or drones; the choice stays in this browser.
  _groups() {
    const box = $("aircraft-types");
    let now = "";
    try { now = localStorage.getItem(TYPE_KEY) || ""; } catch { /* no storage */ }
    if (!(now in TYPES)) now = "";
    const pick = (key) => {
      try { localStorage.setItem(TYPE_KEY, key); } catch { /* no storage */ }
      box.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.type === key));
      $("aircraft-grid").dataset.type = key;
    };
    box.replaceChildren(...[["", "All"], ...Object.entries(TYPES).filter(([k]) => k !== "custom")].map(([key, text]) => {
      const b = el("button", "", text); b.dataset.type = key; b.addEventListener("click", () => pick(key)); return b;
    }));
    pick(now);
  }
  _filed(tile, v) { tile.dataset.type = group(v); return tile; }
  _tile(a) {
    const h = this.hello, v = h.vehicles.find((x) => x.name === a.name), box = this._filed(el("div", "option own"), a), main = el("button", "option-main");
    box.dataset.aircraft = a.name;
    const pic = el("span", "picture"), img = el("img"), f = el("span", "facts");
    img.alt = ""; pic.append(img);
    if (a.visual) picture(img, () => aircraftPicture(a.visual));
    main.append(pic, el("span", "card-name", a.title), el("p", a.ready ? "" : "warn", a.ready ? a.description || "" : `Not finished: ${a.problems[0] || ""}`), f);
    if (v) fillFacts(f, facts(v));
    main.addEventListener("click", () => { if (!v) return this._edit(a); this._choose(a.name); });
    const button = (text, go, cls = "", title = "") => { const b = el("button", `ed-button ${cls}`, text); b.title = title; b.addEventListener("click", () => go(b)); return b; };
    const row = el("div", "btnrow");
    row.append(button("Edit", () => this._edit(a)), button("Controls", () => this._edit(a, "controls")), button("Copy", () => this._change(async () => {
      await api(`/hangar/${a.name}/duplicate`, { method: "POST", json: {} });
    })));
    if (a.changed) {
      const [text, sure, title] = a.shipped ? ["Reset", "Drop your changes?", "Back to the aircraft as it comes with the program"] : ["Delete", "Delete for good?", ""];
      row.append(button(text, (b) => {
        if (b.dataset.sure) return this._change(async () => {
          await api(`/hangar/${a.name}`, { method: "DELETE" });
          if (a.name === h.current) this.actions.aircraft(a.shipped ? a.name : h.vehicles.find((x) => x.name !== a.name).name);
        });
        b.dataset.sure = "1"; b.textContent = sure;
        setTimeout(() => { delete b.dataset.sure; b.textContent = text; }, 4000);
      }, "danger", title));
    }
    box.append(main, row);
    return box;
  }
  _choose(name) {
    this.show("start");
    if (name !== (this.loading || this.hello.current)) this.actions.aircraft(name);
  }
  _edit(a, step) { if (a.damaged) this.message(a.problems[0]); else this.actions.edit(a.name, step); }
  async _change(fn) {
    this.message("");
    try { await fn(); } catch (e) { this.message(e.message); }
    this.actions.refresh();
    this._aircraftPage();
  }
  async _create(start) {
    try {
      const a = await api("/hangar", { method: "POST", json: { title: $("new-name").value.trim() || (start === "quad" ? "My quad" : "My aircraft"), start } });
      $("new-aircraft").close();
      this.actions.edit(a.name);
    } catch (e) { $("new-message").textContent = e.message; }
  }
  _map(f, w, editable) {
    const h = this.hello, box = el("div", `option own${w && w.name === h.world.name ? " active" : ""}`), main = el("button", "option-main"), pic = el("span", "picture"), img = el("img");
    box.dataset.map = f.name;
    img.alt = ""; pic.append(img);
    if (w) picture(img, () => worldPicture(w));
    main.append(pic, el("span", "card-name", f.title), el("p", "", w ? w.description : "Its file was never valid, so there is nothing to show yet."));
    if (f.problems.length) main.append(el("p", "warn", `The file has an error in line ${f.problems[0].line}.${w ? " The last valid version flies." : ""}`));
    if (w && w.course) { const facts = el("span", "facts"); fillFacts(facts, [["Gates", String(w.gates.length - 1)], ["Course length", `${w.laps ? `${w.laps} × ` : ""}${courseLength(w)} m`], ...(w.suits.length ? [["Made for", this._suits(w)]] : [])]); main.append(facts); }
    main.addEventListener("click", () => { if (!w) return this._editMap(f.name); if (w.name !== h.world.name) this.actions.world(w.name); });
    box.append(main);
    if (!editable) return box;
    const button = (text, go, cls = "") => { const b = el("button", `ed-button ${cls}`, text); b.addEventListener("click", () => go(b)); return b; };
    const row = el("div", "btnrow");
    row.append(button("Edit", () => this._editMap(f.name)));
    if (f.flies) row.append(button("Copy", () => this._newMap(`${f.title} (copy)`, f.name)));
    if (f.own && (f.changed || !f.shipped)) {
      const land = !f.shipped && w && w.landscape && h.worlds.filter((x) => x.landscape === w.landscape).length === 1;
      const [text, sure] = f.shipped ? ["Reset", "Drop your changes?"] : ["Delete", land ? "Delete map and landscape?" : "Delete this map?"];
      row.append(button(text, async (b) => {
        if (!b.dataset.sure) { b.dataset.sure = "1"; b.textContent = sure; setTimeout(() => { delete b.dataset.sure; b.textContent = text; }, 4000); return; }
        try { await api(`/maps/${f.name}${land ? "?landscape=1" : ""}`, { method: "DELETE" }); } catch (e) { return this.mapMessage(e.message); }
        if (f.name === h.world.name) this.actions.world(f.shipped ? f.name : "flat"); else this.actions.refresh();
      }, "danger"));
    }
    box.append(row);
    return box;
  }
  async _newMap(title, like) {
    $("new-map").close();
    try { this._editMap((await api("/maps", { method: "POST", json: { title, like } })).name); } catch (e) { this.mapMessage(e.message); }
  }
  // The server answers when the preview of the place is there.
  async _newSwiss() {
    const say = (text, bad) => { $("new-map-message").textContent = text; $("new-map-message").classList.toggle("warn", !!bad); }, go = $("new-map-go");
    go.disabled = true; say("Fetching terrain, photo, trees and houses of this place. That usually takes less than half a minute…");
    try {
      const { name } = await api("/maps", { method: "POST", json: { title: $("new-map-name").value.trim() || "My map", place: $("new-map-place").value, size: Number($("new-map-size").value) } });
      say(""); $("new-map").close(); this._editMap(name);
    } catch (e) { say(e.message, true); }
    go.disabled = false;
  }
  _askMap(swiss) {
    $("new-map-message").textContent = swiss || ""; $("new-map-message").classList.remove("warn");
    for (const id of ["new-map-place", "new-map-size", "new-map-go"]) $(id).disabled = !!swiss;
    $("new-map").showModal();
  }
  _pictured(name) { // a new picture is there: show it
    for (const img of [...document.querySelectorAll(`[data-map="${name}"] img`), ...(this.hello && this.hello.world.name === name ? [$("map-img")] : [])]) picture(img, () => worldPicture((this.hello.worlds || []).find((w) => w.name === name) || this.hello.world));
  }
  async _editMap(name) {
    this.mapMessage("");
    const current = () => this.hello.world.name === name;
    try {
      await openMap(name, { closed: () => (current() ? this.actions.world(name) : this.actions.refresh()), fly: (n) => { if (!current()) this.actions.world(n); this.show("start"); this.actions.fly(); } });
    } catch (e) { this.mapMessage(e.message); }
  }
  mapMessage(text) { $("map-message").textContent = text; }
  message(text) { $("menu-message").textContent = text; }

  async _mapPage() {
    const h = this.hello, worlds = new Map(h.worlds.map((w) => [w.name, w]));
    let files = { maps: h.worlds.map((w) => ({ name: w.name, title: w.title, problems: [] })), editable: false };
    try { files = await api("/maps"); } catch (e) { this.mapMessage(e.message); }
    const tiles = files.maps.map((f) => this._map(f, worlds.get(f.name), files.editable));
    if (files.editable) {
      const add = el("button", "option new");
      add.append(el("span", "plus", "+"), el("span", "card-name", "New map"), el("p", "", "By hand on flat ground, or a real place in Switzerland."));
      add.addEventListener("click", () => this._askMap(files.swiss));
      tiles.unshift(add);
    }
    $("map-grid").replaceChildren(...tiles);
    $("spawn-row").replaceChildren(...((h.info && h.info.spawns) || []).map((s) => {
      const b = el("button", "choice");
      b.dataset.value = s;
      b.append(el("b", "", spawnName(s)), el("span", "", (SPAWNS[s] || ["", ""])[1]));
      b.addEventListener("click", () => this.actions.spawn(s));
      return b;
    }));
    this.setSpawn(this.spawn);
  }
}
