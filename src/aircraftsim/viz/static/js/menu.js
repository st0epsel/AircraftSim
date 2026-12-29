// Start screen: four cards (aircraft, map, fly, analyze) and the pages behind the first two.
import { api } from "./api.js";
import { aircraftPicture, worldPicture } from "./pictures.js";

const $ = (id) => document.getElementById(id);
export const SPAWNS = {
  air: ["In the air", "Trimmed level flight above the runway."],
  runway: ["Runway", "Standing at the start of the runway."],
  launch: ["Hand launch", "Thrown at head height."],
  ground: ["On the ground", "Resting on the ground."],
  floor: ["Floor behind the gate", "Resting on the ground, facing the start gate. The clock starts after the countdown."],
  gate: ["Start gate", "Already flying, in the start gate. The clock starts at zero."],
};
export const spawnName = (s) => (SPAWNS[s] || [s])[0];

const mass = (kg) => (kg < 1 ? `${(kg * 1000).toFixed(0)} g` : `${kg.toFixed(kg < 100 ? 1 : 0)} kg`);
const size = (m) => (m < 1 ? `${(m * 100).toFixed(0)} cm` : `${m.toFixed(2)} m`);

const minutes = (s) => (s.endurance ? [["Battery lasts", `${(s.endurance / 60).toFixed(0)} min`]] : []);
// Basic characteristics as [label, value]; the first three go on the start screen.
function facts(v) {
  if (!v.stats) return [];
  const s = v.stats;
  if (v.kind === "multirotor") {
    return [["Weight", mass(s.mass)], ["Motor to motor", size(s.diagonal)], ["Thrust / weight", s.thrust_to_weight.toFixed(1)],
      ["Rotors", `${s.rotors} × ${size(s.rotor_diameter)}`], ...(v.controller ? [["Controller", v.controller]] : []), ...minutes(s)];
  }
  return [["Weight", mass(s.mass)], ["Wing span", size(s.span)], ["Cruise speed", `${s.cruise_speed.toFixed(0)} m/s`],
    ["Length", size(s.length)], ["Wing area", `${s.wing_area.toFixed(s.wing_area < 10 ? 2 : 1)} m²`],
    ["Wing loading", `${s.wing_loading.toFixed(1)} kg/m²`], ["Aspect ratio", s.aspect_ratio.toFixed(1)], ...minutes(s)];
}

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
    this.own = []; // aircraft of the hangar, finished or not
    document.querySelectorAll("#new-aircraft [data-kind]").forEach((b) => b.addEventListener("click", () => this._create(b.dataset.kind)));
    $("card-aircraft").addEventListener("click", () => this.show("aircraft"));
    $("card-map").addEventListener("click", () => this.show("map"));
    $("card-fly").addEventListener("click", () => actions.fly());
    $("card-analyze").addEventListener("click", () => actions.analyze());
    $("menu-controllers").addEventListener("click", () => actions.controllers());
    $("menu-ghosts").addEventListener("click", () => this.show("ghosts"));
    $("menu-settings").addEventListener("click", () => actions.settings());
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

  setGhost(text) { this.ghost = text; if (this.hello) this.setSpawn(this.spawn); }

  // Who the course was made for, as short names.
  _suits(world) {
    const names = world.suits.map((s) => (this.hello.vehicles.find((v) => v.name === s) || { title: s }).title.replace(/\s*([(,:]|\d[\d.]* m\b).*$/, ""));
    return [...new Set(names)].join(", ");
  }

  // While an aircraft is being loaded: the note covers its picture, on the card (which already
  // shows the new one) and on its tile. Only flying has to wait for it.
  setLoading(vehicle) {
    this.loading = vehicle ? vehicle.name : null;
    $("menu-loading").classList.toggle("hidden", !vehicle);
    $("card-fly").disabled = !!vehicle;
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
    if (course && !w.suits.includes(this.hello.current)) lines.push(["wide warn", `This course was made for: ${this._suits(w)}.`]);
    lines.push(["wide", course ? `Race with ${w.gates.length - 1} gates${w.laps ? `, ${w.laps} laps` : ""}. Ghost: ${this.ghost || "none"}.` : "Free flight, no race."]);
    if (this.hello.code) lines.push(["wide", `Flown by your code: ${this.hello.code.replace(/^\w+\//, "")}.`]);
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

  // Your own aircraft: also those that can't fly yet, with buttons to change them.
  async _ownAircraft() {
    try { this.own = (await api("/hangar")).aircraft; } catch (e) { return this.message(e.message); }
    const h = this.hello, add = el("button", "option new");
    add.append(el("span", "plus", "+"), el("span", "card-name", "New aircraft"), el("p", "", "Import your own model, or start from a quad."));
    add.addEventListener("click", () => { $("new-name").value = ""; $("new-message").textContent = ""; $("new-aircraft").showModal(); });
    $("own-grid").replaceChildren(...this.own.map((a) => {
      const v = h.vehicles.find((x) => x.name === a.name), box = el("div", "option own"), main = el("button", "option-main");
      box.dataset.aircraft = a.name;
      const pic = el("span", "picture"), img = el("img"), f = el("span", "facts");
      img.alt = ""; pic.append(img);
      if (a.visual) picture(img, () => aircraftPicture(a.visual));
      main.append(pic, el("span", "card-name", a.title), el("p", a.ready ? "" : "warn", a.ready ? a.description || "Your own aircraft." : `Not finished: ${a.problems[0] || ""}`), f);
      if (v) fillFacts(f, facts(v));
      main.addEventListener("click", () => { if (!v) return this._edit(a); this._choose(a.name); });
      const button = (text, go, cls = "") => { const b = el("button", `ed-button ${cls}`, text); b.addEventListener("click", () => go(b)); return b; };
      const row = el("div", "btnrow");
      row.append(button("Edit", () => this._edit(a)), button("Controls", () => this._edit(a, "controls")), button("Copy", () => this._change(async () => {
        this.actions.copied(a.name, (await api(`/hangar/${a.name}/duplicate`, { method: "POST", json: {} })).name);
      })), button("Delete", (b) => {
        if (b.dataset.sure) return this._change(async () => { await api(`/hangar/${a.name}`, { method: "DELETE" }); this.actions.deleted(a.name); if (a.name === h.current) this.actions.aircraft(h.vehicles.find((x) => !x.own).name); });
        b.dataset.sure = "1"; b.textContent = "Delete for good?";
        setTimeout(() => { delete b.dataset.sure; b.textContent = "Delete"; }, 4000);
      }, "danger"));
      box.append(main, row);
      return box;
    }), add);
    this._marks();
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
    this._ownAircraft();
  }
  async _create(kind) {
    try {
      const a = await api("/hangar", { method: "POST", json: { title: $("new-name").value.trim() || (kind === "multirotor" ? "My quad" : "My aircraft"), kind } });
      $("new-aircraft").close();
      this.actions.edit(a.name);
    } catch (e) { $("new-message").textContent = e.message; }
  }
  message(text) { $("menu-message").textContent = text; }

  _aircraftPage() {
    const h = this.hello;
    this._ownAircraft();
    $("aircraft-grid").replaceChildren(...h.vehicles.filter((v) => !v.own).map((v) => {
      const b = this._option(false, () => aircraftPicture(v.visual), v.title, v.description || "", facts(v), () => this._choose(v.name));
      if (!v.copy) { b.dataset.aircraft = v.name; return b; }
      // In the editor's format: a copy becomes your own aircraft.
      const box = el("div", "option own"), row = el("div", "btnrow"), copy = el("button", "ed-button", "Copy to My Aircraft");
      b.className = "option-main"; box.dataset.aircraft = v.name;
      copy.addEventListener("click", () => this._change(async () => {
        const to = (await api(`/hangar/${v.name}/duplicate`, { method: "POST", json: {} })).name;
        this.actions.copied(v.name, to);
        this.message("Copied. It is under My Aircraft now, where you can change it.");
      }));
      row.append(copy); box.append(b, row);
      return box;
    }));
    this._marks();
  }

  _mapPage() {
    const h = this.hello;
    $("map-grid").replaceChildren(...h.worlds.map((w) =>
      this._option(w.name === h.world.name, () => worldPicture(w), w.title, w.description,
        w.course ? [["Gates", String(w.gates.length - 1)], ["Course length", `${w.laps ? `${w.laps} × ` : ""}${courseLength(w)} m`], ["Made for", this._suits(w)]] : null, () => {
        if (w.name !== h.world.name) this.actions.world(w.name);
      })));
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
