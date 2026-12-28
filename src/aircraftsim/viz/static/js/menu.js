// Start screen: four cards (aircraft, map, fly, analyze) and the pages behind the first two.
import { aircraftPicture, worldPicture } from "./pictures.js";

const $ = (id) => document.getElementById(id);
export const SPAWNS = {
  air: ["In the air", "Trimmed level flight above the runway."],
  runway: ["Runway", "Standing at the start of the runway."],
  launch: ["Hand launch", "Thrown at head height."],
  ground: ["On the ground", "Resting on the ground."],
  gate: ["Start gate", "Already flying, in the start gate. The clock starts at zero."],
};
export const spawnName = (s) => (SPAWNS[s] || [s])[0];

const mass = (kg) => (kg < 1 ? `${(kg * 1000).toFixed(0)} g` : `${kg.toFixed(kg < 100 ? 1 : 0)} kg`);
const size = (m) => (m < 1 ? `${(m * 100).toFixed(0)} cm` : `${m.toFixed(2)} m`);

// Basic characteristics as [label, value]; the first three go on the start screen.
function facts(v) {
  const s = v.stats || {};
  if (v.kind === "multirotor") {
    return [["Weight", mass(s.mass)], ["Motor to motor", size(s.diagonal)], ["Thrust / weight", s.thrust_to_weight.toFixed(1)],
      ["Rotors", `${s.rotors} × ${size(s.rotor_diameter)}`]];
  }
  return [["Weight", mass(s.mass)], ["Wing span", size(s.span)], ["Cruise speed", `${s.cruise_speed.toFixed(0)} m/s`],
    ["Length", size(s.length)], ["Wing area", `${s.wing_area.toFixed(s.wing_area < 10 ? 2 : 1)} m²`],
    ["Wing loading", `${s.wing_loading.toFixed(1)} kg/m²`], ["Aspect ratio", s.aspect_ratio.toFixed(1)]];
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
function drain() {
  const [img, make] = queue[0];
  try { img.src = make(); } catch (e) { console.warn("picture failed", e); }
  queue.shift();
  if (queue.length) setTimeout(drain, 0);
}

export class Menu {
  // actions: aircraft(name), world(name), spawn(name), fly(), settings(), controls(), ghosts(), analyze()
  constructor(actions) {
    this.actions = actions;
    this.hello = null;
    this.loading = false;
    $("card-aircraft").addEventListener("click", () => this.show("aircraft"));
    $("card-map").addEventListener("click", () => this.show("map"));
    $("card-fly").addEventListener("click", () => actions.fly());
    $("card-analyze").addEventListener("click", () => actions.analyze());
    $("menu-ghosts").addEventListener("click", () => this.show("ghosts"));
    $("menu-settings").addEventListener("click", () => actions.settings());
    $("menu-controls").addEventListener("click", () => actions.controls());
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

  setLoading(text) {
    this.loading = !!text;
    $("menu-loading").classList.toggle("hidden", !text);
    $("menu-loading-text").textContent = text || "";
    $("card-fly").disabled = !!text;
  }

  // Take over what the server says is selected.
  update(hello, spawn) {
    this.hello = hello;
    this.spawn = spawn;
    const v = hello.vehicles.find((x) => x.name === hello.current), w = hello.world;
    if (!v || !w) return;
    $("aircraft-name").textContent = v.title;
    fillFacts($("aircraft-facts"), facts(v).slice(0, 3));
    picture($("aircraft-img"), () => aircraftPicture(v.visual));
    $("map-name").textContent = w.title;
    $("map-facts").replaceChildren(el("span", "wide", w.description));
    picture($("map-img"), () => worldPicture(w));
    this.setSpawn(spawn);
    if (!$("menu-aircraft").classList.contains("hidden")) this._aircraftPage();
    if (!$("menu-map").classList.contains("hidden")) this._mapPage();
  }

  setSpawn(spawn) {
    this.spawn = spawn;
    $("fly-name").textContent = spawn === "gate" ? "Start gate" : `Start: ${spawnName(spawn)}`;
    const w = this.hello.world, course = !!w.course, lines = [];
    if (course && !w.suits.includes(this.hello.current)) lines.push(["wide warn", `This course was made for: ${this._suits(w)}.`]);
    lines.push(["wide", course ? `Race with ${w.gates.length - 1} gates. Ghost: ${this.ghost || "none"}.` : "Free flight, no race."]);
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

  _aircraftPage() {
    const h = this.hello;
    $("aircraft-grid").replaceChildren(...h.vehicles.map((v) =>
      this._option(v.name === h.current, () => aircraftPicture(v.visual), v.title, v.description || "", facts(v), () => {
        if (this.loading) return;
        this.show("start");
        if (v.name !== h.current) this.actions.aircraft(v.name);
      })));
  }

  _mapPage() {
    const h = this.hello;
    $("map-grid").replaceChildren(...h.worlds.map((w) =>
      this._option(w.name === h.world.name, () => worldPicture(w), w.title, w.description,
        w.course ? [["Gates", String(w.gates.length - 1)], ["Course length", `${courseLength(w)} m`], ["Made for", this._suits(w)]] : null, () => {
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
