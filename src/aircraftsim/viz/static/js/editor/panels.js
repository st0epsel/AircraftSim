// The steps of the editor. Each one fills the panel on the right; `ed` is the Editor.
import { api } from "../api.js";
import { COLORS, legend, lineChart, table } from "./chart.js";
import { Form, button, gram, h, metre, section } from "./forms.js";
import { sticks } from "./sticks.js";
import { lookInside, meshSettings } from "./grid.js";
import { convergence, ownTest, tunnelMap } from "./tunnel.js";

const ROLES = [["wing", "Wing"], ["tail", "Horizontal tail"], ["fin", "Fin, winglet"], ["surface", "Control surface"], ["fuselage", "Fuselage"],
  ["wheel", "Wheel"], ["skid", "Skid"], ["pin", "Hinge pin (no weight)"], ["other", "Other"]];
const AXES = [["+x", "+X"], ["-x", "−X"], ["+y", "+Y"], ["-y", "−Y"], ["+z", "+Z"], ["-z", "−Z"]];
const KINDS = { battery: ["Battery", "batteries"], esc: ["ESC", "escs"], motor: ["Motor", "motors"], servo: ["Servo", "servos"], receiver: ["Receiver", "other"], light: ["Light", "other"],
  camera: ["FPV camera", "other"], chase: ["Following camera", "other"], ballast: ["Ballast", "other"] };
const pct = (x) => `${(100 * x).toFixed(0)} %`;

// ------------------------------------------------------------------------------- 1 import
function importStep(ed, f) {
  const src = ed.state.spec.source, files = src.files.length ? src.files : ed.state.files;
  const input = h("input", { type: "file", accept: ".stl", multiple: true, class: "hidden", onchange: () => { ed.importFiles([...input.files]); input.value = ""; } });
  const drop = h("button", { type: "button", class: "drop-zone", disabled: ed.readonly, onclick: () => input.click() },
    h("b", { text: files.length ? "Replace the model" : "Drop STL files here" }), h("span", { text: "or click to choose. Several files at once: one per part." }));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  const again = (change) => ed.importAgain({ files, unit: src.unit, forward: src.forward, up: src.up, ...change });
  const pick = (label, key, options) => {
    const sel = h("select", { disabled: ed.readonly, onchange: () => again({ [key]: sel.value }) }, ...options.map(([v, text]) => h("option", { value: v, text })));
    sel.value = src[key];
    return f.row(label, sel);
  };
  const size = ed.size();
  return [
    section("Name",
      f.text({ label: "Aircraft", key: "title", get: () => ed.doc.title, set: (v, d) => { d.title = v; } }),
      f.text({ label: "Description", key: "description", max: 300, get: () => ed.doc.description, set: (v, d) => { d.description = v; } }),
      colour(ed, f)),
    section("Model", ed.doc.kind === "multirotor" ? h("p", { class: "hint", text: "A model is optional for a quad: it gives the picture, the drag and the weight of the frame." }) : null, drop, input,
      files.length ? h("p", { class: "hint", text: files.join(", ") }) : null),
    size && section("Size and direction",
      h("p", { class: "hint", text: "STL files carry no unit and no directions. These are guesses: the green arrow has to point where the nose points, and the size has to be right." }),
      h("div", { class: "ed-size" }, ...[["Length", size[0]], ["Span", size[1]], ["Height", size[2]]].map(([k, v]) => h("div", {}, h("small", { text: k }), h("b", { text: metre(v) })))),
      pick("Unit in the file", "unit", [["mm", "Millimetres"], ["cm", "Centimetres"], ["m", "Metres"], ["in", "Inches"]]),
      pick("Forward is", "forward", AXES), pick("Up is", "up", AXES)),
  ];
}
function colour(ed, f) {
  const input = h("input", { type: "color", disabled: ed.readonly, oninput: () => ed.edit("color", (d) => { d.color = input.value; }) });
  f.live(() => { input.value = ed.doc.color; });
  return f.row("Colour", input);
}

// ------------------------------------------------------------------------------- 2 bodies
function bodyStep(ed, f) {
  const materials = ed.catalogue.materials || [], at = (i, d = ed.doc) => d.bodies[i];
  const options = (i) => () => { const m = at(i).material, known = !m || materials.some((x) => x.name === m); return [["", "Material …"], ...(known ? [] : [[m, m]]), ...materials.map((x) => [x.name, x.name, x.group])]; };
  // A weight that was typed in is a measurement: a new material doesn't change it.
  const use = (i) => (v, d) => {
    const m = materials.find((x) => x.name === v), b = d.bodies[i];
    b.material = v;
    if (!m) { b.density = null; b.computed = false; } else { Object.assign(b, { density: m.density, wall: m.wall, fill: m.fill }); b.computed = b.computed || !b.mass; }
  };
  const list = h("div", { class: "ed-list" }, ...ed.doc.bodies.map((_, i) => {
    const row = h("div", { class: "ed-item body", onclick: () => ed.select({ type: "body", id: i }) },
      f.text({ label: "", key: `name ${i}`, get: () => at(i).name, set: (v, d) => { at(i, d).name = v; } }),
      f.select({ key: `role ${i}`, options: ROLES, get: () => at(i).role, set: (v, d) => { at(i, d).role = v; } }),
      f.select({ key: `material ${i}`, options: options(i), get: () => at(i).material || "", set: use(i) }),
      f.number({ label: "", unit: "g", key: `mass ${i}`, scale: 1000, min: 0, digits: 1, hint: "Typed in, or worked out from the material", get: () => at(i).mass, set: (v, d) => { at(i, d).mass = v; at(i, d).computed = false; } }));
    row.querySelector("input").setAttribute("aria-label", "Name"); row.querySelector("input").title = "Name: click to change it";
    f.live(() => { row.classList.toggle("active", ed.isSelected("body", i)); row.classList.toggle("computed", !!at(i).computed); });
    return row;
  }));
  // The details follow the selection without the list being built again: a field keeps its cursor.
  const details = h("div", {});
  let shown = null, sub = null;
  f.live(() => {
    const i = ed.sel && ed.sel.type === "body" ? ed.sel.id : null, now = i === null ? "" : `${i} ${at(i).material} ${at(i).computed}`;
    if (now !== shown) { shown = now; sub = new Form(f.edit, f.readonly); details.replaceChildren(...(i === null ? [] : [bodyDetails(ed, sub, i)])); }
    sub.refresh();
  });
  return [
    section(null, h("p", { class: "hint", text: "Name each body, say what it is, and give its material, its weight, or both. A weight you type in counts; without one it follows from the material." }), list,
      f.output("All bodies", () => gram(ed.doc.bodies.reduce((a, b) => a + b.mass, 0)))),
    details,
  ];
}
function bodyDetails(ed, f, i) {
  const now = () => ed.doc.bodies[i], g = ed.state.bodies[i], b = now(), set = (k) => (v, d) => { d.bodies[i][k] = v; };
  const solid = () => (now().density && g.volume ? now().density * g.volume : null);
  return section(b.name,
    b.density ? f.check({ label: "Work out the weight from the material", key: `computed ${i}`, get: () => now().computed, set: set("computed") }) : null,
    b.density ? f.number({ label: "Density", unit: "g/cm³", key: `density ${i}`, scale: 1e-3, digits: 3, min: 0.001, max: 25, step: 0.01, get: () => now().density, set: set("density") }) : null,
    b.computed ? f.number({ label: "Solid skin", unit: "mm", key: `wall ${i}`, scale: 1000, digits: 2, min: 0, max: 100, step: 0.1, get: () => now().wall, set: set("wall"), hint: "For prints: number of walls times nozzle width. 0 for foam, wood and metal." }) : null,
    b.computed ? f.number({ label: "Inside filled", unit: "%", key: `fill ${i}`, scale: 100, digits: 0, min: 0, max: 100, step: 5, get: () => now().fill, set: set("fill"), hint: "100 % is solid, 0 % hollow." }) : null,
    b.computed ? null : f.check({ label: "Hollow: all the weight is in the skin", key: `hollow ${i}`, get: () => now().hollow, set: set("hollow") }),
    f.output("Weight", () => gram(now().mass)),
    f.output(b.density ? "If it were solid" : "Average density", () => (b.density ? solid() && gram(solid()) : now().mass && g.volume ? `${((now().mass / g.volume) / 1000).toFixed(3)} g/cm³` : null)),
    f.output("Volume, skin", () => `${(g.volume * 1e6).toFixed(g.volume < 1e-5 ? 1 : 0)} cm³, ${(g.area * 100).toFixed(g.area < 0.1 ? 2 : 1)} dm²`),
    !b.computed && b.density ? f.output("Your weight against solid", () => (solid() && now().mass ? pct(now().mass / solid()) : null)) : null,
    h("p", { class: "hint", text: b.computed ? "Typical values: foam, wood and filling vary a lot. If you can weigh the part, type its weight in." : "The weight is spread evenly over the body." }),
    g.closed ? null : h("p", { class: "hint warn", text: "This body has gaps in its surface, so it has no exact volume. Its outer hull is used instead." }));
}

// -------------------------------------------------------------------------- 3 electronics
function partStep(ed, f) {
  const quad = ed.doc.kind === "multirotor", p = ed.part();
  const list = h("div", { class: "ed-list" }, ...ed.doc.parts.map((q) => {
    const row = h("div", { class: "ed-item part", onclick: () => ed.select({ type: "part", id: q.id }) }, h("i", { class: `dot ${q.kind}` }), h("b", { text: q.name }), h("span", { text: q.kind === "chase" ? "" : gram(q.mass + (q.propeller ? q.propeller.mass : 0)) }));
    if (q.color) row.firstChild.style.background = q.color;
    f.live(() => row.classList.toggle("active", ed.isSelected("part", q.id)));
    return row;
  }));
  const add = h("div", { class: "ed-adds" }, ...Object.entries(KINDS).map(([kind, [name]]) => button(`+ ${name}`, () => ed.addPart(kind), { disabled: ed.readonly })));
  const power = () => ed.state.report.power;
  return [
    section(null, h("p", { class: "hint", text: "Add the electronics and drag them into place; “Rotate” above the picture turns them. The weights shift the centre of gravity (black and white ball)." }), add, list),
    p && partDetails(ed, f, p, quad),
    section("Full throttle, standing still",
      f.output("Thrust", () => power() && `${power().thrust.toFixed(1)} N = ${gram(power().thrust / 9.80665)}`),
      f.output("Thrust / weight", () => power() && ed.state.report.mass ? (power().thrust / 9.80665 / ed.state.report.mass).toFixed(2) : null),
      f.output("Battery current", () => power() && `${power().current.toFixed(0)} A`),
      f.output("Battery voltage", () => power() && `${power().voltage.toFixed(1)} V`),
      f.output("Propeller speed", () => power() && `${Math.round(power().rpm / 10) * 10} rpm`),
      f.output("Flight time", () => ed.state.report.endurance ? `about ${ed.state.report.endurance.toFixed(0)} min (${quad ? "hovering" : "cruising"})` : null)),
  ];
}
const byName = (a, b) => (a.name < b.name ? -1 : 1);
function partDetails(ed, f, p, quad) {
  const id = p.id, now = () => ed.doc.parts.find((x) => x.id === id) || p, inDoc = (d) => d.parts.find((x) => x.id === id);
  const kinds = ed.catalogue[KINDS[p.kind][1]].filter((e) => !e.kind || e.kind === p.kind);
  const names = kinds.map((e) => [e.name, e.name]);
  const data = (label, key, unit, digits, min, scale = 1) => f.number({ label, unit, key: `${id} ${key}`, digits, min, scale, get: () => now().data[key], set: (v, d) => { inDoc(d).data[key] = v; } });
  const own = { battery: [data("Cells", "cells", "S", 0, 1), data("Capacity", "capacity", "mAh", 0, 10, 1000), data("Resistance", "R", "mΩ", 1, 0.1, 1000), data("Rating", "c_rating", "C", 0, 1), data("Cut-off per cell", "v_cut", "V", 2, 2.5)],
    esc: [data("Largest current", "i_max", "A", 0, 1), data("Resistance", "R", "mΩ", 1, 0, 1000)],
    motor: [data("Kv", "kv", "rpm/V", 0, 10), data("Resistance", "R", "mΩ", 1, 1, 1000), data("No-load current", "i0", "A", 2, 0), data("Largest current", "i_max", "A", 0, 1), data("Diameter", "diameter", "mm", 1, 1, 1000)] }[p.kind] || [];
  const axis = (label, i, sign) => f.number({ label, unit: "mm", key: `${id} pos`, scale: 1000 * sign, digits: 1, get: () => now().pos[i], set: (v, d) => { inDoc(d).pos[i] = v; } });
  const box = section(KINDS[p.kind][0],
    f.select({ label: "Type", key: `${id} type`, options: () => (names.some(([v]) => v === now().name) ? names : [[now().name, `${now().name} (own)`], ...names]), get: () => now().name,
      set: (v, d) => { const e = kinds.find((x) => x.name === v); if (e) Object.assign(inDoc(d), JSON.parse(JSON.stringify({ name: e.name, mass: e.mass, size: e.size, data: e.data || {}, color: e.color || "", source: e.source || "" }))); } }),
    p.kind === "chase" ? null : f.number({ label: "Weight", unit: "g", key: `${id} mass`, scale: 1000, digits: 1, min: 0, get: () => now().mass, set: (v, d) => { inDoc(d).mass = v; } }),
    axis("Behind the nose", 0, -1), axis("To the right", 1, 1), axis("Up", 2, -1));
  if (p.kind === "motor") {
    box.append(propellerRow(ed, f, id, now, inDoc));
    if (!quad) {
      box.append(
        f.number({ label: "Thrust line up", unit: "°", key: `${id} tilt`, digits: 1, min: -180, max: 180, get: () => now().tilt, set: (v, d) => { inDoc(d).tilt = v; }, hint: "0: straight ahead. 90: straight up." }),
        f.number({ label: "Thrust line right", unit: "°", key: `${id} toe`, digits: 1, min: -90, max: 90, get: () => now().toe, set: (v, d) => { inDoc(d).toe = v; } }),
        f.check({ label: "Propeller turns the other way round", key: `${id} rev`, get: () => now().reverse, set: (v, d) => { inDoc(d).reverse = v; } }));
    }
  }
  if (p.kind !== "motor") {
    const turn = (label, i, hint) => f.number({ label, unit: "°", key: `${id} rot`, digits: 1, min: -180, max: 180, step: 5, hint, get: () => (ed.view ? ed.view._rot(now())[i] : 0), set: (v, d) => { const q = inDoc(d), all = [...ed.view._rot(q)]; all[i] = v; q.rot = all; if (q.data.aim) q.data.aim = 0; } });
    box.append(h("h4", { text: "Rotation" }), turn("Roll", 0, "To the right"), turn("Pitch", 1, "Front up"), turn("Yaw", 2, "Front to the right"));
  }
  if (["camera", "chase"].includes(p.kind)) {
    box.append(f.number({ label: "Field of view", unit: "°", key: `${id} fov`, digits: 0, min: 10, max: 150, step: 5, hint: "From the lower to the upper edge of the picture", get: () => now().data.fov, set: (v, d) => { inDoc(d).data.fov = v; } }));
    if (p.kind === "chase") box.append(f.check({ label: "Always look at the aircraft", key: `${id} aim`, get: () => !!now().data.aim, set: (v, d) => { const q = inDoc(d); if (!v) q.rot = [...ed.view._rot(q)]; q.data.aim = v ? 1 : 0; } }));
    box.append(h("p", { class: "hint", text: p.kind === "camera" ? "The view “Cockpit” looks through this camera. The small picture shows what it sees." : "The view “Follow” flies along here, behind the flight path. It isn't a real part and weighs nothing." }));
  }
  if (own.length) box.append(h("details", {}, h("summary", { text: "Data" }), ...own, now().source ? h("p", { class: "hint", text: `Source: ${now().source}` }) : null));
  const single = ["camera", "chase"].includes(p.kind), mirror = button("Mirror to the other side", () => ed.mirrorPart(id));
  f.live(() => { mirror.disabled = ed.readonly || Math.abs(now().pos[1]) < 0.002; }); // in the middle there is no other side
  box.append(h("div", { class: "btnrow" }, single ? null : mirror, single ? null : button("Copy", () => ed.copyPart(id), { disabled: ed.readonly }), button("Remove", () => ed.removePart(id), { disabled: ed.readonly, class: "ed-button danger" })));
  return box;
}
function propellerRow(ed, f, id, now, inDoc) {
  const stored = () => [...ed.catalogue.propellers].sort(byName), copy = (e) => ({ name: e.name, diameter: e.diameter, pitch: e.pitch, mass: e.mass, CT: e.CT, CP: e.CP, source: e.source || "" });
  const options = () => { const n = stored().map((e) => [e.name, e.name]), p = now().propeller; return [...(p ? [] : [["", "choose…"]]), ...(p && !n.some(([v]) => v === p.name) ? [[p.name, p.name]] : []), ...n]; };
  const use = (e) => ed.edit(`${id} prop`, (d) => { inDoc(d).propeller = copy(e); }, { render: true });
  const row = f.select({ label: "Propeller", key: `${id} prop`, options, get: () => (now().propeller || { name: "" }).name, set: (v, d) => { const e = stored().find((x) => x.name === v); if (e) inDoc(d).propeller = copy(e); } });
  const message = h("p", { class: "hint" }), found = h("div", { class: "ed-found" }), search = h("input", { type: "search", placeholder: "for example: apce 9x6" });
  const more = h("details", { class: "ed-more" }, h("summary", { text: "More propellers" }),
    h("p", { class: "hint", text: "Measured propellers of the University of Illinois (UIUC). The one you choose is downloaded and kept." }), search, message, found, ownPropeller(ed, use));
  let index = null;
  const show = () => {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    const hits = Object.entries(index || {}).filter(([k, t]) => words.every((w) => `${k} ${t}`.toLowerCase().includes(w)));
    message.textContent = index ? `${hits.length} propellers${hits.length > 40 ? ", the first 40 shown" : ""}` : "";
    found.replaceChildren(...hits.slice(0, 40).map(([k, t]) => button(t, async () => {
      message.textContent = `Downloading ${t} …`;
      try { const e = await api(`/parts/uiuc/${encodeURIComponent(k)}`, { method: "POST" }); await ed.loadCatalogue(); use(e); } catch (err) { message.textContent = `${err.message}. The stored propellers work without internet.`; }
    }, { disabled: ed.readonly })));
  };
  more.addEventListener("toggle", async () => {
    if (!more.open || index) return;
    message.textContent = "Loading the list …";
    try { index = await api("/parts/uiuc"); show(); } catch (err) { message.textContent = `${err.message}. The stored propellers work without internet.`; }
  });
  search.addEventListener("input", show);
  return h("div", {}, row, more);
}
function ownPropeller(ed, use) {
  const field = (placeholder, type = "text") => h("input", { type, placeholder, step: "any" });
  const name = field("Name"), d = field("Diameter in", "number"), p = field("Pitch in", "number"), message = h("p", { class: "hint" });
  const text = h("textarea", { rows: 5, placeholder: "J CT CP eta\n0.1 0.100 0.045 0.22\n0.3 0.080 0.044 0.55\n…" });
  return h("details", {}, h("summary", { text: "Own measured values" }), h("div", { class: "ed-own" }, name, d, p), text, message, button("Save and use", async () => {
    try {
      const e = await api("/parts/propeller", { method: "POST", json: { name: name.value, diameter: d.value * 0.0254, pitch: p.value * 0.0254, text: /^\s*J/i.test(text.value) ? text.value : `J CT CP\n${text.value}` } });
      await ed.loadCatalogue(); use(e);
    } catch (err) { message.textContent = err.message; }
  }, { disabled: ed.readonly }));
}

// ----------------------------------------------------------------------- 4 control surfaces
const PRESETS = { roll: "Roll", pitch: "Pitch", yaw: "Yaw", flap: "Flap" };
function surfaceStep(ed, f) {
  const doc = ed.doc, used = new Set(doc.surfaces.map((s) => s.body));
  const free = doc.bodies.map((b, i) => [i, b]).filter(([i, b]) => b.role === "surface" && !used.has(i));
  const wings = doc.bodies.map((b, i) => [i, b]).filter(([, b]) => ["wing", "tail", "fin"].includes(b.role));
  const s = ed.surface();
  const list = h("div", { class: "ed-list" }, ...doc.surfaces.map((q) => {
    const what = Object.keys(PRESETS).filter((k) => q[k]).map((k) => PRESETS[k].toLowerCase()).join(" + ") || "no function yet";
    const row = h("div", { class: "ed-item part", onclick: () => ed.select({ type: "surface", id: q.id }) }, h("b", { text: q.name }), h("span", { text: q.body === null ? `drawn · ${what}` : what }));
    f.live(() => row.classList.toggle("active", ed.isSelected("surface", q.id)));
    return row;
  }));
  const draw = wings.length ? h("details", { class: "ed-more", open: !doc.surfaces.length && !free.length }, h("summary", { text: "Draw one on a wing" }),
    h("p", { class: "hint", text: "For models without separate control surfaces: you set the hinge line, and everything behind it on the wing moves (orange in the picture). It works in flight like a separate one." }),
    ...wings.map(([i, b]) => h("div", { class: "ed-draw" }, h("span", { text: b.name }),
      ...(ed.upright(i) ? [button("+ Rudder", () => ed.drawSurface(i, [1]))] : [button("+ Pair", () => ed.drawSurface(i, [-1, 1])), button("Left", () => ed.drawSurface(i, [-1])), button("Right", () => ed.drawSurface(i, [1]))])))) : null;
  return [
    section(null, h("p", { class: "hint", text: "Each surface needs its hinge line and what it is used for. The directions are worked out from its place." }),
      ...free.map(([i, b]) => button(`+ ${b.name}`, () => ed.addSurface(i), { disabled: ed.readonly })), list, ed.readonly ? null : draw),
    s && surfaceDetails(ed, f, s),
    doc.surfaces.length ? sticks(ed, f, { only: ["roll", "pitch", "yaw", "flaps"] }) : null,
    doc.surfaces.length ? section("At full stick", h("p", { class: "hint", text: "How far the surfaces go for each stick, before both are added up." }),
      ...["roll", "pitch", "yaw", "flap"].map((k) => f.number({ label: { ...PRESETS, flap: "Flaps" }[k], unit: "°", key: `control ${k}`, digits: 1, min: 0, max: 60, get: () => ed.doc.control[k], set: (v, d) => { d.control[k] = v; } })),
      stabilised(ed, f)) : null,
  ];
}
function surfaceDetails(ed, f, s) {
  const id = s.id, now = () => ed.doc.surfaces.find((x) => x.id === id) || s, inDoc = (d) => d.surfaces.find((x) => x.id === id);
  const num = (label, key, unit, digits, min, max, scale = 1, hint = "") => f.number({ label, unit, key: `${id} ${key}`, digits, min, max, scale, hint, get: () => now()[key], set: (v, d) => { inDoc(d)[key] = v; } });
  const point = (e) => h("div", { class: "ed-point" }, h("span", { text: e ? "End" : "Start" }), ...[[0, -1, "Behind the nose"], [1, 1, "To the right"], [2, -1, "Up"]].map(([i, sign, hint]) => f.number({ label: "", unit: "", key: `${id} hinge`, scale: 1000 * sign, digits: 1, hint, get: () => now().hinge[e][i], set: (v, d) => { inDoc(d).hinge[e][i] = v; } })),
    button("Move", () => ed.moveEnd(e), { disabled: ed.readonly }));
  const share = (k) => f.number({ label: PRESETS[k], unit: "%", key: `${id} ${k}`, scale: 100, digits: 0, min: k === "flap" ? -100 : 0, max: 100, step: 10, get: () => now()[k], set: (v, d) => { inDoc(d)[k] = v; } });
  return section(s.name,
    f.text({ label: "Name", key: `${id} name`, get: () => now().name, set: (v, d) => { inDoc(d).name = v; } }),
    h("h4", { text: "Hinge line in mm (behind the nose, right, up)" }), point(0), point(1),
    s.body !== null ? h("div", { class: "btnrow" }, button("Suggest again", () => ed.suggestHinge(id), { disabled: ed.readonly })) : null,
    h("h4", { text: "Used for" }), h("div", { class: "ed-shares" }, ...Object.keys(PRESETS).map(share)),
    f.check({ label: "Turn the direction around", key: `${id} inv`, get: () => now().invert, set: (v, d) => { inDoc(d).invert = v; } }),
    h("h4", { text: "Travel and servo" }), num("Up", "up", "°", 0, 0, 60, 1, "For fins: to the left"), num("Down", "down", "°", 0, 0, 60, 1, "For fins: to the right"),
    num("Speed", "speed", "°/s", 0, 5, 5000, 1, "The data sheet says seconds for 60°: 0.1 s is 600 °/s"), num("Delay", "lag", "ms", 0, 5, 1000, 1000),
    h("div", { class: "btnrow" }, button("Mirror to the other side", () => ed.mirrorSurface(id), { disabled: ed.readonly || s.body !== null }), button("Remove", () => ed.removeSurface(id), { disabled: ed.readonly, class: "ed-button danger" })));
}
function stabilised(ed, f) {
  const c = (label, key, unit, digits, max, min = 0) => f.number({ label, unit, key: `control ${key}`, digits, min, max, get: () => ed.doc.control[key], set: (v, d) => { d.control[key] = v; } });
  return h("details", {}, h("summary", { text: "Stabilised mode" }), h("p", { class: "hint", text: "The values of the built-in flying wing. A designer for fixed-wing controllers will follow." }),
    c("Largest bank", "bank_max", "°", 0, 85, 1), c("Largest pitch", "pitch_max", "°", 0, 60, 1), c("Pitch at centre stick", "pitch_offset", "°", 1, 20, -20),
    c("Roll: strength", "kp_roll", "", 2, 20), c("Roll: damping", "kd_roll", "s", 3, 5), c("Pitch: strength", "kp_pitch", "", 2, 20), c("Pitch: steady part", "ki_pitch", "1/s", 2, 20), c("Pitch: damping", "kd_pitch", "s", 3, 5), c("Yaw damping", "k_yaw_damp", "s", 2, 5));
}

// ---------------------------------------------------------------------------- 5 aerodynamics
function aeroStep(ed, f) {
  const box = h("div", {}), job = h("div", { class: "ed-job" });
  const show = () => {
    const c = ed.state.curves, names = { estimate: "Quick estimate", tunnel: "Wind tunnel" };
    const have = Object.keys(names).filter((k) => c[k]);
    const dots = (k, key) => { const p = c[k].points; return p && p.alpha.map((a, i) => [a, p[key][i], !p.settled[i]]); };
    const line = (key) => have.map((k) => ({ name: names[k], color: COLORS[k], x: c[k].alpha, y: c[k][key], dots: dots(k, key) }));
    if (!have.length) return box.replaceChildren(h("p", { class: "hint", text: "No aerodynamics yet. The quick estimate takes a few seconds." }));
    const x = "angle of attack [°]", all = c[have[0]];
    box.replaceChildren(section("Curves, about the centre of gravity", legend(line("CL")) || h("p", { class: "hint", text: names[have[0]] }),
      lineChart({ title: "Lift coefficient", xLabel: x, series: line("CL"), digits: 2 }), lineChart({ title: "Drag coefficient", xLabel: x, series: line("CD"), digits: 4, zero: true }),
      lineChart({ title: "Pitching moment coefficient (falling: stable)", xLabel: x, series: line("Cm"), digits: 3 }),
      c.tunnel ? h("p", { class: "hint", text: `Dots are computed points.${c.tunnel.points.settled.every(Boolean) ? "" : " Hollow ones didn't settle, so they are averages."}` }) : null,
      ...(c.tunnel ? ed.doc.surfaces.filter((s) => c.tunnel.factors[s.id]).map((s) => h("p", { class: "hint", text: `${s.name}: ${pct(c.tunnel.factors[s.id][0])} of the force that the quick estimate expects.` })) : []),
      table(["Angle", ...have.flatMap((k) => ["CL", "CD", "Cm"].map((n) => (have.length > 1 ? `${n} ${k}` : n)))],
        all.alpha.map((a, i) => [a.toFixed(0), ...have.flatMap((k) => { const j = c[k].alpha.indexOf(a); return j < 0 ? ["–", "–", "–"] : [c[k].CL[j].toFixed(3), c[k].CD[j].toFixed(4), c[k].Cm[j].toFixed(3)]; })]))));
  };
  let seen = null;
  f.live(() => { const now = JSON.stringify(ed.state.curves); if (now !== seen) { seen = now; show(); } });
  f.live(() => jobNote(ed, job, "estimate"));
  const outdated = h("p", { class: "hint warn", text: "Shape or control surfaces have changed since then." });
  f.live(() => outdated.classList.toggle("hidden", !ed.state.report.aero_outdated));
  return [
    section(null, h("p", { class: "hint", text: "How the air acts on the aircraft. Moving weights later needs no new calculation." }),
      h("div", { class: "btnrow" }, button("Quick estimate", () => ed.startJob({ kind: "estimate" }), { class: "ed-button go", disabled: ed.readonly })), outdated, job,
      f.number({ label: "Cruise speed", unit: "m/s", key: "cruise", digits: 1, min: 1.5, max: 150, empty: null, placeholder: ed.state.report.speeds ? `${ed.state.report.speeds.cruise.toFixed(1)} (automatic)` : "automatic", get: () => ed.doc.cruise_speed, set: (v, d) => { d.cruise_speed = v; } }),
      ed.state.curves.estimate && ed.state.curves.tunnel ? f.select({ label: "Fly with", key: "aero", options: [["estimate", "Quick estimate"], ["tunnel", "Wind tunnel"]], get: () => ed.doc.aero, set: (v, d) => { d.aero = v; } }) : null),
    tunnelSection(ed, f),
    box,
    section("Key figures", ...figures(ed, f)),
  ];
}

// ------------------------------------------------------------------------------ wind tunnel
const SIZES = [["coarse", "Coarse: quick, for a first look"], ["medium", "Medium"], ["fine", "Fine: needs 8 GB of memory"], ["own", "Own settings"]];
const hours = (m) => (m < 90 ? `${Math.max(1, Math.round(m / 5) * 5)} min` : `${(m / 60).toFixed(1)} hours`);
function tunnelSection(ed, f, quad = false) {
  const note = h("div", {}), job = h("div", { class: "ed-job" }), start = button("Start", () => ed.startJob({ kind: "tunnel", ...ed.tunnel }), { class: "ed-button go" });
  const pick = (label, key, options) => { const s = h("select", { disabled: ed.readonly }, ...options.map(([v, t]) => h("option", { value: v, text: t }))); f.live(() => { if (document.activeElement !== s) s.value = ed.tunnel[key]; }); s.addEventListener("change", () => { ed.tunnel[key] = s.value; ed.meshChosen = true; s.blur(); ed.sweep = null; ed.form.refresh(); ed.askTunnel(); }); return f.row(label, s); };
  const full = h("input", { type: "checkbox", checked: ed.tunnel.full, disabled: ed.readonly });
  full.addEventListener("change", () => { ed.tunnel.full = full.checked; ed.sweep = null; ed.form.refresh(); ed.askTunnel(); });
  f.live(() => {
    const s = ed.sweep, busy = !!ed.job && ed.job.running, left = s && s.runs - s.done;
    start.disabled = ed.readonly || busy || !s || !!s.error || !s.installed || !left;
    start.textContent = s && s.done && left ? "Continue" : "Start";
    note.replaceChildren(...(!s ? [h("p", { class: "hint", text: "…" })] : s.error ? [h("p", { class: "hint warn", text: s.error })] : [
      s.installed ? null : h("p", { class: "hint warn", text: "OpenFOAM isn't installed on this computer. The README says how; or run “aircraftsim tunnel” on one that has it." }),
      h("p", { class: "hint", text: left ? `${s.runs} points${s.done ? `, ${s.done} of them done` : ""}${s.failed ? `, ${s.failed} failed and will be tried again` : ""}. That takes roughly ${hours(s.minutes)}; the first points show it more exactly.` : `All ${s.runs} points are done.` }),
    ].filter(Boolean)));
  });
  f.live(() => jobNote(ed, job, "tunnel"));
  setTimeout(() => ed.askTunnel());
  return section("Wind tunnel",
    h("p", { class: "hint", text: quad ? "Computes the drag from the front, the side and the top, without propellers." : "Computes the flow around the model itself, instead of estimating it. It runs beside everything else, can be stopped at any time and goes on where it was." }),
    pick("Mesh", "mesh", SIZES),
    quad ? null : h("label", { class: "chk", title: "Every surface at four deflections and three angles of attack" }, full, " Full table for each control surface (longer)"),
    meshSettings(ed, f), note, h("div", { class: "btnrow" }, start), job, convergence(ed, f), lookInside(ed, f),
    h("h4", { text: "Points" }), tunnelMap(ed, f), ownTest(ed, f));
}
// Quads with a model: only their drag comes from the shape.
function dragStep(ed, f) {
  const cm2 = (v) => `${(10000 * v).toFixed(0)} cm²`;
  const line = (i, label) => f.output(label, () => { const d = ed.state.drag; return d && (d.tunnel ? `${cm2(d.tunnel[i])} (estimate ${cm2(d.estimate[i])})` : cm2(d.estimate[i])); });
  return [section(null, h("p", { class: "hint", text: "The drag area is the drag coefficient times the area. The estimate takes the silhouette." }), line(0, "From the front"), line(1, "From the side"), line(2, "From the top"),
    ed.state.drag && ed.state.drag.tunnel ? f.select({ label: "Fly with", key: "aero", options: [["estimate", "Estimate"], ["tunnel", "Wind tunnel"]], get: () => ed.doc.aero, set: (v, d) => { d.aero = v; } }) : null), tunnelSection(ed, f, true)];
}
function jobNote(ed, box, kind) {
  const j = ed.job;
  if (!j || j.kind !== kind) return box.replaceChildren();
  const bar = h("div", { class: "bar" }, h("div", { class: "fill" }));
  bar.firstChild.style.width = pct(j.progress);
  if (j.running) return box.replaceChildren(h("span", { text: j.text }), bar, button("Stop", () => ed.stopJob()));
  box.replaceChildren(j.error ? h("p", { class: "hint warn", text: j.error }) : h("p", { class: "hint", text: j.stopped ? (j.kind === "tunnel" ? "Stopped. The finished points are kept." : "Stopped.") : j.kind === "tunnel" && ed.doc.aero !== "tunnel" && ed.state.curves.tunnel ? "Done. To use the result, choose “Wind tunnel” under “Fly with”." : "Done." }));
}
function figures(ed, f) {
  const r = () => ed.state.report, aero = () => ed.state.curves[r().aero_source === "tunnel" ? "tunnel" : "estimate"] || ed.state.curves.estimate;
  return [
    f.output("Weight", () => r().mass && gram(r().mass)),
    f.output("Centre of gravity", () => r().cg && (wing(ed) ? `${metre(-r().cg[0])} behind the nose` : offCentre(ed))),
    f.output("Neutral point", () => (r().x_np === undefined ? null : `${metre(-r().x_np)} behind the nose`)),
    f.output("Stability margin", () => (r().margin === undefined ? null : `${(100 * r().margin).toFixed(1)} % of the chord`)),
    f.output("Wing area", () => aero() && `${(aero().S * 100).toFixed(1)} dm²`),
    f.output("Stall", () => r().speeds && `${r().speeds.stall.toFixed(1)} m/s at ${aero() ? aero().alpha_stall.toFixed(0) : "–"}°`),
    f.output("Cruise", () => r().speeds && `${r().speeds.cruise.toFixed(1)} m/s`),
    f.output("Glide ratio at cruise", () => r().trim && r().mass ? ((r().mass * 9.80665) / r().trim.drag).toFixed(1) : null),
    f.output("Thrust / weight", () => (r().power && r().mass ? (r().power.thrust / 9.80665 / r().mass).toFixed(2) : null)),
    f.output("Hover throttle", () => (r().hover_throttle ? pct(r().hover_throttle) : null)),
    f.output("Motor delay", () => (r().motor_lag ? `${(1000 * r().motor_lag).toFixed(0)} ms` : null)),
    f.output("Flight time", () => (r().endurance ? `about ${r().endurance.toFixed(0)} min` : null)),
  ];
}

// ------------------------------------------------------------------------------ 5 controller
function controllerStep(ed, f) {
  return [section(null, h("p", { class: "hint", text: "The flight controller turns the sticks into motor speeds. Its values are relative to the inertia, so a design fits quads of different size." }),
    f.select({ label: "Controller", key: "controller", options: () => ed.controllers, get: () => ed.doc.controller, set: (v, d) => { d.controller = v; } }),
    button("Open the controller designer", () => ed.design(), { disabled: !ed.state.report.ready, title: "Change the values and see what they do on this quad" }),
    ed.state.report.ready ? null : h("p", { class: "hint", text: "The designer tries the values on this quad, so finish the other steps first." })),
    section("Key figures", f.output("Motor delay", () => (ed.state.report.motor_lag ? `${(1000 * ed.state.report.motor_lag).toFixed(0)} ms` : null)), f.output("Hover throttle", () => (ed.state.report.hover_throttle ? pct(ed.state.report.hover_throttle) : null)))];
}

// --------------------------------------------------------------------------------- controls
function controlsStep(ed, f) {
  return [
    section(null, h("p", { class: "hint", text: "Which channel of the transmitter moves what on this aircraft. Move the sticks: the picture shows if the right surfaces go the right way. Everything here counts for this aircraft only and is kept in this browser." })),
    sticks(ed, f, { title: "Functions and channels", routes: true }),
    section("For all aircraft", h("p", { class: "hint", text: "Calibration, dead zone, expo, shortcuts and the keys are in the controller settings." }), button("Open the controller settings", () => ed.actions.controls())),
  ];
}

// ---------------------------------------------------------------------------- check and fly
function checkStep(ed, f) {
  const notes = h("div", {}), fly = button("▶ Fly", () => ed.fly(), { class: "ed-button go big" });
  f.live(() => {
    const r = ed.state.report;
    notes.replaceChildren(...r.problems.map((t) => h("p", { class: "note bad", text: t })), ...r.warnings.map((t) => h("p", { class: "note warn", text: t })), ...(r.ready ? [h("p", { class: "note good", text: "Ready to fly." })] : []));
    fly.disabled = !r.ready || ed.readonly;
  });
  return [section(null, notes, fly),
    sticks(ed, f, { change: button("Change the channels", () => ed.go("controls")) }),
    section("Key figures", ...figures(ed, f))];
}

// A quad's centre of gravity against the middle of its motors.
function offCentre(ed) {
  const ms = ed.doc.parts.filter((p) => p.kind === "motor"), cg = ed.state.report.cg;
  if (!ms.length) return null;
  const [x, y] = [0, 1].map((i) => cg[i] - ms.reduce((a, m) => a + m.pos[i], 0) / ms.length), mm = (v) => `${(1000 * Math.abs(v)).toFixed(0)} mm`;
  const parts = [Math.abs(x) >= 0.0005 && `${mm(x)} ${x > 0 ? "forward" : "back"}`, Math.abs(y) >= 0.0005 && `${mm(y)} ${y > 0 ? "right" : "left"}`].filter(Boolean);
  return parts.length ? `${parts.join(", ")} of the middle` : "in the middle";
}

const wing = (ed) => ed.doc.kind === "fixed_wing";
export const STEPS = [
  { id: "import", title: "Model", focus: "body", build: importStep, done: (ed) => !wing(ed) || !!ed.state.mesh },
  { id: "bodies", title: "Bodies and weights", focus: "body", quiet: true, build: bodyStep, show: (ed) => !!ed.doc.bodies.length || wing(ed), done: (ed) => ed.doc.bodies.length > 0 && ed.doc.bodies.some((b) => b.mass > 0) },
  { id: "parts", title: "Electronics", focus: "part", xray: true, build: partStep, done: (ed) => ["battery", "motor"].every((k) => ed.doc.parts.some((p) => p.kind === k)) },
  { id: "surfaces", title: "Control surfaces", focus: "surface", build: surfaceStep, show: wing, done: (ed) => ed.doc.surfaces.length > 0 },
  { id: "aero", title: "Aerodynamics", focus: "body", build: aeroStep, show: wing, done: (ed) => !!ed.state.report.aero_source && !ed.state.report.aero_outdated },
  { id: "drag", title: "Drag", focus: "body", build: dragStep, show: (ed) => !wing(ed) && !!ed.state.mesh, done: () => true },
  { id: "controller", title: "Flight controller", focus: "part", xray: true, build: controllerStep, show: (ed) => !wing(ed), done: () => true },
  { id: "controls", title: "Controls", focus: "surface", build: controlsStep, done: (ed) => !wing(ed) || ed.doc.surfaces.length > 0 },
  { id: "check", title: "Check and fly", focus: "part", build: checkStep, done: (ed) => ed.state.report.ready },
];
export { KINDS };
