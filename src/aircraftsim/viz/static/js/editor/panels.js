// The steps of the editor. Each one fills the panel on the right; `ed` is the Editor.
import { api } from "../api.js";
import { FIGURES, PRESETS, TYPES, needs, suits } from "../figures.js";
import { grip } from "../sorting.js";
import { COLORS, legend, lineChart, table } from "./chart.js";
import { Form, button, gram, h, metre, section } from "./forms.js";
import { airButton } from "./grid.js";
import { icon } from "./icons.js";
import { sticks } from "./sticks.js";
import { jobNote } from "./tunnel.js";
import { laminarSwitch, tunnelStep } from "./wind.js";

const ROLES = [["wing", "Wing"], ["tail", "Horizontal tail"], ["fin", "Fin, winglet"], ["surface", "Control surface"], ["fuselage", "Fuselage"],
  ["wheel", "Wheel"], ["skid", "Skid"], ["pin", "Hinge pin (no weight)"], ["other", "Other"]];
const AXES = [["+x", "+X"], ["-x", "−X"], ["+y", "+Y"], ["-y", "−Y"], ["+z", "+Z"], ["-z", "−Z"]];
const KINDS = { battery: ["Battery", "batteries"], esc: ["ESC", "escs"], motor: ["Motor", "motors"], thruster: ["Thrust unit", "other"], servo: ["Servo", "servos"], tilt: ["Tilt mount", "servos"], receiver: ["Receiver", "other"],
  light: ["Light", "other"], camera: ["FPV camera", "other"], chase: ["Following camera", "other"], ballast: ["Ballast", "other"], weight: ["Weight only", "other"] };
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
      ...typeRows(ed, f),
      ed.state.shipped ? h("p", { class: "hint", text: "This aircraft comes with the program. Your changes are kept as your version of it in the hangar folder; “Reset” in the list of aircraft brings the original back." }) : null,
      f.text({ label: "Description", key: "description", max: 300, get: () => ed.doc.description, set: (v, d) => { d.description = v; } }),
      colour(ed, f)),
    section("Model", ed.state.hovers ? h("p", { class: "hint", text: "A model is optional for an aircraft without a wing: it gives the picture, the drag and the weight of the frame." }) : null, drop, input,
      files.length ? h("p", { class: "hint", text: files.join(", ") }) : null),
    size && section("Size and direction",
      h("p", { class: "hint", text: "STL files carry no unit and no directions. These are guesses: the green arrow has to point where the nose points, and the size has to be right." }),
      h("div", { class: "ed-size" }, ...[["Length", size[0]], ["Span", size[1]], ["Height", size[2]]].map(([k, v]) => h("div", {}, h("small", { text: k }), h("b", { text: metre(v) })))),
      pick("Unit in the file", "unit", [["mm", "Millimetres"], ["cm", "Centimetres"], ["m", "Metres"], ["in", "Inches"]]),
      pick("Forward is", "forward", AXES), pick("Up is", "up", AXES)),
  ];
}
// The type: which key figures the overview shows, and nothing else.
function typeRows(ed, f) {
  const now = () => ed.doc.type || "", fits = suits(ed.state);
  const type = f.select({ label: "Type", key: "type", hint: "Which key figures the overview shows, and where the aircraft is listed. What it can do follows from its parts",
    options: [["", `Automatic (${TYPES[fits]})`], ...Object.entries(TYPES)], get: now,
    set: (v, d) => { d.type = v; if (v === "custom" && !(d.figures || []).length) d.figures = [...PRESETS[fits]]; setTimeout(() => ed.render()); } });
  const out = [type];
  if (now() && now() !== "custom" && now() !== fits) out.push(h("p", { class: "hint", text: `Its parts make it a ${TYPES[fits].toLowerCase()} aircraft. Figures that don't exist for it are left out.` }));
  if (now() !== "custom") return out;
  const list = h("div", { class: "ed-list ed-figures" }), chosen = ed.doc.figures || [];
  const put = (figures) => { ed.lastKey = null; ed.edit("figures", (d) => { d.figures = figures; }, { render: true }); ed.lastKey = null; };
  const row = (k, on) => {
    const e = h("div", { class: `ed-item${on ? "" : " fixed off"}` });
    e.dataset.id = k;
    e.append(h("input", { type: "checkbox", checked: on, disabled: ed.readonly, "aria-label": FIGURES[k][0], onchange: () => put(on ? chosen.filter((x) => x !== k) : [...chosen, k]) }),
      h("b", { text: FIGURES[k][0] }), h("span", { text: needs(k, ed.state) ? "" : "not for this aircraft" }));
    if (on && !ed.readonly) e.append(grip(list, e, (byKey) => {
      put([...list.children].filter((x) => !x.classList.contains("fixed")).map((x) => x.dataset.id));
      const again = byKey && document.querySelector(`#ed-panel .ed-figures [data-id="${k}"] .ed-grip`);
      if (again) again.focus();
    }));
    return e;
  };
  list.append(...chosen.filter((k) => FIGURES[k]).map((k) => row(k, true)), ...Object.keys(FIGURES).filter((k) => !chosen.includes(k)).map((k) => row(k, false)));
  out.push(list, h("p", { class: "hint", text: "The first three are on the start screen, too." }));
  return out;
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
      f.output("All bodies", () => gram(ed.doc.bodies.reduce((a, b) => a + (b.weighs === false ? 0 : b.mass), 0)))),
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
    onMount(ed, f, `body ${i}`, now, (d) => d.bodies[i]),
    ...counts(f, `body ${i}`, now, (d) => d.bodies[i], !ed.doc.surfaces.some((q) => q.body === i)),
    f.output("Weight", () => gram(now().mass)),
    f.output(b.density ? "If it were solid" : "Average density", () => (b.density ? solid() && gram(solid()) : now().mass && g.volume ? `${((now().mass / g.volume) / 1000).toFixed(3)} g/cm³` : null)),
    f.output("Volume, skin", () => `${(g.volume * 1e6).toFixed(g.volume < 1e-5 ? 1 : 0)} cm³, ${(g.area * 100).toFixed(g.area < 0.1 ? 2 : 1)} dm²`),
    !b.computed && b.density ? f.output("Your weight against solid", () => (solid() && now().mass ? pct(now().mass / solid()) : null)) : null,
    h("p", { class: "hint", text: b.computed ? "Typical values: foam, wood and filling vary a lot. If you can weigh the part, type its weight in." : "The weight is spread evenly over the body." }),
    g.closed ? null : h("p", { class: "hint warn", text: "This body has gaps in its surface, so it has no exact volume. Its outer hull is used instead." }));
}

// -------------------------------------------------------------------------- 3 components
function partStep(ed, f) {
  const p = ed.part(), m = ed.motorOfProp(), power = () => ed.state.report.power;
  const row = (sel, kind, name, mass, color, more = null) => {
    const e = h("div", { class: `ed-item part${sel.type === "prop" ? " child" : ""}`, onclick: () => ed.select(sel) }, icon(kind, color), h("b", { text: name }), h("span", { text: mass }), more);
    f.live(() => e.classList.toggle("active", ed.isSelected(sel.type, sel.id)));
    return e;
  };
  const list = h("div", { class: "ed-list" });
  // Motors and servos of a tilt mount are listed below it.
  const kids = (id) => ed.doc.parts.filter((q) => q.mount === id && ed.doc.parts.some((x) => x.id === id));
  const child = (q) => [row({ type: "part", id: q.id }, q.kind, q.name, q.weighs === false ? "not counted" : gram(q.mass), q.color), ...(q.propeller ? [row({ type: "prop", id: q.id }, "propeller", q.propeller.name, q.propeller.weighs === false ? "not counted" : gram(q.propeller.mass), "")] : [])];
  // What belongs to a tilt mount moves with it. (The list is built again after that.)
  const sorted = (id) => (byKey) => {
    ed.orderParts([...list.children].flatMap((x) => [x.dataset.id, ...ed.doc.parts.filter((q) => q.mount === x.dataset.id).map((q) => q.id)]));
    const again = byKey && [...document.querySelectorAll("#ed-panel .ed-group")].find((x) => x.dataset.id === id);
    if (again) again.querySelector(".ed-grip").focus();
  };
  list.append(...ed.doc.parts.filter((q) => !(q.mount && ed.doc.parts.some((x) => x.id === q.mount))).map((q) => {
    const weight = (x) => (x.weighs === false ? "not counted" : gram(x.mass)), group = h("div", { class: "ed-group" });
    group.dataset.id = q.id;
    group.append(row({ type: "part", id: q.id }, q.kind, q.name, q.kind === "chase" ? "" : weight(q), q.color, ed.readonly ? null : grip(list, group, sorted(q.id))));
    if (q.propeller) group.append(row({ type: "prop", id: q.id }, "propeller", q.propeller.name, weight(q.propeller), ""));
    if (q.kind === "tilt") for (const k of kids(q.id)) for (const [i, e] of child(k).entries()) { e.classList.add("child"); if (i) e.classList.add("second"); group.append(e); }
    return group;
  }));
  const kinds = Object.entries(KINDS);
  const add = h("div", { class: "ed-adds" }, ...kinds.map(([kind, [name]]) => button(`+ ${name}`, () => ed.addPart(kind), { disabled: ed.readonly })),
    button("+ Custom", () => { ed.customOpen = !ed.customOpen; ed.render(); }, { disabled: ed.readonly, title: "A weight with a name of your own" }));
  const escs = ed.doc.parts.filter((q) => q.kind === "esc"), motors = ed.doc.parts.filter((q) => q.kind === "motor");
  const paired = escs.length > 1 && motors.length > 1 && new Set(escs.map((q) => JSON.stringify(q.data))).size > 1;
  const now = (key, text) => () => (power() && power()[key] !== undefined ? text(power()[key]) : null); // a thrust unit has no current
  return [
    section(null, h("p", { class: "hint", text: "Add the components and drag them into place; “Rotate” above the picture turns them. Their weights shift the centre of gravity (black and white ball)." }), add, ed.customOpen ? customBallast(ed) : null, list,
      paired ? h("p", { class: "hint", text: "Your ESCs differ, so their order counts: the first one feeds the first motor in the list, the second one the second." }) : null),
    p && partDetails(ed, f, p),
    m && propellerDetails(ed, f, m),
    ed.state.mesh ? h("div", { class: "btnrow" }, airButton(ed)) : null,
    section("Full throttle, standing still",
      f.output("Thrust", now("thrust", (v) => `${v.toFixed(1)} N = ${gram(v / 9.80665)}`)),
      f.output("Thrust / weight", () => power() && ed.state.report.mass ? (power().thrust / 9.80665 / ed.state.report.mass).toFixed(2) : null),
      f.output("Battery current", now("current", (v) => `${v.toFixed(0)} A`)),
      f.output("Battery voltage", now("voltage", (v) => `${v.toFixed(1)} V`)),
      f.output("Propeller speed", now("rpm", (v) => `${Math.round(v / 10) * 10} rpm`)),
      f.output("Flight time", () => ed.state.report.endurance ? `about ${ed.state.report.endurance.toFixed(0)} min (${ed.state.glides ? "cruising" : "hovering"})` : null)),
  ];
}
function customBallast(ed) {
  const name = h("input", { type: "text", placeholder: "Name, for example: glue", maxLength: 60, "aria-label": "Name" }), mass = h("input", { type: "number", min: 0.1, step: 0.1, placeholder: "g", "aria-label": "Weight in grams" });
  const keep = h("input", { type: "checkbox" }), message = h("p", { class: "hint warn" });
  const add = async () => {
    if (!name.value.trim() || !(+mass.value > 0)) { message.textContent = "Enter a name and a weight."; return; }
    try { await ed.addBallast(name.value.trim(), mass.value / 1000, keep.checked); } catch (e) { message.textContent = e.message; }
  };
  for (const i of [name, mass]) i.addEventListener("keydown", (e) => { if (e.key === "Enter") add(); });
  return h("div", { class: "ed-custom" }, name, mass, button("Add", add), h("label", { class: "chk" }, keep, " Keep for other aircraft"), message);
}
// The two switches that every component has.
function counts(f, id, now, inDoc, airflow = true) {
  const c = (label, key, hint) => f.check({ label, key: `${id} ${key}`, hint, get: () => now()[key], set: (v, d) => { inDoc(d)[key] = v; } });
  return [c("Weight counts", "weighs", "For the total weight, the centre of gravity and the inertia"), airflow ? c("In the airflow", "airflow", "Its shape takes part in the quick estimate and in the wind tunnel") : null];
}
// A component is in the airflow if it sticks out, unless the user says otherwise.
function inAirflow(ed, f, p, now, inDoc) {
  const found = () => { const a = ed.state.airflow || { shares: {}, counted: [] }, x = a.shares[p.id]; return x === undefined ? null : `${x < 0.005 ? "nothing" : pct(x)} · ${a.counted.includes(p.id) ? "in the airflow" : "not in the airflow"}`; };
  return [f.select({ label: "In the airflow", key: `${p.id} airflow`, hint: "Whether its shape takes part in the quick estimate and in the wind tunnel", options: [["", "Automatic, if it sticks out"], ["yes", "Yes"], ["no", "No"]],
    get: () => (now().airflow === true ? "yes" : now().airflow === false ? "no" : ""), set: (v, d) => { inDoc(d).airflow = v === "" ? null : v === "yes"; } }),
    f.output("Sticks out", found)];
}
// Which tilt mount something belongs to. There is nothing to choose without one.
function onMount(ed, f, id, now, inDoc) {
  const mounts = () => ed.doc.parts.filter((x) => x.kind === "tilt");
  return mounts().length ? f.select({ label: "On the tilt mount", key: `${id} mount`, options: () => [["", "none"], ...mounts().map((m) => [m.id, m.name])], get: () => now().mount || "", set: (v, d) => { inDoc(d).mount = v || null; setTimeout(() => ed.render()); } }) : null;
}
const byName = (a, b) => (a.name < b.name ? -1 : 1);
function partDetails(ed, f, p) {
  const id = p.id, now = () => ed.doc.parts.find((x) => x.id === id) || p, inDoc = (d) => d.parts.find((x) => x.id === id);
  const kinds = p.kind === "tilt" ? [] : ed.catalogue[KINDS[p.kind][1]].filter((e) => !e.kind || e.kind === p.kind);
  const names = kinds.map((e) => [e.name, e.name]);
  const data = (label, key, unit, digits, min, scale = 1) => f.number({ label, unit, key: `${id} ${key}`, digits, min, scale, get: () => now().data[key], set: (v, d) => { inDoc(d).data[key] = v; } });
  const own = { battery: [data("Cells", "cells", "S", 0, 1), data("Capacity", "capacity", "mAh", 0, 10, 1000), data("Resistance", "R", "mΩ", 1, 0.1, 1000), data("Rating", "c_rating", "C", 0, 1), data("Cut-off per cell", "v_cut", "V", 2, 2.5)],
    esc: [data("Largest current", "i_max", "A", 0, 1), data("Resistance", "R", "mΩ", 1, 0, 1000)],
    motor: [data("Kv", "kv", "rpm/V", 0, 10), data("Resistance", "R", "mΩ", 1, 1, 1000), data("No-load current", "i0", "A", 2, 0), data("Largest current", "i_max", "A", 0, 1), data("Diameter", "diameter", "mm", 1, 1, 1000)],
    thruster: [data("Delay", "lag", "ms", 0, 5, 1000), data("Diameter of the jet", "diameter", "mm", 0, 0, 1000)] }[p.kind] || [];
  const axis = (label, i, sign) => f.number({ label, unit: "mm", key: `${id} pos`, scale: 1000 * sign, digits: 1, get: () => now().pos[i], set: (v, d) => { inDoc(d).pos[i] = v; } });
  const box = section(KINDS[p.kind][0],
    p.kind === "tilt" ? null : f.select({ label: "Type", key: `${id} type`, options: () => (names.some(([v]) => v === now().name) ? names : [[now().name, `${now().name} (own)`], ...names]), get: () => now().name,
      set: (v, d) => { const e = kinds.find((x) => x.name === v); if (e) Object.assign(inDoc(d), JSON.parse(JSON.stringify({ name: e.name, mass: e.mass, size: e.size, data: e.data || {}, color: e.color || "", source: e.source || "" }))); } }),
    p.kind === "chase" ? null : f.number({ label: "Weight", unit: "g", key: `${id} mass`, scale: 1000, digits: 1, min: 0, get: () => now().mass, set: (v, d) => { inDoc(d).mass = v; } }),
    ["ballast", "weight", "tilt", "motor", "thruster"].includes(p.kind) ? f.text({ label: "Name", key: `${id} name`, max: 60, get: () => now().name, set: (v, d) => { inDoc(d).name = v; } }) : null,
    axis("Behind the nose", 0, -1), axis("To the right", 1, 1), axis("Up", 2, -1),
    ...(p.kind === "chase" ? [] : counts(f, id, now, inDoc, false)),
    ...(["chase", "weight"].includes(p.kind) ? [] : inAirflow(ed, f, p, now, inDoc)),
    ["ballast", "weight"].includes(p.kind) ? h("label", { class: "chk", title: "For wiring, glue, structure: it is never drawn in flight and never in the airflow" }, h("input", { type: "checkbox", checked: p.kind === "weight", disabled: ed.readonly, onchange: (e) => ed.onlyWeight(id, e.target.checked) }), " Weight only, without a shape") : null,
    p.kind === "weight" ? h("p", { class: "hint", text: "The size says how far the weight is spread. Only the inertia uses it." }) : null);
  const sizes = h("div", {}, h("h4", { text: p.kind === "weight" ? "Spread over" : "Size" }), ...[["Length", 0], ["Width", 1], ["Height", 2]].map(([label, i]) => f.number({ label, unit: "mm", key: `${id} size`, scale: 1000, digits: 1, min: 0.1, get: () => now().size[i], set: (v, d) => { inDoc(d).size[i] = v; } })));
  if (p.kind !== "chase") box.append(sizes);
  if (["motor", "thruster", "servo"].includes(p.kind)) { const m = onMount(ed, f, id, now, inDoc); if (m) box.append(m); }
  if (p.kind === "tilt") box.append(...mountDetails(ed, f, id, now, inDoc));
  if (p.kind === "thruster") box.append(h("h4", { text: "Thrust" }), data("At 0 % throttle", "t0", "N", 2, 0), data("At 100 % throttle", "t1", "N", 2, 0),
    f.number({ label: "No thrust left at", unit: "m/s", key: `${id} v0`, digits: 1, min: 0, get: () => now().data.v0 || 0, set: (v, d) => { inDoc(d).data.v0 = v; }, hint: "Airspeed. 0: the thrust is the same at any speed." }),
    h("p", { class: "hint", text: "A straight line in between. For early designs: replace it by a motor and a propeller once you know which." }));
  if (["motor", "thruster"].includes(p.kind)) {
    if (p.kind === "motor" && !p.propeller) box.append(propellerRow(ed, f, id, now, inDoc));
    const at = p.mount ? " With the tilt mount at 0°." : "";
    box.append(
      f.number({ label: "Thrust line up", unit: "°", key: `${id} tilt`, digits: 1, min: -180, max: 180, get: () => now().tilt, set: (v, d) => { inDoc(d).tilt = v; }, hint: `0: straight ahead. 90: straight up, as on a quad.${at}` }),
      f.number({ label: "Thrust line right", unit: "°", key: `${id} toe`, digits: 1, min: -90, max: 90, get: () => now().toe, set: (v, d) => { inDoc(d).toe = v; }, hint: at }),
      p.kind === "thruster" ? "" : f.check({ label: "Propeller turns the other way round", key: `${id} rev`, hint: "Seen from behind it turns to the left then", get: () => now().reverse, set: (v, d) => { inDoc(d).reverse = v; } }));
  }
  if (!["motor", "thruster", "tilt"].includes(p.kind)) {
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
// Pivot, axis, end angles and servo of a tilt mount (docs/concepts/control-setups.md, section 6).
function mountDetails(ed, f, id, now, inDoc) {
  const AXES3 = [["0,1,0", "Across: from forward to up"], ["1,0,0", "Along the aircraft: sideways"], ["0,0,1", "Upright: left and right"]], key = () => now().turns.join();
  const num = (label, k, unit, digits, min, max, scale = 1, hint = "") => f.number({ label, unit, key: `${id} ${k}`, digits, min, max, scale, hint, get: () => now()[k], set: (v, d) => { inDoc(d)[k] = v; } });
  const others = () => ed.doc.parts.filter((x) => x.kind === "tilt" && x.id !== id && !x.follows), own = h("div", {}, h("h4", { text: "Its servo" }), num("Speed", "speed", "°/s", 0, 2, 5000), num("Delay", "lag", "ms", 0, 5, 2000, 1000));
  const lead = () => ed.doc.parts.find((x) => x.id === now().follows) || now(), slide = h("input", { type: "range", step: 1, "aria-label": "Try the angle" }), shown = h("small", {});
  slide.addEventListener("input", () => { ed.tried = +slide.value; });
  f.frame(() => { slide.min = lead().low; slide.max = lead().high; if (document.activeElement !== slide) slide.value = ed.tried ?? 0; shown.textContent = `${Math.round(ed.tilts[id] || 0)}°`; });
  const follows = others().length || now().follows ? f.select({ label: "Turned by", key: `${id} follows`, options: () => [["", "a servo of its own"], ...others().map((m) => [m.id, `the servo of ${m.name}`])], get: () => now().follows || "", set: (v, d) => { inDoc(d).follows = v || null; } }) : null;
  f.live(() => own.classList.toggle("hidden", !!now().follows));
  const out = (ed.state.outputs || []).find((o) => o.id === id);
  return [h("p", { class: "hint", text: "The position above is the pivot. Motors are drawn and entered as they stand at 0°." }),
    f.select({ label: "Axis", key: `${id} turns`, options: () => [...AXES3, ...(AXES3.some(([v]) => v === key()) ? [] : [[key(), "own"]])], get: key, set: (v, d) => { inDoc(d).turns = v.split(",").map(Number); } }),
    ...[0, 1, 2].map((i) => f.number({ label: ["Axis, forward", "Axis, right", "Axis, down"][i], unit: "", key: `${id} turns`, digits: 3, min: -1, max: 1, step: 0.1, get: () => now().turns[i], set: (v, d) => { const t = [...inDoc(d).turns]; t[i] = v; if (Math.hypot(...t) > 0.01) inDoc(d).turns = t; } })),
    num("From", "low", "°", 0, -180, 180, 1, "End stop. 0° is how the motor is entered"), num("To", "high", "°", 0, -180, 180, 1, "End stop. 90° is straight up for a motor that points ahead at 0°"),
    follows, own, h("div", { class: "ed-row" }, h("span", { text: "Try the angle" }), slide, shown),
    out ? h("p", { class: "hint", text: `Its output is called ${out.name}. The step Controls says what moves it.` }) : null].filter(Boolean);
}
function propellerDetails(ed, f, p) {
  const id = p.id, now = () => ed.doc.parts.find((x) => x.id === id) || p, inDoc = (d) => d.parts.find((x) => x.id === id), prop = () => now().propeller || p.propeller, usual = () => 1000 * (now().size[0] / 2 + 0.006);
  return section("Propeller", propellerRow(ed, f, id, now, inDoc),
    f.number({ label: "Weight", unit: "g", key: `${id} prop mass`, scale: 1000, digits: 1, min: 0, get: () => prop().mass, set: (v, d) => { inDoc(d).propeller.mass = v; } }),
    f.select({ label: "Place", key: `${id} prop side`, options: p.tilt > 45 ? [["front", "On top of the motor"], ["behind", "Below the motor"]] : [["front", "In front of the motor"], ["behind", "Behind the motor"]], hint: "Seen in the direction of the thrust", get: () => prop().side, set: (v, d) => { inDoc(d).propeller.side = v; } }),
    f.number({ label: "Distance", unit: "mm", key: `${id} prop offset`, scale: 1000, digits: 1, min: 0, max: 2000, empty: null, placeholder: `${usual().toFixed(1)} (automatic)`, hint: "From the middle of the motor to the propeller", get: () => prop().offset, set: (v, d) => { inDoc(d).propeller.offset = v; } }),
    f.output("Diameter × pitch", () => `${(prop().diameter / 0.0254).toFixed(1)} × ${(prop().pitch / 0.0254).toFixed(1)} in`),
    ...counts(f, `${id} prop`, prop, (d) => inDoc(d).propeller, false),
    prop().source ? h("p", { class: "hint", text: `Source: ${prop().source}` }) : null,
    h("div", { class: "btnrow" }, button("To the motor", () => ed.select({ type: "part", id })), button("Remove", () => ed.removePropeller(id), { disabled: ed.readonly, class: "ed-button danger" })));
}
function propellerRow(ed, f, id, now, inDoc) {
  const stored = () => [...ed.catalogue.propellers].sort(byName), copy = (e) => ({ name: e.name, diameter: e.diameter, pitch: e.pitch, mass: e.mass, CT: e.CT, CP: e.CP, source: e.source || "" }), put = (d, e) => { const q = inDoc(d); q.propeller = { side: "front", offset: null, weighs: true, ...q.propeller, ...copy(e) }; };
  const options = () => { const n = stored().map((e) => [e.name, e.name]), p = now().propeller; return [...(p ? [] : [["", "choose…"]]), ...(p && !n.some(([v]) => v === p.name) ? [[p.name, p.name]] : []), ...n]; };
  const use = (e) => ed.edit(`${id} prop`, (d) => put(d, e), { render: true });
  const row = f.select({ label: "Propeller", key: `${id} prop`, options, get: () => (now().propeller || { name: "" }).name, set: (v, d) => { const e = stored().find((x) => x.name === v); if (e) { put(d, e); queueMicrotask(() => ed.render()); } } });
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
    h("p", { class: "hint", text: "For models without separate control surfaces: you set the hinge line, and everything behind it is cut out of the wing (orange in the picture), with flat ends at right angles to the hinge. The wind tunnel computes the same solid." }),
    ...wings.map(([i, b]) => h("div", { class: "ed-draw" }, h("span", { text: b.name }),
      ...(ed.upright(i) ? [button("+ Rudder", () => ed.drawSurface(i, [1]))] : [button("+ Pair", () => ed.drawSurface(i, [-1, 1])), button("Left", () => ed.drawSurface(i, [-1])), button("Right", () => ed.drawSurface(i, [1]))])))) : null;
  return [
    section(null, h("p", { class: "hint", text: "Each surface needs its hinge line and what it is used for. The directions are worked out from its place." }),
      ...free.map(([i, b]) => button(`+ ${b.name}`, () => ed.addSurface(i), { disabled: ed.readonly })), list, ed.readonly ? null : draw),
    s && surfaceDetails(ed, f, s),
    doc.surfaces.length ? zeroPoints(ed, f) : null,
    doc.surfaces.length ? sticks(ed, f, { only: ["roll", "pitch", "yaw", "flaps"] }) : null,
    doc.surfaces.length ? section("At full stick", h("p", { class: "hint", text: "How far the surfaces go for each stick, before both are added up." }),
      ...["roll", "pitch", "yaw", "flap"].map((k) => f.number({ label: { ...PRESETS, flap: "Flaps" }[k], unit: "°", key: `control ${k}`, digits: 1, min: 0, max: 60, get: () => ed.doc.control[k], set: (v, d) => { d.control[k] = v; } }))) : null,
  ];
}
// Where the surfaces stand with the sticks centred (docs/concepts/aircraft-editor.md, section 4).
// Until an angle is typed in or "Find" is pressed, they are worked out and follow the aircraft.
function zeroPoints(ed, f) {
  const zero = () => ed.state.report.zero || {}, own = () => ed.doc.control.trim === "own";
  const speed = f.number({ label: "Trim speed", unit: "m/s", key: "trim speed", digits: 1, min: 1.5, max: 150, empty: null, placeholder: ed.state.report.speeds ? `${ed.state.report.speeds.cruise.toFixed(1)} (cruise)` : "cruise", hint: "Hands off, the aircraft flies level at this speed", get: () => ed.doc.control.trim_speed, set: (v, d) => { d.control.trim_speed = v; } });
  const field = (s) => f.number({ label: s.name, unit: "°", key: `${s.id} neutral`, digits: 1, min: -45, max: 45, step: 0.5, hint: "Down is positive, for fins right", get: () => ed.neutral(ed.doc.surfaces.find((x) => x.id === s.id) || s), set: (v, d) => ed.setNeutral(d, s.id, v) });
  const note = h("p", { class: "hint" }), missing = h("p", { class: "hint warn" });
  f.live(() => {
    note.textContent = own() ? "Your own angles. Nothing is added to them." : "Worked out for the trim speed, and they follow when the aircraft changes. As soon as you change one, all of them are yours.";
    missing.textContent = zero().speed && !zero().angles ? `No level flight is possible at ${zero().speed.toFixed(1)} m/s.` : "";
  });
  return section("Zero-points",
    h("p", { class: "hint", text: "Where each surface stands with the sticks centred: down is positive, for fins right." }),
    ...ed.doc.surfaces.map(field), note,
    speed, missing, h("div", { class: "btnrow" }, button("Find optimal values", () => ed.takeZero(), { disabled: ed.readonly, title: "Fills in the angles for level flight at the trim speed. You can change them afterwards." })),
    f.output("Flies level hands off at", () => (own() ? (zero().hands_off ? `${zero().hands_off.toFixed(1)} m/s` : zero().speed ? "no speed" : null) : zero().angles ? `${zero().speed.toFixed(1)} m/s` : null)));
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
    s.body === null ? num("Gap at both ends", "gap", "mm", 1, 0, 20, 1, "Between the surface and the wing beside it. The hinge itself is closed, as with tape. The wind tunnel computes this gap; its mesh needs very small cells there") : null,
    h("h4", { text: "With the sticks centred" }),
    f.number({ label: "Neutral angle", unit: "°", key: `${id} neutral`, digits: 1, min: -45, max: 45, step: 0.5, hint: "Down is positive, for fins right. A value typed in here switches all surfaces to your own angles", get: () => ed.neutral(now()), set: (v, d) => ed.setNeutral(d, id, v) }),
    f.output("", () => (ed.doc.control.trim === "own" ? "your own angle" : "worked out, see Zero-points")),
    h("h4", { text: "Used for" }), h("div", { class: "ed-shares" }, ...Object.keys(PRESETS).map(share)),
    f.check({ label: "Turn the direction around", key: `${id} inv`, get: () => now().invert, set: (v, d) => { inDoc(d).invert = v; } }),
    h("h4", { text: "Travel and servo" }), num("Up", "up", "°", 0, 0, 60, 1, "For fins: to the left"), num("Down", "down", "°", 0, 0, 60, 1, "For fins: to the right"),
    num("Speed", "speed", "°/s", 0, 5, 5000, 1, "The data sheet says seconds for 60°: 0.1 s is 600 °/s"), num("Delay", "lag", "ms", 0, 5, 1000, 1000),
    h("div", { class: "btnrow" }, button("Mirror to the other side", () => ed.mirrorSurface(id), { disabled: ed.readonly }), button("Remove", () => ed.removeSurface(id), { disabled: ed.readonly, class: "ed-button danger" })));
}
// ---------------------------------------------------------------------------- 5 aerodynamics
function aeroStep(ed, f) {
  const box = h("div", {}), job = h("div", { class: "ed-job" });
  const show = () => {
    const c = ed.state.curves, names = { estimate: "Quick estimate", tunnel: "Wind tunnel" };
    const have = Object.keys(names).filter((k) => c[k]);
    const dots = (k, key) => { const p = c[k].points; return p && p.alpha.map((a, i) => [a, p[key][i], !p.settled[i]]); };
    const line = (key) => have.map((k) => ({ name: names[k], color: COLORS[k], x: c[k].alpha, y: c[k][key], dots: dots(k, key),
      band: k === flown(ed) && c[k].worst && c[k].worst[key] ? [c[k].worst[key], c[k].best[key]] : null }));
    const drag = [...line("CD"), ...(c.tunnel && c.tunnel.turbulent ? [{ name: "Wind tunnel, all turbulent", color: COLORS.tunnel, x: c.tunnel.alpha, y: c.tunnel.turbulent, faint: true }] : [])];
    if (!have.length) return box.replaceChildren(h("p", { class: "hint", text: "No aerodynamics yet. The quick estimate takes a few seconds." }));
    const x = "angle of attack [°]", all = c[have[0]];
    box.replaceChildren(section("Curves, about the centre of gravity", legend(line("CL")) || h("p", { class: "hint", text: names[have[0]] }),
      lineChart({ title: "Lift coefficient", xLabel: x, series: line("CL"), digits: 2 }), lineChart({ title: "Drag coefficient", xLabel: x, series: drag, digits: 4, zero: true }),
      lineChart({ title: "Pitching moment coefficient (falling: stable)", xLabel: x, series: line("Cm"), digits: 3 }),
      all.worst ? h("p", { class: "hint", text: "The shaded band is how wrong the curve you fly with may be. The sources are under Key figures." }) : null,
      c.tunnel && c.tunnel.turbulent ? h("p", { class: "hint", text: "The faint line is what the wind tunnel computed, with a turbulent boundary layer everywhere. The dots lie on it." }) : null,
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
      h("div", { class: "btnrow" }, button("Quick estimate", () => ed.startJob({ kind: "estimate" }), { class: "ed-button go", disabled: ed.readonly })), outdated, job, howItWorks(),
      f.number({ label: "Cruise speed", unit: "m/s", key: "cruise", digits: 1, min: 1.5, max: 150, empty: null, placeholder: ed.state.report.speeds ? `${ed.state.report.speeds.cruise.toFixed(1)} (automatic)` : "automatic", get: () => ed.doc.cruise_speed, set: (v, d) => { d.cruise_speed = v; } }),
      ed.state.curves.estimate && ed.state.curves.tunnel ? f.select({ label: "Fly with", key: "aero", options: [["estimate", "Quick estimate"], ["tunnel", "Wind tunnel"]], get: () => ed.doc.aero, set: (v, d) => { d.aero = v; } }) : null,
      ed.state.curves.tunnel ? laminarSwitch(ed, f) : null,
      f.select({ label: "Fly as", key: "fly_as", options: [["pessimistic", "Pessimistic"], ["expected", "Expected"], ["optimistic", "Optimistic"]], get: () => ed.doc.fly_as || "expected", set: (v, d) => { d.fly_as = v; } }),
      h("p", { class: "hint", text: "Pessimistic: the earliest stall and the most drag within the uncertainty. Does it still fly then?" })),
    box,
    section("Key figures", ...figures(ed, f), uncertainty(ed, f)),
  ];
}

const flown = (ed) => (ed.state.report.aero_source === "tunnel" ? "tunnel" : "estimate");
// Where the uncertainty of stall and drag comes from.
function uncertainty(ed, f) {
  const box = h("div", {});
  f.live(() => {
    const r = ed.state.report.ranges;
    if (!r) return box.replaceChildren();
    const part = (x) => `${x.low < 1 ? `−${Math.round(100 * (1 - x.low))}` : "0"} to ${x.high > 1 ? `+${Math.round(100 * (x.high - 1))}` : "0"} %`;
    const rows = (k, name) => [[name, part(r[k])], ...r[k].sources.map((x) => [`· ${x.name}`, part(x)])];
    box.replaceChildren(h("details", { class: "ed-more" }, h("summary", { text: "How uncertain, and why?" }), table(["Quantity and source", "Range"], [...rows("lift", "Highest lift"), ...rows("drag", "Drag of the sections")]),
      h("p", { class: "hint", text: "The sources are independent, so their widths add like the sides of a right angle, not one on top of the other. Measured airfoils: what the same method gets wrong on wings that were measured in a real wind tunnel." })));
  });
  return box;
}

// The long version is in docs/concepts/aircraft-editor.md, section 5.
function howItWorks() {
  const p = (title, text) => h("p", { class: "hint" }, h("b", { text: `${title} ` }), text);
  return h("details", { class: "ed-more" }, h("summary", { text: "How does the quick estimate work?" }),
    p("The shape.", "Wings, tails and fins are cut into slices across the span. Each slice gives its chord, twist and section, straight from your model."),
    p("Lift.", "A vortex lattice: every slice is replaced by small vortices, just strong enough that no air flows through the wing. All surfaces are solved together, so the tail feels the air that the wing turns down. This also gives the damping when the aircraft rolls, pitches or yaws, and the effect of the control surfaces."),
    p("Drag and stall.", "The lattice knows no friction. So a neural network that was trained on a section program (NeuralFoil) says for every slice how much drag it has at this speed, and how much lift it can carry before the flow separates."),
    p("Fuselage.", "Simple formulas for slender bodies: friction, and a moment that lifts the nose further."),
    p("Expect about", "10 % on the lift, 5 to 10 % of the chord on the neutral point, 10 to 30 % on damping and drag. Control surfaces come out too strong, by up to 75 % on an aircraft with published values. The real stall usually comes earlier."),
    p("Not included:", "gaps, separated flow at the hinges, and what wing and fuselage do to each other's friction. That is what the wind tunnel is for."));
}
function figures(ed, f) {
  const span = (v, digits) => (v && v.every((x) => x) ? ` (${Math.min(...v).toFixed(digits)} to ${Math.max(...v).toFixed(digits)})` : "");
  const r = () => ed.state.report, aero = () => ed.state.curves[r().aero_source === "tunnel" ? "tunnel" : "estimate"] || ed.state.curves.estimate;
  return [
    f.output("Weight", () => r().mass && gram(r().mass)),
    f.output("Centre of gravity", () => r().cg && (ed.state.glides ? `${metre(-r().cg[0])} behind the nose` : offCentre(ed))),
    f.output("Neutral point", () => (r().x_np === undefined ? null : `${metre(-r().x_np)} behind the nose`)),
    f.output("Stability margin", () => (r().margin === undefined ? null : `${(100 * r().margin).toFixed(1)} % of the chord`)),
    f.output("Wing area", () => aero() && `${(aero().S * 100).toFixed(1)} dm²`),
    f.output("Stall", () => r().speeds && `${r().speeds.stall.toFixed(1)} m/s at ${aero() ? aero().alpha_stall.toFixed(0) : "–"}°${span(r().ranges && r().ranges.stall, 1)}`),
    f.output("Cruise", () => r().speeds && `${r().speeds.cruise.toFixed(1)} m/s`),
    f.output("Glide ratio at cruise", () => r().trim && r().mass ? `${((r().mass * 9.80665) / r().trim.drag).toFixed(1)}${span(r().ranges && r().ranges.glide, 1)}` : null),
    f.output("Thrust / weight", () => (r().power && r().mass ? (r().power.thrust / 9.80665 / r().mass).toFixed(2) : null)),
    f.output("Hover throttle", () => (r().hover_throttle ? pct(r().hover_throttle) : null)),
    f.output("Motor delay", () => (r().motor_lag ? `${(1000 * r().motor_lag).toFixed(0)} ms` : null)),
    f.output("Flight time", () => (r().endurance ? `about ${r().endurance.toFixed(0)} min` : null)),
  ];
}

// --------------------------------------------------------------------------------- controls
// The setups are saved by themselves, apart from the document: undo doesn't reach them.
function controlsStep(ed, f) {
  f.frame(() => ed.control.frame());
  return [ed.control.box, sticks(ed, f, { title: "Try it" }),
    section("For all aircraft", h("p", { class: "hint", text: "Calibration, dead zone, expo, shortcuts, the switch between control setups and the keys are in the controller settings." }), button("Open the controller settings", () => ed.actions.controls()))];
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

const glides = (ed) => ed.state.glides, hovers = (ed) => ed.state.hovers;
// Every aircraft has the same steps. ``why`` says why one has nothing to do (yet), and which step
// would change that; its title is grey then.
const NO_MODEL = "This aircraft has no model";
const noBodies = (ed) => (ed.doc.bodies.length ? null : [`${NO_MODEL}, so there are no bodies to name and weigh. Import one in the step Model. An aircraft that only hovers can fly without it.`, "import"]);
const noWing = (ed, text) => (glides(ed) ? null : ed.doc.bodies.length ? [`No aerodynamic surfaces: no body of this aircraft is a wing. ${text} If it has a wing, choose that role for the body in the step Airframe.`, "bodies"] : [`No aerodynamic surfaces: this aircraft has no model. ${text} Import a model with a wing in the step Model to get them.`, "import"]);
const noSurfaces = (ed) => (ed.doc.surfaces.length ? null : noWing(ed, "Its motors alone steer it."));
const noAero = (ed) => noWing(ed, ed.state.mesh ? "Its drag is an estimate, which the step Wind tunnel can replace." : "Its drag is a typical value for its size.");
const noTunnel = (ed) => (ed.state.mesh ? (glides(ed) || hovers(ed) ? null : ["The wind tunnel needs to know what the aircraft is: mark a body as wing in the step Airframe, or add motors that lift it.", "bodies"]) : [`${NO_MODEL}, so there is nothing to put into the wind tunnel. Import one in the step Model.`, "import"]);
export function missing(ed, s) {
  const [text, step] = s.why(ed), to = STEPS.find((x) => x.id === step);
  return [section(null, h("p", { class: "ed-missing", role: "status", text }), button(`Go to ${to.title}`, () => ed.go(step)))];
}
export const STEPS = [
  { id: "import", title: "Model", focus: "body", build: importStep, done: (ed) => !!ed.state.mesh || (hovers(ed) && !glides(ed)) },
  { id: "bodies", title: "Airframe", focus: "body", quiet: true, build: bodyStep, why: noBodies, done: (ed) => ed.doc.bodies.some((b) => b.mass > 0) },
  { id: "parts", title: "Components", focus: "part", xray: true, build: partStep, done: (ed) => ed.doc.parts.some((p) => p.kind === "thruster") || ["battery", "motor"].every((k) => ed.doc.parts.some((p) => p.kind === k)) },
  { id: "surfaces", title: "Control surfaces", focus: "surface", build: surfaceStep, why: noSurfaces, done: (ed) => ed.doc.surfaces.length > 0 },
  { id: "aero", title: "Aerodynamics", focus: "body", build: aeroStep, why: noAero, done: (ed) => !!ed.state.report.aero_source && !ed.state.report.aero_outdated },
  { id: "tunnel", title: "Wind tunnel", focus: "body", build: tunnelStep, optional: true, why: noTunnel, done: (ed) => !!(ed.state.curves.tunnel || (ed.state.drag && ed.state.drag.tunnel)) },
  { id: "controls", title: "Controls", focus: "surface", build: controlsStep, done: () => true },
  { id: "check", title: "Check and fly", focus: "part", build: checkStep, done: (ed) => ed.state.report.ready },
];
export { KINDS };
