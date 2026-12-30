// The step "Wind tunnel": first the mesh, then the points, then the results. Nothing is computed
// before its mesh has been built and could be looked at.
import { COLORS, legend, lineChart, table } from "./chart.js";
import { experimentRows } from "./experiments.js";
import { button, h, section } from "./forms.js";
import { airButton, lookInside, meshForecast, meshSettings } from "./grid.js";
import { convergence, jobNote, ownTest, runningPoints, tunnelMap, turned } from "./tunnel.js";

const SIZES = [["coarse", "Coarse: quick, for a first look"], ["medium", "Medium"], ["fine", "Fine: needs 8 GB of memory"], ["own", "Own settings"]];
const hours = (m) => (m < 90 ? `${Math.max(1, Math.round(m / 5) * 5)} min` : `${(m / 60).toFixed(1)} hours`);
const pct = (x) => `${(100 * x).toFixed(0)} %`;

const tiltOf = (x) => { const m = / t(-?[\d.]+)$/.exec(x.shape); return m ? +m[1] : null; };
function shapeText(ed, x) {
  const turn = turned(ed, x.deflect), tilt = tiltOf(x);
  return [turn || "Neutral", tilt !== null && `mounts at ${tilt}°`, !x.half && ed.sweep.shapes.some((o) => o.half) && "whole aircraft"].filter(Boolean).join(", ");
}
// The shape chosen in the list, or the one that is needed next.
function chosen(ed) {
  const all = (ed.sweep && ed.sweep.shapes) || [];
  return all.find((x) => x.shape === ed.shape) || all.find((x) => x.left) || all[0] || null;
}

// ------------------------------------------------------------------------------- 1 the mesh
function meshPart(ed, f) {
  const sel = h("select", { disabled: ed.readonly }, ...SIZES.map(([v, t]) => h("option", { value: v, text: t })));
  sel.addEventListener("change", () => { ed.tunnel.mesh = sel.value; ed.meshChosen = true; sel.blur(); ed.sweep = null; ed.form.refresh(); ed.askTunnel().then(() => { if (ed.gridPanel.point) ed.showGrid(null); }); });
  f.live(() => { if (document.activeElement !== sel) sel.value = ed.tunnel.mesh; });
  const shape = h("select", {}), note = h("p", { class: "hint" });
  shape.addEventListener("change", () => { ed.shape = shape.value; shape.blur(); ed.form.refresh(); const x = chosen(ed); if (ed.gridPanel.point) ed.showGrid(x.picture || "sketch"); });
  const build = button("Build the mesh", () => {
    const x = chosen(ed);
    if (x.picture) return ed.showGrid(x.picture);
    ed.showMesh = true;
    return ed.startJob({ kind: "tunnel", mesh: ed.tunnel.mesh, only_mesh: true, test: { deflect: Object.fromEntries(x.deflect), whole: !x.half, tilt: tiltOf(x) } });
  }, { class: "ed-button go" });
  const preview = button("Show what gets refined", () => ed.showGrid("sketch")), job = h("div", { class: "ed-job" });
  f.live(() => {
    const s = ed.sweep, x = chosen(ed), busy = !!ed.job && ed.job.running;
    const list = ((s && s.shapes) || []).map((o) => [o.shape, `${shapeText(ed, o)}${o.picture ? " ✓" : ""}`]), text = JSON.stringify(list);
    if (shape.dataset.list !== text) { shape.dataset.list = text; shape.replaceChildren(...list.map(([v, t]) => h("option", { value: v, text: t }))); }
    if (x) shape.value = x.shape;
    preview.disabled = !x;
    build.textContent = x && x.picture ? "Show the mesh" : "Build the mesh";
    build.disabled = !x || (!x.picture && (ed.readonly || busy || !s.installed));
    note.textContent = !x ? "" : x.picture ? "This mesh is ready. It is kept until the shape or a setting changes." : "Not built yet with these settings.";
    // Meshes that a running sweep builds for itself are shown here as well.
    const now = busy && (runningPoints(ed).find((n) => /^mesh/i.test(n.text)) || ed.job.now), own = ed.job && ed.job.mesh;
    if (own) jobNote(ed, job, "tunnel");
    else if (now && /^mesh/i.test(now.text)) jobNote(ed, job, "tunnel", { running: true, progress: now.share, text: now.text.replace(/^./, (c) => c.toUpperCase()) });
    else job.replaceChildren();
  });
  return section("1 · Mesh",
    h("p", { class: "hint", text: "The air around the aircraft is divided into small cells. How fine they are decides about the result and the time. Every deflection is a shape of its own and gets its own mesh." }),
    f.row("Mesh", sel), meshSettings(ed, f), meshForecast(ed, f),
    f.row("Shape", shape), note, h("div", { class: "btnrow" }, airButton(ed), preview, build), job);
}

// ----------------------------------------------------------------------------- 2 the points
function pointsPart(ed, f) {
  const note = h("div", {}), job = h("div", { class: "ed-job" }), start = button("Start", () => ed.startJob({ kind: "tunnel", mesh: ed.tunnel.mesh, parallel: ed.tunnel.parallel || undefined }), { class: "ed-button go" });
  const lanes = h("select", {}, ...[0, 1, 2, 3, 4].map((n) => h("option", { value: n, text: n ? String(n) : "Automatic" })));
  lanes.addEventListener("change", () => { ed.tunnel.parallel = +lanes.value; lanes.blur(); ed.form.refresh(); });
  const atOnce = () => { const n = ed.tunnel.parallel || (ed.sweep && ed.sweep.parallel) || 1; return n > 1 ? 0.8 * n : 1; }; // each is a little slower
  f.live(() => { lanes.value = ed.tunnel.parallel || 0; lanes.options[0].textContent = ed.sweep && ed.sweep.parallel ? `Automatic (${ed.sweep.parallel})` : "Automatic"; lanes.disabled = ed.readonly || (!!ed.job && ed.job.running); });
  f.live(() => {
    const s = ed.sweep, busy = !!ed.job && ed.job.running, left = s && s.runs - s.done, next = s && s.shapes && s.shapes.find((x) => x.left), locked = !!next && !next.picture;
    start.disabled = ed.readonly || busy || !s || !!s.error || !s.installed || !left || locked;
    start.textContent = s && s.done && left ? "Continue" : "Start";
    note.replaceChildren(...(!s ? [h("p", { class: "hint", text: "…" })] : s.error ? [h("p", { class: "hint warn", text: s.error })] : [
      s.installed ? null : h("p", { class: "hint warn", text: "OpenFOAM isn't installed on this computer. The README says how; or run “aircraftsim tunnel” on one that has it." }),
      h("p", { class: "hint", text: !s.runs ? "No points: switch a row on or add one." : left ? `${s.runs} points on ${s.shapes.length} ${s.shapes.length === 1 ? "mesh" : "meshes"}${s.done ? `, ${s.done} of them done` : ""}${s.failed ? `, ${s.failed} failed and will be tried again` : ""}. That takes roughly ${hours(s.minutes / atOnce())}; the first points show it more exactly.` : `All ${s.runs} points are done.` }),
      locked && s.installed && !busy ? h("p", { class: "note warn", text: `First build and look at the mesh above: ${shapeText(ed, next)}. Then this can start.` }) : null,
    ].filter(Boolean)));
  });
  f.live(() => { if (ed.job && ed.job.mesh) job.replaceChildren(); else jobNote(ed, job, "tunnel"); });
  return section("2 · Points",
    h("p", { class: "hint", text: `Every row is computed at all its angles, sideslips and speeds. Click a row to change it.${ed.state.glides ? "" : " Without a wing the wind comes from every side in turn. Propellers are left out, unless you put them in the airflow: then they stand still."}` }),
    experimentRows(ed, f), tunnelMap(ed, f), note, f.row("Points at once", lanes), h("div", { class: "btnrow" }, start), job, convergence(ed, f));
}

// ---------------------------------------------------------------------------- 3 the results
// Speeds are an order, not separate things: one hue, from light (slow) to strong (fast).
const speedColor = (i, n) => { const t = n > 1 ? i / (n - 1) : 1; return `hsl(${20 - 2 * t} ${70 + 8 * t}% ${84 - 30 * t}%)`; };
function speedCurves(ed, f) {
  const box = h("div", {});
  let seen = null;
  f.live(() => {
    const c = ed.state.curves.tunnel, e = ed.state.curves.estimate, key = JSON.stringify([c, e]);
    if (key === seen) return;
    seen = key;
    if (!c) return box.replaceChildren(h("p", { class: "hint", text: "The curves appear as soon as five angles without deflection are done." }));
    const list = [{ speed: c.speed, alpha: c.alpha, CL: c.CL, CD: c.CD, Cm: c.Cm, main: true }, ...(c.speeds || [])].sort((a, b) => a.speed - b.speed), p = c.points;
    const dots = (q, k) => p.alpha.map((a, i) => [a, p[k][i], !p.settled[i], p.speed[i] || c.speed]).filter((d) => Math.abs(d[3] - q.speed) < 0.005 * q.speed);
    const name = (q) => `${q.speed.toFixed(1)} m/s${q.main && list.length > 1 ? " (cruise)" : ""}`;
    const series = (k) => [...(e ? [{ name: "Quick estimate", color: COLORS.before, x: e.alpha, y: e[k], faint: true }] : []),
      ...list.map((q, i) => ({ name: list.length > 1 ? name(q) : "Wind tunnel", color: list.length > 1 ? speedColor(i, list.length) : COLORS.tunnel, x: q.alpha, y: q[k], dots: dots(q, k), band: q.main && c.worst && c.worst[k] ? [c.worst[k], c.best[k]] : null })),
      ...(k === "CD" && c.turbulent ? [{ name: "All turbulent, as computed", color: COLORS.tunnel, x: c.alpha, y: c.turbulent, faint: true }] : [])];
    const x = "angle of attack [°]", chart = (title, k, digits, more = {}) => lineChart({ title, xLabel: x, series: series(k), digits, ...more });
    box.replaceChildren(...[legend(series("CL")), chart("Lift coefficient", "CL", 2), chart("Drag coefficient", "CD", 4, { zero: true }), chart("Pitching moment coefficient (falling: stable)", "Cm", 3),
      h("p", { class: "hint", text: `About the centre of gravity. Dots are computed points.${p.settled.every(Boolean) ? "" : " Hollow ones didn't settle, so they are averages."}` }),
      ...ed.doc.surfaces.filter((s) => c.factors && c.factors[s.id]).map((s) => h("p", { class: "hint", text: `${s.name}: ${pct(c.factors[s.id][0])} of the force that the quick estimate expects.` })),
      table(["Angle", ...list.flatMap((q) => ["CL", "CD", "Cm"].map((n) => (list.length > 1 ? `${n} ${q.speed.toFixed(0)} m/s` : n)))], c.alpha.map((a, i) => [a.toFixed(0), ...list.flatMap((q) => [q.CL[i].toFixed(3), q.CD[i].toFixed(4), q.Cm[i].toFixed(3)])]))].filter(Boolean));
  });
  const straight = h("p", { class: "hint" });
  f.live(() => { const n = ((ed.sweep && ed.sweep.straight) || []).length; straight.textContent = n ? `${n} finished ${n === 1 ? "point lies" : "points lie"} on a straight line between the neighbours (double ring in the map). On a finer mesh or at another speed you could leave ${n === 1 ? "it" : "them"} out.` : ""; });
  return h("div", {}, box, straight);
}
const looking = (ed, f) => [h("p", { class: "hint", text: "Click a computed point in the map above to see its flow on the left." }), ownTest(ed, f), lookInside(ed, f)];

// The wind tunnel's boundary layer is turbulent everywhere; that of a small wing is not.
export function laminarSwitch(ed, f) {
  const on = f.check({ label: "Subtract the drag that laminar flow saves", get: () => ed.doc.laminar !== false, set: (v, d) => { d.laminar = v; } });
  const old = h("p", { class: "hint", text: "This sweep is from before the correction. Start it once more: nothing is computed again." });
  f.live(() => old.classList.toggle("hidden", !!(ed.state.curves.tunnel && ed.state.curves.tunnel.laminar)));
  return h("div", {}, on, old);
}
const direction = (ed, f) => {
  const now = h("p", { class: "hint" });
  f.live(() => { const [r, p, y] = ed.doc.flight_direction || [0, 0, 0]; now.textContent = `Direction of flight: ${r || p || y ? [p && `${Math.abs(p)}° ${p > 0 ? "up" : "down"}`, y && `${Math.abs(y)}° ${y > 0 ? "right" : "left"}`, r && `rolled ${r}°`].filter(Boolean).join(", ") : "straight ahead"}. The wind blows against the thick arrow, and angles count from it. Finished points stay valid when you turn it.`; });
  return h("div", {}, now, h("div", { class: "btnrow ed-heading" }, button("Turn it", () => ed.view.showRings(true), { disabled: ed.readonly })));
};
export function tunnelStep(ed, f) {
  setTimeout(() => ed.askTunnel());
  const { glides } = ed.state, measured = () => (glides ? ed.state.curves.tunnel : ed.state.drag && ed.state.drag.tunnel);
  const use = measured() ? f.select({ label: "Fly with", key: "aero", options: [["estimate", glides ? "Quick estimate" : "Estimate"], ["tunnel", "Wind tunnel"]], get: () => ed.doc.aero, set: (v, d) => { d.aero = v; } }) : null;
  const results = glides ? [measured() ? laminarSwitch(ed, f) : null, speedCurves(ed, f)] : dragAreas(ed, f);
  return [section(null, h("p", { class: "hint", text: "Computes the flow around the model itself instead of estimating it. It runs beside everything else, can be stopped at any time and goes on where it was." }), direction(ed, f)),
    meshPart(ed, f), pointsPart(ed, f), section("3 · Results", use, ...results, ...looking(ed, f))];
}
// Without a wing: force and moment from every side. The drag areas are the figures to compare.
function dragAreas(ed, f) {
  const cm2 = (v) => `${(10000 * v).toFixed(0)} cm²`;
  const line = (i, label) => f.output(label, () => { const d = ed.state.drag; return d && (d.tunnel ? `${cm2(d.tunnel[i])} (estimate ${cm2(d.estimate[i])})` : cm2(d.estimate[i])); });
  return [h("p", { class: "hint", text: "The drag area is the drag coefficient times the area. The estimate takes the silhouette. The wind tunnel gives all forces and moments from every side; six points from different sides are enough for a first table." }), line(0, "Wind from the front"), line(1, "From the side"), line(2, "From above or below")];
}
