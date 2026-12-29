// The wind tunnel in the editor: a map of all points (what is done, what is running, how it went),
// the convergence of the point being computed, and the controls of the flow picture on the stage.
import { legend, lineChart } from "./chart.js";
import { SCALES, forgetFlows, gradient, loadFlow } from "./flow.js";
import { switchPoint } from "./experiments.js";
import { button, h, section } from "./forms.js";

const $ = (id) => document.getElementById(id);
const deg = (v) => `${v < 0 ? "−" : ""}${Math.abs(v)}°`;
const pct = (x) => `${(100 * x).toFixed(0)} %`;
const STATES = { done: "computed", unsettled: "did not settle, average", running: "being computed", waiting: "waiting", failed: "failed", off: "left out" };

// Names of the deflected surfaces: both elevons at 10° are "Elevons +10°".
export function turned(ed, deflect) {
  if (!deflect.length) return "";
  const name = (id) => (ed.doc.surfaces.find((s) => s.id === id) || { name: id }).name, sign = (d) => `${d > 0 ? "+" : "−"}${Math.abs(d)}°`;
  const plain = (id) => name(id).replace(/\s*\b(left|right)\b/i, "");
  if (deflect.length > 1 && deflect.every(([i, d]) => d === deflect[0][1] && plain(i) === plain(deflect[0][0]))) return `${plain(deflect[0][0])}s ${sign(deflect[0][1])}`;
  return deflect.map(([i, d]) => `${name(i)} ${sign(d)}`).join(", ");
}
// Angles count from the direction of flight. The aircraft's own ones are stored.
const seen = (p) => (p.seen ? p.seen : [p.alpha, p.beta]).map((v) => +v.toFixed(1));
export function says(ed, p) {
  const [alpha, beta] = seen(p);
  return [`${deg(alpha)} angle of attack`, beta && `${deg(beta)} sideslip`, p.tilt !== null && p.tilt !== undefined && `mounts at ${deg(p.tilt)}`, turned(ed, p.deflect), p.speed && `${p.speed} m/s`, p.down && "from above"].filter(Boolean).join(", ");
}
// The lift with its flutter, where the flow never comes to rest.
const values = (p) => (p.CL === undefined ? "" : `lift ${p.CL.toFixed(3)}${p.spread > 0.01 ? ` ± ${p.spread.toFixed(2)}` : ""}, drag ${p.CD.toFixed(4)}`);

// Several points may be computed at the same time. All of them, the main one first:
export const runningPoints = (ed) => (ed.job && ed.job.running && ed.job.now ? [ed.job.now, ...(ed.job.others || [])] : []);
export const isLive = (point) => /^live\d*$/.test(point || "");
// The one whose picture is shown, or the main one.
export function watched(ed, name = ed.flow && ed.flow.point) { const all = runningPoints(ed); return all.find((n) => n.live === name) || all[0] || null; }

// The single test being computed, from its id: "test coarse half s1-10 s2-10 a8 b0 v16".
function runningTest(now) {
  const m = now && /^test (\w+) (.*?) a(-?[\d.]+) b(-?[\d.]+)(?: v([\d.]+))?$/.exec(now.id);
  if (!m) return null;
  const deflect = [...m[2].matchAll(/ (\S+?)([+-][\d.]+)(?= |$)/g)].map(([, id, d]) => [id, +d]);
  return { id: `${m[2]} a${m[3]} b${m[4]}${m[5] ? ` v${m[5]}` : ""}`, mesh: m[1], alpha: +m[3], beta: +m[4], speed: m[5] ? +m[5] : null, deflect, state: "running", flow: null };
}

// --------------------------------------------------------------------------------- the map
const meshName = (m) => (m.startsWith("own") ? `own mesh ${m.slice(4)}` : `${m} mesh`);
export function tunnelMap(ed, f) {
  const box = h("div", { class: "tn-map" });
  let shown = "";
  f.live(() => {
    const s = ed.sweep, all = runningPoints(ed), test = runningTest(all[0]);
    if (!s || !s.points) { box.replaceChildren(); shown = ""; return; }
    // Single tests are points like the others, in rows of their own.
    const same = (p) => test && p.id === test.id && p.mesh === test.mesh, tests = [...(s.tests || []).filter((p) => !same(p)), ...(test ? [test] : [])];
    const points = [...s.points, ...tests].map((p) => ({ ...p, a: seen(p)[0], b: seen(p)[1] })), test_ = test && points[points.length - 1], runs = (p) => (p.mesh ? p === test_ && all[0] : all.find((n) => n.id === p.id));
    const key = JSON.stringify([points, all.map((n) => [n.id, Math.round(n.share * 50)]), ed.flow && ed.flow.point]);
    if (key === shown) return;
    shown = key;
    const alphas = [...new Set(points.map((p) => p.a))].sort((a, b) => a - b), rows = new Map();
    const halves = s.points.some((q) => q.id.startsWith("half"));
    for (const p of points) {
      const whole = halves && p.id.startsWith("full") && !p.b, plain = [p.b ? `sideslip ${deg(p.b)}` : "", p.tilt !== null && p.tilt !== undefined && `mounts ${deg(p.tilt)}`, turned(ed, p.deflect)].filter(Boolean).join(", ") || "straight";
      const name = [plain, p.speed && `${p.speed} m/s`, whole && "whole", p.down && "down"].filter(Boolean).join(", ");
      const row = p.mesh ? `Test ${p.mesh}: ${name}` : name.replace(/^./, (c) => c.toUpperCase());
      if (!rows.has(row)) rows.set(row, new Map());
      rows.get(row).set(p.a, p);
    }
    const cell = (p) => {
      if (!p) return h("span", {});
      const run = runs(p), state = run ? "running" : p.off ? "off" : p.state, choice = !p.mesh && !p.flow && !p.extra && !run && !ed.readonly && !!s.experiments;
      const b = h("button", { type: "button", class: `tn-point ${state}${(s.straight || []).includes(p.id) && !p.mesh ? " straight" : ""}${ed.flow && ed.flow.point === (run ? run.live || "live" : p.flow) ? " shown" : ""}`, disabled: !p.flow && !run && !choice, onclick: () => (choice ? switchPoint(ed, p.id) : ed.showFlow(run ? run.live || "live" : p.flow)),
        title: [says(ed, p), p.mesh && `single test, ${meshName(p.mesh)}`, STATES[state], values(p), p.error, p.flow || run ? "Click to see the flow" : choice ? (p.off ? "Click to compute it, too" : "Click to leave it out") : state === "waiting" ? "" : "no picture of the flow", p.cells && `${Math.round(p.cells / 1000)},000 cells, ${p.iterations} iterations`, p.yplus && `y⁺ ${p.yplus[2]} on average, ${p.yplus[1]} at most`, p.again && "the first try failed; this is a second one from rest, with smaller steps", p.old && "computed with earlier settings of this mesh", p.extra && "from an earlier plan: it still counts"].filter(Boolean).join("\n") });
      if (run) b.style.setProperty("--share", `${360 * run.share}deg`);
      return b;
    };
    const grid = h("div", { class: "tn-grid" }, h("small", { text: "Angle of attack" }), ...alphas.map((a) => h("small", { class: "num", text: deg(a) })),
      ...[...rows].flatMap(([name, row]) => [h("span", { class: "tn-row", text: name.replace(/^Test (\w+?)(?:_\w+)?: /, "Test, $1: "), title: name }), ...alphas.map((a) => cell(row.get(a)))]));
    grid.style.gridTemplateColumns = `minmax(78px, 1fr) repeat(${alphas.length}, ${alphas.length > 9 ? 18 : 26}px)`;
    const used = new Set(points.map((p) => (runs(p) ? "running" : p.off ? "off" : p.state)));
    const seen_ = points.some((p) => p.flow || runs(p)), open = !ed.readonly && s.experiments && points.some((p) => !p.mesh && !p.flow);
    const hint = [seen_ && "Click a blue or a yellow point to see its flow.", open && "Click a waiting point to leave it out."].filter(Boolean).join(" ");
    box.replaceChildren(h("p", { class: "hint", text: hint }), grid, h("div", { class: "tn-key" }, ...Object.keys(STATES).filter((k) => used.has(k)).map((k) => h("span", {}, h("i", { class: `tn-point ${k}` }), STATES[k]))));
  });
  return box;
}

// Lift and drag of the running point over the iterations: they have to become level.
const EQUATIONS = [["pressure", "Pressure", "#338ced"], ["speed", "Speed", "#e76624"], ["k", "k", "#199e70"], ["omega", "ω", "#c98500"]];
export function convergence(ed, f) {
  const box = h("div", { class: "tn-live" });
  let seen = "";
  f.live(() => {
    const now = watched(ed), key = now ? `${now.id} ${now.iteration} ${now.share}` : "";
    if (key === seen) return;
    seen = key;
    if (!now) return box.replaceChildren();
    // The first iterations jump wildly and would squeeze the rest into a line.
    const n = now.n || [], from = n.findIndex((v) => v >= Math.max(20, 0.12 * (now.iteration || 0))), cut = (l) => l.slice(Math.max(0, from));
    const line = (k, name) => lineChart({ title: name, xLabel: "iteration", height: 104, digits: k === "CL" ? 3 : 4, series: [{ name, color: "#338ced", x: cut(n), y: cut(now[k]) }] });
    box.replaceChildren(...(cut(n).length > 4 ? [h("p", { class: "hint", text: runningPoints(ed).length > 1 ? `${says(ed, (ed.sweep && ed.sweep.points || []).find((p) => p.id === now.id) || { alpha: 0 })}: done when both lines have become level. Click another running point in the map to see that one.` : "The point being computed. It is done when both lines have become level." }), line("CL", "Lift coefficient"), line("CD", "Drag coefficient"), ...residuals(now)] : [h("p", { class: "hint", text: now.text.startsWith("mesh") ? "Building the mesh for this shape …" : "The flow is starting …" })]));
  });
  return box;
}
// How far each equation is from being solved, in powers of ten.
function residuals(now) {
  const r = now.residuals || {}, series = EQUATIONS.filter(([k]) => (r[k] || []).length > 4).map(([k, name, color]) => ({ name, color, x: (now.n || []).slice(0, r[k].length), y: r[k].map((v) => (v > 0 ? Math.log10(v) : NaN)) }));
  if (!series.length) return [];
  return [lineChart({ title: "Error left in each equation: −4 means 1/10,000", xLabel: "iteration", height: 150, digits: 1, series }), legend(series), h("p", { class: "hint", text: "They have to fall and then stay low (k and ω are the turbulence). A line that is frozen or rises again means trouble." })];
}

// ------------------------------------------------------------------------------ one's own test
export function ownTest(ed, f) {
  const want = ed.wish, field = (label, get, set, lim) => {
    const i = h("input", { type: "number", step: 1, min: -lim, max: lim, value: get(), "aria-label": label });
    i.addEventListener("input", () => { const v = parseFloat(i.value), ok = Math.abs(v) <= lim; i.classList.toggle("bad", !ok); if (ok) set(v); });
    return f.row(label, i, "°");
  };
  const speed = h("input", { type: "number", step: 1, min: 1, max: 150, value: want.speed ?? "", "aria-label": "Speed" });
  speed.addEventListener("input", () => { const v = speed.value === "" ? null : parseFloat(speed.value), ok = v === null || (v >= 1 && v <= 150); speed.classList.toggle("bad", !ok); if (ok) want.speed = v; });
  f.live(() => { speed.placeholder = ed.sweep && ed.sweep.speed ? `${ed.sweep.speed.toFixed(1)} (cruise)` : "cruise"; });
  const list = h("div", { class: "ed-list" }), go = button("Compute this one", () => ed.startJob({ kind: "tunnel", mesh: ed.tunnel.mesh, test: want }), { class: "ed-button go" }), hint = h("p", { class: "hint" });
  let seen = "";
  f.live(() => {
    const s = ed.sweep || {}, busy = !!ed.job && ed.job.running;
    go.disabled = ed.readonly || busy || !s.installed;
    const even = !want.beta && ed.doc.surfaces.every((q, _, all) => (want.deflect[q.id] || 0) === (want.deflect[all[0].id] || 0)), minutes = s.one && s.one[even ? 0 : 1];
    hint.textContent = minutes ? `Roughly ${Math.max(1, Math.round(minutes))} min with the mesh chosen above. A new shape needs a mesh of its own first; the next angle with the same shape is quicker.` : "";
    const key = JSON.stringify([s.tests, ed.flow && ed.flow.point]);
    if (key === seen) return;
    seen = key;
    list.replaceChildren(...(s.tests || []).map((p) => h("div", { class: `ed-item part${ed.flow && ed.flow.point === p.flow ? " active" : ""}`, onclick: () => p.flow && ed.showFlow(p.flow) }, h("b", { text: says(ed, p) }), h("span", { text: values(p) }))));
  });
  const mounts = ed.doc.parts.some((p) => p.kind === "tilt"), tilt = h("input", { type: "number", step: 5, min: -180, max: 180, value: want.tilt ?? "", placeholder: "as it flies", "aria-label": "Angle of the tilt mounts" });
  tilt.addEventListener("input", () => { const v = tilt.value === "" ? null : parseFloat(tilt.value), ok = v === null || Math.abs(v) <= 180; tilt.classList.toggle("bad", !ok); if (ok) want.tilt = v; });
  return h("details", { class: "ed-more", open: ed.wishOpen, ontoggle: (e) => { ed.wishOpen = e.target.open; } }, h("summary", { text: "Test of your own" }),
    h("p", { class: "hint", text: "Any angle from the direction of flight and any deflection, just to look at the flow. It doesn't change the aircraft's data." }),
    field("Angle of attack", () => want.alpha, (v) => { want.alpha = v; }, 180), field("Sideslip, wind from the right", () => want.beta, (v) => { want.beta = v; }, 90), f.row("Speed", speed, "m/s"),
    mounts ? f.row("Tilt mounts at", tilt, "°") : null,
    ...ed.doc.surfaces.map((s) => field(s.name, () => want.deflect[s.id] || 0, (v) => { want.deflect[s.id] = v; }, 60)),
    hint, h("div", { class: "btnrow" }, go), list);
}

// ----------------------------------------------------------------------- the flow on the stage
export class FlowPanel {
  constructor(ed) {
    this.ed = ed;
    $("fl-close").addEventListener("click", () => ed.showFlow(null));
    $("fl-prev").addEventListener("click", () => this.step(-1)); $("fl-next").addEventListener("click", () => this.step(1));
    $("fl-play").addEventListener("click", () => this.play(!this.timer));
    $("fl-cuts").addEventListener("change", (e) => { ed.view.flow.set({ cuts: e.target.value }); this._legend(); e.target.blur(); });
    $("fl-lines").addEventListener("change", (e) => { ed.view.flow.set({ lines: e.target.checked }); this._legend(); });
    $("fl-skin").addEventListener("change", (e) => { ed.view.flow.set({ skin: e.target.checked }); this._legend(); });
    $("fl-mesh").addEventListener("click", () => { const s = ed.sweep || {}, p = [...(s.points || []), ...(s.tests || [])].find((q) => q.flow === ed.flow.point); ed.showGrid(p && p.drawn ? p.drawn : (watched(ed) || {}).grid); });
    $("fl-air").addEventListener("click", () => ed.view.step(!ed.view.wide));
    this.wanted = 0;
  }
  // All points with a picture that differ from the shown one in the angle of attack only, or else
  // all with a picture.
  row() {
    const { ed } = this, s = ed.sweep || {}, all = [...(s.points || []), ...(s.tests || [])].filter((p) => p.flow), here = all.find((p) => p.flow === (ed.flow || {}).point);
    const like = (p) => JSON.stringify([seen(p)[1], p.tilt, p.deflect, p.mesh, p.speed, p.down]);
    const row = here ? all.filter((p) => like(p) === like(here)).sort((a, b) => seen(a)[0] - seen(b)[0]) : all;
    return row.length > 1 ? row : all;
  }
  step(n) {
    const row = this.row(), i = row.findIndex((p) => p.flow === (this.ed.flow || {}).point);
    if (row.length) this.ed.showFlow(row[(i + n + row.length) % row.length].flow, true);
  }
  play(on) {
    clearInterval(this.timer);
    this.timer = on ? setInterval(() => this.step(1), 1600) : null;
    $("fl-play").textContent = on ? "❚❚ Stop" : "▶ Play the angles";
  }
  // point: file name, "live" or null. Returns when it is on the screen.
  async show(point) {
    const { ed } = this, n = ++this.wanted;
    if (!point) { this.play(false); ed.flow = null; if (ed.view.wind) { ed.view.showFlow(null); ed.view.setAir(null); } $("ed-flow").classList.add("hidden"); return; }
    try {
      const d = await loadFlow(ed.name, point, !isLive(point));
      if (n !== this.wanted || !ed.doc) return;
      ed.flow = { point, head: d.head };
      ed.view.showFlow(d);
      ed.view.setAir(d.head.box, d.head.half);
      $("fl-air").classList.toggle("hidden", !d.head.box);
      $("ed-flow").classList.remove("hidden");
      this._caption(); this._legend();
    } catch (e) { if (n === this.wanted) ed._status(e.message, true); }
  }
  _caption() {
    const { ed } = this, { point, head } = ed.flow, s = ed.sweep || {}, p = [...(s.points || []), ...(s.tests || [])].find((q) => (isLive(point) ? q.id === head.id : q.flow === point));
    $("fl-title").textContent = p ? says(ed, p) : says(ed, { alpha: head.alpha, beta: head.beta, deflect: head.deflect || [] });
    $("fl-values").textContent = isLive(point) ? `still computing, iteration ${head.iteration}` : [p && values(p), p && p.state === "unsettled" ? "the flow did not settle: a moment of it" : "", p && p.mesh && meshName(p.mesh), p && p.old && "with earlier settings", p && p.cells && `${Math.round(p.cells / 1000)},000 cells`, p && p.yplus && `y⁺ ${p.yplus[2]}`, `${head.speed.toFixed(0)} m/s`].filter(Boolean).join(" · ");
    const many = this.row().length > 1;
    $("fl-mesh").classList.toggle("hidden", !(p && p.drawn) && !(isLive(point) && (watched(ed) || {}).grid));
    for (const id of ["fl-prev", "fl-next", "fl-play"]) $(id).disabled = !many;
  }
  _legend() {
    const o = this.ed.view.flow.options, bar = (key, what) => {
      const s = SCALES[key], strip = h("i", {});
      strip.style.background = gradient;
      return h("div", { class: "fl-scale" }, h("b", { text: what }), h("div", {}, strip, h("div", { class: "ticks" }, ...s.ticks.map(([, t]) => h("small", { text: t })))), h("small", { class: "ends", text: `${s.ends[0]} ↔ ${s.ends[1]}` }));
    };
    const cp = [o.skin && "skin", o.cuts === "cp" && "cuts"].filter(Boolean), speed = [o.cuts === "speed" && "cuts", o.lines && "streamlines"].filter(Boolean);
    $("fl-legend").replaceChildren(...(cp.length ? [bar("cp", `Pressure (${cp.join(", ")})`)] : []), ...(speed.length ? [bar("speed", `Speed (${speed.join(", ")})`)] : []));
  }
}
// How a computation is going. other: something else to say than what the job itself reports
export function jobNote(ed, box, kind, other) {
  const j = other || ed.job;
  if (!j || (!other && j.kind !== kind)) return box.replaceChildren();
  const bar = h("div", { class: "bar" }, h("div", { class: "fill" }));
  bar.firstChild.style.width = pct(j.progress);
  if (j.running) return box.replaceChildren(h("span", { text: j.text }), bar, ...(other ? [] : [button("Stop", () => ed.stopJob())]));
  const done = j.mesh ? "Done: the mesh is on the left." : kind === "tunnel" && ed.doc.aero !== "tunnel" && ed.state.curves.tunnel ? "Done. To use the result, choose “Wind tunnel” under “Fly with”." : "Done.";
  box.replaceChildren(j.error ? h("p", { class: "hint warn", text: j.error }) : h("p", { class: "hint", text: j.stopped ? (kind === "tunnel" && !j.mesh ? "Stopped. The finished points are kept." : "Stopped.") : done }));
}
