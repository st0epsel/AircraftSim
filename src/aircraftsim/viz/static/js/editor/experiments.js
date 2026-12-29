// Which points the wind tunnel computes: rows of angles, sideslips, speeds and deflections, saved
// with the aircraft (`experiments` in aircraft.json; none there means the default set).
import { api } from "../api.js";
import { button, h } from "./forms.js";
import { turned } from "./tunnel.js";

const copy = (x) => JSON.parse(JSON.stringify(x));
const minus = (v) => String(v).replace("-", "−");

// "-8, -4 0:2:12" -> [-8, -4, 0, 2, ..., 12]; null if something in it isn't a number
export function numbers(text) {
  const out = [];
  for (const word of text.replace(/[−–]/g, "-").replace(/°/g, "").split(/[\s,;]+/).filter(Boolean)) {
    const v = word.split(":").map((x) => (/^[-+]?(\d+\.?\d*|\.\d+)$/.test(x) ? +x : NaN));
    if (v.some(Number.isNaN) || ![1, 3].includes(v.length)) return null;
    if (v.length === 1) { out.push(v[0]); continue; }
    const [a, step, b] = v, n = Math.floor((b - a) / step + 1e-6);
    if (!(n >= 0 && n < 200)) return null;
    for (let i = 0; i <= n; i++) out.push(+(a + i * step).toFixed(6));
  }
  return [...new Set(out)];
}
function span(list, unit) {
  const l = [...list].sort((a, b) => a - b), of = (v) => minus(v) + unit;
  return l.length > 3 ? `${of(l[0])} to ${of(l[l.length - 1])} (${l.length})` : l.map(of).join(", ");
}

export const rowsOf = (ed) => ed.doc.experiments || (ed.sweep && ed.sweep.experiments);
let later;
function change(ed, key, fn, render = false) {
  const from = rowsOf(ed);
  if (!from || ed.readonly) return;
  const now = copy(from);
  fn(now);
  ed.edit(`points ${key}`, (d) => { d.experiments = now; });
  if (render) ed.form.refresh();
  clearTimeout(later);
  later = setTimeout(() => ed.askTunnel(), 450);
}
// Leave a point out, or take it in again.
export function switchPoint(ed, id) {
  change(ed, `off ${id}`, (e) => { e.off = e.off.includes(id) ? e.off.filter((x) => x !== id) : [...e.off, id]; });
}

function name(ed, r) {
  const side = r.beta.some((b) => b) ? "Sideslip" : "";
  return [side, turned(ed, Object.entries(r.deflect))].filter(Boolean).join(", ") || (r.whole ? "Straight, whole aircraft" : "Straight");
}
function row(ed, f, i) {
  const now = () => (rowsOf(ed) || { rows: [] }).rows[i];
  const list = (label, key, unit, lim, hint, empty) => {
    const input = h("input", { type: "text", disabled: ed.readonly, "aria-label": label, placeholder: empty || "" });
    input.addEventListener("input", () => {
      const v = numbers(input.value), ok = v && (v.length || empty) && v.every((x) => x >= lim[0] && x <= lim[1]) && v.length <= lim[2];
      input.classList.toggle("bad", !ok);
      if (ok) change(ed, `${i} ${key}`, (e) => { e.rows[i][key] = v; });
    });
    f.live(() => { if (document.activeElement !== input && now()) input.value = now()[key].join(", "); });
    input.addEventListener("blur", () => { input.classList.remove("bad"); if (now()) input.value = now()[key].join(", "); });
    return f.row(label, input, unit, hint);
  };
  const turn = (s) => {
    const input = h("input", { type: "number", step: 1, min: -60, max: 60, disabled: ed.readonly, "aria-label": s.name });
    input.addEventListener("input", () => {
      const v = input.value === "" ? 0 : parseFloat(input.value), ok = Math.abs(v) <= 60;
      input.classList.toggle("bad", !ok);
      if (ok) change(ed, `${i} ${s.id}`, (e) => { if (v) e.rows[i].deflect[s.id] = v; else delete e.rows[i].deflect[s.id]; });
    });
    f.live(() => { if (document.activeElement !== input && now()) input.value = now().deflect[s.id] || 0; });
    return f.row(s.name, input, "°", "Positive: trailing edge down, or to the right for fins");
  };
  const on = h("input", { type: "checkbox", disabled: ed.readonly, "aria-label": "Compute this row", onclick: (e) => e.stopPropagation(), onchange: () => change(ed, `${i} on`, (e) => { e.rows[i].on = on.checked; }) });
  const title = h("b", {}), what = h("small", {});
  const whole = h("input", { type: "checkbox", disabled: ed.readonly, onchange: () => change(ed, `${i} whole`, (e) => { e.rows[i].whole = whole.checked; }) });
  const box = h("details", { class: "ex-row", open: ed.openRow === i, ontoggle: (e) => { if (e.target.open) ed.openRow = i; else if (ed.openRow === i) ed.openRow = null; } },
    h("summary", {}, on, h("span", {}, title, what)),
    list("Angles of attack", "alpha", "°", [-180, 180, 60], "From the direction of flight, separated by commas. 0:2:12 means from 0 to 12 in steps of 2"),
    list("Sideslip", "beta", "°", [-90, 90, 30], "Wind from the right is positive. Needs the whole aircraft, so twice the time"),
    list("Speeds", "speeds", "m/s", [1, 150, 12], "Several speeds use the same mesh", `cruise${ed.sweep && ed.sweep.speed ? ` (${ed.sweep.speed.toFixed(1)} m/s)` : ""}`),
    h("h4", { text: "Deflections" }), ...ed.doc.surfaces.map(turn),
    h("label", { class: "chk", title: "Half is enough if shape and wind are the same on both sides. It is found out by itself." }, whole, " Whole aircraft, even if half would do"),
    h("div", { class: "btnrow" }, button("Copy", () => { ed.openRow = i + 1; change(ed, "copy", (e) => e.rows.splice(i + 1, 0, copy(e.rows[i])), true); }, { disabled: ed.readonly }),
      button("Remove", () => { ed.openRow = null; change(ed, "remove", (e) => e.rows.splice(i, 1), true); }, { disabled: ed.readonly, class: "ed-button danger" })));
  f.live(() => {
    const r = now();
    if (!r) return;
    on.checked = r.on; whole.checked = r.whole; box.classList.toggle("off", !r.on);
    title.textContent = name(ed, r);
    what.textContent = [span(r.alpha, "°"), r.beta.some((b) => b) && `β ${span(r.beta, "°")}`, r.speeds.length && span(r.speeds, " m/s")].filter(Boolean).join(" · ");
  });
  return box;
}

export function experimentRows(ed, f) {
  const box = h("div", { class: "ex-rows" }), message = h("p", { class: "hint" });
  let seen = "", parts = [];
  f.live(() => {
    const e = rowsOf(ed), n = e ? e.rows.length : 0, key = `${n} ${ed.doc.surfaces.map((s) => s.id + s.name)}`;
    if (key === seen) return;
    seen = key;
    // The fields of rows that are gone must not be updated any more.
    const inner = Object.create(f, { live: { value: (fn) => { parts.push(fn); fn(); } } });
    parts = [];
    box.replaceChildren(...Array.from({ length: n }, (_, i) => row(ed, inner, i)));
  });
  f.live(() => { for (const fn of parts) fn(); });
  const down = h("input", { type: "checkbox", disabled: ed.readonly, onchange: () => change(ed, "down", (e) => { e.down = down.checked; }) });
  f.live(() => { const e = rowsOf(ed); down.checked = !!(e && e.down); });
  const preset = async (full) => {
    ed.openRow = null;
    if (!full) { ed.edit("points default", (d) => { d.experiments = null; }); return ed.askTunnel(); }
    try {
      const all = (await api(`/hangar/${ed.name}/tunnel?mesh=${ed.tunnel.mesh}&full=true`)).experiments;
      ed.edit("points full", (d) => { d.experiments = all; });
      await ed.askTunnel();
    } catch (e) { message.textContent = e.message; }
  };
  const fresh = () => {
    const n = rowsOf(ed).rows.length;
    ed.openRow = n;
    change(ed, "add", (e) => e.rows.push({ on: true, alpha: [4], beta: [0], speeds: [], deflect: {}, whole: false }), true);
  };
  const tilt = h("input", { type: "number", step: 5, min: -180, max: 180, placeholder: "as it flies", disabled: ed.readonly, "aria-label": "Tilt mounts at" });
  tilt.addEventListener("input", () => { const v = tilt.value === "" ? null : parseFloat(tilt.value); if (v === null || Math.abs(v) <= 180) change(ed, "tilt", (e) => { e.tilt = v; }); });
  f.live(() => { const e = rowsOf(ed); if (document.activeElement !== tilt) tilt.value = (e && e.tilt) ?? ""; });
  const mounts = ed.doc.parts.some((p) => p.kind === "tilt") ? h("div", {}, f.row("Tilt mounts at", tilt, "°", "One position at a time"), h("p", { class: "hint", text: "Empty: where they stand in normal flight. Only those points make the table for flying; others are for looking at." })) : null;
  return h("div", {}, box, mounts, message,
    h("div", { class: "btnrow" }, button("+ Row", fresh, { disabled: ed.readonly }),
      button("Default set", () => preset(false), { disabled: ed.readonly, title: "What a table to fly with needs, at cruise speed" }),
      button("Full table", () => preset(true), { disabled: ed.readonly, title: ed.state.glides ? "Every kind of surface at four deflections and three angles of attack. Takes much longer" : "Every 30° instead of 45°. Takes twice as long" })),
    !ed.state.glides ? null : h("label", { class: "chk", title: "The same angles once more, falling. If both ways differ, that is the hysteresis of the stall. Flying uses the rising one." }, down, " Near the stall also on the way down"));
}
