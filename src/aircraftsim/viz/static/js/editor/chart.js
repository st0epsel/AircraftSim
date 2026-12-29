// Line charts of the editor: thin lines on a quiet grid, a crosshair that reads all series.
import { h } from "./forms.js";

const NS = "http://www.w3.org/2000/svg";
const W = 330, L = 40, R = 10, T = 8, B = 30;
export const COLORS = { estimate: "#338ced", tunnel: "#e76624", now: "#338ced", second: "#e76624", before: "#8b95a7" };

function s(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].find((k) => k * mag >= raw - 1e-12) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) out.push(Math.abs(v) < 1e-9 * step ? 0 : v);
  return [out, step];
}
// As many decimals as the step needs: 0.25 has two, 0.2 has one.
const plain = (v, step) => { let n = 0; while (n < 6 && Math.abs(step * 10 ** n - Math.round(step * 10 ** n)) > 1e-6) n++; return v.toFixed(n); };

// series: [{name, color, x: [], y: [], faint, dots: [[x, y, hollow]]}]; limits: [{y, name}] as dashed lines
export function lineChart({ title, xLabel, series, digits = 3, height = 150, zero = false, limits = [], unit = "" }) {
  const H = height, all = series.filter((q) => q.x.length);
  const box = h("figure", { class: "chart" }, h("figcaption", { text: title }));
  if (!all.length) return box;
  const xs = all.flatMap((q) => q.x), ys = [...all.flatMap((q) => q.y), ...all.flatMap((q) => (q.dots || []).map((d) => d[1])), ...all.flatMap((q) => (q.band || []).flat()), ...limits.map((l) => l.y)].filter(Number.isFinite);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = Math.min(...ys, zero ? 0 : Infinity), y1 = Math.max(...ys, zero ? 0 : -Infinity);
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const pad = 0.06 * (y1 - y0);
  y0 -= zero && y0 === 0 ? 0 : pad; y1 += pad;
  const X = (v) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - R), Y = (v) => H - B - ((v - y0) / (y1 - y0)) * (H - B - T);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  const [yt, ys_] = ticks(y0, y1, 4), [xt, xs_] = ticks(x0, x1, 6);
  for (const v of yt) {
    svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: v === 0 ? "axis" : "grid" }));
    svg.append(s("text", { x: L - 5, y: Y(v) + 3.5, "text-anchor": "end" }, plain(v, ys_)));
  }
  for (const v of xt) svg.append(s("text", { x: X(v), y: H - B + 13, "text-anchor": "middle" }, plain(v, xs_)));
  svg.append(s("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, xLabel));
  for (const l of limits) {
    svg.append(s("line", { x1: L, x2: W - R, y1: Y(l.y), y2: Y(l.y), class: "limit" }));
    svg.append(s("text", { x: W - R, y: Y(l.y) - 4, "text-anchor": "end" }, l.name));
  }
  for (const q of all) if (q.band) { // how wrong it may be: [one end, the other end]
    const at = (y, x) => `${X(x).toFixed(1)} ${Y(y).toFixed(1)}`, [a, b] = q.band;
    svg.append(s("path", { d: `M${[...q.x.map((x, i) => at(a[i], x)), ...q.x.map((x, i) => at(b[i], x)).reverse()].join("L")}Z`, fill: q.color, class: "band" }));
  }
  for (const q of all) {
    let d = "", pen = false;
    q.x.forEach((x, i) => { const ok = Number.isFinite(q.y[i]); if (ok) d += `${pen ? "L" : "M"}${X(x).toFixed(1)} ${Y(q.y[i]).toFixed(1)}`; pen = ok; });
    svg.append(s("path", { d, stroke: q.color, class: q.faint ? "line faint" : "line" }));
    for (const [x, y, hollow] of q.dots || []) svg.append(s("circle", hollow ? { cx: X(x), cy: Y(y), r: 3.6, stroke: q.color, class: "dot hollow" } : { cx: X(x), cy: Y(y), r: 4, fill: q.color, class: "dot" }));
  }
  const cross = s("line", { y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  svg.append(cross);
  const tip = h("div", { class: "tip hidden" });
  const at = (q, x) => { // value of a series at x, between its points
    const i = q.x.findIndex((v) => v >= x - 1e-9);
    if (i < 0 || (i === 0 && x < q.x[0] - 1e-9)) return null;
    if (i === 0) return q.y[0];
    const f = (x - q.x[i - 1]) / (q.x[i] - q.x[i - 1] || 1);
    return q.y[i - 1] + f * (q.y[i] - q.y[i - 1]);
  };
  const grid = [...all].sort((a, b) => b.x.length - a.x.length)[0].x;
  svg.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
    const want = x0 + ((px - L) / (W - L - R)) * (x1 - x0);
    const x = grid.reduce((a, b) => (Math.abs(b - want) < Math.abs(a - want) ? b : a));
    cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(h("small", { text: `${xLabel.replace(/\s*\[.*/, "")} ${plain(x, xs_ / 10)}` }), ...all.map((q) => {
      const v = at(q, x), key = h("i"); key.style.background = q.color;
      return h("div", {}, key, h("b", { text: v === null ? "–" : `${v.toFixed(digits)}${unit}` }), h("span", { text: q.name }));
    }));
    tip.classList.remove("hidden");
    const left = (X(x) / W) * r.width;
    tip.style.left = left > r.width / 2 ? "" : `${left + 10}px`;
    tip.style.right = left > r.width / 2 ? `${r.width - left + 10}px` : "";
  });
  svg.addEventListener("pointerleave", () => { tip.classList.add("hidden"); cross.setAttribute("visibility", "hidden"); });
  box.append(h("div", { class: "plot" }, svg, tip));
  return box;
}

// One legend for a group of charts; a single series needs none.
export function legend(series) {
  if (series.length < 2) return null;
  return h("div", { class: "legend" }, ...series.map((q) => { const key = h("i", { class: q.faint ? "faint" : "" }); key.style.background = q.color; return h("span", {}, key, q.name); }));
}

// The same numbers as a table, for reading and copying.
export function table(columns, rows) {
  return h("details", { class: "values" }, h("summary", { text: "Values as a table" }),
    h("table", {}, h("tr", {}, ...columns.map((c) => h("th", { text: c }))), ...rows.map((r) => h("tr", {}, ...r.map((c) => h("td", { text: c }))))));
}
