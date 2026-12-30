// The lines of a block diagram, drawn and moved here instead of by LiteGraph: a line runs through
// its handles (``link.route``, up to 12 points), and between two of them is a spot that becomes a
// new handle when it is dragged. Concept: docs/concepts/block-diagrams.md, section "Lines".
export const MOST = 12;
const NEAR = 7, STEPS = 16; // pixels on the screen; pieces of a curve for finding the nearest

const mix = (a, b, s) => a + (b - a) * s;
const far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// Bézier curves through all points: out of a block to the right, into one from the left, and at a
// handle along the direction from the point before to the one after.
export function curves(points) {
  const last = points.length - 1;
  const way = points.map((p, i) => {
    if (i === 0 || i === last) return [1, 0];
    const a = points[i - 1], b = points[i + 1], d = far(a, b) || 1;
    return [(b[0] - a[0]) / d, (b[1] - a[1]) / d];
  });
  return points.slice(1).map((b, i) => {
    const a = points[i], d = 0.25 * far(a, b), u = way[i], v = way[i + 1];
    return [a, [a[0] + u[0] * d, a[1] + u[1] * d], [b[0] - v[0] * d, b[1] - v[1] * d], b];
  });
}
export function at(c, s) {
  const p = (i) => { const [a, b, d, e] = c.map((x) => x[i]), k = mix(b, d, s); return mix(mix(mix(a, b, s), k, s), mix(k, mix(d, e, s), s), s); };
  return [p(0), p(1)];
}

export class Lines {
  // host: the diagram editor. It has graph, canvas (LiteGraph), page, _changed(), _props().
  constructor(host) {
    Object.assign(this, { host, chosen: null, over: null, drag: null, last: null });
    host.canvas.drawConnections = (g) => this.draw(g);
    const el = host.el, on = (type, fn) => el.addEventListener(type, fn, true);
    on("pointerdown", (e) => this._down(e));
    on("pointermove", (e) => this._move(e));
    for (const t of ["pointerup", "pointercancel"]) on(t, (e) => this._up(e));
    on("pointerleave", () => this._hover(null));
    // On the way down to the canvas, because LiteGraph keeps these keys to itself.
    host.canvasBox.addEventListener("keydown", (e) => {
      if (!this.chosen) return;
      const gone = (e.key === "Delete" || e.key === "Backspace") && this.remove();
      if (e.key === "Escape") this.choose(null); else if (!gone) return;
      e.preventDefault(); e.stopImmediatePropagation();
    }, true);
  }
  get all() { return Object.values(this.host.graph.links).filter((l) => l && this._nodes(l).every(Boolean)); }
  _nodes(l) { const g = this.host.graph; return [g.getNodeById(l.origin_id), g.getNodeById(l.target_id)]; }
  // An input has at most one line, so this names it, also after the diagram was loaded again.
  key(l) { const b = this._nodes(l)[1]; return `${b.properties.id}.${b.inputs[l.target_slot].name}`; }
  get link() { return (this.chosen && this.all.find((l) => this.key(l) === this.chosen)) || null; }
  points(l) {
    const [a, b] = this._nodes(l);
    return [[...a.getConnectionPos(false, l.origin_slot)], ...(l.route || []), [...b.getConnectionPos(true, l.target_slot)]];
  }
  // Handles in use, and the spots between them where a new one can be pulled out.
  handles(l) {
    const route = l.route || [], used = route.map((p, i) => ({ p, i, used: true }));
    if (route.length >= MOST) return used;
    return [...used, ...curves(this.points(l)).map((c, i) => ({ p: at(c, 0.5), i, used: false }))];
  }
  middle(l) {
    const c = curves(this.points(l)), n = c.length;
    return n % 2 ? at(c[(n - 1) / 2], 0.5) : c[n / 2][0];
  }
  // Blocks at both ends moved together: the handles go along.
  follow() {
    for (const l of this.all) {
      const [a, b] = this._nodes(l), now = [a.pos[0], a.pos[1], b.pos[0], b.pos[1]], was = l.ends;
      l.ends = now;
      if (!was || !(l.route || []).length) continue;
      const [x, y, u, v] = now.map((q, i) => q - was[i]);
      if ((x || y) && Math.abs(x - u) < 1e-3 && Math.abs(y - v) < 1e-3) l.route = l.route.map((p) => [p[0] + x, p[1] + y]);
    }
  }
  draw(g) {
    this.follow();
    const c = this.host.canvas, k = 1 / c.ds.scale;
    g.save(); g.lineJoin = g.lineCap = "round";
    const top = (l) => (this.key(l) === this.chosen ? 2 : this.key(l) === this.over ? 1 : 0);
    for (const l of this.all.sort((a, b) => top(a) - top(b))) {
      const how = top(l);
      g.beginPath();
      curves(this.points(l)).forEach(([a, p, q, b], i) => { if (!i) g.moveTo(...a); g.bezierCurveTo(...p, ...q, ...b); });
      g.strokeStyle = ["#6d7f9c", "#a9bad6", "#4ea1ff"][how]; g.lineWidth = how === 2 ? 3 : 2;
      g.stroke();
      if (!how || !this.host.page || !this.host.page.editable) continue;
      for (const x of this.handles(l)) {
        g.beginPath(); g.arc(...x.p, (x.used ? 5 : 3.5) * Math.max(1, k), 0, 2 * Math.PI);
        g.fillStyle = x.used ? g.strokeStyle : "#11151c"; g.fill();
        g.lineWidth = 1.5 * Math.max(1, k); g.stroke();
      }
    }
    g.restore();
  }

  // ------------------------------------------------------------------------ the pointer
  _place(e) { return this.host.canvas.convertEventToCanvasOffset(e); }
  // The line under the pointer, and its handle there. A block on top of it comes first.
  hit(p) {
    const c = this.host.canvas, near = NEAR / c.ds.scale;
    if (this.host.graph.getNodeOnPos(p[0], p[1], c.visible_nodes, 5)) return null;
    let best = null;
    for (const l of this.all) {
      let d = Infinity;
      for (const x of curves(this.points(l))) {
        let a = x[0];
        for (let i = 1; i <= STEPS; i++) {
          const b = at(x, i / STEPS), u = [b[0] - a[0], b[1] - a[1]], s = Math.min(1, Math.max(0, ((p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1]) / (u[0] ** 2 + u[1] ** 2 || 1)));
          d = Math.min(d, far(p, [a[0] + s * u[0], a[1] + s * u[1]])); a = b;
        }
      }
      if (this.key(l) === this.chosen) d -= near / 2; // where lines cross, the chosen one is meant
      if (d <= near && (!best || d < best.d)) best = { link: l, d };
    }
    if (!best) return null;
    const spots = this.handles(best.link).map((x) => ({ ...x, d: far(p, x.p) })).filter((x) => x.d <= 1.4 * near).sort((a, b) => a.d - b.d);
    return { link: best.link, handle: spots[0] || null };
  }
  _down(e) {
    if (e.button !== 0 || !this.host.page) return;
    const p = this._place(e), found = this.hit(p);
    if (!found) { if (this.chosen) this.choose(null); return; }
    e.preventDefault(); e.stopImmediatePropagation(); // LiteGraph gets no mouse event either
    this.choose(found.link);
    const { link, handle } = found, key = this.key(link), now = performance.now(), edit = this.host.page.editable;
    const again = this.last && handle && handle.used && this.last.key === key && this.last.i === handle.i && now - this.last.when < 400;
    this.last = handle && handle.used ? { key, i: handle.i, when: now } : null;
    if (again && edit) {
      this.last = null;
      link.route.splice(handle.i, 1);
      this._done();
    } else if (handle && edit) {
      this.drag = { link, key, i: handle.i, used: handle.used, from: p, off: [handle.p[0] - p[0], handle.p[1] - p[1]], moved: false };
      this.host.el.setPointerCapture(e.pointerId);
    }
  }
  _move(e) {
    const d = this.drag, p = this._place(e);
    if (!d) {
      if (e.buttons || this.host.canvas.connecting_node) return;
      const found = this.hit(p);
      this._hover(found && this.key(found.link), !!(found && found.handle));
      return;
    }
    e.stopImmediatePropagation();
    if (!d.moved && far(p, d.from) < 3 / this.host.canvas.ds.scale) return;
    if (!d.used) { d.link.route = [...(d.link.route || [])]; d.link.route.splice(d.i, 0, [0, 0]); d.used = true; }
    d.moved = true; this.last = null;
    d.link.route[d.i] = [Math.round(p[0] + d.off[0]), Math.round(p[1] + d.off[1])];
    this._redraw();
  }
  _up(e) {
    if (!this.drag) return;
    e.stopImmediatePropagation();
    const { moved } = this.drag;
    this.drag = null;
    if (moved) this._done();
  }
  _hover(key, grab = false) {
    this.host.canvasBox.classList.toggle("on-line", !!key);
    this.host.canvasBox.classList.toggle("on-handle", grab && !!this.host.page && this.host.page.editable);
    if (key !== this.over) { this.over = key; this._redraw(); }
  }
  _redraw() { this.host.canvas.setDirty(true, true); }
  _done() { this._redraw(); this.host._changed(); this.host._props(); }

  // ------------------------------------------------------------------- what can be done
  choose(l) {
    if (l) this.host.canvas.deselectAllNodes();
    this.chosen = l ? this.key(l) : null;
    this._redraw();
    this.host._props(null);
  }
  remove() {
    const l = this.link;
    if (!l || !this.host.page.editable) return false;
    this.chosen = this.over = null;
    this.host.graph.removeLink(l.id);
    this._redraw(); this.host._changed(); this.host._props(null);
    return true;
  }
  straighten() { const l = this.link; if (l && this.host.page.editable) { l.route = []; this._done(); } }
  // For the file: [block, input, points] of each line that has handles.
  routes() {
    this.follow();
    return this.all.filter((l) => (l.route || []).length).map((l) => {
      const b = this._nodes(l)[1];
      return [b.properties.id, b.inputs[l.target_slot].name, l.route.map((p) => p.map(Math.round))];
    }).sort((a, b) => (`${a[0]}.${a[1]}` < `${b[0]}.${b[1]}` ? -1 : 1));
  }
  load(routes) {
    for (const [block, input, points] of routes || []) {
      const l = this.all.find((x) => this.key(x) === `${block}.${input}`);
      if (l) l.route = points.map((p) => [...p]);
    }
  }
}
