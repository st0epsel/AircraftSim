// What the wind tunnel has computed, in 3D: pressure on the skin, speed or pressure on cuts along
// the flow, and streamlines with drops that drift along. Everything in editor axes.
import * as THREE from "three";

// Blue: less pressure than around, or faster than the wind. Red: more pressure, or slower. Grey:
// undisturbed.
const STOPS = [[-1, "#1d5fd0"], [-0.5, "#79aef0"], [0, "#e4e6ea"], [0.5, "#f2957f"], [1, "#cc2f26"]].map(([t, c]) => [t, new THREE.Color(c)]);
export const SCALES = {
  cp: { name: "Pressure", at: (v) => v / 1.5, ticks: [[-1, "≤ −1.5"], [0, "0"], [1, "1.5"]], ends: ["suction", "excess"] },
  speed: { name: "Speed", at: (v) => (1 - v) / 0.6, ticks: [[-1, "≥ 1.6 ×"], [0, "wind"], [1, "≤ 0.4 ×"]], ends: ["faster", "slower"] },
};
function shade(t, out) {
  t = Math.max(-1, Math.min(1, t));
  let i = 1;
  while (STOPS[i][0] < t) i++;
  const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i];
  return out.copy(ca).lerp(cb, (t - a) / (b - a));
}
export const gradient = `linear-gradient(90deg, ${STOPS.map(([t, c]) => `${c.getStyle()} ${50 + 50 * t}%`).join(", ")})`;

const cache = new Map();
// -> {head, skin, cuts: [...], lines: [...]}, each patch {pos, tri, cp, speed}
export async function loadFlow(name, point, keep = true) {
  const key = `${name} ${point}`;
  if (keep && cache.has(key)) return cache.get(key);
  const r = await fetch(`/api/hangar/${name}/flow/${point}`);
  if (!r.ok) throw new Error("the picture of this point is missing");
  const d = parse(await r.arrayBuffer());
  if (keep) { if (cache.size > 30) cache.delete(cache.keys().next().value); cache.set(key, d); }
  return d;
}
export const forgetFlows = () => cache.clear();
// The server's own file format: a JSON header and arrays -> {head, get(name)}
export function unpack(buf) {
  const n = new DataView(buf).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const TYPES = { f4: Float32Array, u4: Uint32Array, i2: Int16Array };
  const get = (k) => { const e = head.arrays[k]; return e && new TYPES[e[0]](buf, 4 + n + e[1], e[2]); };
  return { head, get };
}
function parse(buf) {
  const { head, get } = unpack(buf);
  const patch = (k) => ({ pos: get(`${k}.pos`), tri: get(`${k}.tri`), cp: get(`${k}.cp`), speed: get(`${k}.speed`) });
  const lines = [], start = get("lines.start"), side = get("lines.side");
  for (let i = 0; start && i < start.length - 1; i++) lines.push({ pos: get("lines.pos").subarray(3 * start[i], 3 * start[i + 1]), speed: get("lines.speed").subarray(start[i], start[i + 1]), side: side ? side[i] : 0 });
  return { head, skin: patch("skin"), cuts: head.cuts.map((y, i) => ({ y, ...patch(`cut${i}`) })), lines };
}

export class FlowModel {
  constructor(parent) {
    this.group = new THREE.Group();
    parent.add(this.group);
    this.shown = null;
    this.options = { skin: true, cuts: "speed", lines: true };
  }
  clear() {
    this.shown = null;
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
    this.group.clear();
    this.drops = null;
  }
  set(options) { Object.assign(this.options, options); if (this.shown) this.show(this.shown); }

  show(d) {
    this.clear();
    this.shown = d;
    const half = d.head.half, o = this.options, add = (mesh, mirror = half) => {
      this.group.add(mesh);
      if (mirror) { const m = mesh.clone(); m.scale.y = -1; this.group.add(m); }
    };
    let lo = Infinity, hi = -Infinity;
    for (let i = 1; i < d.skin.pos.length; i += 3) { lo = Math.min(lo, d.skin.pos[i]); hi = Math.max(hi, d.skin.pos[i]); }
    this.span = half ? 2 * hi : hi - lo;
    add(skin(d.skin, o.skin));
    if (o.cuts !== "off") for (const c of d.cuts) add(cut(c, o.cuts, bounds(d.skin.pos)), half && Math.abs(c.y) > 0.02 * this.span);
    if (o.lines && d.lines.length) this._lines(d.lines, half);
  }

  _lines(lines, half) {
    const radius = 0.0011 * this.span, pos = [], col = [], idx = [], c = new THREE.Color(), sides = 5;
    this.tracks = [];
    // Pairs from one place at the leading edge: a little lighter above the wing, darker below.
    const above = new THREE.Color("#ffffff"), below = new THREE.Color("#101828");
    for (const { pos: p, speed, side: which } of lines) {
      const n = speed.length, at = (i) => new THREE.Vector3(p[3 * i], p[3 * i + 1], p[3 * i + 2]), first = pos.length / 3, time = [0];
      let side = new THREE.Vector3(0, 0, 1);
      for (let i = 0; i < n; i++) {
        const here = at(i), t = at(Math.min(i + 1, n - 1)).sub(at(Math.max(i - 1, 0))).normalize();
        const u = new THREE.Vector3().crossVectors(side, t);
        if (u.lengthSq() < 1e-6) u.set(1, 0, 0); else u.normalize();
        const v = new THREE.Vector3().crossVectors(t, u);
        side = v;
        shade(SCALES.speed.at(speed[i] / 1000), c);
        if (which) c.lerp(which > 0 ? above : below, which > 0 ? 0.3 : 0.32);
        for (let k = 0; k < sides; k++) {
          const a = (2 * Math.PI * k) / sides, q = here.clone().addScaledVector(u, radius * Math.cos(a)).addScaledVector(v, radius * Math.sin(a));
          pos.push(q.x, q.y, q.z); col.push(c.r, c.g, c.b);
          if (i < n - 1) { const s = first + i * sides, j = (k + 1) % sides; idx.push(s + k, s + j, s + k + sides, s + j, s + j + sides, s + k + sides); }
        }
        if (i) time.push(time[i - 1] + here.distanceTo(at(i - 1)) / Math.max(0.05, (speed[i] + speed[i - 1]) / 2000));
      }
      this.tracks.push({ p, time });
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx);
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.75, side: THREE.DoubleSide }));
    this.group.add(m);
    if (half) { const q = m.clone(); q.scale.y = -1; this.group.add(q); }
    // Drops: evenly spread in time, so they bunch up where the air is slow.
    this.each = 5; this.clock = 0; this.mirror = half;
    this.drops = new THREE.InstancedMesh(new THREE.SphereGeometry(2.6 * radius, 8, 6), new THREE.MeshBasicMaterial({ color: "#ffffff" }), this.tracks.length * this.each * (half ? 2 : 1));
    this.drops.frustumCulled = false;
    this.group.add(this.drops);
  }

  frame(dt) {
    if (!this.drops) return;
    this.clock += dt * 0.45 * this.span; // the wind crosses the picture in a few seconds
    const m = new THREE.Matrix4(), v = new THREE.Vector3(), w = new THREE.Vector3();
    let n = 0;
    this.tracks.forEach(({ p, time }, j) => {
      const all = time[time.length - 1];
      for (let k = 0; k < this.each; k++) {
        const t = (this.clock + ((k + ((j * 0.37) % 1)) / this.each) * all) % all;
        let i = 1;
        while (time[i] < t) i++;
        v.fromArray(p, 3 * (i - 1)).lerp(w.fromArray(p, 3 * i), (t - time[i - 1]) / (time[i] - time[i - 1] || 1));
        this.drops.setMatrixAt(n++, m.makeTranslation(v.x, v.y, v.z));
        if (this.mirror) this.drops.setMatrixAt(n++, m.makeTranslation(v.x, -v.y, v.z));
      }
    });
    this.drops.instanceMatrix.needsUpdate = true;
  }
}

function bounds(pos) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i++) { const k = i % 3; if (pos[i] < lo[k]) lo[k] = pos[i]; if (pos[i] > hi[k]) hi[k] = pos[i]; }
  return [lo, hi];
}
// The skin, coloured by pressure. A little fixed light keeps the shape readable without hiding
// the colours.
function skin({ pos, tri, cp }, coloured) {
  const g = new THREE.BufferGeometry(), n = cp.length, col = new Float32Array(3 * n), c = new THREE.Color(), light = new THREE.Vector3(0.35, 0.3, -0.89).normalize(), v = new THREE.Vector3();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(tri, 1));
  g.computeVertexNormals();
  const normal = g.getAttribute("normal");
  for (let i = 0; i < n; i++) {
    if (coloured) shade(SCALES.cp.at(cp[i] / 1000), c); else c.set("#c9ced6");
    const s = 0.8 + 0.2 * Math.abs(v.fromBufferAttribute(normal, i).dot(light));
    col[3 * i] = c.r * s; col[3 * i + 1] = c.g * s; col[3 * i + 2] = c.b * s;
  }
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  return new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
}
// A cut: only what differs from the undisturbed wind is opaque, and it fades out at the edges.
function cut(c, key, [lo, hi]) {
  const g = new THREE.BufferGeometry(), n = c.cp.length, col = new Float32Array(4 * n), out = new THREE.Color(), scale = SCALES[key], rim = 0.35 * (hi[0] - lo[0]), box = bounds(c.pos);
  for (let i = 0; i < n; i++) {
    const t = scale.at(c[key][i] / 1000);
    shade(t, out);
    const x = c.pos[3 * i], z = c.pos[3 * i + 2], edge = Math.min(x - box[0][0], box[1][0] - x, z - box[0][2], box[1][2] - z) / rim;
    col.set([out.r, out.g, out.b, Math.min(1, 1.5 * edge) * Math.min(0.92, Math.max(0, 2.2 * Math.abs(t) - 0.07))], 4 * i);
  }
  g.setAttribute("position", new THREE.BufferAttribute(c.pos, 3)); g.setIndex(new THREE.BufferAttribute(c.tri, 1)); g.setAttribute("color", new THREE.BufferAttribute(col, 4));
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
  m.renderOrder = 5;
  return m;
}
