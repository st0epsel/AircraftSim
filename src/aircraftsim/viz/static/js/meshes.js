// Imported models: the triangles of an own aircraft, loaded once per version.
import * as THREE from "three";

const cache = new Map();

// -> Promise of [{name, geometry}], in editor axes (x forward, y right, z down, metres).
export function loadMesh(name, version) {
  const key = `${name} ${version}`;
  if (!cache.has(key)) {
    if (cache.size > 12) cache.delete(cache.keys().next().value);
    cache.set(key, fetch(`/api/hangar/${name}/mesh?v=${version}`).then((r) => {
      if (!r.ok) throw new Error(`mesh ${name}: ${r.status}`);
      return r.arrayBuffer();
    }).then(parse).catch((e) => { cache.delete(key); throw e; }));
  }
  return cache.get(key);
}

// Length of the header (uint32), JSON header, then position and normal per corner (float32).
function parse(buf) {
  const n = new DataView(buf).getUint32(0, true);
  const { start, names } = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const data = new Float32Array(buf, 4 + n);
  return names.map((name, i) => {
    const corners = new THREE.InterleavedBuffer(data.subarray(start[i] * 18, start[i + 1] * 18), 6);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.InterleavedBufferAttribute(corners, 3, 0));
    geometry.setAttribute("normal", new THREE.InterleavedBufferAttribute(corners, 3, 3));
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return { name, geometry };
  });
}

// A control surface drawn on a wing: everything behind the hinge line, between its two ends. (The
// same part that the quick estimate and the wind tunnel move: hangar/surfaces.py, Region.) Returns
// {rest, flap} as new shapes with closed cut faces, or null if the line cuts nothing off.
export function cutFlap(geometry, [a, b], upright) {
  const k = upright ? 2 : 1, len = b[k] - a[k]; // the coordinate along the surface
  if (Math.abs(len) < 1e-4) return null;
  const lo = Math.min(a[k], b[k]), hi = Math.max(a[k], b[k]), on = (p, i) => a[i] + ((p[k] - a[k]) / len) * (b[i] - a[i]);
  const planes = [(p) => on(p, 0) - p[0], (p) => p[k] - lo, (p) => hi - p[k]];
  // Two fins in one body have the same height: take the one that the line is on.
  if (upright) planes.push((p) => hi - lo - 2 * (p[1] - on(p, 1)), (p) => hi - lo + 2 * (p[1] - on(p, 1)));
  const { array, stride } = geometry.getAttribute("position").data ?? pack(geometry), n = array.length / stride;
  const rest = [], flap = [];
  for (let i = 0; i < n; i += 3) {
    let poly = [0, 1, 2].map((j) => Array.from(array.subarray((i + j) * stride, (i + j) * stride + 6)));
    const outside = [];
    for (const f of planes) {
      const [inner, outer] = split(poly, f);
      if (outer.length > 2) outside.push(outer);
      poly = inner;
      if (poly.length < 3) break;
    }
    if (poly.length < 3) { fan(rest, [0, 1, 2].map((j) => array.subarray((i + j) * stride, (i + j) * stride + 6))); continue; }
    fan(flap, poly);
    for (const q of outside) fan(rest, q);
  }
  if (!flap.length || !rest.length) return null;
  caps(planes, on, flap, rest);
  return { rest: shape(rest), flap: shape(flap) };
}
function pack(geometry) { // position and normal side by side
  const p = geometry.getAttribute("position"), q = geometry.getAttribute("normal"), array = new Float32Array(6 * p.count);
  for (let i = 0; i < p.count; i++) array.set([p.getX(i), p.getY(i), p.getZ(i), q.getX(i), q.getY(i), q.getZ(i)], 6 * i);
  return { array, stride: 6 };
}
function split(poly, f) {
  const d = poly.map(f), inner = [], outer = [];
  poly.forEach((p, i) => {
    const j = (i + 1) % poly.length, q = poly[j];
    (d[i] >= 0 ? inner : outer).push(p);
    if (d[i] >= 0 !== d[j] >= 0) { const t = d[i] / (d[i] - d[j]), m = p.map((v, c) => v + t * (q[c] - v)); inner.push(m); outer.push(m); }
  });
  return [inner, outer];
}
function fan(out, poly) { for (let i = 2; i < poly.length; i++) out.push(...poly[0], ...poly[i - 1], ...poly[i]); }
// Close both parts where they were cut: from each piece of the rim to the hinge line, or to the
// middle of the end face.
function caps(planes, on, flap, rest) {
  const eps = 1e-6, rim = planes.map(() => []);
  for (let i = 0; i < flap.length; i += 18) {
    for (let e = 0; e < 3; e++) {
      const p = flap.slice(i + 6 * e, i + 6 * e + 3), j = i + 6 * ((e + 1) % 3), q = flap.slice(j, j + 3);
      planes.forEach((f, c) => { if (Math.abs(f(p)) < eps && Math.abs(f(q)) < eps) rim[c].push([p, q]); });
    }
  }
  rim.forEach((edges, c) => {
    if (!edges.length) return;
    const f = planes[c], o = [0, 0, 0], g = [0, 1, 2].map((i) => f(o.map((v, j) => (i === j ? 1 : 0))) - f(o)), l = Math.hypot(...g);
    const out = g.map((v) => -v / l); // away from the flap
    const middle = [0, 1, 2].map((i) => edges.reduce((s, [p, q]) => s + p[i] + q[i], 0) / (2 * edges.length));
    const foot = (p) => (c ? middle : [0, 1, 2].map((i) => on(p, i)));
    for (const [p, q] of edges) {
      const u = foot(p), v = foot(q);
      for (const tri of c ? [[p, q, u]] : [[p, q, v], [p, v, u]]) {
        const [x, y] = [1, 2].map((m) => tri[m].map((w, i) => w - tri[0][i]));
        const turn = (x[1] * y[2] - x[2] * y[1]) * out[0] + (x[2] * y[0] - x[0] * y[2]) * out[1] + (x[0] * y[1] - x[1] * y[0]) * out[2];
        const [r, s, w] = turn >= 0 ? tri : [tri[0], tri[2], tri[1]], back = out.map((m) => -m);
        flap.push(...r, ...out, ...s, ...out, ...w, ...out);
        rest.push(...r, ...back, ...w, ...back, ...s, ...back);
      }
    }
  });
}
function shape(list) {
  const data = new THREE.InterleavedBuffer(new Float32Array(list), 6), g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.InterleavedBufferAttribute(data, 3, 0));
  g.setAttribute("normal", new THREE.InterleavedBufferAttribute(data, 3, 3));
  g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}

// A body that turns about a hinge: a group at the hinge with the mesh hanging in it.
// Positive angles turn right-handed about the axis.
export class Hinged {
  constructor(object, point, axis) {
    this.pivot = new THREE.Group();
    this.pivot.position.set(...point);
    object.position.set(-point[0], -point[1], -point[2]);
    this.pivot.add(object);
    this.axis = new THREE.Vector3(...axis).normalize();
  }
  turn(angle) { this.pivot.quaternion.setFromAxisAngle(this.axis, angle); }
}
