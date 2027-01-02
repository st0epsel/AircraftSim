// Masts and cables. Everything is made of round bars: each is a strip that always faces the camera,
// and never gets thinner than a pixel, only fainter. Otherwise wires would break up into dots.
import * as THREE from "three";
import { END, material } from "./common.js";

const MAST = 8, CABLE = 9, CELL = 500, WARN = [0.75, 0.16, 0.03], WHITE = [0.68, 0.67, 0.64]; // numbers of a row; [m]
const STEEL = [0.3, 0.32, 0.32], WOOD = [0.17, 0.115, 0.075], WIRE = [0.11, 0.115, 0.12], CONCRETE = [0.5, 0.49, 0.46], YELLOW = [0.62, 0.4, 0.04], GLASS = [0.16, 0.22, 0.19];
const PYLON_ARMS = [[0.97, 0.11], [0.84, 0.16], [0.71, 0.13]]; // height and half width of each, as shares of the height

// What a mast of a kind looks like: bars (a, b, radius, colour, radius at b) around its foot; x across the cables, y up, z along.
// spin(hub, a, b, radius, colour, radius at b): a bar that turns around the hub.
function mastBars(add, kind, h, reach, marked, spin) {
  const paint = (c, y) => marked ? (Math.floor(y / Math.max(3, h / 7)) % 2 ? WHITE : WARN) : c;
  const pole = (r, top, c) => { const n = marked ? Math.ceil(h / Math.max(3, h / 7)) : 1; for (let k = 0; k < n; k++) { const s = k / n, t = (k + 1) / n, w = (v) => r + (top - r) * v; add([0, s * h - (k ? 0 : 1), 0], [0, t * h, 0], w(s), paint(c, (s + t) / 2 * h), w(t)); } };
  // A mast of steel bars: four corners that come closer, and zigzags between them.
  const lattice = (y0, y1, a, b, r, c) => {
    const n = Math.max(2, Math.round((y1 - y0) / Math.max(1.5, 1.6 * (a + b)))), at = (k) => { const t = 1 - (1 - k / n) ** 1.15, y = y0 + t * (y1 - y0), w = a + (b - a) * t; return [[-w, y, -w], [w, y, -w], [w, y, w], [-w, y, w]]; };
    for (let k = 0; k < n; k++) { const p = at(k), q = at(k + 1), own = paint(c, (p[0][1] + q[0][1]) / 2); for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; add(p[i], q[i], r, own); if (k) add(p[i], p[j], 0.5 * r, own); add(k % 2 ? p[i] : p[j], k % 2 ? q[j] : q[i], 0.5 * r, own); } }
    return at(0);
  };
  if (kind === 0) { pole(0.15, 0.1, WOOD); add([-1.15, h - 0.35, 0], [1.15, h - 0.35, 0], 0.06, STEEL); for (const x of [-1, 1]) { add([0, h - 1, 0], [0.8 * x, h - 0.35, 0], 0.025, STEEL); add([x, h - 0.35, 0], [x, h - 0.05, 0], 0.045, [0.25, 0.12, 0.07]); } } // wires of the power line
  else if (kind === 1) {
    const foot = lattice(0, h, 0.055 * h + 0.4, 0.3, 0.07 + 0.0012 * h, STEEL); for (const p of foot) add([p[0] * 1.03, -3, p[2] * 1.03], p, 0.1, STEEL);
    for (const [y, w] of PYLON_ARMS) for (const s of [-1, 1]) { const e = [s * w * h, y * h, 0]; for (const z of [-0.5, 0.5]) { add([0.3 * s, y * h, z], e, 0.05, STEEL); add([0.3 * s, y * h + 0.045 * h, z], e, 0.04, STEEL); } add(e, [e[0], e[1] - 0.05 * h, 0], 0.07, GLASS); }
  } else if (kind === 2) { const r = Math.min(0.55, 0.16 + 0.012 * h); pole(r, 0.65 * r, STEEL); for (const z of [-0.5, 0.5]) add([-2.1, h - 0.2, z], [2.1, h - 0.2, z], 0.09, STEEL); for (const x of [-2, 2]) add([x, h - 0.1, -1.6], [x, h - 0.1, 1.6], 0.13, WIRE); }
  else if (kind === 3) { if (h > 18) { lattice(0, h * 0.9, 0.012 * h + 0.35, 0.3, 0.05, STEEL); add([0, h * 0.9, 0], [0, h, 0], 0.07, paint(STEEL, h)); } else pole(0.16, 0.08, STEEL); }
  else if (kind === 4) pole(Math.max(0.7, 0.032 * h), Math.max(0.5, 0.02 * h), CONCRETE);
  else if (kind === 5) { // a tower crane; the heights are those of its tip
    const R = reach || 0.7 * h, y = h - Math.min(7, 0.15 * h), w = 0.9; lattice(0, y, w, w, 0.08, YELLOW); add([0, y, 0], [0, h, 0], 0.14, YELLOW); const n = Math.ceil(R / 3);
    for (let k = 0; k < n; k++) { const a = k / n * R, b = (k + 1) / n * R, m = (a + b) / 2; for (const x of [-0.7, 0.7]) { add([x, y, a], [x, y, b], 0.06, YELLOW); add([x, y, a], [0, y + 1.3, m], 0.035, YELLOW); add([0, y + 1.3, m], [x, y, b], 0.035, YELLOW); } if (k) add([0, y + 1.3, m - R / n], [0, y + 1.3, m], 0.06, YELLOW); }
    for (const x of [-0.6, 0.6]) add([x, y, 0], [x, y, -0.28 * R], 0.1, YELLOW); add([0, y - 1.6, -0.26 * R], [0, y + 0.4, -0.26 * R], 1.1, CONCRETE); add([0, h, 0], [0, y + 1.3, 0.6 * R], 0.03, WIRE); add([0, h, 0], [0, y, -0.26 * R], 0.03, WIRE); add([1.4, y - 1.6, 0.4], [1.4, y + 0.6, 0.4], 0.75, WHITE);
  } else { const R = reach || 0.38 * h, y = h - R, white = [0.66, 0.67, 0.67]; add([0, -1, 0], [0, y, 0], 0.022 * h, white, 0.013 * h); add([0, y, -0.05 * R], [0, y, 0.12 * R], 0.045 * R, white); for (let k = 0; k < 3; k++) { const a = 2.0944 * k, at = (s) => [s * R * Math.sin(a), y + s * R * Math.cos(a), 0.11 * R]; spin([0, y, 0.11 * R], at(0), at(0.22), 0.02 * R, white, 0.035 * R); spin([0, y, 0.11 * R], at(0.22), at(1), 0.035 * R, white, 0.006 * R); } }
}

// Places of the wires beside the middle of a cable: [across, down], as shares of the height of a pylon, or in metres.
const WIRES = { pole: [[-1, 0], [0, 0], [1, 0]], pylon: [[0, 0], ...PYLON_ARMS.flatMap(([y, w]) => [[-w, 1.05 - y], [w, 1.05 - y]])], cableway: [[-2, 0], [2, 0]], cable: [[0, 0]] };

const TIPS = 60; // [m/s] speed of the tips of all blades, as long as there is no wind

// Where they stand, for a camera that wants a free view: foot and height.
export function mastsOf(d) {
  const out = []; for (let i = 0; i < (d.masts || []).length; i += MAST) { const [e, n, up, h] = d.masts.subarray(i, i + 4); out.push({ x: e, y: up, z: -n, h }); }
  return out;
}

export function obstacleBars(masts, cables, rotors = []) { // rotors: gets the bars that turn, each with hub, turns per second / 2 pi, direction and start.
  // all bars: [ax, ay, az, ra, bx, by, bz, rb, r, g, b, kind]; kind 0: of a mast, 1: wire, 2: a ball
  const cells = new Map(), put = (a, b, ra, rb, c, kind) => { const k = Math.floor(a[0] / CELL) * 1000 + Math.floor(a[2] / CELL); let to = cells.get(k); if (!to) cells.set(k, (to = [[], []])); to[kind ? 1 : 0].push(a[0], a[1], a[2], ra, b[0], b[1], b[2], rb, c[0], c[1], c[2], kind); };
  const list = []; for (let i = 0; i < masts.length; i += MAST) { const [e, n, up, h, kind, turn, reach, marked] = masts.subarray(i, i + MAST), m = { x: e, z: -n, h, kind, turn }; list.push(m); const c = Math.cos(turn), s = Math.sin(turn), at = (p) => [e + c * p[0] + s * p[2], up + p[1], -n + s * p[0] - c * p[2]];
    const first = (e * 0.7 + n * 1.3) % 6.283;
    mastBars((a, b, r, colour, rb = r) => put(at(a), at(b), r, rb, colour, 0), kind, h, reach, marked > 0.5, (hub, a, b, r, colour, rb) => rotors.push(...at(a), r, ...at(b), rb, ...colour, 0, ...at(hub), TIPS / (reach || 0.38 * h), turn, first)); }
  for (let i = 0; i < cables.length; i += CABLE) {
    const [e0, n0, u0, e1, n1, u1, sag, kind, marked] = cables.subarray(i, i + CABLE), A = [e0, u0, -n0], B = [e1, u1, -n1], dx = B[0] - A[0], dz = B[2] - A[2], long = Math.hypot(dx, dz);
    // At each end the wires hang on the arms of the mast there, which stands across all its cables.
    const ends = [A, B].map((p) => { const m = list.find((q) => Math.hypot(q.x - p[0], q.z - p[2]) < 2.5); let x = -dz / long, z = dx / long; if (m && m.kind < 3) { const mx = Math.cos(m.turn), mz = Math.sin(m.turn), s = mx * x + mz * z < 0 ? -1 : 1; x = s * mx; z = s * mz; } return { x, z, m }; });
    const steel = !kind && ends.some((q) => q.m && q.m.kind === 1), wires = WIRES[kind === 1 ? "cableway" : kind === 2 ? "cable" : steel ? "pylon" : "pole"], r = kind === 1 ? 0.022 : steel ? 0.016 : 0.008, n = Math.min(64, Math.max(6, Math.ceil(long / 8)));
    wires.forEach(([across, down], w) => {
      const [p, q] = [A, B].map((v, k) => { const h = steel ? (ends[k].m?.kind === 1 ? ends[k].m.h : 12) : 1; return [v[0] + ends[k].x * across * h, v[1] - down * h, v[2] + ends[k].z * across * h]; }), at = (t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t - 4 * sag * t * (1 - t), p[2] + (q[2] - p[2]) * t];
      for (let k = 0; k < n; k++) put(at(k / n), at((k + 1) / n), r, r, WIRE, 1);
      if (marked > 0.5 && !w) for (let k = 1, m = Math.max(2, Math.round(long / 40)); k < m; k++) { const b = at(k / m); put(b, b, 0.35, 0.35, WARN, 2); }
    });
  }
  return cells;
}

const LIKE = `attribute vec4 a, b, c;
  #ifdef SPIN
  attribute vec4 hub; attribute vec2 way; vec3 spun(vec3 p) { float t = mod(uTime * hub.w, 6.2831853) + way.y; vec3 k = vec3(sin(way.x), 0.0, -cos(way.x)), v = p - hub.xyz; return hub.xyz + v * cos(t) + cross(k, v) * sin(t); }
  #else
  vec3 spun(vec3 p) { return p; }
  #endif
  uniform float uTall, uThin; varying vec3 vP, vC, vX, vZ; varying vec2 vQ; varying float vPart, vBall;
  void main() { vec3 A = spun(a.xyz), B = spun(b.xyz), p = mix(A, B, position.y), v = cameraPosition - p, along = B - A; float r = mix(a.w, b.w, position.y), ball = step(1.5, c.w); if (uThin < 0.5) v = uSun;
    if (ball > 0.5) { along = cross(v, vec3(v.z, 0.0, -v.x)) + vec3(0.0, 1e-5, 0.0); } along = normalize(along); vec3 side = cross(along, v); side = normalize(side + vec3(1e-6, 0.0, 1e-6));
    float deep = abs((viewMatrix * vec4(p, 1.0)).z), pixel = uThin * deep * 2.0 / (projectionMatrix[1][1] * uTall), wide = max(r, 0.55 * pixel); vPart = uThin < 0.5 ? 1.0 : r / wide;
    vP = p + side * position.x * wide + ball * along * (2.0 * position.y - 1.0) * wide; vQ = vec2(position.x, ball * (2.0 * position.y - 1.0)); vX = side; vZ = normalize(cross(side, along)); if (dot(vZ, v) < 0.0) vZ = -vZ; vC = c.rgb; vBall = ball;
    gl_Position = projectionMatrix * viewMatrix * vec4(vP, 1.0); }`;

export function buildObstacles(d) {
  const group = new THREE.Group(), shade = new THREE.Group(), tall = { value: 1000 }, quad = new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, -1, 1, 0, 1, 1, 0], 3), size = new THREE.Vector4();
  const look = (solid, vertex = LIKE) => material({ side: THREE.DoubleSide, transparent: true, depthWrite: solid, blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor, uniforms: { uTall: tall, uThin: { value: 1 } }, vertex,
    fragment: `varying vec3 vP, vC, vX, vZ; varying vec2 vQ; varying float vPart, vBall; void main() { float q = dot(vQ, vQ); if (q > 1.0) discard; vec3 up = cross(vZ, vX), n = normalize(vX * vQ.x + up * vQ.y + vZ * sqrt(max(0.0, 1.0 - q)));
      gl_FragColor = vec4(haze(lit(vC, n, sunlit(vP + 0.1 * uSun, n) * cloud(vP)), vP), vPart);${END}}` });
  const looks = [look(true), look(false)], dark = material({ side: THREE.DoubleSide, uniforms: { uTall: tall, uThin: { value: 0 } }, vertex: LIKE, fragment: "varying vec2 vQ; void main() { if (dot(vQ, vQ) > 1.0) discard; gl_FragColor = vec4(1.0); }" });
  const rotors = []; for (const cell of obstacleBars(d.masts, d.cables, rotors).values()) cell.forEach((rows, k) => {
    if (!rows.length) return; const g = new THREE.InstancedBufferGeometry(), all = new THREE.InstancedInterleavedBuffer(new Float32Array(rows), 12), box = new THREE.Box3(), p = new THREE.Vector3(); g.setAttribute("position", quad); g.setIndex([0, 1, 2, 2, 1, 3]);
    for (const [i, name] of ["a", "b", "c"].entries()) g.setAttribute(name, new THREE.InterleavedBufferAttribute(all, 4, 4 * i)); g.instanceCount = rows.length / 12; for (let i = 0; i < rows.length; i += 12) { box.expandByPoint(p.fromArray(rows, i)); box.expandByPoint(p.fromArray(rows, i + 4)); }
    g.boundingBox = box; g.boundingSphere = box.expandByScalar(2).getBoundingSphere(new THREE.Sphere());
    const m = new THREE.Mesh(g, looks[k]); m.renderOrder = 5 + k; m.onBeforeRender = (renderer) => { tall.value = renderer.getCurrentViewport(size).w; }; group.add(m); if (!k) shade.add(new THREE.Mesh(g, dark));
  });
  if (rotors.length) { // turned by the graphics card: nothing to do for the program. Without shadows, which aren't drawn anew for each picture.
    const W = 18, g = new THREE.InstancedBufferGeometry(), all = new THREE.InstancedInterleavedBuffer(new Float32Array(rotors), W), box = new THREE.Box3(), p = new THREE.Vector3(); g.setAttribute("position", quad); g.setIndex([0, 1, 2, 2, 1, 3]); g.instanceCount = rotors.length / W;
    for (const [name, n, at] of [["a", 4, 0], ["b", 4, 4], ["c", 4, 8], ["hub", 4, 12], ["way", 2, 16]]) g.setAttribute(name, new THREE.InterleavedBufferAttribute(all, n, at));
    for (let i = 0; i < rotors.length; i += W) box.expandByPoint(p.fromArray(rotors, i + 12)); g.boundingBox = box; g.boundingSphere = box.expandByScalar(80).getBoundingSphere(new THREE.Sphere());
    const m = new THREE.Mesh(g, look(true, `#define SPIN\n${LIKE}`)); m.renderOrder = 5; m.onBeforeRender = (renderer) => { tall.value = renderer.getCurrentViewport(size).w; }; group.add(m);
  }
  return { group, shade };
}
