// The 3D world: sky and light (always the same) plus the ground, obstacles, race course and
// decoration the server describes (sim/worlds.py). Used by the live view and the map pictures.
// On a landscape (landscape/) its ground, sky and light take the place of these.
// What is drawn for obstacles and gate frames is exactly what the strike detection tests.
import * as THREE from "three";
import { nedToThree } from "./frames.js";
import { FAR, FORMAT, Landscape, NEAR } from "./landscape/index.js";
import { Plain } from "./landscape/plain.js";

export { FAR, NEAR }; // limits of every camera that may see a landscape

const GATE_OPEN = "#ff2d20"; // filling of a gate that still has to be flown through
const GATE_DONE = "#35ff86"; // filling once it counts
const COURSE = "#a44dff"; // line through the gates
const STRIPES = { start: ["#1d63d8", "#f4f4f4"], gate: ["#d42020", "#f4f4f4"], finish: ["#14161a", "#f4f4f4"] };
const COLORS = { wall: "#d9d2c3", roof: "#8c4a3a", pole: "#e4e7ea", bridge: "#7d8a99", arch: "#b9a98c",
  beam: "#b8683a", pillar: "#d6b23a", hull: "#7c2f2a", deckhouse: "#eceff2", cable: "#23272e", cabin: "#d8342c", lake: "#3f86a8" };
const GROUND = { // base colour, speckle as [min, range] per channel, colour of the 50 m grid
  grass: ["#5f7d4a", [[40, 40], [70, 40], [30, 20]], "rgba(255,255,255,0.18)"],
  sand: ["#b98d5c", [[130, 50], [90, 40], [50, 30]], "rgba(80,45,15,0.16)"],
  concrete: ["#7c8086", [[90, 50], [95, 50], [100, 50]], "rgba(255,255,255,0.22)"],
  water: ["#2d6f93", [[50, 40], [115, 45], [150, 45]], "rgba(255,255,255,0.07)"],
};

// ---------------------------------------------------------------- textures
function canvasTexture(w, h, draw) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function groundTexture([base, speckle, grid]) {
  const t = canvasTexture(256, 256, (g) => {
    g.fillStyle = base; g.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 400; i++) { // speckle for motion cues
      const shade = Math.random();
      g.fillStyle = `rgba(${speckle.map(([a, b]) => a + (0.8 * shade + 0.2 * Math.random()) * b).join(",")},0.5)`;
      g.fillRect(Math.random() * 256, Math.random() * 256, 3, 3);
    }
    g.strokeStyle = grid; g.lineWidth = 2;
    g.strokeRect(0, 0, 256, 256);
  });
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function stripeTexture([a, b]) {
  const t = canvasTexture(64, 8, (g) => {
    g.fillStyle = a; g.fillRect(0, 0, 64, 8);
    g.fillStyle = b; g.fillRect(32, 0, 32, 8);
  });
  t.wrapS = THREE.RepeatWrapping;
  return t;
}

// Surfaces of large obstacles: [side length of one tile in metres, drawing on 256 x 256].
const SURFACES = {
  rock: [16, (g) => {
    let seed = 5;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let y = 0; y < 256;) { // layers of sandstone
      const h = 6 + rnd() * 22, l = 38 + rnd() * 16;
      g.fillStyle = `hsl(${18 + rnd() * 10},${38 + rnd() * 14}%,${l}%)`; g.fillRect(0, y, 256, h);
      g.fillStyle = "rgba(40,15,5,0.28)"; g.fillRect(0, y, 256, 1.5);
      y += h;
    }
    for (let i = 0; i < 260; i++) {
      g.fillStyle = rnd() < 0.5 ? "rgba(50,20,8,0.22)" : "rgba(255,215,170,0.18)";
      g.fillRect(rnd() * 256, rnd() * 256, 2 + rnd() * 10, 2 + rnd() * 5);
    }
  }],
  tower: [28, (g) => windows(g, "#8796a8", 8, 0.62, 0.7, ["#22354a", "#2c4660", "#3a5a78", "#e9d9a0"])],
  house: [14, (g) => windows(g, "#c9b08e", 4, 0.4, 0.5, ["#3a4654", "#4a5a6c", "#f0dc9a"])],
  shelf: [4, (g) => {
    g.fillStyle = "#3b4148"; g.fillRect(0, 0, 256, 256);
    const boxes = ["#b98a55", "#a87845", "#c79a63", "#7f95a8"];
    for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) {
      g.fillStyle = boxes[(i * 5 + j * 3) % 4]; g.fillRect(i * 64 + 6, j * 85 + 22, 50, 54);
    }
    g.fillStyle = "#e07b2a";
    for (let j = 0; j < 3; j++) g.fillRect(0, j * 85 + 76, 256, 9);
    g.fillRect(0, 0, 6, 256);
  }],
  cliff: [18, (g) => strata(g, 9, () => 34, () => 24, "rgba(60,48,30,0.25)")],
  stack: [18, (g) => strata(g, 9, () => 34, () => 24, "rgba(60,48,30,0.25)")],
  mountain: [30, (g) => strata(g, 12, () => 205, () => 7, "rgba(35,40,50,0.22)", 52)],
  viaduct: [6, (g) => { // cut stones
    g.fillStyle = "#a39d8f"; g.fillRect(0, 0, 256, 256);
    for (let y = 0; y < 8; y++) for (let x = -1; x < 4; x++) { g.fillStyle = ["#b0aa9b", "#9a9485", "#a8a294"][(3 * y + 5 * x + 15) % 3]; g.fillRect(x * 64 + (y % 2) * 32 + 1, y * 32 + 1, 62, 30); }
  }],
  dam: [12, (g) => { g.fillStyle = "#b9bcbd"; g.fillRect(0, 0, 256, 256); g.fillStyle = "rgba(60,66,70,0.35)"; for (let k = 0; k < 4; k++) { g.fillRect(k * 64, 0, 2, 256); g.fillRect(0, k * 64, 256, 2); } g.fillStyle = "rgba(70,84,80,0.18)"; for (let k = 0; k < 9; k++) g.fillRect(k * 31 + 8, 40 + (k * 53) % 90, 9, 170); }],
  lighthouse: [17, (g) => { g.fillStyle = "#f4f4f2"; g.fillRect(0, 0, 256, 256); g.fillStyle = "#cf2f27"; g.fillRect(0, 0, 256, 128); }],
  pylon: [24, (g) => { g.fillStyle = "#e3342b"; g.fillRect(0, 0, 256, 128); g.fillStyle = "#f6f6f6"; g.fillRect(0, 128, 256, 128); }],
};
// Layers of rock: seed, hue, saturation, colour of the cracks, lightness.
function strata(g, start, hue, sat, crack, light = 56) {
  let seed = start;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let y = 0; y < 256;) {
    const h = 10 + rnd() * 30;
    g.fillStyle = `hsl(${hue() + rnd() * 8},${sat() + rnd() * 6}%,${light + rnd() * 12}%)`; g.fillRect(0, y, 256, h);
    g.fillStyle = crack; g.fillRect(0, y, 256, 1.5);
    y += h;
  }
  for (let i = 0; i < 200; i++) { g.fillStyle = rnd() < 0.55 ? crack : "rgba(255,250,235,0.14)"; g.fillRect(rnd() * 256, rnd() * 256, 2 + rnd() * 5, 4 + rnd() * 16); }
}
function windows(g, wall, n, w, h, panes) {
  g.fillStyle = wall; g.fillRect(0, 0, 256, 256);
  const c = 256 / n;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    g.fillStyle = panes[(i * 7 + j * 5 + i * j) % panes.length];
    g.fillRect((i + (1 - w) / 2) * c, (j + (1 - h) / 2) * c, w * c, h * c);
  }
}

// Swiss flag: 32 x 32 units, cross arms 6 wide and 7 long.
function swissFlagTexture() {
  const t = canvasTexture(256, 256, (g) => {
    const u = 256 / 32;
    g.fillStyle = "#da291c"; g.fillRect(0, 0, 256, 256);
    g.fillStyle = "#ffffff";
    g.fillRect(13 * u, 6 * u, 6 * u, 20 * u);
    g.fillRect(6 * u, 13 * u, 20 * u, 6 * u);
  });
  t.anisotropy = 4;
  return t;
}

// ------------------------------------------------------------------ field
function buildSky(scene) {
  scene.background = new THREE.Color("#9ec9f0");
  scene.fog = new THREE.Fog("#9ec9f0", 800, 9000);
  return { background: scene.background, fog: scene.fog, lights: addLights(scene) };
}

// size, [north, east]: only a piece of ground around a point, for the review.
function buildGround(world, size = 20000, middle = [0, 0]) {
  const grp = new THREE.Group();
  const tex = groundTexture(GROUND[world.ground] || GROUND.grass);
  tex.repeat.set(size / 50, size / 50);
  // Ground and runway are flat layers drawn first without depth writes, so they never
  // z-fight each other (or hide the aircraft) however coarse the depth buffer is.
  const flat = (geo, mat, order, n, e) => {
    const m = new THREE.Mesh(geo, mat);
    m.rotation.x = -Math.PI / 2;
    m.renderOrder = order;
    m.position.copy(nedToThree([n, e, order < -2 ? 0 : -0.01 * (order + 3)]));
    grp.add(m);
  };
  flat(new THREE.PlaneGeometry(size, size), new THREE.MeshLambertMaterial({ map: tex, depthWrite: false }), -3, ...middle);
  for (const p of world.patches || []) {
    const g = new THREE.ShapeGeometry(new THREE.Shape(p.outline.map(([n, e]) => new THREE.Vector2(e, n)))), uv = g.attributes.uv, map = groundTexture(GROUND[p.ground] || GROUND.grass);
    for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / 50, uv.getY(i) / 50);
    flat(g, new THREE.MeshLambertMaterial({ map, depthWrite: false }), -2, 0, 0);
  }
  if (world.runway === false) return grp;
  const len = 800, wid = 30;
  flat(new THREE.PlaneGeometry(wid, len), new THREE.MeshLambertMaterial({ color: "#4a4d52", depthWrite: false }), -2, len / 2 - 60, 0);
  const paint = new THREE.MeshBasicMaterial({ color: "#f2f2f2", depthWrite: false });
  const dash = new THREE.PlaneGeometry(0.6, 12);
  for (let n = -40; n < len - 80; n += 30) flat(dash, paint, -1, n + 6, 0);
  return grp;
}

export function addLights(scene) {
  const sky = new THREE.HemisphereLight("#ffffff", "#4a5a3a", 1.6), sun = new THREE.DirectionalLight("#ffffff", 1.6);
  sun.position.set(300, 800, 200);
  scene.add(sky, sun);
  return [sky, sun];
}

function buildTrees([n0, n1, e0, e1]) {
  const n = 600;
  const inst = new THREE.InstancedMesh(new THREE.ConeGeometry(3, 12, 6), new THREE.MeshLambertMaterial({ color: "#2f5d34" }), n);
  const m4 = new THREE.Matrix4();
  let k = 0, seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  while (k < n) {
    const N = (rnd() - 0.5) * 6000, E = (rnd() - 0.5) * 6000;
    const s = 0.6 + rnd() * 1.2;
    if (N > n0 && N < n1 && E > e0 && E < e1) continue; // keep the flying area clear
    m4.makeScale(s, s, s).setPosition(E, 6 * s, -N);
    inst.setMatrixAt(k++, m4);
  }
  inst.frustumCulled = false;
  return inst;
}

// ---------------------------------------------------------------- obstacles
const TINTS = ["#ffffff", "#dcd8d2", "#c3c6cc"]; // neighbours of the same kind differ a little

// Materials are shared by all obstacles of a kind: { side, top } for each kind and tint.
function surface(cache, o, i) {
  const known = SURFACES[o.kind], key = known ? `${o.kind} ${i % TINTS.length}` : o.kind;
  if (cache[key]) return cache[key];
  if (!known) {
    const m = new THREE.MeshLambertMaterial({ color: COLORS[o.kind] || "#b0b0b0" });
    return (cache[key] = { side: m, top: m });
  }
  const [tile, draw] = known, map = canvasTexture(256, 256, draw);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 8;
  const color = TINTS[i % TINTS.length];
  const plain = { rock: "#a87350", tower: "#6b7683", house: "#8a5a48", shelf: "#59616a", pylon: "#e3342b", cliff: "#6d8a4d", stack: "#7f9560", mountain: "#8d9893", viaduct: "#7c776c", dam: "#9da1a3", lighthouse: "#2b2f36" }[o.kind];
  return (cache[key] = { tile, side: new THREE.MeshLambertMaterial({ map, color }), top: new THREE.MeshLambertMaterial({ color: plain }) });
}

// Scale the texture coordinates of a part so that one tile measures `tile` metres.
function tileUV(geo, tile, sizes) {
  const uv = geo.attributes.uv;
  sizes.forEach(([first, count, w, h]) => {
    for (let k = first; k < first + count; k++) uv.setXY(k, uv.getX(k) * w / tile, uv.getY(k) * h / tile);
  });
}

// A pine fills the cylinder that is tested, apart from its pointed top.
function pine(o, i, cache) {
  const green = (cache[`pine ${i % 3}`] ||= new THREE.MeshLambertMaterial({ color: ["#2f5d34", "#28523a", "#3a6a38"][i % 3], flatShading: true }));
  const bark = (cache.bark ||= new THREE.MeshLambertMaterial({ color: "#5b4433" }));
  const grp = new THREE.Group(), add = (geo, mat, y) => { const m = new THREE.Mesh(geo, mat); m.position.y = y; grp.add(m); };
  add(new THREE.CylinderGeometry(0.2 * o.r, 0.25 * o.r, 0.25 * o.height, 6), bark, 0.125 * o.height);
  for (const [from, share] of [[0.12, 0.45], [0.38, 0.38], [0.64, 0.36]]) add(new THREE.CylinderGeometry(0.12 * o.r, o.r * (1.05 - 0.35 * from), share * o.height, 9), green, (from + share / 2) * o.height);
  grp.position.copy(nedToThree(o.base));
  grp.rotation.y = i;
  return grp;
}

function buildObstacle(o, i, cache) {
  if (o.kind === "pine") return pine(o, i, cache);
  const { side: mat, top, tile } = surface(cache, o, i);
  if (o.type === "cylinder") {
    const grp = new THREE.Group();
    const geo = new THREE.CylinderGeometry(o.r, o.r, o.height, 20);
    if (tile) tileUV(geo, tile, [[0, 42, Math.max(1, Math.round(2 * Math.PI * o.r / tile)) * tile, o.height]]); // seamless around
    const rod = new THREE.Mesh(geo, [mat, top, top]);
    rod.position.y = o.height / 2;
    grp.add(rod);
    grp.position.copy(nedToThree(o.base));
    if (o.kind !== "pole") return grp;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(o.r * 2, 16, 12), new THREE.MeshLambertMaterial({ color: "#d9b13b" }));
    ball.position.y = o.height;
    grp.add(ball);
    return grp;
  }
  const [along, across, up] = o.size;
  const geo = new THREE.BoxGeometry(across, up, along); // x = east, z = south
  if (tile) tileUV(geo, tile, [[0, 8, along, up], [16, 8, across, up]]); // the four walls
  const m = new THREE.Mesh(geo, [mat, mat, top, top, mat, mat]);
  m.position.copy(nedToThree(o.center));
  m.rotation.y = -o.yaw;
  return m;
}

// A flag hanging from its upper corner: the cloth falls in folds and sways a little.
function buildFlag(f) {
  const N = 24, s = f.size;
  const geo = new THREE.PlaneGeometry(1, 1, N, N);
  const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ map: swissFlagTexture(), side: THREE.DoubleSide }));
  const uv = geo.attributes.uv, pos = geo.attributes.position;
  mesh.userData.sway = (t) => {
    for (let i = 0; i < pos.count; i++) {
      const u = uv.getX(i), v = 1 - uv.getY(i); // u: pole -> free end, v: top -> bottom
      const lift = 0.05 * Math.sin(0.9 * t) + 0.03 * Math.sin(2.3 * t + 1);
      const fold = Math.sin(3.2 * Math.PI * u + 0.9 * v + 0.6 * Math.sin(0.7 * t));
      pos.setXYZ(i,
        s * (0.66 + lift) * (u - 0.12 * u * v),
        -s * (v + (0.62 - lift) * Math.pow(u, 1.35)),
        s * 0.09 * fold * Math.sqrt(u) * (0.5 + 0.5 * v) + s * 0.05 * u * Math.sin(1.3 * t));
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
  };
  mesh.userData.sway(0);
  mesh.position.copy(nedToThree(f.top));
  mesh.rotation.y = Math.PI / 2 - f.heading; // local +x points along the heading
  mesh.frustumCulled = false;
  return mesh;
}

// The violet line from gate to gate, a quarter of the opening below the gate centres.
function buildCourseLine(w) {
  const g = w.gates[0], pts = w.line.map((p) => nedToThree([p[0], p[1], p[2] + 0.25 * g.height]));
  const curve = new THREE.CatmullRomCurve3(pts);
  const look = { color: COURSE, transparent: true, opacity: 0.85, fog: false };
  const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, pts.length, 0.007 * g.width, 6), new THREE.MeshBasicMaterial(look));
  // A one-pixel line keeps it visible where the tube is thinner than a pixel.
  const thin = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial(look));
  const grp = new THREE.Group();
  grp.add(tube, thin);
  return grp;
}

// One gate: striped frame (four bars) around a translucent filling.
// Same geometry as Gate.bar_boxes in sim/gates.py.
function buildGate(gd, stripes) {
  const grp = new THREE.Group();
  const w = gd.width, h = gd.height, t = gd.bar || 0.08 * Math.min(w, h);
  const bar = (len, horizontal) => {
    const tex = stripes.clone();
    tex.needsUpdate = true;
    tex.repeat.set(Math.max(1, Math.round(len / (4 * t))), 1);
    const geo = new THREE.BoxGeometry(horizontal ? len : t, horizontal ? t : len, t);
    if (!horizontal) { // stripes run along the bar: rotate the UVs of the vertical bars
      const uv = geo.attributes.uv;
      for (let i = 0; i < uv.count; i++) { const u = uv.getX(i); uv.setXY(i, uv.getY(i), u); }
    }
    return new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ map: tex }));
  };
  // local frame: x = lateral (right of the passage direction), y = up, z = against passage
  const top = bar(w + 2 * t, true); top.position.y = h / 2 + t / 2;
  const bot = bar(w + 2 * t, true); bot.position.y = -h / 2 - t / 2;
  const left = bar(h, false); left.position.x = -w / 2 - t / 2;
  const right = bar(h, false); right.position.x = w / 2 + t / 2;
  grp.add(top, bot, left, right);
  const sheet = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
    new THREE.MeshBasicMaterial({ color: GATE_OPEN, transparent: true, opacity: 0.32,
      side: THREE.DoubleSide, depthWrite: false }));
  grp.add(sheet);
  grp.userData = { name: gd.name, width: w, sheet, flash: 0 };
  grp.position.copy(nedToThree(gd.center));
  // three.js: north = -z, east = +x. Passage heading psi -> the group's -z axis points along it.
  grp.rotation.set(gd.tilt || 0, -gd.heading, 0, "YXZ");
  return grp;
}

// Side length and middle [north, east] of a square that holds everything on the map.
export function extent(w) {
  const pts = [...(w.line || []), ...(w.gates || []).map((g) => g.center), ...(w.obstacles || []).map((o) => o.center || o.base)];
  if (w.runway !== false) pts.push([-60, 0], [740, 0]);
  if (!pts.length) return [1000, [0, 0]];
  const [n0, n1, e0, e1] = [0, 1].flatMap((k) => [Math.min(...pts.map((p) => p[k])), Math.max(...pts.map((p) => p[k]))]);
  return [Math.max(n1 - n0, e1 - e0) + 160, [(n0 + n1) / 2, (e0 + e1) / 2]];
}

// ------------------------------------------------------------------- world
// The review shows it as a model: without sky and trees, on a piece of ground, see-through.
export class WorldModel {
  // renderer: needed for landscapes. simple: finished landscapes are shown like previews, too. said(text): for the user, "" when it is over.
  constructor(scene, { model = false, renderer = null, simple = false, said = () => {} } = {}) {
    Object.assign(this, { model, renderer, simple, said, land: null, wanted: 0 });
    this.scene = scene;
    this.group = null;
    this.gates = [];
    this.flags = [];
    this.t = 0;
    this.race = null; // frame.race: which gates count, which one is next
    if (!model) this.sky = buildSky(scene);
  }

  // landed(): called when a landscape is there. patient: a landscape that is chosen isn't loaded
  // before ``begin()``; ready: nothing is missing and nothing is on its way.
  get ready() { return !this.due && !this.busy; }
  begin() {
    if (!this.due) return;
    const name = this.due;
    this.due = null;
    this._landscape(name);
  }
  set(world) {
    this._clear();
    const w = (this.world = world || {});
    this.group = new THREE.Group();
    this.plain = new THREE.Group(); // the ground as long as there is no landscape
    this.group.add(this.plain);
    if (!w.landscape) this.plain.add(this.model ? buildGround(w, ...extent(w)) : buildGround(w));
    if (!this.model) {
      const name = w.landscape || null, here = this.land && this.land.key.startsWith(`${name} `);
      this.due = null;
      if (name && this.patient && !here) { this.wanted++; this.busy = false; this._leave(); this.due = name; this.said(""); } else this._landscape(name);
    }
    if (w.trees !== false && !w.landscape && !this.model) this.group.add(buildTrees(w.clear || [-150, 900, -80, 80]));
    const materials = {};
    (w.obstacles || []).forEach((o, i) => { const mesh = buildObstacle(o, i, materials); mesh.userData.thing = { i, gate: false }; this.group.add(mesh); });
    this.flags = (w.flags || []).map(buildFlag);
    const stripes = {};
    for (const role of Object.keys(STRIPES)) stripes[role] = stripeTexture(STRIPES[role]);
    this.gates = (w.gates || []).map((g) => buildGate(g, stripes[g.role] || stripes.gate));
    this.gates.forEach((g, i) => { g.userData.thing = { i, gate: true }; });
    if ((w.line || []).length > 1) this.group.add(buildCourseLine(w));
    this.race = null;
    for (const o of [...this.flags, ...this.gates]) this.group.add(o);
    this.scene.add(this.group);
    if (this.opacity !== undefined) this.setOpacity(this.opacity);
  }

  setOpacity(share) {
    this.opacity = share;
    if (!this.group) return;
    this.group.visible = share > 0;
    this.group.traverse((o) => {
      for (const m of [o.material || []].flat()) {
        const own = (m.userData.own ||= { opacity: m.opacity, transparent: m.transparent });
        m.opacity = own.opacity * share;
        if (m.transparent !== (own.transparent || share < 1)) { m.transparent = own.transparent || share < 1; m.needsUpdate = true; }
      }
    });
  }

  setSimple(on) { if (on === this.simple) return; this.simple = on; if (this.world) this._landscape(this.world.landscape || null); }
  // Loads a landscape, or keeps the one that is there. Without one the map has flat ground.
  async _landscape(name) {
    this.busy = true;
    const mine = ++this.wanted, get = (file) => fetch(`/landscapes/${encodeURIComponent(name)}/${encodeURIComponent(file)}`);
    try {
      const info = name ? await get("landscape.json") : null;
      if (info && !info.ok) throw new Error(`There is no landscape "${name}" in maps/landscapes`);
      const now = info ? await info.json() : null;
      const simple = now && (now.preview || this.simple), key = now && `${name} ${now.revision || "preview"}${simple ? " simple" : ""}`;
      if (mine !== this.wanted || (now && this.land && this.land.key === key)) return;
      this._leave();
      if (!now) return;
      this.said(`Loading the landscape "${name}"…`);
      if (now.format !== FORMAT) throw new Error(`The landscape "${name}" has the format ${now.format}, needed is ${FORMAT}: make it again`);
      const land = simple ? await Plain.load(get, now) : await Landscape.load(this.renderer, get);
      if (mine !== this.wanted) return land.dispose(); // another map was chosen in the meantime
      this.land = land; land.key = key; this.scene.add(land.group);
      if (simple) { this.said(""); this.landed?.(); return; } // under the plain sky
      const [sky, sun] = this.sky.lights, { light } = land, up = light(0, 1, 0), down = light(0, -1, 0);
      this.scene.background = null; this.scene.fog = null; // it has its own
      const as = (lamp, color, c) => { const most = Math.max(...c, 1e-3); color.setRGB(...c.map((v) => v / most)); lamp.intensity = most * Math.PI; };
      as(sky, sky.color, up); sky.groundColor.setRGB(...down.map((v) => v / Math.max(...up, 1e-3)));
      as(sun, sun.color, land.beam.toArray()); sun.position.copy(land.sun).multiplyScalar(1000);
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping; this.renderer.toneMappingExposure = 0.95;
      this.said(""); this.landed?.();
    } catch (e) {
      if (mine !== this.wanted) return;
      this._leave(); console.error(e); this.said(e.message);
      if (this.plain && !this.plain.children.length) this.plain.add(buildGround({ runway: false }));
    } finally { if (mine === this.wanted) this.busy = false; }
  }
  _leave() { // back to the plain sky
    if (!this.land) return;
    this.scene.remove(this.land.group); this.land.dispose(); this.land = null;
    for (const l of this.sky.lights) this.scene.remove(l);
    this.sky = buildSky(this.scene); this.renderer.toneMapping = THREE.NoToneMapping;
  }
  // Height of the ground under a point [m].
  ground(x, z) { return this.land ? this.land.ground(x, z) : 0; }
  // Right before a picture, when the camera stands where it will be.
  prepare(camera, dt) { if (this.land) this.land.update(camera, dt); }

  dispose() { this._clear(); this.wanted++; if (!this.model) this._leave(); }
  _clear() {
    if (!this.group) return;
    this.scene.remove(this.group);
    this.group.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      for (const m of [o.material || []].flat()) { if (m.map) m.map.dispose(); m.dispose(); }
    });
    this.group = null;
  }

  flashGate(name) { for (const g of this.gates) if (g.userData.name === name) g.userData.flash = 1; }

  // camera: position of the eye; a filling fades when it is close, so it never blinds the pilot.
  update(dt, camera) {
    this.t += dt;
    for (const f of this.flags) f.userData.sway(this.t);
    const r = this.race;
    this.gates.forEach((g, i) => {
      const u = g.userData, m = u.sheet.material;
      u.flash = Math.max(0, u.flash - dt / 1.2);
      const pulse = r && r.next === i ? 0.13 * (1 + Math.sin(5 * this.t)) : 0;
      m.color.set(r && r.passed.includes(i) ? GATE_DONE : GATE_OPEN);
      const near = camera ? THREE.MathUtils.clamp(camera.distanceTo(g.position) / (2 * u.width), 0.25, 1) : 1;
      m.opacity = near * ((r && r.passed.includes(i) ? 0.24 : 0.32) + pulse + 0.4 * u.flash);
    });
  }
}
