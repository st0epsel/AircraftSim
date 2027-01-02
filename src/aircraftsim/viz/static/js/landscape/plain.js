// The simple view of a landscape, for placing gates: terrain with the aerial photo, and trees,
// houses, masts and cables as simple shapes. Loads in a moment and runs on small computers. It
// reads previews and finished landscapes alike; the latter with the measured trees.
import * as THREE from "three";
import { obstacleBars } from "./obstacles.js";

const MOST = 750; // squares of the terrain along a side
const BLOCKS = 8, WOOD = 300, NEAR = 350; // pieces of the terrain along a side; [m] side of a piece of wood; up to where its crowns are round
const WALL = [0.72, 0.68, 0.6], PAINT = { 1: [0.36, 0.25, 0.16], 2: [0.34, 0.16, 0.11], 3: [0.2, 0.24, 0.28], 10: [0.05, 0.07, 0.14] }; // materials of a finished house
const Y = new THREE.Vector3(0, 1, 0);

export class Plain {
  static async load(get, info) {
    const l = new Plain(); l.info = info; l.group = new THREE.Group();
    const file = async (name) => { const r = await get(name); if (!r.ok) throw new Error(`${name}: ${r.status}`); return r; }, floats = async (name) => new Float32Array(await (await file(name)).arrayBuffer());
    const table = async (t) => { if (!t) return []; const a = await floats(t.file), n = t.columns.length; return Array.from({ length: t.count }, (_, i) => Object.fromEntries(t.columns.map((c, k) => [c, a[i * n + k]]))); };
    const raw = (t) => (t ? floats(t.file) : new Float32Array(0)), { tables, meshes } = info;
    const [heights, photo, trees, stems, houses, masts, cables] = await Promise.all([floats(info.area.heights), file(info.area.photo).then((r) => r.blob()).then((b) => createImageBitmap(b, { imageOrientation: "flipY" })), table(tables.trees), table(tables.stems), table(meshes.houses), raw(tables.masts), raw(tables.cables)]);
    l.heights = heights; l.n = Math.round(Math.sqrt(heights.length));
    for (const s of stems) if (!s.east && !s.north) trees[s.tree].bare = s.rise; // by a street the crown begins higher
    l.#terrain(photo); l.#trees(trees); l.#houses(houses); l.#bars(masts, cables);
    return l;
  }

  #terrain(photo) {
    const { size } = this.info, n = this.n - 1, k = Math.ceil(n / MOST), m = Math.floor(n / k), at = (i) => Math.min(n, i * k), pos = new Float32Array(3 * (m + 1) ** 2), uv = new Float32Array(2 * (m + 1) ** 2), index = new Uint32Array(6 * m * m);
    for (let i = 0, p = 0; i <= m; i++) for (let j = 0; j <= m; j++, p++) {
      const a = i === m ? n : at(i), b = j === m ? n : at(j); // the last row is always the edge
      pos.set([(b / n - 0.5) * size, this.heights[a * (n + 1) + b], (0.5 - a / n) * size], 3 * p); uv.set([b / n, a / n], 2 * p);
    }
    for (let i = 0, q = 0; i < m; i++) for (let j = 0; j < m; j++, q += 6) { const a = i * (m + 1) + j, b = a + m + 1; index.set([a, a + 1, b, b, a + 1, b + 1], q); }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); g.setIndex(new THREE.BufferAttribute(index, 1)); g.computeVertexNormals();
    const map = new THREE.Texture(photo); map.flipY = false; map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8; map.needsUpdate = true;
    const material = new THREE.MeshLambertMaterial({ map }), cut = (i) => Math.round(i * m / BLOCKS), p = new THREE.Vector3();
    for (let a = 0; a < BLOCKS; a++) for (let b = 0; b < BLOCKS; b++) { // in pieces: what is behind the camera isn't drawn
      const part = new Uint32Array(6 * (cut(a + 1) - cut(a)) * (cut(b + 1) - cut(b))), box = new THREE.Box3(), one = new THREE.BufferGeometry();
      for (let i = cut(a), q = 0; i < cut(a + 1); i++, q += 6 * (cut(b + 1) - cut(b))) part.set(index.subarray(6 * (i * m + cut(b)), 6 * (i * m + cut(b + 1))), q);
      for (let i = cut(a); i <= cut(a + 1); i++) for (let j = cut(b); j <= cut(b + 1); j++) box.expandByPoint(p.fromArray(pos, 3 * (i * (m + 1) + j)));
      for (const name of ["position", "normal", "uv"]) one.setAttribute(name, g.attributes[name]);
      one.setIndex(new THREE.BufferAttribute(part, 1)); one.boundingBox = box; one.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
      this.group.add(new THREE.Mesh(one, material));
    }
  }

  #trees(trees) { // in pieces of wood, with simpler crowns from afar
    const q = new THREE.Quaternion(), M = new THREE.Matrix4(), at = new THREE.Vector3(), by = new THREE.Vector3(), fir = this.info.tree_kinds.map((k) => k.shape === "fir"), woods = new Map();
    for (const t of trees) { const k = `${fir[t.kind]} ${Math.floor(t.east / WOOD)} ${Math.floor(t.north / WOOD)}`; if (!woods.has(k)) woods.set(k, []); woods.get(k).push(t); }
    const cone = new THREE.ConeGeometry(1, 1, 6, 1, true).translate(0, 0.5, 0), ball = [1, 0].map((n) => new THREE.IcosahedronGeometry(0.5, n).translate(0, 0.5, 0));
    const [dark, light] = ["#3d5b3c", "#5d8043"].map((color) => new THREE.MeshLambertMaterial({ color, flatShading: true }));
    this.woods = [];
    const open = trees.filter((t) => t.bare), stems = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 6, 1, true).translate(0, 0.5, 0), new THREE.MeshLambertMaterial({ color: "#5c4a38" }), open.length); // the stems that one sees
    open.forEach((t, i) => stems.setMatrixAt(i, M.compose(at.set(t.east, t.up, -t.north), q, by.set(t.trunk, t.bare + 0.3 * (t.height - t.bare), t.trunk)))); stems.frustumCulled = false; this.group.add(stems);
    for (const [k, some] of woods) {
      const pointed = k.startsWith("true"), mesh = new THREE.InstancedMesh(pointed ? cone : ball[0], pointed ? dark : light, some.length), wide = pointed ? 1 : 2;
      some.forEach((t, i) => { const low = t.bare ? t.bare + 0.1 * (t.height - t.bare) : 0.12 * t.height; M.compose(at.set(t.east, t.up + low, -t.north), q, by.set(wide * t.crown, t.height - low, wide * t.crown)); mesh.setMatrixAt(i, M); });
      mesh.computeBoundingSphere(); this.group.add(mesh);
      if (pointed) continue;
      const far = new THREE.InstancedMesh(ball[1], light, 0); far.instanceMatrix = mesh.instanceMatrix; far.count = some.length; far.boundingSphere = mesh.boundingSphere;
      this.group.add(far); this.woods.push([mesh, far]);
    }
  }

  #houses(corners) {
    const pos = new Float32Array(3 * corners.length), color = new Float32Array(3 * corners.length);
    corners.forEach((c, i) => { pos.set([c.east, c.up, -c.north], 3 * i); color.set((this.info.preview ? c.material && PAINT[2] : PAINT[c.material]) || WALL, 3 * i); });
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(color, 3)); g.computeVertexNormals();
    this.group.add(new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })));
  }

  #bars(masts, cables) { // the same bars as in the finished landscape
    const rotors = [], rows = [], wires = [];
    for (const [bars, lines] of obstacleBars(masts, cables, rotors).values()) { for (let i = 0; i < bars.length; i += 12) rows.push(bars.slice(i, i + 12)); for (let i = 0; i < lines.length; i += 12) wires.push(lines[i], lines[i + 1], lines[i + 2], lines[i + 4], lines[i + 5], lines[i + 6]); }
    for (let i = 0; i < rotors.length; i += 18) rows.push(rotors.slice(i, i + 12));
    const mesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 6).translate(0, 0.5, 0), new THREE.MeshLambertMaterial({ color: "#ffffff" }), rows.length), M = new THREE.Matrix4(), c = new THREE.Color();
    rows.forEach((b, i) => { const from = new THREE.Vector3(...b.slice(0, 3)), way = new THREE.Vector3(...b.slice(4, 7)).sub(from), long = way.length(), r = Math.max(0.1, (b[3] + b[7]) / 2); mesh.setMatrixAt(i, M.compose(from, new THREE.Quaternion().setFromUnitVectors(Y, way.normalize()), new THREE.Vector3(r, Math.max(long, 0.01), r))); mesh.setColorAt(i, c.setRGB(b[8], b[9], b[10])); });
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(wires, 3));
    this.group.add(mesh, new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: "#20242a", transparent: true, opacity: 0.45 })));
  }

  ground(x, z) { // height under a point
    const { size } = this.info, m = this.n - 1, h = this.heights, n = this.n, f = (v) => Math.min(m - 1e-6, Math.max(0, (v / size + 0.5) * m)), i = f(-z), j = f(x), a = Math.floor(i), b = Math.floor(j), p = i - a, q = j - b;
    return (h[a * n + b] * (1 - q) + h[a * n + b + 1] * q) * (1 - p) + (h[(a + 1) * n + b] * (1 - q) + h[(a + 1) * n + b + 1] * q) * p;
  }
  update(camera) { for (const [near, far] of this.woods) { const s = near.boundingSphere; near.visible = camera.position.distanceTo(s.center) < s.radius + NEAR; far.visible = !near.visible; } }
  dispose() { this.group.traverse((o) => { o.geometry?.dispose(); if (o.isInstancedMesh) o.dispose(); if (o.material) { o.material.map?.image.close?.(); o.material.map?.dispose(); o.material.dispose(); } }); }
}
