// Imported models: the triangles of an own aircraft, loaded once per version.
import * as THREE from "three";

const cache = new Map();

// -> Promise of [{name, geometry}], in editor axes (x forward, y right, z down, metres).
export const loadMesh = (name, version) => load(name, "mesh", version);
// Control surfaces that are only drawn on a wing, cut out of it by the server (hangar/solids.py):
// the same solids that the wind tunnel computes. -> Promise of a map with "body <i>", the wing with
// the recess, and each surface by its id.
export const loadCut = (name, version) => (version ? load(name, "cut", version) : Promise.resolve([])).then((l) => new Map(l.map((x) => [x.name, x.geometry])));
function load(name, what, version) {
  const key = `${name} ${what} ${version}`;
  if (!cache.has(key)) {
    if (cache.size > 24) cache.delete(cache.keys().next().value);
    cache.set(key, fetch(`/api/hangar/${name}/${what}?v=${version}`).then((r) => {
      if (!r.ok) throw new Error(`${what} ${name}: ${r.status}`);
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
