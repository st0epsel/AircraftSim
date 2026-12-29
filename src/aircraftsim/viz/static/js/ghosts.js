// Ghost and lines: a half-transparent aircraft that repeats a recorded trajectory, and
// trajectories drawn as lines. Viewer only, nothing here can be hit.
// See docs/concepts/races.md.
import * as THREE from "three";
import { nedToThree, quatNedToThree } from "./frames.js";
import { buildVehicle } from "./models.js";
import { indexAt } from "./store.js";

const FAR = 0.5, NEAR = 0.04; // opacity
const FADE = [1.5, 8]; // distances between which it fades, in aircraft sizes

export class GhostLayer {
  constructor(scene) {
    this.scene = scene;
    this.data = null; // {t, pos, quat, visual}
    this.model = null;
    this.materials = []; // [material, its own opacity]
    this.opacity = 0;
    this.lines = new THREE.Group();
    scene.add(this.lines);
  }

  setGhost(data) {
    if (this.model) { this.scene.remove(this.model); dispose(this.model); }
    this.data = data;
    this.model = null;
    this.materials = [];
    if (!data) return;
    this.model = buildVehicle(data.visual || {});
    this.size = this.model.userData.size || 2;
    this._collect();
    const model = this.model; // imported models get their bodies a moment later
    if (model.userData.ready) model.userData.ready.then(() => { if (this.model === model) this._collect(); });
    this.model.visible = false;
    this.scene.add(this.model);
  }

  _collect() {
    const seen = new Map(this.materials);
    this.model.traverse((o) => { for (const m of [o.material || []].flat()) if (!seen.has(m)) seen.set(m, null); });
    this.materials = [...seen].map(([m, known]) => {
      if (known !== null) return [m, known];
      const own = m.transparent ? m.opacity : 1;
      m.transparent = true;
      m.depthWrite = false;
      if (m.color) m.color.lerp(new THREE.Color("#e8f4ff"), 0.45); // paler than a real aircraft
      return [m, own];
    });
  }

  // list: [{pos, color}]
  setLines(list) {
    for (const l of this.lines.children) dispose(l);
    this.lines.clear();
    for (const { pos, color } of list) {
      const geo = new THREE.BufferGeometry().setFromPoints(pos.map(nedToThree));
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9, fog: false }));
      line.frustumCulled = false;
      this.lines.add(line);
    }
  }

  // t: time on the ghost's clock (null: hidden); player: position of the aircraft being flown.
  update(t, player, size) {
    if (!this.model) return;
    const d = this.data;
    this.model.visible = t !== null && t <= d.t[d.t.length - 1];
    if (!this.model.visible) return;
    const i = indexAt(d.t, t), j = Math.min(i + 1, d.t.length - 1);
    const f = j > i ? THREE.MathUtils.clamp((t - d.t[i]) / (d.t[j] - d.t[i]), 0, 1) : 0;
    this.model.position.copy(nedToThree(d.pos[i])).lerp(nedToThree(d.pos[j]), f);
    this.model.quaternion.copy(quatNedToThree(d.quat[i])).slerp(quatNedToThree(d.quat[j]), f);
    const s = Math.max(size, this.size), dist = this.model.position.distanceTo(player);
    this.opacity = NEAR + (FAR - NEAR) * THREE.MathUtils.smoothstep(dist, FADE[0] * s, FADE[1] * s);
    for (const [m, own] of this.materials) m.opacity = own * this.opacity;
  }
}

function dispose(object) {
  object.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    for (const m of [o.material || []].flat()) m.dispose();
  });
}
