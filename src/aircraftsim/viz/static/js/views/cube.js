// 3D "cube" view: all trajectories inside their bounding box, navigable with
// OrbitControls (left-drag rotate, right-drag pan, wheel zoom), with a time scrubber.
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { nedToThreeArr, quatNedToThree, nedToThree } from "../frames.js";
import { buildVehicle } from "../models.js";
import { TrajStore, indexAt } from "../store.js";
import { WorldModel } from "../world.js";

const MODELS = 100; // more aircraft than this are drawn as dots
const DOT = new THREE.SphereGeometry(1, 8, 8);

function label(text, color = "#cfd6e2") {
  const c = document.createElement("canvas");
  const g = c.getContext("2d"), font = "bold 34px sans-serif";
  g.font = font;
  c.width = Math.max(256, Math.ceil(g.measureText(text).width) + 16); c.height = 64;
  g.font = font; g.fillStyle = color; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, c.width / 2, 32);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.userData.aspect = c.width / c.height;
  return s;
}

export class CubeView {
  constructor(canvas, store, info) {
    this.canvas = canvas;
    this.store = store;
    this.info = info;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#11151c");
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 1e6);
    this.camera.position.set(200, 150, 200);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#334", 2.0));
    this.map = new WorldModel(this.scene, { model: true });
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this.templates = new Map(); // visual -> {model, size}
    this.share = 0.05; // largest dimension of the aircraft, as a share of the box
    this.builtVersion = -1;
    this.fitted = false;
    this.lastRebuild = 0;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setWorld(world) { this.map.set(world); }
  setMap(share) { this.map.setOpacity(share); }
  setAircraftSize(share) { this.share = share; this.updateMarkers(); }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  rebuild() {
    const eps = this.store.episodes();
    this.scene.remove(this.group);
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.isSprite) { o.material.map.dispose(); o.material.dispose(); } });
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.eps = eps;
    this.builtVersion = this.store.version;
    if (!eps.length) { this.info.textContent = "Nothing selected: tick a trajectory in the list."; return; }
    const box = new THREE.Box3(), crashes = [];
    for (const ep of eps) {
      const arr = new Float32Array(ep.pos.length * 3);
      ep.pos.forEach((p, i) => nedToThreeArr(p, arr, 3 * i));
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(arr, 3));
      geo.computeBoundingBox();
      box.union(geo.boundingBox);
      const line = (from, to, look = {}) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(arr.subarray(3 * from, 3 * to), 3));
        this.group.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: ep.color, ...look })));
      };
      line(0, ep.end);
      if (ep.end < ep.pos.length) line(Math.max(0, ep.end - 1), ep.pos.length, { transparent: true, opacity: 0.25 });
      if (ep.crash) crashes.push(ep.crash);
      // Start marker
      const s = new THREE.Mesh(new THREE.SphereGeometry(1, 8, 8), new THREE.MeshBasicMaterial({ color: ep.color }));
      s.position.set(arr[0], arr[1], arr[2]);
      s.userData.marker = true;
      this.group.add(s);
    }
    box.min.y = Math.min(box.min.y, 0); // include the ground
    const size = new THREE.Vector3(); box.getSize(size);
    const m = Math.max(size.x, size.y, size.z, 10);
    box.expandByScalar(m * 0.04);
    box.getSize(size);
    this.box = box;
    this.scale = m;
    this.group.add(new THREE.Box3Helper(box, "#5c6a80"));
    // Ground grid at y = 0 spanning the box footprint
    const gsize = Math.max(size.x, size.z);
    const grid = new THREE.GridHelper(gsize, 10, "#3b4658", "#2a3240");
    const c = new THREE.Vector3(); box.getCenter(c);
    grid.position.set(c.x, 0, c.z);
    this.group.add(grid);
    for (const o of this.group.children) if (o.userData.marker) o.scale.setScalar(m * 0.006);
    // Axis labels
    const lbl = (t, x, y, z) => { const s = label(t); s.position.set(x, y, z); s.scale.set(m * 0.08, m * 0.02, 1); this.group.add(s); };
    lbl("N ↑", c.x, 0, box.min.z - m * 0.04);
    lbl("E →", box.max.x + m * 0.05, 0, c.z);
    lbl(`${box.max.y.toFixed(0)} m`, box.min.x, box.max.y, box.min.z);
    for (const crash of crashes) {
      const at = nedToThree(crash.pos), cross = label("✕", "#ff3b30");
      cross.position.copy(at); cross.scale.set(m * 0.16, m * 0.04, 1); cross.renderOrder = 10;
      this.group.add(cross);
      if (crashes.length > 8) continue; // too many to read
      const s = label(TrajStore.reason(crash), "#ff8a80");
      s.position.set(at.x, at.y + m * 0.028, at.z); s.scale.set(m * 0.019 * s.userData.aspect, m * 0.019, 1); s.renderOrder = 10;
      this.group.add(s);
    }
    this.info.textContent = `Drag to turn, wheel to zoom · box ${size.z.toFixed(0)} m N × ${size.x.toFixed(0)} m E × ${size.y.toFixed(0)} m up`;
    if (!this.fitted) this.fit();
  }

  fit() {
    if (!this.box) return;
    const c = new THREE.Vector3(); this.box.getCenter(c);
    const d = (this.scale * 1.4) / Math.min(1, this.camera.aspect); // also in a narrow pane
    this.controls.target.copy(c);
    this.camera.position.set(c.x + d * 0.7, c.y + d * 0.6, c.z + d * 0.7);
    this.camera.near = d / 1000; this.camera.far = d * 100; this.camera.updateProjectionMatrix();
    this.fitted = true;
  }

  // One model per kind of aircraft; the markers are copies that share its geometry. size: its
  // largest dimension along x, y or z [m].
  template(visual) {
    const key = JSON.stringify(visual);
    let t = this.templates.get(key);
    if (t) return t;
    const model = buildVehicle(visual);
    const measure = () => {
      const d = new THREE.Box3().setFromObject(model, true).getSize(new THREE.Vector3());
      t.size = Math.max(d.x, d.y, d.z) || model.userData.size;
    };
    t = { model, size: 1 };
    measure();
    if (model.userData.ready) model.userData.ready.then(() => { measure(); this.buildMarkers(); }); // the mesh is here
    this.templates.set(key, t);
    return t;
  }

  buildMarkers() {
    this.scene.remove(this.markers);
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    (this.eps || []).forEach((ep, k) => {
      let m;
      if (k < MODELS && ep.quat) {
        const t = this.template(ep.visual);
        m = t.model.clone();
        m.userData.unit = 1 / t.size;
      } else {
        m = new THREE.Mesh(DOT, new THREE.MeshBasicMaterial({ color: ep.color }));
        m.userData.unit = 0.12;
      }
      this.markers.add(m);
    });
    this.updateMarkers();
  }

  // Place and size of the aircraft. All are equally large, whatever their real size: a small one
  // can be seen on a large map.
  updateMarkers() {
    if (!this.eps || !this.eps.length) return;
    const time = this.store.scrubTime(this.eps);
    this.eps.forEach((ep, k) => {
      const m = this.markers.children[k], i = indexAt(ep.t, time);
      m.visible = i >= 0;
      if (i < 0) return;
      m.scale.setScalar(this.share * this.scale * m.userData.unit);
      m.position.copy(nedToThree(ep.pos[i]));
      if (ep.quat) m.quaternion.copy(quatNedToThree(ep.quat[i]));
    });
    this.markerTime = time;
  }

  render() {
    const now = performance.now();
    // Many logs may arrive one after the other: rebuild at most 4x per second.
    if (this.builtVersion !== this.store.version && now - this.lastRebuild > 250) {
      this.rebuild(); this.lastRebuild = now; this.buildMarkers();
    } else if (this.eps && this.store.scrubTime(this.eps) !== this.markerTime) {
      this.updateMarkers();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
