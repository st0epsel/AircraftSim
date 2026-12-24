// 3D "cube" view: all trajectories inside their bounding box, navigable with
// OrbitControls (left-drag rotate, right-drag pan, wheel zoom), with a time scrubber.
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { nedToThreeArr, quatNedToThree, nedToThree } from "../frames.js";
import { buildVehicle } from "../models.js";
import { indexAt } from "../store.js";

function label(text, color = "#cfd6e2") {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 64;
  const g = c.getContext("2d");
  g.font = "bold 34px sans-serif"; g.fillStyle = color; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, 128, 32);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.userData.aspect = 4;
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
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this.builtVersion = -1;
    this.fitted = false;
    this.visual = {};
    this.lastRebuild = 0;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setVisual(v) { this.visual = v || {}; this.builtVersion = -1; }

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
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.eps = eps;
    if (!eps.length) { this.info.textContent = "No trajectories: fly, or tick a log on the right."; return; }
    const box = new THREE.Box3();
    for (const ep of eps) {
      const arr = new Float32Array(ep.pos.length * 3);
      ep.pos.forEach((p, i) => nedToThreeArr(p, arr, 3 * i));
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(arr, 3));
      geo.computeBoundingBox();
      box.union(geo.boundingBox);
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: ep.color }));
      this.group.add(line);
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
    this.info.textContent = `${eps.length} trajectory(ies) · box ${size.z.toFixed(0)} m N × ${size.x.toFixed(0)} m E × ${size.y.toFixed(0)} m up`;
    if (!this.fitted) this.fit();
    this.builtVersion = this.store.version;
  }

  fit() {
    if (!this.box) return;
    const c = new THREE.Vector3(); this.box.getCenter(c);
    const d = this.scale * 1.4;
    this.controls.target.copy(c);
    this.camera.position.set(c.x + d * 0.7, c.y + d * 0.6, c.z + d * 0.7);
    this.camera.near = d / 1000; this.camera.far = d * 100; this.camera.updateProjectionMatrix();
    this.fitted = true;
  }

  updateMarkers() {
    this.scene.remove(this.markers);
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    if (!this.eps || !this.eps.length) return;
    const time = this.store.scrubTime(this.eps);
    const vs = Math.max(1, this.scale / ((this.visual.span || 2) * 25));
    this.eps.forEach((ep, k) => {
      const i = indexAt(ep.t, time);
      if (i < 0) return;
      if (k < 8 && ep.quat) {
        const m = buildVehicle(this.visual);
        m.scale.setScalar(vs);
        m.position.copy(nedToThree(ep.pos[i]));
        m.quaternion.copy(quatNedToThree(ep.quat[i]));
        this.markers.add(m);
      } else {
        const s = new THREE.Mesh(new THREE.SphereGeometry(this.scale * 0.006, 8, 8), new THREE.MeshBasicMaterial({ color: ep.color }));
        s.position.copy(nedToThree(ep.pos[i]));
        this.markers.add(s);
      }
    });
    this.markerTime = time;
  }

  render() {
    const now = performance.now();
    // Live flights change every frame: rebuild at most 4x per second.
    if (this.builtVersion !== this.store.version && now - this.lastRebuild > 250) {
      this.rebuild(); this.lastRebuild = now; this.updateMarkers();
    } else if (this.eps && this.store.scrubTime(this.eps) !== this.markerTime) {
      this.updateMarkers();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
