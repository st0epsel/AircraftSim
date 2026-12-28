// Live flying feed: world, vehicle, trail, cameras (chase / ground pilot / cockpit / orbit) and
// the slow turn around the aircraft shown on the start screen (showcase).
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { nedToThree, nedToThreeArr, quatNedToThree } from "../frames.js";
import { buildVehicle } from "../models.js";
import { WorldModel } from "../world.js";
import { GhostLayer } from "../ghosts.js";

const TRAIL_N = 3000;

const FOV = 60; // vertical, degrees
const MIN_WIDTH = 1 / 20; // ground pilot: zoom in when the aircraft is smaller than this share of the width...
const MAX_ZOOM = 5; // ...up to this factor

export class LiveView {
  constructor(canvas) {
    this.canvas = canvas;
    // Log depth: near 5 cm (cockpit) to 20 km (horizon) without z-fighting.
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.world = new WorldModel(this.scene);
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 20000);
    this.camera.position.set(-10, 5, 10);

    this.vehicle = new THREE.Group();
    this.scene.add(this.vehicle);
    this.size = 2;
    this.ghosts = new GhostLayer(this.scene);
    this.ghostTime = null; // on the ghost's clock; null hides it

    // Shadow dot: a dark disc straight below the vehicle (sun overhead) for judging height
    // and the touchdown point on approach. Drawn over ground and runway, under the aircraft.
    this.shadow = new THREE.Mesh(new THREE.CircleGeometry(1, 32),
      new THREE.MeshBasicMaterial({ color: "#000000", transparent: true, opacity: 0.5, depthWrite: false }));
    this.shadow.rotation.x = -Math.PI / 2;
    this.shadow.renderOrder = 0;
    this.scene.add(this.shadow);

    const tg = new THREE.BufferGeometry();
    this.trailPos = new Float32Array(TRAIL_N * 3);
    tg.setAttribute("position", new THREE.BufferAttribute(this.trailPos, 3));
    tg.setDrawRange(0, 0);
    this.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.7 }));
    this.trail.frustumCulled = false;
    this.scene.add(this.trail);
    this.trailN = 0;

    this.camMode = "chase";
    this.showcase = false;
    this.zoom = 1;
    this.turn = 0;
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.enabled = false;
    this.frame = null;
    this.smoothPos = new THREE.Vector3();
    this.smoothFwd = new THREE.Vector3(0, 0, -1);
    this.pilotPos = nedToThree([60, -40, -1.7]); // RC pilot stands beside the runway
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setVehicle(visual) {
    this.scene.remove(this.vehicle);
    this.vehicle = buildVehicle(visual || {});
    this.size = this.vehicle.userData.size || 2;
    this.isMultirotor = (visual || {}).type === "multirotor";
    this.scene.add(this.vehicle);
    this.clearTrail();
    this.smoothPos.set(0, 0, 0);
  }

  setWorld(world) {
    this.world.set(world);
    if (world && world.pilot_pos) this.pilotPos = nedToThree(world.pilot_pos);
  }

  flashGate(name) { this.world.flashGate(name); }
  setRace(race) { this.world.race = race; }

  clearTrail() { this.trailN = 0; this.trail.geometry.setDrawRange(0, 0); }

  update(frame) {
    if (this.frame && frame.t < this.frame.t) this.clearTrail();
    this.frame = frame;
    const p = nedToThree(frame.pos);
    this.vehicle.position.copy(p);
    this.vehicle.quaternion.copy(quatNedToThree(frame.quat));
    // Shadow dot: radius ~ a third of the span, fading with height (gone above ~40 spans).
    const hgt = Math.max(0, frame.height_agl ?? -frame.pos[2]);
    const r = Math.max(0.12, this.size * 0.3);
    this.shadow.scale.set(r, r, 1);
    this.shadow.position.set(p.x, p.y - hgt + 0.03, p.z);
    this.shadow.material.opacity = 0.55 * Math.max(0.15, 1 - hgt / (40 * this.size + 20));
    if (this.trailN >= TRAIL_N) {
      this.trailPos.copyWithin(0, 3 * 500);
      this.trailN -= 500;
    }
    nedToThreeArr(frame.pos, this.trailPos, 3 * this.trailN);
    this.trailN++;
    this.trail.geometry.attributes.position.needsUpdate = true;
    this.trail.geometry.setDrawRange(0, this.trailN);
  }

  setCamera(mode) {
    this.camMode = mode;
    this._enterCamera();
  }

  // Start screen: turn slowly around the aircraft instead of using the chosen camera.
  setShowcase(on) {
    this.showcase = on;
    this.trail.visible = !on;
    this.ghosts.lines.visible = !on;
    this.turn = 0;
    this._enterCamera();
  }

  _enterCamera() {
    this.orbit.enabled = this.camMode === "orbit" && !this.showcase;
    if (this.orbit.enabled) {
      this.orbit.target.copy(this.vehicle.position);
      this.camera.position.copy(this.vehicle.position).add(new THREE.Vector3(this.size * 3, this.size, this.size * 3));
    }
    this.smoothPos.set(0, 0, 0); // the chase camera starts in place, not from afar
    this.zoom = 1;
    this._setFov(FOV);
  }

  _setFov(fov) {
    if (this.camera.fov === fov) return;
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
  }

  resize() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(dt) {
    this.world.update(dt, this.camera.position);
    const v = this.vehicle;
    this.ghosts.update(this.showcase ? null : this.ghostTime, v.position, this.size);
    const cam = this.camera;
    const a = 1 - Math.exp(-dt * 6);
    if (this.showcase) {
      this.turn += dt * 0.25;
      const d = this.size * 1.5 + 0.2, az = 0.75 + this.turn;
      cam.position.copy(v.position).add(new THREE.Vector3(Math.sin(az) * d, d * 0.32, -Math.cos(az) * d));
      cam.up.set(0, 1, 0);
      cam.lookAt(v.position);
    } else if (this.camMode === "chase") {
      // Aircraft: follow the flight path. Multirotors strafe and hover: follow the heading.
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(v.quaternion);
      if (this.isMultirotor) fwd.y = 0;
      else if (this.frame && Math.hypot(...this.frame.vel_ned) > 2) fwd.copy(nedToThree(this.frame.vel_ned)).normalize();
      if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1); // pointing straight up/down
      fwd.y *= 0.3; fwd.normalize();
      this.smoothFwd.lerp(fwd, a).normalize();
      const d = this.size * 3 + 3;
      const target = v.position.clone().addScaledVector(this.smoothFwd, -d).add(new THREE.Vector3(0, this.size * 0.8 + 1, 0));
      if (this.smoothPos.lengthSq() === 0 || this.smoothPos.distanceTo(target) > 500) this.smoothPos.copy(target);
      this.smoothPos.lerp(target, a);
      if (this.smoothPos.y < 0.5) this.smoothPos.y = 0.5;
      cam.position.copy(this.smoothPos);
      cam.up.set(0, 1, 0);
      cam.lookAt(v.position);
    } else if (this.camMode === "cockpit") {
      // Body forward (FRD x) maps to three.js -z in the model frame = camera look direction.
      const eye = new THREE.Vector3(0, this.size * 0.05, -this.size * 0.25).applyQuaternion(v.quaternion);
      cam.position.copy(v.position).add(eye);
      cam.quaternion.copy(v.quaternion);
    } else if (this.camMode === "ground") {
      cam.position.copy(this.pilotPos);
      cam.up.set(0, 1, 0);
      cam.lookAt(v.position);
      // Zoom so that the aircraft never gets smaller than MIN_WIDTH of the screen width.
      const wide = 2 * cam.position.distanceTo(v.position) * Math.tan((FOV / 2) * Math.PI / 180) * cam.aspect;
      const want = THREE.MathUtils.clamp(MIN_WIDTH * wide / this.size, 1, MAX_ZOOM);
      this.zoom += (want - this.zoom) * a;
      this._setFov(2 * Math.atan(Math.tan((FOV / 2) * Math.PI / 180) / this.zoom) * 180 / Math.PI);
    } else {
      this.orbit.target.lerp(v.position, a * 2);
      this.orbit.update();
    }
    this.renderer.render(this.scene, cam);
  }
}
