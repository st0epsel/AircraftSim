// Live flying feed: world, vehicle, trail, cameras (chase / ground pilot / cockpit / orbit) and
// the slow turn around the aircraft shown on the start screen (showcase).
import * as THREE from "three";
import { OrbitControls } from "three/OrbitControls";
import { aimAt, frdQuatToThree, nedToThree, partQuat } from "../frames.js";
import { buildVehicle, freeModel, isMultirotor } from "../models.js";
import { WorldModel } from "../world.js";
import { GhostLayer } from "../ghosts.js";
import { Motion, Smooth, eulerOf } from "./motion.js";
import { Land } from "./land.js";

const TRAIL_N = 3000;

const FOV = 60; // vertical, degrees
const QUAD_TILT = 25; // degrees up, for quads without an FPV camera of their own
const MIN_WIDTH = 1 / 20; // ground pilot: zoom in when the aircraft is smaller than this share of the width...
const MAX_ZOOM = 5; // ...up to this factor

export class LiveView {
  constructor(canvas) {
    this.canvas = canvas;
    // Log depth: near 5 cm (cockpit) to 20 km (horizon) without z-fighting.
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.world = new WorldModel(this.scene, { real: true });
    this.land = new Land(this.scene, canvas); // real terrain, for maps that have a landscape
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 20000);
    this.camera.position.set(-10, 5, 10);

    this.vehicle = new THREE.Group();
    this.scene.add(this.vehicle);
    this.size = 2;
    this.ghosts = new GhostLayer(this.scene);
    this.ghostStart = null; // simulation time at which the ghost starts; null hides it, Infinity: it waits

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
    this.motion = new Motion(); // the aircraft as drawn: between the received frames
    this.vel = new THREE.Vector3();
    this.camQuat = new THREE.Quaternion();
    // The camera follows the drawn aircraft exactly. Only where it looks from is smoothed.
    this.dir = new Smooth(0.45);
    this.drag = new Smooth(0.5);
    this.look = new THREE.Vector3();
    this.pilotPos = nedToThree([60, -40, -1.7]); // RC pilot stands beside the runway
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setVehicle(visual) {
    this.scene.remove(this.vehicle);
    freeModel(this.vehicle);
    this.vehicle = buildVehicle(visual || {});
    this.size = this.vehicle.userData.size || 2;
    this.isMultirotor = isMultirotor(visual || {});
    this.eye = this.vehicle.userData.eye; // cockpit camera, forward / right / down of the CG
    const { fpv = this.isMultirotor ? { pos: this.eye || [this.size * 0.25, 0, -this.size * 0.05], rot: [0, QUAD_TILT, 0], fov: FOV } : null, chase } = this.vehicle.userData.cameras || {}, quat = (rot) => frdQuatToThree(partQuat(rot));
    this.fpv = fpv ? { ...fpv, quat: quat(fpv.rot) } : null;
    // A following camera that doesn't look at the aircraft: by how much it is turned away.
    this.follow = chase ? { ...chase, off: chase.aim ? null : quat(aimAt(chase.pos, [0, 0, 0])).invert().multiply(quat(chase.rot)) } : null;
    if (this.fpv) this.eye = this.fpv.pos;
    this.scene.add(this.vehicle);
    this.clearTrail();
    this.motion.clear();
    this._enterCamera();
  }

  setWorld(world) {
    this.world.set(world);
    this.land.set(world && world.landscape);
    [this.camera.near, this.camera.far] = this.land.on ? [0.1, 60000] : [0.05, 20000];
    this.camera.updateProjectionMatrix();
    if (world && world.pilot_pos) this.pilotPos = nedToThree(world.pilot_pos);
  }

  flashGate(name) { this.world.flashGate(name); }
  setRace(race) { this.world.race = race; }

  clearTrail() { this.trailN = 0; this.trail.geometry.setDrawRange(0, 0); }

  // now: when the frame arrived [ms]
  update(frame, now = performance.now()) {
    if (this.frame && frame.t < this.frame.t) this.clearTrail();
    this.frame = frame;
    this.motion.push(frame, now / 1000);
  }

  // What the displays show: the newest frame with the attitude and speed that are drawn. With the
  // cockpit camera the attitude is that of the camera, so that the horizon fits the picture.
  shown() {
    const f = this.frame, v = this.vehicle, moving = this.motion.t !== null;
    if (!f || !moving) return f;
    const cockpit = this.camMode === "cockpit" && !this.showcase, c = this.camera.quaternion;
    // view, look: where the camera points (as angles and as quaternion), which is not ahead if it
    // is mounted at an angle.
    return { ...f, euler: eulerOf(cockpit ? this.camQuat : v.quaternion), view: cockpit ? eulerOf(c) : null, look: cockpit ? [c.w, -c.z, c.x, -c.y] : null, pos: [-v.position.z, v.position.x, -v.position.y], vel_ned: [-this.vel.z, this.vel.x, -this.vel.y] };
  }

  // Aircraft, shadow dot and trail at the moment to be drawn.
  _place(now, dt = 0) {
    const v = this.vehicle, f = this.frame, before = this.motion.t;
    if (f && v.userData.animate) v.userData.animate(f.controls || {}, dt);
    if (!f || !this.motion.sample(now / 1000, v.position, v.quaternion, this.vel)) return;
    const p = v.position, ground = -f.pos[2] - (f.height_agl ?? -f.pos[2]), hgt = Math.max(0, p.y - ground);
    // Shadow dot: radius ~ a third of the span, fading with height (gone above ~40 spans).
    const r = Math.max(0.12, this.size * 0.3);
    this.shadow.scale.set(r, r, 1);
    this.shadow.position.set(p.x, ground + 0.03, p.z);
    this.shadow.material.opacity = 0.55 * Math.max(0.15, 1 - hgt / (40 * this.size + 20));
    if (before !== null && this.motion.t <= before) return;
    if (this.trailN >= TRAIL_N) {
      this.trailPos.copyWithin(0, 3 * 500);
      this.trailN -= 500;
    }
    p.toArray(this.trailPos, 3 * this.trailN);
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
    this.dir.reset(); this.drag.reset(); // the camera starts in place, not from afar
    this.fresh = true;
    this.zoom = 1;
    const own = { cockpit: this.fpv, chase: this.follow }[this.camMode];
    this._setFov(own && !this.showcase ? own.fov : FOV);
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

  render(dt, now = performance.now()) {
    this._place(now, dt);
    this.world.update(dt, this.camera.position);
    const v = this.vehicle, t = this.motion.t;
    const wait = this.showcase || this.ghostStart === null || t === null;
    this.ghosts.update(wait ? null : Math.max(0, t - this.ghostStart), v.position, this.size);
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
      else if (this.vel.length() > 2) fwd.copy(this.vel).normalize();
      if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1); // pointing straight up/down
      fwd.y *= 0.3; fwd.normalize();
      const back = this.dir.step(fwd, dt).clone().normalize();
      const drag = this.drag.step(this.vel, dt); // falls back a little with speed
      const [ahead, right, down] = this.follow ? this.follow.pos : [-(this.size * 3 + 3), 0, -(this.size * 0.8 + 1)];
      const side = new THREE.Vector3(-back.z, 0, back.x).normalize(); // to the right of the way
      cam.position.copy(v.position).addScaledVector(back, ahead).addScaledVector(side, right).addScaledVector(drag, -0.16 * Math.min(1, Math.hypot(ahead, right, down) / 6));
      cam.position.y = Math.max(this.land.ground(cam.position.x, cam.position.z) + Math.min(0.5, this.size), cam.position.y - down);
      cam.up.set(0, 1, 0);
      cam.lookAt(v.position);
      if (this.follow && this.follow.off) cam.quaternion.multiply(this.follow.off);
    } else if (this.camMode === "cockpit") {
      // Body forward (FRD x) maps to three.js -z in the model frame = camera look direction.
      if (this.fresh) this.camQuat.copy(v.quaternion);
      this.camQuat.slerp(v.quaternion, 1 - Math.exp(-dt / 0.035)); // only the finest shaking
      const [ahead, right, down] = this.eye || [this.size * 0.25, 0, -this.size * 0.05];
      const eye = new THREE.Vector3(right, -down, -ahead).applyQuaternion(this.camQuat);
      cam.position.copy(v.position).add(eye);
      cam.quaternion.copy(this.camQuat);
      if (this.fpv) cam.quaternion.multiply(this.fpv.quat);
    } else if (this.camMode === "ground") {
      cam.position.copy(this.pilotPos);
      cam.up.set(0, 1, 0);
      // The pilot's eyes move along with the aircraft and settle on it.
      if (this.fresh || this.look.distanceTo(v.position) > 50) this.look.copy(v.position);
      this.look.addScaledVector(this.vel, dt).lerp(v.position, 1 - Math.exp(-dt / 0.12));
      cam.lookAt(this.look);
      // Zoom so that the aircraft never gets smaller than MIN_WIDTH of the screen width.
      const wide = 2 * cam.position.distanceTo(v.position) * Math.tan((FOV / 2) * Math.PI / 180) * cam.aspect;
      const want = THREE.MathUtils.clamp(MIN_WIDTH * wide / this.size, 1, MAX_ZOOM);
      this.zoom += (want - this.zoom) * a;
      this._setFov(2 * Math.atan(Math.tan((FOV / 2) * Math.PI / 180) / this.zoom) * 180 / Math.PI);
    } else {
      // The camera moves with the aircraft; the mouse turns it.
      const move = v.position.clone().sub(this.orbit.target);
      this.orbit.target.copy(v.position);
      cam.position.add(move);
      this.orbit.update();
    }
    this.fresh = false;
    if (this.land.on) this.land.render(cam, dt, now); else this.renderer.render(this.scene, cam);
  }
}
