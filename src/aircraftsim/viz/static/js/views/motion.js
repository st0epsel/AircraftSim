// Smooth motion between the frames of the simulator. Frames arrive unevenly (network, timers), but
// the browser draws at a steady rate: drawing just the newest frame makes the aircraft jump by none
// or two steps. So it is drawn a little behind the newest frame, between the two around that moment.
import * as THREE from "three";
import { nedToThree, quatNedToThree } from "../frames.js";

const DELAY = 0.025; // s behind the newest frame: 1.5 frames
const AHEAD = 0.04; // s that a missing frame is bridged with the last speed
const SETTLE = 0.5; // s, how fast the estimate of the arrival delay follows

export class Motion {
  constructor() { this.clear(); }
  clear() { this.frames = []; this.offset = null; this.still = true; this.t = null; }

  // now: s on the clock of the page
  push(frame, now) {
    const last = this.frames[this.frames.length - 1];
    if (last && (frame.t < last.f.t - 1e-6 || Math.hypot(...frame.pos.map((x, i) => x - last.f.pos[i])) > 60)) this.clear();
    if (last && this.frames.length && Math.abs(frame.t - last.f.t) < 1e-6) { // paused, or on hold
      this.still = true;
      last.f = frame;
      return;
    }
    const p = { f: frame, pos: nedToThree(frame.pos), quat: quatNedToThree(frame.quat), vel: nedToThree(frame.vel_ned || [0, 0, 0]) };
    if (last && this.frames.length && p.quat.dot(last.quat) < 0) p.quat.set(-p.quat.x, -p.quat.y, -p.quat.z, -p.quat.w);
    const late = now - frame.t;
    if (this.offset === null || this.still || Math.abs(late - this.offset) > 0.12) this.offset = late;
    else this.offset += (late - this.offset) * (1 - Math.exp(-(frame.t - last.f.t) / SETTLE));
    this.still = this.frames.length === 0;
    this.frames.push(p);
    if (this.frames.length > 12) this.frames.shift();
  }

  // Put the state at the moment to be drawn into pos, quat and vel. Returns false without a frame.
  sample(now, pos, quat, vel) {
    const fs = this.frames, n = fs.length;
    if (!n) return false;
    const newest = fs[n - 1];
    let t = now - this.offset - DELAY;
    if (this.still || t > newest.f.t + AHEAD) t = Math.min(t, newest.f.t + (this.still ? 0 : AHEAD));
    if (this.t !== null && t < this.t) t = Math.min(this.t, newest.f.t + AHEAD); // never backwards
    this.t = t;
    let i = n - 1;
    while (i > 0 && fs[i].f.t > t) i--;
    const a = fs[i], b = fs[Math.min(i + 1, n - 1)];
    if (a === b) {
      pos.copy(a.pos).addScaledVector(a.vel, Math.max(0, t - a.f.t));
      quat.copy(a.quat); vel.copy(a.vel);
    } else {
      const u = THREE.MathUtils.clamp((t - a.f.t) / (b.f.t - a.f.t), 0, 1);
      pos.lerpVectors(a.pos, b.pos, u); quat.slerpQuaternions(a.quat, b.quat, u); vel.lerpVectors(a.vel, b.vel, u);
    }
    return true;
  }
}

// Low-pass of second order (two equal steps in a row): starts and stops without a kink.
export class Smooth {
  constructor(tau) { this.tau = tau; this.mid = null; this.value = new THREE.Vector3(); }
  reset() { this.mid = null; }
  step(target, dt) {
    if (!this.mid) { this.mid = target.clone(); this.value.copy(target); return this.value; }
    const a = 1 - Math.exp(-2 * dt / this.tau);
    this.mid.lerp(target, a);
    return this.value.lerp(this.mid, a);
  }
}

// Roll, pitch, yaw (rad) of an attitude in three.js coordinates.
export function eulerOf(q) {
  const w = q.w, x = -q.z, y = q.x, z = -q.y; // back to [w, x, y, z], body -> NED
  return [Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
    Math.asin(THREE.MathUtils.clamp(2 * (w * y - z * x), -1, 1)),
    Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))];
}
