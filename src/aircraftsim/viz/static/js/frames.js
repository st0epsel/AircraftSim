// Frame conventions — JS mirror of src/aircraftsim/frames.py (keep in sync).
// Sim: NED position, FRD body, quaternion [w, x, y, z] body -> NED.
// three.js: x = East, y = Up, z = South  (three = C · ned, C = [[0,1,0],[0,0,-1],[-1,0,0]]).
import * as THREE from "three";

export function nedToThree(p) {
  return new THREE.Vector3(p[1], -p[2], -p[0]);
}

export function nedToThreeArr(p, out, i) {
  out[i] = p[1]; out[i + 1] = -p[2]; out[i + 2] = -p[0];
}

// Rotation C R C^T has quaternion (w, C v).  three.js Quaternion(x, y, z, w).
export function quatNedToThree(q) {
  return new THREE.Quaternion(q[2], -q[3], -q[1], q[0]);
}

// Rotation of a part given as [roll, pitch, yaw] in degrees: in body axes (FRD), and as seen in
// three.js, where a camera without rotation looks ahead.
export function partQuat(rot = [0, 0, 0]) {
  const [r, p, y] = rot.map((v) => (v * Math.PI) / 180);
  return new THREE.Quaternion().setFromEuler(new THREE.Euler(r, p, y, "ZYX"));
}
export function partRot(q) {
  const e = new THREE.Euler().setFromQuaternion(q, "ZYX");
  return [e.x, e.y, e.z].map((v) => +((v * 180) / Math.PI).toFixed(2));
}
export const frdQuatToThree = (q) => new THREE.Quaternion(q.y, -q.z, -q.x, q.w);
// [roll, pitch, yaw] of something at `from` that looks at `to` (body axes, metres).
export function aimAt(from, to) {
  const [x, y, z] = to.map((v, i) => v - from[i]);
  return [0, Math.atan2(-z, Math.hypot(x, y)), Math.atan2(y, x)].map((v) => +((v * 180) / Math.PI).toFixed(2));
}

// Matrix mapping FRD model coordinates into the three.js body frame (apply to meshes once).
export const FRD_TO_THREE = new THREE.Matrix4().set(
  0, 1, 0, 0,
  0, 0, -1, 0,
  -1, 0, 0, 0,
  0, 0, 0, 1,
);
