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

// Matrix mapping FRD model coordinates into the three.js body frame (apply to meshes once).
export const FRD_TO_THREE = new THREE.Matrix4().set(
  0, 1, 0, 0,
  0, 0, -1, 0,
  -1, 0, 0, 0,
  0, 0, 0, 1,
);
