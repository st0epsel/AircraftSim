// The shapes of components: the editor, the flight and the wind tunnel use the same
// (hangar/airflow.py, part_solid). Editor axes, metres.
import * as THREE from "three";
import { partQuat } from "./frames.js";

export const KIND_COLOR = { battery: "#e8b13a", esc: "#3fa66b", motor: "#59626f", tilt: "#d6589a", thruster: "#e0703a", servo: "#4a7fd6", receiver: "#9b6fd0", ballast: "#a3a9b3", light: "#ffffff", camera: "#20242c", chase: "#20242c", weight: "#ffffff" };
const DRIVES = ["motor", "thruster"];
const UP = new THREE.Vector3(0, 1, 0); // a cylinder of three.js stands along y

export const thrustAxis = (p) => {
  const t = (p.tilt * Math.PI) / 180, y = (p.toe * Math.PI) / 180;
  return [Math.cos(t) * Math.cos(y), Math.cos(t) * Math.sin(y), -Math.sin(t)];
};
// p: a component of an aircraft's file. A cylinder along the thrust, a pin along the axis of a
// tilt mount, else a box. Without its place.
export function partMesh(p, material) {
  const [l, w, t] = p.size, long = Math.max(l, w, t), pin = p.kind === "tilt";
  if (!pin && !DRIVES.includes(p.kind)) return new THREE.Mesh(new THREE.BoxGeometry(l, w, t), material);
  const m = new THREE.Mesh(pin ? new THREE.CylinderGeometry(0.22 * long, 0.22 * long, 1.6 * long, 24) : new THREE.CylinderGeometry(w / 2, w / 2, l, 24), material);
  m.quaternion.setFromUnitVectors(UP, new THREE.Vector3(...(pin ? p.turns : thrustAxis(p))).normalize());
  return m;
}
// The same with its place and its turn, for an aircraft that flies.
export function placedPart(p) {
  const m = partMesh(p, new THREE.MeshStandardMaterial({ color: p.color || KIND_COLOR[p.kind] || "#999", roughness: 0.5 }));
  if (p.kind !== "tilt" && !DRIVES.includes(p.kind)) m.quaternion.copy(partQuat(p.rot));
  m.position.set(...p.pos);
  m.castShadow = true;
  return m;
}
