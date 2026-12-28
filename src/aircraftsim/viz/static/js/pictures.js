// Still pictures of aircraft and maps for the start screen, rendered once each.
import * as THREE from "three";
import { nedToThree } from "./frames.js";
import { buildVehicle } from "./models.js";
import { WorldModel, addLights } from "./world.js";

const W = 640, H = 400;
const cache = new Map();
let renderer = null;

function shoot(scene, camera) {
  if (!renderer) {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true, logarithmicDepthBuffer: true });
    renderer.setSize(W, H, false);
  }
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL("image/png");
}

// Move the camera along its viewing direction until the whole box is just in view.
function fit(camera, box, dir, margin = 1.08) {
  const mid = box.getCenter(new THREE.Vector3());
  camera.position.copy(mid).add(dir);
  camera.lookAt(mid);
  camera.updateMatrixWorld();
  const inv = camera.quaternion.clone().invert();
  const ty = Math.tan((camera.fov * Math.PI) / 360) / margin, tx = ty * camera.aspect;
  let d = 0;
  for (let i = 0; i < 8; i++) {
    const p = new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z)
      .sub(mid).applyQuaternion(inv);
    d = Math.max(d, p.z + Math.abs(p.x) / tx, p.z + Math.abs(p.y) / ty);
  }
  camera.position.copy(mid).addScaledVector(dir.clone().normalize(), d);
}

export function aircraftPicture(visual) {
  const key = `aircraft ${JSON.stringify(visual)}`;
  if (!cache.has(key)) {
    const scene = new THREE.Scene();
    addLights(scene);
    const model = buildVehicle(visual);
    scene.add(model);
    model.updateMatrixWorld(true);
    const camera = new THREE.PerspectiveCamera(28, W / H, 0.01, 500);
    fit(camera, new THREE.Box3().setFromObject(model), new THREE.Vector3(-0.75, 0.62, -1)); // from the front left, above
    cache.set(key, shoot(scene, camera));
  }
  return cache.get(key);
}

export function worldPicture(world) {
  const key = `world ${world.name}`;
  if (!cache.has(key)) {
    const scene = new THREE.Scene();
    const model = new WorldModel(scene);
    model.set(world);
    const camera = new THREE.PerspectiveCamera(42, W / H, 0.5, 20000);
    camera.position.copy(nedToThree(world.view[0]));
    camera.lookAt(nedToThree(world.view[1]));
    cache.set(key, shoot(scene, camera));
    model.dispose();
  }
  return cache.get(key);
}
