// Still pictures of aircraft and maps for the start screen, rendered once each.
import * as THREE from "three";
import { nedToThree } from "./frames.js";
import { buildVehicle, freeModel } from "./models.js";
import { WorldModel } from "./world.js";

const W = 640, H = 400;
const cache = new Map();
let renderer = null;

function shoot(scene, camera, w = W, h = H) {
  if (!renderer) {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.VSMShadowMap; // soft edges
  }
  renderer.setSize(w, h, false);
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

// The hangar behind the aircraft. Source and licence: img/SOURCES.md.
let hangar = null;
function backdrop() {
  hangar ||= new THREE.TextureLoader().loadAsync(new URL("../img/hangar.jpg", import.meta.url).href)
    .then((t) => { t.colorSpace = THREE.SRGBColorSpace; return t; })
    .catch(() => new THREE.Color("#8d8478")); // the picture works without it, too
  return hangar;
}

// The aircraft on the hangar floor, seen from the front left. The floor only shows the shadow.
// aspect: width / height of the place it is shown in, so that nothing is cut off.
export async function aircraftPicture(visual, aspect = W / H) {
  aspect = Math.round(THREE.MathUtils.clamp(aspect, 0.5, 2.4) * 10) / 10;
  const h = aspect < 1.2 ? 640 : H, w = Math.round(h * aspect);
  const key = `aircraft ${aspect} ${JSON.stringify(visual)}`;
  if (!cache.has(key)) {
    const scene = new THREE.Scene(), model = buildVehicle(visual);
    const [back] = await Promise.all([backdrop(), model.userData.ready]);
    scene.background = back;
    if (back.isTexture) { // the middle of the photo, not squeezed
      const own = back.image.width / back.image.height, x = Math.min(1, aspect / own), y = Math.min(1, own / aspect);
      back.repeat.set(x, y); back.offset.set((1 - x) / 2, (1 - y) / 2);
    }
    scene.add(model);
    model.updateMatrixWorld(true);
    model.traverse((o) => { if (o.isMesh) o.castShadow = !o.material.transparent; });
    const box = new THREE.Box3().setFromObject(model), size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3());
    const reach = Math.max(size.x, size.z);
    const camera = new THREE.PerspectiveCamera(28, w / h, 0.01, 500);
    fit(camera, box, new THREE.Vector3(-0.8, 0.42, -1), 1.12);
    scene.add(new THREE.HemisphereLight("#fff6e8", "#8a7a68", 2.1));
    const sun = new THREE.DirectionalLight("#fff3dc", 2.4);
    sun.position.set(mid.x - 0.35 * reach, box.max.y + 1.6 * reach, mid.z - 0.2 * reach);
    sun.target.position.copy(mid);
    sun.castShadow = true;
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 0.01 * reach, far: 4 * reach });
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.radius = 9; sun.shadow.blurSamples = 20; sun.shadow.bias = -0.002;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8 * reach, 8 * reach), new THREE.ShadowMaterial({ opacity: 0.5 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(mid.x, box.min.y - 0.004 * reach, mid.z);
    floor.receiveShadow = true;
    scene.add(sun, sun.target, floor);
    cache.set(key, shoot(scene, camera, w, h));
    sun.dispose(); freeModel(model); floor.geometry.dispose(); floor.material.dispose();
  }
  return cache.get(key);
}

// The camera of a map's picture. On a landscape it has to be above the ground there.
function viewer(world, aspect, model) {
  const camera = new THREE.PerspectiveCamera(42, aspect, 0.5, 60000), land = model.land, over = (p, by) => { if (land) p.y = Math.max(p.y, land.ground(p.x, p.z) + by); return p; };
  let [from, to] = world.view.map(nedToThree);
  if (land && !(world.gates || []).length) { const s = land.info.size; [from, to] = [new THREE.Vector3(0.12 * s, 0.16 * s, 0.34 * s), new THREE.Vector3(0, 0, -0.05 * s)]; over(from, 0.06 * s); }
  // A mast close in front of it would fill the picture: then from further round the same place.
  const away = from.clone().sub(to), free = (p) => !(land && land.masts || []).some((m) => {
    const way = [to.x - p.x, to.z - p.z], far = Math.hypot(...way), ahead = ((m.x - p.x) * way[0] + (m.z - p.z) * way[1]) / far, side = Math.abs((m.x - p.x) * way[1] - (m.z - p.z) * way[0]) / far;
    return ahead > 0 && ahead < 120 && side < 3 + 0.6 * ahead && m.y + m.h > p.y - 20;
  });
  for (const turn of [0, 25, -25, 50, -50, 80, -80, 180]) { const p = over(away.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), turn * Math.PI / 180).add(to), 2); if (free(p)) { from = p; break; } }
  camera.position.copy(over(from, 2)); camera.lookAt(over(to, 0)); camera.updateMatrixWorld();
  return camera;
}

const address = (world) => `/api/maps/${encodeURIComponent(world.name)}/picture`;
async function keep(world, blob) { // on the server, next to the map's file
  const r = await fetch(`${address(world)}?revision=${encodeURIComponent(world.revision || "")}`, { method: "PUT", headers: { "X-AircraftSim": "1" }, body: blob });
  if (r.ok) document.dispatchEvent(new CustomEvent("map-picture", { detail: world.name }));
  return r.ok;
}
const jpeg = (canvas) => new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.86));

// Of a landscape: taken where it is loaded anyway. hide: what doesn't belong to the map.
export async function takePicture(renderer, scene, model, hide = []) {
  const { world } = model, { width, height } = renderer.domElement, was = hide.map((o) => o.visible), aspect = width / height, camera = viewer(world, aspect, model);
  if (!width || !height) return false;
  if (aspect < W / H) { camera.fov = 2 * Math.atan(Math.tan(camera.fov * Math.PI / 360) * W / H / aspect) * 180 / Math.PI; camera.updateProjectionMatrix(); } // as wide as it will be shown
  hide.forEach((o) => { o.visible = false; });
  for (let k = 0; k < 3; k++) { model.prepare(camera, 0.016); renderer.render(scene, camera); } // trees and shadows take their places
  hide.forEach((o, i) => { o.visible = was[i]; });
  const out = document.createElement("canvas"), w = Math.min(width, height * W / H), h = w * H / W; out.width = W; out.height = H;
  out.getContext("2d").drawImage(renderer.domElement, (width - w) / 2, (height - h) / 2, w, h, 0, 0, W, H);
  return keep(world, await jpeg(out));
}

// The picture that is kept beside the map. If it is missing or too old, a map on flat ground is
// drawn now; a landscape shows its aerial photo until the map is opened once.
export async function worldPicture(world) {
  const kept = await fetch(address(world)).catch(() => null);
  if (kept && kept.ok) return URL.createObjectURL(await kept.blob());
  if (world.landscape) return `/landscapes/${encodeURIComponent(world.landscape)}/area.jpg`;
  const key = `world ${world.name} ${world.revision || ""}`;
  if (!cache.has(key)) {
    const scene = new THREE.Scene();
    const model = new WorldModel(scene);
    model.set(world);
    cache.set(key, shoot(scene, viewer(world, W / H, model)));
    const copy = document.createElement("canvas"); copy.width = W; copy.height = H; copy.getContext("2d").drawImage(renderer.domElement, 0, 0);
    model.dispose();
    jpeg(copy).then((blob) => keep(world, blob)).catch(() => {}); // without a hangar there is no place for it
  }
  return cache.get(key);
}
