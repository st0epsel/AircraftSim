// Procedural vehicle meshes from the "visual" spec sent by the server.
// Geometry is authored in FRD body coordinates (x fwd, y right, z down) and
// mapped into three.js with FRD_TO_THREE once.
import * as THREE from "three";
import { FRD_TO_THREE, partQuat } from "./frames.js";
import { placedPart } from "./shapes.js";
import { Hinged, loadCut, loadMesh } from "./meshes.js";

function box(sx, sy, sz, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
  m.position.set(x, y, z);
  m.castShadow = true;
  return m;
}

function fixedWing(v) {
  const g = new THREE.Group();
  const span = v.span || 2, len = v.length || 1.5, chord = v.chord || span / 8;
  const fd = v.fuselage_diameter || len / 10, arm = v.tail_arm || len * 0.6;
  const body = new THREE.MeshStandardMaterial({ color: v.color || "#d9534f", roughness: 0.6 });
  const dark = new THREE.MeshStandardMaterial({ color: "#2b2f36", roughness: 0.8 });
  const wingZ = v.high_wing ? -fd * 0.55 : 0;
  // Fuselage (along x)
  const fus = new THREE.Mesh(new THREE.CylinderGeometry(fd * 0.5, fd * 0.25, len, 12), body);
  fus.rotation.z = -Math.PI / 2; // cylinder axis +y -> +x (wide end forward)
  fus.position.x = (len - 2.1 * arm) / 2; // nose at len - 1.05 arm, tail at -1.05 arm
  g.add(fus);
  g.add(box(chord, span, chord * 0.12, body, 0, 0, wingZ));                     // wing
  g.add(box(chord * 0.7, span * 0.35, chord * 0.08, body, -arm, 0, 0));        // h-tail
  g.add(box(chord * 0.8, chord * 0.06, span * 0.13, body, -arm, 0, -span * 0.065)); // fin (up = -z)
  // Wing-tip markers (red left / green right) help reading attitude.
  g.add(box(chord * 0.3, chord * 0.2, chord * 0.2, new THREE.MeshBasicMaterial({ color: "#ff3030" }), 0, -span / 2, wingZ));
  g.add(box(chord * 0.3, chord * 0.2, chord * 0.2, new THREE.MeshBasicMaterial({ color: "#30ff60" }), 0, span / 2, wingZ));
  // Prop disc
  const pd = v.prop_diameter || fd * 2;
  const disc = new THREE.Mesh(new THREE.CircleGeometry(pd / 2, 24),
    new THREE.MeshBasicMaterial({ color: "#222", transparent: true, opacity: 0.25, side: THREE.DoubleSide }));
  disc.rotation.y = Math.PI / 2;
  disc.position.x = fus.position.x + len / 2 + 0.01;
  g.add(disc);
  // Gear legs
  const h = v.gear_height || fd * 1.6;
  g.add(box(fd * 0.1, fd * 0.1, h, dark, len * 0.3, 0, h / 2));
  g.add(box(fd * 0.1, span * 0.3, fd * 0.1, dark, -chord * 0.4, 0, h));
  return g;
}

function multirotor(v) {
  const g = new THREE.Group();
  const arm = v.arm || 0.12, rd = v.rotor_diameter || 0.13;
  const body = new THREE.MeshStandardMaterial({ color: v.color || "#3a7bd5", roughness: 0.5 });
  g.add(box(arm * 0.7, arm * 0.45, arm * 0.25, body));
  const front = new THREE.MeshBasicMaterial({ color: "#ff4040", transparent: true, opacity: 0.45, side: THREE.DoubleSide });
  const back = new THREE.MeshBasicMaterial({ color: "#d0d0d0", transparent: true, opacity: 0.35, side: THREE.DoubleSide });
  for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const x = sx * arm * Math.SQRT1_2, y = sy * arm * Math.SQRT1_2;
    const a = box(arm, arm * 0.08, arm * 0.06, body, x / 2, y / 2, 0);
    a.rotation.z = Math.atan2(y, x);
    g.add(a);
    const d = new THREE.Mesh(new THREE.CircleGeometry(rd / 2, 24), sx > 0 ? front : back);
    d.position.set(x, y, -arm * 0.15);
    g.add(d); // CircleGeometry lies in x-y plane: already horizontal in FRD
  }
  g.add(box(arm * 0.35, arm * 0.05, arm * 0.05, new THREE.MeshBasicMaterial({ color: "#ffcc00" }), arm * 0.45, 0, 0));
  return g;
}

// Swept flying wing: planform from span / chords / sweep, elevons, winglets, centre pod and
// a pusher prop. Positions relative to the CG (x_cg is measured aft of the root LE).
function flyingWing(v) {
  const g = new THREE.Group();
  const b = v.span || 1.4, cr = v.root_chord || 0.28, ct = v.tip_chord || 0.14;
  const tl = Math.tan(((v.sweep_le_deg ?? 28) * Math.PI) / 180), xcg = v.x_cg ?? cr * 0.75;
  const body = new THREE.MeshStandardMaterial({ color: v.color || "#e8a33d", roughness: 0.6, side: THREE.DoubleSide });
  const elev = new THREE.MeshStandardMaterial({ color: "#5a4a3a", roughness: 0.7, side: THREE.DoubleSide });
  const dark = new THREE.MeshStandardMaterial({ color: "#2b2f36", roughness: 0.8 });
  const t = cr * 0.08; // thickness
  // FRD: x forward = -(geometry x - xcg); planform quad per side, extruded along z.
  const X = (gx) => -(gx - xcg);
  const ef = v.elevon_chord_frac ?? 0.25, y0 = v.elevon_y0 ?? 0.15;
  const quad = (pts, mat, zc, th) => {
    const s = new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(x, y)));
    const geo = new THREE.ExtrudeGeometry(s, { depth: th, bevelEnabled: false });
    const m = new THREE.Mesh(geo, mat);
    m.position.z = zc - th / 2;
    m.castShadow = true;
    return m;
  };
  const dih = ((v.dihedral_deg ?? 0) * Math.PI) / 180;
  for (const sy of [-1, 1]) {
    // each half wing in its own group, rolled about the body x axis by the dihedral
    // (FRD, z down: the tips go up)
    const side = new THREE.Group();
    side.rotation.x = -sy * dih;
    g.add(side);
    const yt = (sy * b) / 2, xtLE = (b / 2) * tl;
    const c0 = (y) => cr + ((ct - cr) * Math.abs(y)) / (b / 2);
    // main wing (without elevons) + elevon strip
    const le = (y) => Math.abs(y) * tl;
    const hinge = (y) => le(y) + c0(y) * (1 - ef);
    side.add(quad([[X(0), 0], [X(xtLE), yt], [X(hinge(yt)), yt], [X(hinge(sy * y0)), sy * y0], [X(cr), 0]], body, 0, t));
    side.add(quad([[X(hinge(sy * y0)), sy * y0], [X(hinge(yt)), yt], [X(le(yt) + ct), yt], [X(le(sy * y0) + c0(y0)), sy * y0]], elev, 0, t * 0.6));
    // winglet (up = -z)
    const wh = v.winglet_height || 0.1;
    const fin = box(ct * 0.8, t * 0.4, wh, body, X(xtLE + ct * 0.5), yt, -wh / 2);
    side.add(fin);
    // tip markers
    side.add(box(0.03, 0.03, 0.03, new THREE.MeshBasicMaterial({ color: sy < 0 ? "#ff3030" : "#30ff60" }), X(xtLE + ct * 0.3), yt, 0));
  }
  // pod
  const pod = v.pod || [[-0.08, 0], [0.05, 0.035], [0.3, 0.012]];
  const x0 = pod[0][0], x1 = pod[pod.length - 1][0], rmax = Math.max(...pod.map((p) => p[1]));
  const cyl = new THREE.Mesh(new THREE.CylinderGeometry(rmax * 0.8, rmax * 0.4, x1 - x0, 12), dark);
  cyl.rotation.z = Math.PI / 2; // axis +y -> -x (wide end forward)
  cyl.position.set(X((x0 + x1) / 2), 0, 0);
  g.add(cyl);
  // pusher prop disc
  const pd = v.prop_diameter || 0.18;
  const disc = new THREE.Mesh(new THREE.CircleGeometry(pd / 2, 24),
    new THREE.MeshBasicMaterial({ color: "#222", transparent: true, opacity: 0.25, side: THREE.DoubleSide }));
  disc.rotation.y = Math.PI / 2;
  disc.position.set(X(v.prop_x ?? x1 + 0.03), 0, -0.02);
  g.add(disc);
  return g;
}

// A propeller seen as a disc, with its blades while it turns slowly. Normal along `axis`.
export function propeller(diameter, axis, color = "#222") {
  const g = new THREE.Group(), spin = new THREE.Group();
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...axis).normalize());
  g.add(new THREE.Mesh(new THREE.CircleGeometry(diameter / 2, 32),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false })));
  spin.add(box(diameter, diameter * 0.07, diameter * 0.012, new THREE.MeshStandardMaterial({ color: "#1b1e24", roughness: 0.6 })));
  g.add(spin);
  g.userData.turn = (speed, dt) => { spin.visible = speed < 80; spin.rotation.z += Math.min(speed, 25) * dt; };
  // For trying the sticks: `share` of full speed, slow enough to see the direction (+1, -1).
  g.userData.show = (share, direction, dt) => { spin.rotation.z += direction * 22 * share * dt; g.children[0].material.opacity = share > 0.002 ? 0.18 + 0.4 * share : 0.12; };
  return g;
}

// An imported model. The bodies arrive a moment later (userData.ready); control surfaces and
// propellers move with the frames (userData.animate).
function meshModel(v) {
  const g = new THREE.Group(), all = new THREE.Group(), cg = v.cg || [0, 0, 0];
  all.position.set(-cg[0], -cg[1], -cg[2]); // the origin of a flying aircraft is its CG
  g.add(all);
  const color = new THREE.Color(v.color || "#d8dde3");
  const skin = new THREE.MeshStandardMaterial({ color, roughness: 0.55 });
  const moving = new THREE.MeshStandardMaterial({ color: color.clone().lerp(new THREE.Color("#e8622c"), 0.55), roughness: 0.6, side: THREE.DoubleSide });
  // Tilt mounts: groups that turn, with the motors and bodies they carry.
  const mounts = (v.mounts || []).map((m) => {
    const group = new THREE.Group(), axis = new THREE.Vector3(...m.axis).normalize(), at = new THREE.Vector3(...m.pivot);
    all.add(group);
    const turn = (angle) => { group.quaternion.setFromAxisAngle(axis, angle); group.position.copy(at).sub(at.clone().applyQuaternion(group.quaternion)); };
    turn(m.rest);
    for (const q of v.parts ? [] : m.motors || []) { // recorded before all components were drawn
      const c = new THREE.Mesh(new THREE.CylinderGeometry(q.size[1] / 2, q.size[1] / 2, q.size[0], 20), new THREE.MeshStandardMaterial({ color: "#59626f", roughness: 0.5 })); c.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...q.axis)); c.position.set(...q.pos); c.castShadow = true; group.add(c); }
    return { ...m, group, turn };
  });
  const carrier = (id) => (mounts.find((m) => m.id === id) || { group: all }).group, holds = (i) => (mounts.find((m) => m.bodies.includes(i)) || { group: all }).group;
  const props = (v.props || []).map((p) => { const m = propeller(p.diameter, p.axis); m.position.set(...p.pos); carrier(p.mount).add(m); return Object.assign(m, { motor: p.motor }); });
  for (const p of v.parts || []) carrier(p.kind === "servo" ? null : p.mount).add(placedPart(p)); // (its servo stays)
  (v.tips || []).forEach((p, i) => {
    const s = 0.008 * (v.span || 1);
    all.add(box(3 * s, s, s, new THREE.MeshBasicMaterial({ color: i ? "#30ff60" : "#ff3030" }), ...p));
  });
  const hinges = (v.surfaces || []).map(() => null);
  // (Without the cut, for example of a deleted aircraft, the surfaces just don't move.)
  g.userData.ready = Promise.all([loadMesh(v.name, v.version), loadCut(v.name, v.cut).catch(() => new Map())]).then(([bodies, cut]) => {
    const own = new Map();
    (v.surfaces || []).forEach((s, i) => { if (s.body !== null && bodies[s.body]) own.set(s.body, i); });
    bodies.forEach(({ geometry }, i) => {
      (v.surfaces || []).forEach((s, j) => { // drawn on this body
        if (s.body !== null || s.wing !== i || !cut.has(s.id)) return;
        const m = new THREE.Mesh(cut.get(s.id), moving);
        m.castShadow = true;
        hinges[j] = new Hinged(m, s.a, s.axis);
        holds(i).add(hinges[j].pivot);
      });
      geometry = cut.get(`body ${i}`) || geometry;
      const m = new THREE.Mesh(geometry, own.has(i) ? moving : skin);
      m.castShadow = true;
      if (!own.has(i)) return holds(i).add(m);
      const s = v.surfaces[own.get(i)], h = new Hinged(m, s.a, s.axis);
      hinges[own.get(i)] = h;
      holds(i).add(h.pivot);
    });
  }).catch(() => { all.add(fixedWing({ ...v, type: "" })); }); // deleted meanwhile: a plain shape in old recordings
  g.userData.animate = (c, dt) => {
    (c.surfaces || []).forEach((d, i) => { if (hinges[i]) hinges[i].turn(d); });
    (c.motors || []).forEach((w, i) => { const p = props.find((q) => (q.motor ?? props.indexOf(q)) === i); if (p) p.userData.turn(Math.abs(w), dt); });
    for (const m of mounts) if (c.tilts && c.tilts[m.servo] !== undefined) m.turn(c.tilts[m.servo]);
  };
  const nose = -cg[0]; // the origin of the model is its foremost point
  g.userData.eye = [nose + 0.03 * (v.length || 1), 0, -0.03 * (v.length || 1)];
  return g;
}

export const isMultirotor = (visual) => visual.type === "multirotor" || visual.kind === "multirotor"; // hovers, and has no wing

// Free what a model holds on the graphics card. Also when its shapes are still being loaded.
export function freeModel(model) {
  const free = () => model.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    for (const m of [o.material || []].flat()) { if (m.map) m.map.dispose(); m.dispose(); }
  });
  free();
  Promise.resolve(model.userData.ready).then(free, () => {});
}

export function buildVehicle(visual = {}) {
  const make = { multirotor, flying_wing: flyingWing, mesh: meshModel }[visual.type] || fixedWing;
  const inner = make(visual), cg = visual.cg || [0, 0, 0], big = 0.006 * (visual.span || 1);
  if (visual.type !== "mesh") for (const p of visual.parts || []) { // its motors are part of the simple picture
    if (p.kind === "motor") continue;
    const m = placedPart(p);
    m.position.sub(new THREE.Vector3(...cg)); inner.add(m);
  }
  for (const l of visual.lights || []) { // seen from afar they need a little size
    const m = box(...l.size.map((v) => Math.max(v, big)), new THREE.MeshBasicMaterial({ color: l.color }), ...l.pos.map((v, i) => v - cg[i]));
    m.quaternion.copy(partQuat(l.rot));
    m.castShadow = false;
    inner.add(m);
  }
  // Cameras placed in the editor, relative to the centre of gravity.
  const at = (c) => c && { ...c, pos: c.pos.map((v, i) => v - cg[i]) }, cameras = visual.cameras || {};
  inner.userData.cameras = { fpv: at(cameras.fpv), chase: at(cameras.chase) };
  inner.matrixAutoUpdate = false;
  inner.matrix.copy(FRD_TO_THREE);
  const outer = new THREE.Group();
  outer.add(inner);
  Object.assign(outer.userData, inner.userData); // ready, animate, eye, cameras
  outer.userData.size = isMultirotor(visual) ? (visual.arm || 0.12) * 3 : Math.max(visual.span || 2, visual.length || 1.5);
  return outer;
}
