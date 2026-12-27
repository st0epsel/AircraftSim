// Viewer entry point: wires the WebSocket link, input, trajectory store and views.
import { Link } from "./ws.js";
import { Input, FUNCTIONS } from "./gamepad.js";
import { TrajStore, PALETTE } from "./store.js";
import { LiveView, drawADI, drawSticks } from "./views/live.js";
import { CubeView } from "./views/cube.js";
import { TopView } from "./views/topview.js";

const $ = (id) => document.getElementById(id);
const link = new Link();
const input = new Input();
const store = new TrajStore();
const live = new LiveView($("live-canvas"));
const cube = new CubeView($("cube-canvas"), store, $("cube-info"));
const top = new TopView($("top-canvas"), store, $("top-info"));
window.aircraftsim = { link, input, store, live, cube, top }; // handle for debugging from the console

let tab = "live";
let hello = null;
let lastFrame = null;
let paused = false;
let seq = 0;

// ---------------------------------------------------------------- tabs
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
function setTab(t) {
  tab = t;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${t}`));
  const withLogs = t === "cube" || t === "top";
  $("logs-panel").classList.toggle("hidden", !withLogs);
  document.body.classList.toggle("with-logs", withLogs);
  if (withLogs) refreshLogs();
  if (t === "gamepad") buildMappingTable();
  top.dirty = true;
}

function toast(msg) {
  const el = $("live-msg");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add("hidden"), 2500);
}

// ---------------------------------------------------------------- link
link.on("open", () => { $("st-ws").textContent = "connected"; $("st-ws").className = "pill good"; });
link.on("close", () => { $("st-ws").textContent = "offline"; $("st-ws").className = "pill bad"; });
link.on("hello", (m) => {
  hello = m;
  const sel = $("vehicle");
  sel.innerHTML = "";
  for (const v of m.vehicles || []) {
    const o = document.createElement("option");
    o.value = v.name; o.textContent = v.title; sel.appendChild(o);
  }
  if (m.current) sel.value = m.current;
  sel.disabled = !(m.vehicles || []).length;
  updateSpawns(m.info, m.spawn);
  $("chk-record").checked = !!m.recording;
  if (m.info) { live.setVehicle(m.info.visual); cube.setVisual(m.info.visual); }
  else { toast("View-only mode: no live simulation (use the 3D Cube / Top View tabs)"); setTab("cube"); }
  live.setGates(m.gates || []);
  top.setGates(m.gates || []);
  store.clearLive();
});
function updateSpawns(info, current) {
  const sel = $("spawn");
  sel.innerHTML = "";
  for (const s of (info && info.spawns) || []) {
    const o = document.createElement("option"); o.value = s; o.textContent = s; sel.appendChild(o);
  }
  if (current) sel.value = current;
}
link.on("frame", (f) => {
  if (lastFrame && f.t < lastFrame.t - 1e-6) { live.clearTrail(); store.clearLive(); }
  lastFrame = f;
  paused = f.paused;
  $("btn-pause").textContent = paused ? "Resume" : "Pause";
  $("st-failsafe").classList.toggle("hidden", !f.failsafe || f.hold);
  $("st-hold").classList.toggle("hidden", !f.hold);
  // Contact / crash flags: display only, the simulation carries on.
  const onGround = !!(f.contact && f.contact.on_ground);
  $("st-ground").classList.toggle("hidden", !onGround);
  $("st-crash").classList.toggle("hidden", !f.crash);
  $("crash-banner").classList.toggle("hidden", !f.crash);
  if (f.crash) { $("crash-msg").textContent = f.crash.msg.replace(/^CRASH:\s*/, ""); $("st-crash").title = f.crash.msg; }
  // Gate flag: correct passages since the last reset.
  const nGates = hello && hello.gates ? hello.gates.length : 0;
  const passed = f.gates ? f.gates.passed : 0;
  $("st-gates").textContent = `gates ${passed}`;
  $("st-gates").className = `pill${passed ? " good" : ""}${nGates ? "" : " hidden"}`;
  live.update(f);
  store.addLive(f);
});
link.on("event", (m) => {
  if (m.kind !== "crash") toast(m.kind === "gate" ? `✓ ${m.msg}` : m.msg); // crashes: banner
  if (m.kind === "gate") live.flashGate(m.gate);
  if (m.log_name) refreshLogs();
});

// ---------------------------------------------------------------- header controls
$("vehicle").addEventListener("change", (e) => {
  toast(`loading ${e.target.value} (first time compiles, a few seconds)…`);
  link.send({ type: "vehicle", name: e.target.value });
});
$("btn-reset").addEventListener("click", () => doReset());
$("spawn").addEventListener("change", () => doReset());
$("btn-pause").addEventListener("click", () => link.send({ type: "pause", value: !paused }));
$("chk-record").addEventListener("change", (e) => link.send({ type: "record", value: e.target.checked }));
function doReset() { link.send({ type: "reset", spawn: $("spawn").value }); live.clearTrail(); store.clearLive(); }
input.onReset = doReset;
input.onKey = (e) => {
  if (e.code === "KeyR") doReset();
  else if (e.code === "Space") link.send({ type: "pause", value: !paused });
  else if (e.code === "KeyC") $("hud-cam").textContent = live.cycleCamera();
};

// ---------------------------------------------------------------- logs panel
async function refreshLogs() {
  let logs = [];
  try { logs = await (await fetch("/api/logs")).json(); } catch { return; }
  const list = $("log-list");
  list.innerHTML = "";
  logs.forEach((l) => {
    const row = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    const entry = store.logs.get(l.name);
    cb.checked = !!(entry && entry.visible);
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = entry ? PALETTE[entry.color0 % PALETTE.length] : "#444";
    cb.addEventListener("change", async () => {
      if (cb.checked && !store.logs.get(l.name)) {
        const data = await (await fetch(`/api/logs/${encodeURIComponent(l.name)}`)).json();
        store.setLog(l.name, data, true);
        sw.style.background = PALETTE[store.logs.get(l.name).color0 % PALETTE.length];
        if (data.meta && data.meta.info && !lastFrame) cube.setVisual(data.meta.info.visual);
        cube.fitted = false; top.view = null;
      } else store.setVisible(l.name, cb.checked);
    });
    row.append(cb, sw, document.createTextNode(` ${l.name}`));
    list.appendChild(row);
  });
}
$("btn-refresh-logs").addEventListener("click", refreshLogs);
$("chk-live-trail").addEventListener("change", (e) => { store.liveVisible = e.target.checked; store.bump(); });
let playing = false;
$("scrub").addEventListener("input", (e) => { store.scrub = e.target.value / 1000; playing = false; $("btn-play").textContent = "▶"; });
$("btn-play").addEventListener("click", () => {
  playing = !playing;
  if (playing && store.scrub >= 0.999) store.scrub = 0;
  $("btn-play").textContent = playing ? "❚❚" : "▶";
});

// ---------------------------------------------------------------- gamepad tab
function buildMappingTable() {
  const t = $("pad-map");
  t.innerHTML = "<tr><th>function</th><th>axis / button</th><th>invert</th></tr>";
  const n = Math.max(input.raw.length, 8);
  for (const f of FUNCTIONS) {
    const m = input.profile.map[f];
    const tr = document.createElement("tr");
    const sel = document.createElement("select");
    sel.innerHTML = `<option value="-1">—</option>` +
      Array.from({ length: n }, (_, i) => `<option value="${i}">${i < (input.pad ? input.pad.axes.length : 8) ? "axis " + i : "button " + (i - input.pad.axes.length)}</option>`).join("");
    sel.value = String(m.axis);
    sel.addEventListener("change", () => { m.axis = Number(sel.value); input.save(); });
    const inv = document.createElement("input");
    inv.type = "checkbox"; inv.checked = m.invert;
    inv.addEventListener("change", () => { m.invert = inv.checked; input.save(); });
    const td = (el) => { const d = document.createElement("td"); if (typeof el === "string") d.textContent = el; else d.appendChild(el); return d; };
    tr.append(td(f), td(sel), td(inv));
    t.appendChild(tr);
  }
  $("pad-deadband").value = input.profile.deadband;
  $("pad-expo").value = input.profile.expo;
}
$("pad-deadband").addEventListener("change", (e) => { input.profile.deadband = Number(e.target.value); input.save(); });
$("pad-expo").addEventListener("change", (e) => { input.profile.expo = Number(e.target.value); input.save(); });
$("pad-source").addEventListener("change", (e) => { input.source = e.target.value; });
$("pad-cal").addEventListener("click", () => {
  if (input.calibrating) { input.finishCalibration(); $("pad-cal").textContent = "Calibrate"; toast("calibration saved"); }
  else { input.startCalibration(); $("pad-cal").textContent = "Done"; }
});
$("pad-reset").addEventListener("click", () => { input.resetProfile(); buildMappingTable(); });

function bars(container, values, labels, signed = true) {
  if (container.children.length !== values.length) {
    container.innerHTML = values.map((_, i) =>
      `<div class="axis"><span>${labels[i]}</span><div class="bar"><div class="mid"></div><div class="fill"></div></div><span class="v">0</span></div>`).join("");
  }
  values.forEach((v, i) => {
    const row = container.children[i];
    const fill = row.querySelector(".fill");
    if (Array.isArray(signed) ? signed[i] : signed) { const a = Math.max(-1, Math.min(1, v)); fill.style.left = `${50 + Math.min(0, a) * 50}%`; fill.style.width = `${Math.abs(a) * 50}%`; }
    else { fill.style.left = "0"; fill.style.width = `${Math.max(0, Math.min(1, v)) * 100}%`; }
    row.querySelector(".v").textContent = v.toFixed(2);
  });
}

function updateGamepadTab(c) {
  $("pad-device").textContent = input.pad ? `${input.pad.id} (mapping: ${input.pad.mapping || "non-standard"})`
    : "No gamepad detected. Plug in the radio (EdgeTX: USB → Joystick) and move a stick. Keyboard is active.";
  const labels = input.raw.map((_, i) => (input.pad && i >= input.pad.axes.length ? `B${i - input.pad.axes.length}` : `A${i}`));
  bars($("pad-axes"), input.raw, labels);
  bars($("pad-out"), [...c.sticks, c.mode, c.aux[0], c.aux[1], c.aux[2]],
    ["roll", "pitch", "yaw", "thr", "mode", "brake", "flaps", "arm"],
    [true, true, true, false, false, false, false, false]); // sticks in [-1,1], the rest in [0,1]
}

// ---------------------------------------------------------------- HUD
function updateHUD(f, c) {
  const deg = (r) => (r * 180 / Math.PI).toFixed(1);
  // Mode the flight controller actually uses (a vehicle may lock it), else the switch.
  const mode = f.controls && f.controls.mode !== undefined ? f.controls.mode : c.mode;
  $("hud-ias").textContent = f.airspeed.toFixed(1);
  $("hud-alt").textContent = f.height_agl.toFixed(1);
  $("hud-alpha").textContent = deg(f.alpha);
  $("hud-beta").textContent = deg(f.beta);
  $("hud-hdg").textContent = (((f.euler[2] * 180 / Math.PI) % 360 + 360) % 360).toFixed(0);
  $("hud-vs").textContent = (-f.vel_ned[2]).toFixed(1);
  $("hud-t").textContent = f.t.toFixed(1);
  const kind = hello && hello.info ? hello.info.kind : "fixed_wing";
  const modeName = kind === "multirotor" ? (mode > 0.5 ? "ANGLE" : "ACRO") : (mode > 0.5 ? "STABILISED" : "MANUAL");
  $("hud-mode").textContent = (c.aux[2] < 0.5 ? "DISARMED · " : "") + modeName;
  drawADI($("hud-adi"), f.euler);
  drawSticks($("hud-sticks"), c.sticks, kind === "multirotor" ? (mode > 0.5 ? "ANGLE" : "ACRO") : (mode > 0.5 ? "STAB" : "MAN"));
}

// ---------------------------------------------------------------- main loop
let tPrev = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - tPrev) / 1000);
  tPrev = now;
  const c = input.poll(dt);
  link.send({ type: "controls", ...c, seq: seq++ });
  $("st-input").textContent = input.label();
  $("st-input").className = input.pad ? "pill good" : "pill";
  if (playing) {
    store.scrub = Math.min(1, store.scrub + dt * 0.05);
    $("scrub").value = String(Math.round(store.scrub * 1000));
    if (store.scrub >= 1) { playing = false; $("btn-play").textContent = "▶"; }
  }
  if (tab === "cube" || tab === "top") {
    const eps = store.episodes();
    $("scrub-t").textContent = eps.length ? `t = ${store.scrubTime(eps).toFixed(1)} s` : "t = –";
  }
  if (tab === "live") { live.render(dt); if (lastFrame) updateHUD(lastFrame, c); }
  else if (tab === "cube") cube.render();
  else if (tab === "top") top.render();
  else if (tab === "gamepad") updateGamepadTab(c);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
addEventListener("gamepadconnected", (e) => { toast(`gamepad: ${e.gamepad.id}`); if (tab === "gamepad") buildMappingTable(); });
