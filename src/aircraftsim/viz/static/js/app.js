// Viewer entry point: wires the WebSocket link, input, trajectory store and views.
import { Link } from "./ws.js";
import { KeyMap } from "./keys.js";
import { Input } from "./gamepad.js";
import { ControlsWindow } from "./controls.js";
import { StartWindow } from "./start.js";
import { Settings, bindSelect, buildChoices } from "./settings.js";
import { Menu, spawnName } from "./menu.js";
import { Ghosts, ResultWindow, buildGhostPage, formatTime } from "./race.js";
import { ClassicHud, drawSticks } from "./hud/classic.js";
import { FpvHud } from "./hud/fpv.js";
import { LightHud } from "./hud/light.js";
import { LiveView } from "./views/live.js";
import { Analyze } from "./analyze.js";

const $ = (id) => document.getElementById(id);
const link = new Link();
const keys = new KeyMap();
const input = new Input(keys);
const live = new LiveView($("live-canvas"));
const analyze = new Analyze();
const settings = new Settings();
const classic = new ClassicHud($("hud-classic"));
const fpv = { fpv: new FpvHud($("hud-fpv")), light: new LightHud($("hud-fpv")) }; // full-screen displays
const menu = new Menu({
  aircraft: (name) => selectVehicle(name),
  world: (name) => link.send({ type: "world", name }),
  spawn: (name) => { $("spawn").value = name; menu.setSpawn(name); doReset(); },
  fly: () => toStart(),
  settings: () => openWindow("settings"),
  controls: () => openWindow("controls"),
  ghosts: () => ghosts.refresh(), // new runs may have been stored
  analyze: () => openAnalyze(),
});
const ghosts = new Ghosts(live.ghosts);
const results = new ResultWindow({ again: () => restart(), menu: () => goHome() });
const controls = new ControlsWindow(input);
const startWindow = new StartWindow({
  start: () => go(), reset: () => restart(), menu: () => goHome(),
  controls: () => openWindow("controls"), settings: () => openWindow("settings"),
});

// "menu": start screen, the sim is on HOLD at the start position. "ready": game screen, still on
// HOLD, waiting for the start key or the throttle gesture. "countdown": 3 s. "flying": controls
// are sent, the sim runs. "paused": frozen in flight; goes on through the countdown.
let phase = "menu";
let tab = "home";
let hello = null;
let lastFrame = null;
let seq = 0;

// ---------------------------------------------------------------- tabs
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
  const t = b.dataset.tab;
  if (t === "home") goHome();
  else if (t === "live" && phase === "menu") toStart();
  else setTab(t);
}));
function setTab(t) {
  tab = t;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${t}`));
}
function openAnalyze() {
  setTab("analyze");
  analyze.open(hello && hello.world && hello.world.name, hello && hello.current);
}
$("an-back").addEventListener("click", () => goHome());

// ---------------------------------------------------------------- start, pause and countdown
let countdown = null;
let before = "ready"; // where the countdown came from: "ready" or "paused"
function setPhase(p) {
  phase = p;
  clearInterval(countdown);
  $("countdown").classList.add("hidden");
  document.body.classList.toggle("at-home", p === "menu");
  const waiting = p === "ready" || p === "paused";
  $("tab-live").classList.toggle("waiting", waiting);
  startWindow.show(waiting ? p : null);
  $("btn-pause").textContent = p === "paused" ? "Resume" : "Pause";
  $("btn-pause").disabled = p === "ready";
  const slot = $(p === "menu" ? "preview-slot" : "live-slot"), canvas = $("live-canvas");
  if (canvas.parentElement === slot && live.showcase === (p === "menu")) return;
  slot.appendChild(canvas); // one 3D view for the preview and the flight
  live.setShowcase(p === "menu");
}
// Back to the start position with the sim on HOLD (no controls are sent outside "flying").
function park() {
  link.send({ type: "release" });
  link.send({ type: "pause", value: false });
  doReset();
}
function goHome() {
  setPhase("menu");
  menu.show("start");
  setTab("home");
  park();
}
// To the start position. The countdown waits for the pilot.
function toStart() {
  if (!hello || !hello.info || menu.loading) return;
  setPhase("ready");
  setTab("live");
  park();
}
// Start or continue: 3 s countdown, then the pilot flies.
function go() {
  if ((phase !== "ready" && phase !== "paused") || menu.loading) return;
  before = phase;
  setPhase("countdown");
  setTab("live");
  let n = 3;
  const show = (text) => {
    const b = $("countdown").querySelector("b");
    b.replaceWith(Object.assign(document.createElement("b"), { textContent: text })); // restarts the animation
    $("countdown").classList.remove("hidden");
  };
  show(n);
  countdown = setInterval(() => {
    n -= 1;
    if (n > 0) return show(n);
    setPhase("flying");
    link.send({ type: "pause", value: false });
    show("GO");
    countdown = setTimeout(() => $("countdown").classList.add("hidden"), 700);
  }, 1000);
}
function pause() {
  if (phase === "countdown") setPhase(before);
  else if (phase === "flying") { link.send({ type: "pause", value: true }); setPhase("paused"); setTab("live"); }
}
// A window over the game stops the flight.
const windowOpen = () => !!document.querySelector("dialog[open]");
function openWindow(id) {
  pause();
  if (id === "controls") controls.open();
  else if (!$(id).open) $(id).showModal();
}
let relaunch = false; // the aircraft was changed on the game screen: wait at the start with the new one
function selectVehicle(name) {
  relaunch = phase !== "menu";
  const v = hello.vehicles.find((x) => x.name === name);
  menu.setLoading(`Loading ${v ? v.title : name}. The first time takes a few seconds.`);
  toast(`loading ${name} (first time compiles, a few seconds)…`);
  link.send({ type: "vehicle", name, spawn: $("spawn").value });
}

// ---------------------------------------------------------------- settings
bindSelect(settings, "hud", $("sel-hud"));
bindSelect(settings, "camera", $("sel-camera"));
buildChoices(settings, "hud", $("set-hud"));
buildChoices(settings, "camera", $("set-camera"));
$("btn-settings").addEventListener("click", () => openWindow("settings"));
$("btn-controls").addEventListener("click", () => openWindow("controls"));
settings.on(() => {
  $("hud-classic").classList.toggle("hidden", settings.hud !== "classic");
  $("hud-fpv").classList.toggle("hidden", settings.hud === "classic");
  $("tab-live").classList.toggle("light", settings.hud === "light");
  if (live.camMode !== settings.camera) live.setCamera(settings.camera);
  $("hud-cam").textContent = settings.label("camera");
});

// ---------------------------------------------------------------- ghost
for (const id of ["chk-ghost", "chk-ghost-page"]) {
  $(id).addEventListener("change", (e) => { ghosts.setOn(e.target.checked); e.target.blur(); });
}
ghosts.onChange(() => {
  $("chk-ghost").checked = $("chk-ghost-page").checked = ghosts.on;
  menu.setGhost(ghosts.summary());
  buildGhostPage(ghosts, $("ghost-table"));
});
// The ghost flies on the race clock; without a course on the time since the reset. Before the
// clock starts (practice) it waits in the start gate.
let clockStart = 0;
function ghostTime(f) {
  if (f.race && f.race.clock === null) return 0;
  if (!f.race) clockStart = 0;
  else if (!f.race.result) clockStart = f.t - f.race.clock;
  return f.t - clockStart;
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
  menu.setLoading("");
  $("chk-record").checked = !!m.recording;
  analyze.worlds = m.worlds || [];
  if (m.info) live.setVehicle(m.info.visual);
  else { // recorded logs only
    $("tabs").classList.add("hidden");
    $("an-back").classList.add("hidden");
    openAnalyze();
  }
  if (m.world) {
    if (!shownWorld || shownWorld !== m.world.name) live.setWorld(m.world);
    shownWorld = m.world.name;
    menu.update(m, $("spawn").value);
    $("ghosts-world").textContent = m.world.title;
    if (m.info) ghosts.refresh(m.world.name, m.current);
    if (phase === "menu") analyze.card(m.world);
  }
  if (relaunch && phase !== "menu") toStart();
  relaunch = false;
  resetDisplays();
});
let shownWorld = null;
function updateSpawns(info, current) {
  const sel = $("spawn");
  sel.innerHTML = "";
  for (const s of (info && info.spawns) || []) {
    const o = document.createElement("option"); o.value = s; o.textContent = spawnName(s); sel.appendChild(o);
  }
  if (current && [...sel.options].some((o) => o.value === current)) sel.value = current;
}
const courseGates = () => (hello && hello.world && hello.world.gates) || [];
link.on("frame", (f) => {
  if (lastFrame && f.t < lastFrame.t - 1e-6) live.clearTrail();
  lastFrame = f;
  $("st-failsafe").classList.toggle("hidden", !f.failsafe || f.hold || phase !== "flying");
  $("st-hold").classList.toggle("hidden", !f.hold || phase !== "flying");
  // Contact / crash flags: display only, the simulation carries on.
  const onGround = !!(f.contact && f.contact.on_ground);
  $("st-ground").classList.toggle("hidden", !onGround);
  $("st-crash").classList.toggle("hidden", !f.crash);
  $("crash-banner").classList.toggle("hidden", !f.crash);
  const race = f.race || null;
  $("crash-note").textContent = race && !race.valid ? `the run no longer counts · ${keys.name("reset")} = try again` : `display only · ${keys.name("reset")} = reset`;
  if (phase !== "menu") results.update(race);
  if (results.open) $("crash-banner").classList.add("hidden"); // the result says it, too
  if (f.crash) { $("crash-msg").textContent = f.crash.msg.replace(/^CRASH:\s*/, ""); $("st-crash").title = f.crash.msg; }
  $("st-gates").textContent = raceText(race);
  $("st-gates").className = `pill race${!race ? " hidden" : race.valid ? "" : " bad"}`;
  live.setRace(race);
  live.ghostTime = ghostTime(f);
  live.update(f);
});
function raceText(race) {
  if (!race) return "";
  if (race.clock === null) return "practice: fly through the start gate";
  const n = race.splits.length, total = courseGates().length - 1;
  return `${formatTime(race.clock)} · gate ${n}/${total}${race.standing ? "" : " · practice"}`;
}
link.on("event", (m) => {
  // Crashes have the banner, a finished run the result window.
  if (m.kind === "run") ghosts.stale = true;
  else if (m.kind !== "crash") toast(m.kind === "gate" ? `${m.ok === false ? "✗" : "✓"} ${m.msg}` : m.msg);
  if (m.kind === "gate" && m.ok !== false) live.flashGate(m.gate);
  if (m.log_name && tab === "analyze") analyze.refresh();
  if (m.log_name && tab === "home" && hello) analyze.card(hello.world);
});

// ---------------------------------------------------------------- header controls
$("vehicle").addEventListener("change", (e) => { selectVehicle(e.target.value); e.target.blur(); });
$("btn-reset").addEventListener("click", (e) => { e.target.blur(); restart(); });
$("spawn").addEventListener("change", (e) => { menu.setSpawn(e.target.value); e.target.blur(); restart(); });
$("btn-pause").addEventListener("click", (e) => { e.target.blur(); if (phase === "paused") go(); else pause(); });
$("chk-record").addEventListener("change", (e) => link.send({ type: "record", value: e.target.checked }));
function doReset() {
  link.send({ type: "reset", spawn: $("spawn").value });
  live.clearTrail(); resetDisplays();
  if (ghosts.stale) ghosts.refresh();
}
function resetDisplays() { for (const d of Object.values(fpv)) d.reset(); } // greatest height, start point
// A race goes back to its start gate and waits there. Any other flight starts again at once.
function restart() { if (phase === "flying" && $("spawn").value !== "gate") doReset(); else toStart(); }
input.active = () => phase !== "menu" && !windowOpen();
input.onAction = (id) => {
  if (id === "start") { if (tab === "live") go(); }
  else if (id === "pause") pause();
  else if (id === "reset") restart();
  else if (id === "camera") settings.next("camera");
};
input.onLost = () => { if (phase === "flying") { pause(); toast("The controller was disconnected"); } };
keys.on(() => { // the keys named on the screen
  document.querySelectorAll("[data-key]").forEach((e) => { e.textContent = keys.name(e.dataset.key); });
  $("btn-reset").title = `Reset (${keys.name("reset")})`;
  $("btn-pause").title = `Pause (${keys.name("pause")})`;
  $("lbl-camera").title = `Camera (${keys.name("camera")})`;
});

// ---------------------------------------------------------------- HUD
function updateHUD(f, c) {
  // Mode the flight controller actually uses (a vehicle may lock it), else the switch.
  const mode = f.controls && f.controls.mode !== undefined && !f.hold ? f.controls.mode : c.mode;
  const multirotor = hello && hello.info && hello.info.kind === "multirotor";
  const modeName = multirotor ? (mode > 0.5 ? "Angle" : "Acro") : (mode > 0.5 ? "Stabilised" : "Manual");
  const armed = c.aux[2] >= 0.5;
  if (settings.hud !== "classic") {
    const g = f.race && f.race.next !== null ? courseGates()[f.race.next] : null;
    fpv[settings.hud].draw({
      f, armed, waiting: phase !== "flying", mode: modeName, throttle: c.sticks[3], camera: settings.label("camera"),
      title: hello && hello.info ? hello.info.title.replace(/\s*[(,].*$/, "") : "",
      world: hello && hello.world, next: f.race ? f.race.next : null, trim: c.trim[1],
      fov: settings.camera === "cockpit" ? live.camera.fov : 60,
      race: raceText(f.race),
      gate: g && { name: g.name, distance: Math.hypot(...g.center.map((x, i) => x - f.pos[i])) },
    });
    return;
  }
  classic.draw({ f });
  $("hud-t").textContent = f.t.toFixed(1);
  $("hud-mode").textContent = (armed ? "" : "DISARMED · ") + modeName.toUpperCase();
  drawSticks($("hud-sticks"), c.sticks, modeName.toUpperCase());
}

// ---------------------------------------------------------------- main loop
let tPrev = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - tPrev) / 1000);
  tPrev = now;
  const c = input.poll(dt);
  if (phase === "flying") link.send({ type: "controls", ...c, seq: seq++ });
  $("st-input").textContent = input.label();
  $("st-input").className = input.pad ? "pill good" : "pill";
  if (tab === "live") { live.render(dt); if (lastFrame) updateHUD(lastFrame, c); }
  else if (tab === "home") { if (hello) { live.render(dt); analyze.mini.render(); } }
  else if (tab === "analyze") analyze.render(dt);
  if (phase === "ready" || phase === "paused") { if (tab === "live" && !windowOpen()) startWindow.update(c.sticks[3]); }
  if (controls.isOpen) controls.update(c);
  requestAnimationFrame(loop);
}
setPhase("menu");
window.aircraftsim = { link, input, live, analyze, settings, keys, controls, menu, fpv, ghosts, results, phase: () => phase }; // for the console
requestAnimationFrame(loop);
addEventListener("gamepadconnected", (e) => { toast(`Controller: ${e.gamepad.id}`); });
