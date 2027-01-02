// Viewer entry point: wires the WebSocket link, input, trajectory store and views.
import { Link } from "./ws.js";
import { KeyMap } from "./keys.js";
import { Input } from "./gamepad.js";
import { ControlsWindow } from "./controls.js";
import { StartWindow } from "./start.js";
import { Settings, bindSelect, buildChoices } from "./settings.js";
import { Menu, spawnName } from "./menu.js";
import { Ghosts, ResultWindow, buildGhostPage, formatTime, startOf } from "./race.js";
import { ClassicHud, drawSticks } from "./hud/classic.js";
import { FpvHud } from "./hud/fpv.js";
import { LightHud } from "./hud/light.js";
import { LiveView } from "./views/live.js";
import { Analyze } from "./analyze.js";
import { Editor } from "./editor/editor.js";
import { Controllers } from "./controllers.js";
import { Board } from "./board.js";
import { CodeWatch, SetupsPanel } from "./setups.js";
import { api } from "./api.js";

const $ = (id) => document.getElementById(id);
const link = new Link();
const keys = new KeyMap();
const input = new Input(keys);
const live = new LiveView($("live-canvas"));
live.said = (text) => { $("land-note").textContent = text; $("land-source").textContent = live.world.land ? live.world.land.info.sources.join(" · ") : ""; };
const analyze = new Analyze();
const settings = new Settings();
const classic = new ClassicHud($("hud-classic"));
const fpv = { fpv: new FpvHud($("hud-fpv")), light: new LightHud($("hud-fpv")) }; // full-screen displays
const menu = new Menu({
  aircraft: (name) => selectVehicle(name),
  world: (name) => { awaited = name; link.send({ type: "world", name }); },
  spawn: (name) => { $("spawn").value = name; menu.setSpawn(name); doReset(); },
  fly: () => toStart(),
  settings: () => openWindow("settings"),
  controls: () => openWindow("controls"),
  ghosts: () => ghosts.refresh(), // new runs may have been stored
  analyze: () => openAnalyze(),
  edit: (name, step) => openEditor(name, step),
  controllers: () => openControllers(hello && hello.current),
  refresh: () => link.send({ type: "hangar" }),
  closed: () => { $("closed").classList.remove("hidden"); link.on("open", () => location.reload()); }, // started again
});
const editor = new Editor(input, {
  controls: () => openWindow("controls"),
  close: (name, changed) => { leaveEditor(name, changed); menu.show("aircraft"); },
  fly: async (name) => {
    try { menu.list = (await api("/hangar")).aircraft; } catch { /* only the picture on the card */ }
    setTab("home"); menu.show("start"); selectVehicle(name); toStart();
  },
  controllers: (name, setup) => openControllers(name, setup, () => openEditor(name, "controls", setup)),
  taken: (name) => takeOldRoutes(name),
});
// The values for hovering, with step responses: a page of its own.
let designerBack = null;
const designer = new Controllers({
  close: () => { if (designerBack) designerBack(); else { setTab("home"); menu.show("aircraft"); } },
  fly: (name) => { setTab("home"); menu.show("start"); if (hello.current !== name) selectVehicle(name); toStart(); },
  changed: () => link.send({ type: "hangar" }),
});
async function openControllers(name, setup = null, back = null) {
  designerBack = back;
  const able = hello ? hello.vehicles.filter((v) => v.hovers) : [];
  try {
    setTab("controllers");
    await designer.open(able, able.some((v) => v.name === name) ? name : (able[0] || {}).name, setup);
  } catch (e) { setTab("home"); menu.message(e.message); }
}
// ---- control setups: the one that flies is chosen in the bar at the top
let flown = { aircraft: null, setups: [], setup: "" };
const active = () => flown.setups.find((s) => s.id === flown.setup) || null;
const constants = new SetupsPanel($("constants"), input, { small: true, on: { close: () => dock(false) } });
function dock(on) {
  $("tab-live").classList.toggle("tuning", on);
  if (on && flown.aircraft) constants.open(flown.aircraft, flown.setup);
}
const docked = () => $("tab-live").classList.contains("tuning");
$("btn-constants").addEventListener("click", (e) => { e.target.blur(); dock(!docked()); });
$("sel-setup").addEventListener("change", (e) => { flySetup(e.target.value); e.target.blur(); });
function flySetup(id) { if (id !== flown.setup) link.send({ type: "setup", id }); }
function showSetups(m) {
  const before = `${flown.aircraft} ${flown.setup}`;
  flown = { aircraft: m.aircraft || (hello && hello.current), setups: m.setups || [], setup: m.setup || "" };
  const now = active(), sel = $("sel-setup");
  ghosts.code = now && ["code", "diagram"].includes(now.kind) ? now.controller : null; // its runs are ranked separately
  sel.replaceChildren(...flown.setups.map((s) => new Option(s.title, s.id)));
  sel.value = flown.setup;
  $("lbl-setup").classList.toggle("hidden", !flown.setups.length);
  $("btn-constants").classList.toggle("hidden", !flown.setups.length);
  menu.setSetup(now);
  board.show({ ...m, aircraft: flown.aircraft, setup: flown.setup });
  if (docked() && before !== `${flown.aircraft} ${flown.setup}`) { if (flown.setups.length) dock(true); else dock(false); }
}
// Channels per aircraft were kept in this browser before they belonged to the setups.
async function takeOldRoutes(name) {
  const channels = input.takeOld(name);
  if (!channels) return;
  try {
    const { setups } = await api(`/setups/${encodeURIComponent(name)}`);
    for (const s of setups) if (!Object.keys(s.channels).length) await api(`/setups/${encodeURIComponent(name)}/${s.id}`, { method: "PUT", json: { channels } });
  } catch (e) { console.warn("channels not taken over", e); }
}
// Whose channels count: of the setup on the screen, or of the one that flies.
let routed = null;
function routes() {
  const s = tab === "editor" && editor.isOpen ? editor.setup() : active(), r = (s && s.channels) || null;
  if (r !== routed) { routed = r; input.setRoutes(r); }
}
const ghosts = new Ghosts(live.ghosts);
const results = new ResultWindow({ again: () => flyAgain(), reset: () => restart(), menu: () => goHome() });
const controls = new ControlsWindow(input);
controls.title = () => (active() || { title: "" }).title;
const watch = new CodeWatch();
const board = new Board($("tab-live"), { recording: () => $("chk-record").checked });
$("menu-setups").addEventListener("click", (e) => { e.currentTarget.blur(); if (hello && hello.current) openSetups(hello.current); });
const startWindow = new StartWindow({
  start: () => go(), reset: () => restart(), menu: () => goHome(),
  controls: () => openWindow("controls"), settings: () => openWindow("settings"),
});

// "menu": start screen, the sim is on HOLD at the start position. "ready": game screen, still on
// HOLD, waiting for the start key or the throttle gesture. "countdown": 3 s. "flying": controls
// are sent, the sim runs. "paused": frozen in flight; goes on through the countdown. "over": some
// seconds after a crash or the finish everything stands still until the reset.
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

// ---------------------------------------------------------------- aircraft editor
async function openEditor(name, step, setup) {
  try {
    setTab("editor"); // the 3D view needs its size
    await editor.open(name, step, setup);
  } catch (e) { setTab("home"); menu.message(e.message); }
}
function leaveEditor(name, changed) {
  setTab("home");
  // An aircraft that is loaded has to be built again. Otherwise only the menus are out of date.
  if (changed && hello && hello.current === name) selectVehicle(name);
  else link.send({ type: "hangar" });
}
let awaited = null; // the map that was asked for and isn't there yet

// ---------------------------------------------------------------- loading screens
// At the program's start: until the start window has its pictures. An aircraft that is still
// being compiled doesn't hold it up.
const splash = { since: performance.now(), on: true };
function lift() {
  const waited = performance.now() - splash.since;
  if (splash.on && !hello && waited > 4000) $("splash").querySelector("small").textContent = "Reading the aircraft. The first time takes a little longer…";
  if (!splash.on || !hello || (hello.live && !menu.pictured() && waited < 20000)) return;
  splash.on = false;
  $("splash").classList.add("gone");
  setTimeout(() => $("splash").remove(), 600);
}
// Before a flight: until aircraft and landscape are there and were drawn a few times, so that the
// flight doesn't begin with a jerk.
let boarding = 0; // pictures still to be drawn, 0: no flight is waiting
const missing = () => [
  ...(!hello || !hello.info || menu.loading ? [`Aircraft: ${(menu.shown || {}).title || "…"}`] : []),
  ...(awaited || !live.world.ready ? [`Landscape: ${awaited ? ((hello.worlds || []).find((w) => w.name === awaited) || { title: awaited }).title : hello.world.title}`] : []),
];
function showBoard(text = "") {
  const first = $("boarding").classList.contains("hidden");
  $("boarding").classList.remove("hidden");
  $("boarding").classList.toggle("failed", !!text);
  $("boarding-title").textContent = text ? "This aircraft can't be loaded" : "Getting ready to fly";
  $("boarding-what").textContent = text || missing().join(" · ") || "Nearly there…";
  if (first) $("boarding-back").focus();
}
function leaveBoard() { boarding = 0; $("boarding").classList.add("hidden"); }
function checkBoard() {
  if (!boarding) return;
  live.world.begin();
  if (missing().length) { boarding = 4; showBoard(); } else if (--boarding === 0) { leaveBoard(); toStart(true); }
}
$("boarding-back").addEventListener("click", () => goHome());
$("boarding").addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Escape") goHome(); });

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
  $("btn-pause").disabled = p === "ready" || p === "over";
  if (p !== "over") results.hide();
  const focus = document.activeElement; // the keys belong to the game
  if (p !== "menu" && focus && focus !== document.body && !focus.closest("dialog, #tune-dock")) focus.blur();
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
  leaveBoard();
  setPhase("menu");
  menu.show("start");
  setTab("home");
  park();
}
// To the start position, as soon as everything is loaded. The countdown waits for the pilot.
function toStart(loaded = false) {
  if (!hello) return;
  if (!loaded && (missing().length || boarding)) { boarding = 4; showBoard(); return; }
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
let loading = null; // the aircraft that was asked for; the server knows it, too
function showLoading(name) {
  loading = name;
  menu.setLoading(name && (hello.vehicles.find((x) => x.name === name) || menu.list.find((x) => x.name === name) || { name, title: name }));
}
function selectVehicle(name) {
  showLoading(name);
  toast(`loading ${name} (first time compiles, a few seconds)…`);
  link.send({ type: "vehicle", name, spawn: $("spawn").value });
}

// ---------------------------------------------------------------- settings
bindSelect(settings, "hud", $("sel-hud"));
bindSelect(settings, "camera", $("sel-camera"));
buildChoices(settings, "hud", $("set-hud"));
buildChoices(settings, "camera", $("set-camera"));
buildChoices(settings, "battery", $("set-battery"));
function sendBattery() { link.send({ type: "battery", endless: settings.battery === "endless" }); }
let sentBattery = settings.battery;
settings.on(() => { if (settings.battery !== sentBattery) { sentBattery = settings.battery; sendBattery(); } });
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
function ghostStart(f) {
  if (f.race && f.race.clock === null) return Infinity;
  if (!f.race) clockStart = 0;
  else if (!f.race.result) clockStart = f.t - f.race.clock;
  return clockStart;
}

function toast(msg) {
  const el = $("live-msg");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.add("hidden"), 2500);
}

// ---------------------------------------------------------------- link
link.on("open", () => { loading = awaited = null; $("st-ws").textContent = "connected"; $("st-ws").className = "pill good"; });
link.on("close", () => { $("st-ws").textContent = "offline"; $("st-ws").className = "pill bad"; });
link.on("loading", (m) => { if (hello) showLoading(m.name); }); // perhaps chosen in another window
link.on("hello", (m) => {
  hello = m;
  updateSpawns(m.info, m.spawn);
  const arrived = loading !== null && m.current === loading;
  if (m.loading) { if (m.loading !== menu.loading) showLoading(m.loading); } else if (!loading || arrived || m.failed === loading) showLoading(null);
  if (m.failed) { toast(`${m.failed} can't be loaded: ${m.reason}`); menu.message(`${m.failed} can't be loaded: ${m.reason}`); if (boarding) { boarding = 0; showBoard(`${m.failed}: ${m.reason}`); } }
  if (!!m.endless !== (settings.battery === "endless")) sendBattery();
  $("chk-record").checked = !!m.recording;
  analyze.worlds = m.worlds || [];
  if (m.info) live.setVehicle(m.info.visual);
  else if (!m.live) { // recorded logs only
    $("tabs").classList.add("hidden");
    $("an-back").classList.add("hidden");
    openAnalyze();
  }
  if (m.world) {
    if (awaited === m.world.name) awaited = null;
    const world = `${m.world.name} ${m.world.revision}`; // a map whose file was edited is another one
    if (shownWorld !== world) live.setWorld(m.world);
    shownWorld = world;
    menu.update(m, $("spawn").value);
    $("ghosts-world").textContent = m.world.title;
    showSetups({ aircraft: m.current, setups: m.setups, setup: m.setup, displays: m.displays, board: m.board });
    if (m.current) takeOldRoutes(m.current);
    if (m.info) ghosts.refresh(m.world.name, m.current, $("spawn").value);
    if (phase === "menu") analyze.card(m.world);
  }
  resetDisplays();
});
link.on("setups", (m) => { if (hello && m.aircraft === hello.current) showSetups(m); });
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
  const end = f.end || null, over = !!end && end.over;
  if (over && phase === "flying") { setPhase("over"); results.show(f.race, f.crash); }
  else if (!over && phase === "over") setPhase("flying"); // a reset
  const onGround = !!(f.contact && f.contact.on_ground);
  $("st-ground").classList.toggle("hidden", !onGround);
  $("tab-live").classList.toggle("crashed", !!f.crash); // a spectator sees no instruments
  const race = f.race || null, result = race && race.result;
  $("end-banner").classList.toggle("hidden", !end || over);
  if (end && !over) {
    $("end-banner").classList.toggle("good", !f.crash && result.ok);
    $("end-title").textContent = f.crash ? "CRASH" : result.ok ? "FINISH" : "RUN FAILED";
    $("end-msg").textContent = f.crash ? f.crash.msg.replace(/^CRASH:\s*/, "") : result.ok ? formatTime(result.time) : result.problems[0];
    $("end-note").textContent = `the flight ends in ${Math.ceil(end.left)} s · ${keys.name("reset")} = reset`;
  }
  $("st-gates").textContent = raceText(race);
  $("st-gates").className = `pill race${!race ? " hidden" : race.valid ? "" : " bad"}`;
  watch.update(f);
  board.update(f);
  live.setRace(race);
  live.ghostStart = ghostStart(f);
  live.update(f);
});
function raceText(race) {
  if (!race) return "";
  if (race.clock === null) return "practice: fly through the start gate";
  const n = race.splits.length, total = courseGates().length - 1;
  const lap = race.laps ? ` · lap ${race.lap}/${race.laps}` : "", gate = race.laps ? race.gate : n;
  return `${formatTime(race.clock)}${lap}${gate === null ? "" : ` · gate ${gate}/${total}`}${race.standing ? "" : " · practice"}`;
}
link.on("event", (m) => {
  // A crash and the finish have the banner.
  if (m.kind === "run") ghosts.stale = true;
  else if (m.kind !== "crash") toast(m.kind === "gate" ? `${m.ok === false ? "✗" : "✓"} ${m.msg}` : m.msg);
  if (m.kind === "gate" && m.ok !== false) live.flashGate(m.gate);
  if (m.log_name && tab === "analyze") analyze.refresh();
  if (m.log_name && tab === "home" && hello) analyze.card(hello.world);
});

// ---------------------------------------------------------------- header controls
$("btn-reset").addEventListener("click", (e) => { e.target.blur(); restart(); });
$("spawn").addEventListener("change", (e) => { menu.setSpawn(e.target.value); e.target.blur(); restart(); });
$("btn-pause").addEventListener("click", (e) => { e.target.blur(); if (phase === "paused") go(); else pause(); });
$("chk-record").addEventListener("change", (e) => link.send({ type: "record", value: e.target.checked }));
function doReset() {
  link.send({ type: "reset", spawn: $("spawn").value });
  live.clearTrail(); resetDisplays(); watch.clear(); board.clear();
  if (ghosts.stale || ghosts.start !== startOf($("spawn").value)) ghosts.refresh(undefined, undefined, $("spawn").value);
}
function resetDisplays() { for (const d of Object.values(fpv)) d.reset(); } // greatest height, start point
const timedStart = () => ["gate", "floor"].includes($("spawn").value);
// A race goes back to its start and waits there. Any other flight starts again at once.
function restart() {
  if ((phase !== "flying" && phase !== "over") || timedStart()) return toStart();
  if (phase === "over") setPhase("flying");
  doReset();
}
// After a flight: the next one, from the start position and with the countdown.
function flyAgain() { toStart(); go(); }
input.active = () => phase !== "menu" && !windowOpen();
input.onAction = (id) => {
  if (id === "start") { if (tab === "live") { if (phase === "over") flyAgain(); else go(); } }
  else if (id === "pause") pause();
  else if (id === "reset") restart();
  else if (id === "camera") settings.next("camera");
  else if (id === "setup" && flown.setups.length > 1) flySetup(flown.setups[(flown.setups.findIndex((s) => s.id === flown.setup) + 1) % flown.setups.length].id);
};
input.onSetup = (at) => { const n = flown.setups.length; if (n) flySetup(flown.setups[Math.round(at * (n - 1))].id); };
input.onLost = () => { if (phase === "flying") { pause(); toast("The controller was disconnected"); } };
keys.on(() => { // the keys named on the screen
  document.querySelectorAll("[data-key]").forEach((e) => { e.textContent = keys.name(e.dataset.key); });
  $("btn-reset").title = `Reset (${keys.name("reset")})`;
  $("btn-pause").title = `Pause (${keys.name("pause")})`;
  $("lbl-camera").title = `Camera (${keys.name("camera")})`;
});

// ---------------------------------------------------------------- HUD
function updateHUD(c) {
  const f = live.shown();
  // Mode the flight controller actually uses (a vehicle may lock it), else the switch.
  const mode = f.controls && f.controls.mode !== undefined && !f.hold ? f.controls.mode : c.mode;
  const { hovers, glides } = (hello && hello.info) || {}, setup = active(), wing = f.extra && f.extra.wing_share;
  const how = hovers ? (mode > 0.5 ? "Angle" : "Acro") : mode > 0.5 ? "Stabilised" : "Manual";
  const own = f.code && f.code.state === "on", phaseName = !(hovers && glides) || wing === undefined ? "" : wing > 0.9 ? " · Wing" : wing < 0.1 ? " · Hover" : ` · ${Math.round(100 * wing)} % wing`;
  const modeName = (own ? setup ? setup.title : "Code" : setup && setup.kind === "direct" ? "Direct" : how) + phaseName;
  const armed = c.aux[2] >= 0.5;
  if (settings.hud !== "classic") {
    const g = f.race && f.race.next !== null ? courseGates()[f.race.next] : null;
    fpv[settings.hud].draw({
      f, armed, waiting: phase !== "flying" && phase !== "over", mode: modeName, throttle: c.sticks[3], camera: settings.label("camera"),
      title: hello && hello.info ? hello.info.title.replace(/\s*[(,].*$/, "") : "",
      world: hello && hello.world, next: f.race ? f.race.next : null, passed: f.race ? f.race.passed : [], trim: c.trim[1],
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
const covered = () => document.querySelector("#map-page:not(.hidden), #diagram:not(.hidden), #closed:not(.hidden)"); // a page of its own on top
function loop(now) {
  requestAnimationFrame(loop);
  // Only a flight needs more than 60 pictures a second: spares the graphics card on fast screens.
  if (now - tPrev < 13 && tab !== "live") return;
  const dt = Math.min(0.1, (now - tPrev) / 1000);
  tPrev = now;
  routes(); lift(); checkBoard();
  const c = input.poll(dt);
  if (phase === "flying") link.send({ type: "controls", ...c, seq: seq++ });
  $("st-input").textContent = input.label();
  $("st-input").className = input.pad ? "pill good" : "pill";
  if (covered()) { /* nothing below it can be seen */ }
  else if (tab === "live") { live.render(dt, now); if (lastFrame) updateHUD(c); }
  else if (tab === "home") { if (hello) { live.render(dt, now); analyze.mini.render(); } }
  else if (tab === "analyze") analyze.render(dt);
  else if (tab === "editor") editor.frame(dt, c);
  if (phase === "ready" || phase === "paused") { if (tab === "live" && !windowOpen()) startWindow.update(c.sticks[3]); }
  else if (phase === "over" && tab === "live" && !windowOpen()) results.update(c.sticks[3]);
  if (controls.isOpen) controls.update(c);
}
setPhase("menu");
window.aircraftsim = { editor, designer, link, input, live, analyze, settings, keys, controls, menu, constants, fpv, ghosts, results, phase: () => phase }; // for the console
requestAnimationFrame(loop);
addEventListener("gamepadconnected", (e) => { toast(`Controller: ${e.gamepad.id}`); });
