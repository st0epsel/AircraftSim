// RC transmitter (EdgeTX USB joystick) + keyboard input -> normalised ControlFrame.
//
// The browser Gamepad API is polled (no events for axis motion). EdgeTX enumerates
// as a HID gamepad (VID:PID 1209:4F54); in "Classic" mode the channels appear as
// axes in order (AETR default: CH1 ail, CH2 ele, CH3 thr, CH4 rud, CH5.., CH6..).
// Calibration stores min / centre / max per axis, which also removes EdgeTX's
// small centre asymmetry. Everything persists in localStorage. The keys are in keys.js.
import { KeyMap } from "./keys.js";

const STORE_KEY = "aircraftsim.gamepad.v1";

// What a channel or button of the controller can do: [group, name, how to show it to "Detect"].
export const FUNCTIONS = {
  throttle: ["sticks", "Throttle", "Push the throttle all the way up and hold it."],
  yaw: ["sticks", "Yaw", "Move the yaw stick all the way to the right and hold it."],
  pitch: ["sticks", "Pitch", "Pull the pitch stick all the way back (nose up) and hold it."],
  roll: ["sticks", "Roll", "Move the roll stick all the way to the right and hold it."],
  mode: ["switches", "Flight mode", "Flip the switch to stabilised / angle."],
  arm: ["switches", "Arm", "Flip the switch to armed."],
  flaps: ["switches", "Flaps", "Flip the switch to flaps out."],
  brake: ["switches", "Brake", "Flip the switch to brake on."],
  code: ["switches", "Own code flies", "Flip the switch to where your own code flies."],
  transition: ["switches", "Transition", "Flip the switch to wing flight."],
  aux1: ["free", "Free 1", "Move the switch or knob to its upper end."],
  aux2: ["free", "Free 2", "Move the switch or knob to its upper end."],
  aux3: ["free", "Free 3", "Move the switch or knob to its upper end."],
  aux4: ["free", "Free 4", "Move the switch or knob to its upper end."],
  aux5: ["free", "Free 5", "Move the switch or knob to its upper end."],
  aux6: ["free", "Free 6", "Move the switch or knob to its upper end."],
  setup: ["shortcuts", "Control setup", "Flip the switch to its last position, or press the button."],
  start: ["shortcuts", "Start / continue", "Press the button or flip the switch."],
  pause: ["shortcuts", "Pause", "Press the button or flip the switch."],
  reset: ["shortcuts", "Reset", "Press the button or flip the switch."],
  camera: ["shortcuts", "Next camera", "Press the button or flip the switch."],
};
// Functions of keys that work as long as the key is down.
const HOLD = new Set(["throttle_up", "throttle_down", "yaw_left", "yaw_right", "pitch_down", "pitch_up", "roll_left", "roll_right", "brake"]);
const group = (name) => FUNCTIONS[name][0];
const FREE = Object.keys(FUNCTIONS).filter((f) => group(f) === "free");
const SHORTCUTS = Object.keys(FUNCTIONS).filter((f) => group(f) === "shortcuts" && f !== "setup");

function defaultMap() {
  const map = Object.fromEntries(Object.keys(FUNCTIONS).map((f) => [f, { axis: -1, invert: false }])); // -1 = not used
  map.roll.axis = 0;
  map.pitch = { axis: 1, invert: true }; // EdgeTX: stick back = negative channel; our +pitch = pull back
  map.throttle.axis = 2;
  map.yaw.axis = 3;
  return map;
}
const defaultProfile = () => ({
  map: defaultMap(),
  cal: {}, // axis -> {min, center, max}
  deadband: 0.02,
  expo: 0.3,
  source: "auto", // "keyboard": ignore the controller
});

// Typing into a field is not flying. A ticked checkbox may keep the focus: keys still work.
// A list in the top bar that was opened and closed again gives the keys back to the game.
function typing(t, code, playing) {
  if (!t || !t.tagName) return false;
  if (t.tagName === "SELECT" && playing && !t.closest("dialog") && !/^(Arrow|Enter|Escape|Tab|Space)/.test(code)) { t.blur(); return false; }
  return t.tagName === "SELECT" || t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && !["checkbox", "radio"].includes(t.type)
    && (t.type !== "range" || !!t.closest("dialog")));
}

export class Input {
  constructor(keys) {
    this.keys = keys;
    this.profile = this.load();
    this.held = new Map(); // keys that are down -> [the function they work, the combination]
    this.alone = null; // a modifier that was pressed, with nothing else so far
    this.onKey = null; // told about every key press that arrives (keyboard page)
    this.kb = { throttle: 0, mode: 0, arm: 1, flaps: 0, code: 1, transition: 0, trim: 0, roll: 0, pitch: 0, yaw: 0 };
    this.calibrating = null;
    this.learning = null;
    this.capture = null; // the next key goes to this function (keyboard page)
    this.pad = null;
    this.raw = [];
    this.out = null;
    this.active = () => true; // is a flight on the screen, with no window open over it?
    this.onAction = null; // start, pause, reset, camera, setup
    this.onSetup = null; // a switch chooses the control setup: told its position, 0..1
    this.onLost = null; // the controller was unplugged
    this._was = {}; // state of the shortcut switches
    this._before = null; // keyboard state while the controls window is open
    this.keyThrottle = false; // the keys took the throttle over from the transmitter's stick
    // Channels of the control setup in use, where they differ: {function: {axis, invert}}
    this.routes = {};
    this._testers = new Set();
    this._stickAt = 0;
    // First in line (capture): an add-on that takes keys away gets in the way less often.
    addEventListener("keydown", (e) => this.keydown(e), true);
    addEventListener("keyup", (e) => this.keyup(e), true);
    addEventListener("blur", () => this.held.clear());
  }

  load() {
    const def = defaultProfile();
    try {
      const p = JSON.parse(localStorage.getItem(STORE_KEY));
      if (p && p.map) return { ...def, ...p, map: { ...def.map, ...p.map } };
    } catch { /* ignore */ }
    return def;
  }
  save() { try { localStorage.setItem(STORE_KEY, JSON.stringify(this.profile)); } catch { /* ignore */ } }
  // Channels and response as delivered. The calibration belongs to the device and stays.
  resetProfile() { const { cal, source } = this.profile; this.profile = { ...defaultProfile(), cal, source }; this.save(); }

  // ---- which channel does what: a control setup can have its own, for some or all functions
  isOwn(name) { return !!this.routes[name]; }
  route(name) { return this.routes[name] || this.profile.map[name]; }
  setRoutes(routes) { this.routes = routes || {}; this._was = {}; this._at = null; }
  // m: {axis, invert}, for all setups that have no own one
  setRoute(name, m) { this.profile.map[name] = m; this._was = {}; this.save(); }
  // What was kept in this browser per aircraft, before there were control setups. Once only.
  takeOld(aircraft) {
    const own = (this.profile.own || {})[aircraft];
    if (own) { delete this.profile.own[aircraft]; this.save(); }
    return own || null;
  }
  channelName(i) {
    const axes = this.pad ? this.pad.axes.length : 8;
    return i < 0 ? "not used" : i < axes ? `Channel ${i + 1}` : `Button ${i - axes + 1}`;
  }

  // ---- keyboard
  keydown(e) {
    if (e.onCanvas) return; // diagram.js
    const code = KeyMap.code(e), combo = KeyMap.combo(e), modifier = KeyMap.modifier(code);
    if (!e.repeat) this.alone = modifier ? code : null;
    if (this.onKey && combo && !e.repeat) this.onKey(combo);
    if (this.capture) {
      e.preventDefault();
      if (!e.repeat && code && !modifier) this._take(combo); // a modifier waits for the key that follows
      return;
    }
    if (!code || typing(e.target, code, this.active())) return;
    const id = this.keys.find(combo);
    this.held.set(code, [id, combo]);
    if (!id) return; // the browser's own shortcuts keep working
    // A modifier that is part of a combination, too: only on its own, when it is let go.
    if (modifier && this.keys.uses(modifier) && !HOLD.has(id)) return;
    this._press(id, e);
  }
  _take(combo) { const take = this.capture; this.capture = null; take(combo); }
  keyup(e) {
    const code = KeyMap.code(e), modifier = KeyMap.modifier(code), alone = this.alone === code;
    if (alone) this.alone = null;
    if (this.capture) { if (alone) this._take(code); return; }
    const [id] = this.held.get(code) || [];
    this.held.delete(code);
    if (!modifier) return;
    for (const [k, [f, combo]] of this.held) if (f && this.keys.map[f] === combo && combo.split("+").slice(0, -1).includes(modifier)) this.held.delete(k);
    if (alone && id && this.keys.uses(modifier) && !HOLD.has(id)) this._press(id, e);
  }
  _press(id, e) {
    const code = KeyMap.code(e);
    if (this._before && code.startsWith("Arrow")) e.preventDefault(); // trying the keys does not scroll the window
    const act = ["start", "pause", "reset", "camera", "setup"].includes(id);
    if (!this.active() && (!this._before || act)) { // while trying: only what moves the aircraft
      if (this._before && (e.ctrlKey || e.altKey || e.metaKey)) e.preventDefault(); // Ctrl + R must not reload the page
      return;
    }
    e.preventDefault();
    if (e.repeat && !id.startsWith("trim")) return;
    const k = this.kb;
    switch (id) {
      case "mode_manual": k.mode = 0; break;
      case "mode_stable": k.mode = 1; break;
      case "arm": k.arm = k.arm ? 0 : 1; break;
      case "code": k.code = k.code ? 0 : 1; break;
      case "transition": k.transition = k.transition ? 0 : 1; break;
      case "flaps": k.flaps = k.flaps ? 0 : 1; break;
      case "trim_up": k.trim += 0.01; break;
      case "trim_down": k.trim -= 0.01; break;
      default: if (this.onAction && act) this.onAction(id);
    }
  }
  // The keys move the sticks in the controls window and in the editor, too, but what is tried
  // there does not change the flight. who: the page that asks.
  testing(on, who = "window") {
    if (on === this._testers.has(who)) return;
    if (on) this._testers.add(who); else this._testers.delete(who);
    if (on && !this._before) this._before = { kb: { ...this.kb }, keyThrottle: this.keyThrottle };
    else if (!this._testers.size) { this.kb = this._before.kb; this.keyThrottle = this._before.keyThrottle; this._before = null; }
    this.held.clear();
  }
  pressed(id) { for (const [held] of this.held.values()) if (held === id) return true; return false; }
  down(id) { return this.pressed(id) && (this.active() || this._before) ? 1 : 0; }

  findPad() {
    const pads = (navigator.getGamepads ? navigator.getGamepads() : []).filter(Boolean);
    if (!pads.length) return null;
    const edge = pads.find((p) => /1209|4f54|edgetx|radiomaster|opentx/i.test(p.id));
    return edge || pads[0];
  }

  // ---- calibration: record the range of every channel, then take the centre
  startCalibration() { this.calibrating = {}; }
  cancelCalibration() { this.calibrating = null; }
  finishCalibration() {
    if (!this.calibrating) return;
    for (const [i, c] of Object.entries(this.calibrating)) {
      const center = this.raw[i] ?? 0;
      if (c.max - c.min > 0.2) this.profile.cal[i] = { min: c.min, max: c.max, center };
    }
    this.calibrating = null;
    this.save();
  }
  clearCalibration() { this.profile.cal = {}; this.save(); }

  // ---- "Detect": take the channel that the pilot moves. The end it is held at gives the direction.
  // take({axis, invert}): what to do with it, normally the channel for all setups.
  learn(name, done, take = (m) => this.setRoute(name, m)) { this.learning = { name, done, take, from: null, axis: -1, held: 0 }; }
  _learn(dt) {
    const l = this.learning;
    if (!l.from || l.from.length !== this.raw.length) { l.from = [...this.raw]; return; }
    const moved = this.raw.map((v, i) => Math.abs(v - l.from[i]));
    const i = moved.indexOf(Math.max(...moved));
    const there = moved[i] > 0.5 && Math.abs(this.raw[i]) > 0.5;
    l.held = there && i === l.axis ? l.held + dt : 0;
    l.axis = i;
    const button = i >= this.pad.axes.length;
    if (!there || (!button && l.held < 0.15)) return;
    this.learning = null;
    l.take({ axis: i, invert: !button && this.raw[i] < 0 });
    l.done(i);
  }

  norm(axis, centered = true) {
    const r = this.raw[axis] ?? 0;
    const c = this.profile.cal[axis];
    if (!c) return centered ? r : (r + 1) / 2;
    if (!centered) return Math.min(1, Math.max(0, (r - c.min) / (c.max - c.min)));
    const v = r >= c.center ? (r - c.center) / Math.max(1e-6, c.max - c.center)
                            : (r - c.center) / Math.max(1e-6, c.center - c.min);
    return Math.min(1, Math.max(-1, v));
  }

  shape(x) {
    const db = this.profile.deadband, e = this.profile.expo;
    const s = Math.sign(x), a = Math.abs(x);
    const y = a < db ? 0 : (a - db) / (1 - db);
    return s * ((1 - e) * y + e * y * y * y);
  }

  // Value of a function: throttle 0..1, everything else -1..1; null = no channel.
  fn(name, m = this.route(name)) {
    if (!m || m.axis < 0 || m.axis >= this.raw.length) return null;
    if (name === "throttle") {
      const t = this.norm(m.axis, false);
      return m.invert ? 1 - t : t;
    }
    // A switch rests at one end, so its "centre" says nothing: use the ends only.
    const v = group(name) === "sticks" ? this.norm(m.axis, true) : 2 * this.norm(m.axis, false) - 1;
    return m.invert ? -v : v;
  }
  isOn(name, m) { const v = this.fn(name, m); return v === null ? null : v > (name === "mode" ? -0.33 : 0.33); }

  // With a transmitter, the throttle keys take over from where its stick is. The stick gets
  // the throttle back as soon as it is moved.
  throttle(stick, dt) {
    const k = this.kb, dir = this.down("throttle_up") - this.down("throttle_down");
    if (stick !== null) {
      if (dir) {
        if (!this.keyThrottle) k.throttle = stick;
        this.keyThrottle = true;
        this._stickAt = stick;
      } else if (this.keyThrottle && Math.abs(stick - this._stickAt) > 0.05) this.keyThrottle = false;
      if (!this.keyThrottle) return (k.throttle = stick);
    }
    k.throttle = Math.min(1, Math.max(0, k.throttle + (dir * dt) / this.keys.feel.throttle));
    return k.throttle;
  }

  // ---- poll once per animation frame
  poll(dt) {
    const pad = this.profile.source === "keyboard" ? null : this.findPad();
    const lost = this.pad && !pad && this.profile.source !== "keyboard";
    this.pad = pad;
    this.raw = pad ? Array.from(pad.axes) : [];
    // Buttons appended as extra "axes" (-1 / +1) so they can be mapped like switches.
    if (pad) pad.buttons.forEach((b) => this.raw.push(b.pressed ? 1 : -1));
    if (lost && this.onLost) this.onLost();
    if (this.calibrating) {
      this.raw.forEach((v, i) => {
        const c = (this.calibrating[i] ||= { min: v, max: v });
        c.min = Math.min(c.min, v); c.max = Math.max(c.max, v);
      });
    }
    if (this.learning && pad) this._learn(dt);

    const k = this.kb, { travel, stick } = this.keys.feel, rate = (travel / stick) * dt;
    for (const [axis, plus, minus] of [["roll", "roll_right", "roll_left"], ["pitch", "pitch_up", "pitch_down"], ["yaw", "yaw_right", "yaw_left"]]) {
      const target = travel * (this.down(plus) - this.down(minus));
      k[axis] += Math.max(-rate, Math.min(rate, target - k[axis]));
    }
    const throttle = this.throttle(pad ? this.fn("throttle") : null, dt);
    const knob = (name, key) => { const v = this.fn(name); return v === null ? key : (v + 1) / 2; }; // 0..1, also in between
    const sw = (name, key) => (this.isOn(name) ?? key) ? 1 : 0; // without a switch the key decides
    this.out = {
      sticks: [...["roll", "pitch", "yaw"].map((a) => (pad ? this.shape(this.fn(a) ?? 0) : k[a])), throttle],
      mode: sw("mode", k.mode),
      trim: [0, k.trim, 0],
      aux: [Math.max(sw("brake", 0), this.down("brake")), sw("flaps", k.flaps), sw("arm", k.arm), knob("transition", k.transition), ...FREE.map((f) => this.fn(f) ?? 0)],
      code: !!sw("code", k.code),
    };
    // Shortcut switches act when they are switched on, not when they are found switched on.
    for (const id of SHORTCUTS) {
      const on = this.isOn(id);
      if (on && this._was[id] === false && this.active() && this.onAction) this.onAction(id);
      this._was[id] = on;
    }
    this._choose();
    return this.out;
  }

  // A button takes the next control setup. Every position of a switch stands for one of them.
  _choose() {
    const m = this.profile.map.setup, v = this.fn("setup", m);
    if (v === null) { this._at = null; return; }
    const at = Math.round(v * 20), button = !!this.pad && m.axis >= this.pad.axes.length;
    if (this._at === null || this._at === undefined) this._at = at; // as it was found
    if (at === this._at || !this.active()) return;
    // A switch passes its middle quickly: wait until it rests.
    if (at !== this._next) { this._next = at; this._since = performance.now(); return; }
    if (!button && performance.now() - this._since < 120) return;
    this._at = at;
    if (button) { if (v > 0 && this.onAction) this.onAction("setup"); } else if (this.onSetup) this.onSetup((v + 1) / 2);
  }

  label() {
    if (this.pad) return this.pad.id.slice(0, 28);
    return "keyboard";
  }
}
