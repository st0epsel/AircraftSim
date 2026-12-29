// Which key does what, and how fast the keys move the sticks. Kept in the browser.
// Keys are stored by their place on the keyboard (KeyboardEvent.code) and shown with the letter
// of the pilot's layout. A combination is the held modifiers and the key: "Ctrl+Shift+KeyR".
const STORE_KEY = "aircraftsim.keys.v1";

// id: [group, name, default key]. Mode 2: left stick = throttle and yaw, right stick = pitch and roll.
export const ACTIONS = {
  throttle_up: ["left", "Throttle up", "KeyW"],
  throttle_down: ["left", "Throttle down", "KeyS"],
  yaw_left: ["left", "Yaw left", "KeyA"],
  yaw_right: ["left", "Yaw right", "KeyD"],
  pitch_down: ["right", "Nose down", "ArrowUp"],
  pitch_up: ["right", "Nose up", "ArrowDown"],
  roll_left: ["right", "Roll left", "ArrowLeft"],
  roll_right: ["right", "Roll right", "ArrowRight"],
  start: ["game", "Start / continue", "Enter"],
  pause: ["game", "Pause", "Escape"],
  reset: ["game", "Reset (back to the start)", "Ctrl+KeyR"],
  camera: ["game", "Next camera", "KeyC"],
  mode_manual: ["aircraft", "Manual / Acro", "Digit1"],
  mode_stable: ["aircraft", "Stabilised / Angle", "Digit2"],
  trim_up: ["aircraft", "Trim nose up", "KeyT"],
  trim_down: ["aircraft", "Trim nose down", "KeyG"],
  flaps: ["aircraft", "Flaps", "KeyF"],
  brake: ["aircraft", "Brake (hold)", "KeyB"],
  arm: ["aircraft", "Arm / disarm", "KeyX"],
  code: ["aircraft", "Own code on / off", "KeyO"],
  transition: ["aircraft", "Hover / wing flight", "KeyV"],
  setup: ["aircraft", "Next control setup", "KeyN"],
};
// The flying keys were the other way round at first (arrows = left stick). A map that still has
// all of them gets the new ones; a map the pilot changed stays as it is.
const FIRST = {
  throttle_up: "ArrowUp", throttle_down: "ArrowDown", yaw_left: "ArrowLeft", yaw_right: "ArrowRight",
  pitch_down: "KeyW", pitch_up: "KeyS", roll_left: "KeyA", roll_right: "KeyD",
};
// Slider settings: [default, min, max, step].
export const FEEL = {
  travel: [1, 0.2, 1, 0.05], // stick deflection of a held key
  stick: [0.35, 0.1, 1.5, 0.05], // s from the centre to full deflection
  throttle: [1.7, 0.5, 5, 0.1], // s from zero to full throttle
};
const NAMES = {
  ArrowUp: "↑", ArrowDown: "↓", ArrowLeft: "←", ArrowRight: "→", Escape: "Esc", Delete: "Del", Insert: "Ins",
  ShiftLeft: "Shift left", ShiftRight: "Shift right", ControlLeft: "Ctrl left", ControlRight: "Ctrl right",
  AltLeft: "Alt", AltRight: "Alt Gr", CapsLock: "Caps Lock", PageUp: "Page ↑", PageDown: "Page ↓",
};

const MODIFIERS = { Ctrl: "ctrlKey", Shift: "shiftKey", Alt: "altKey", Meta: "metaKey" };
const HELD = { Control: "Ctrl", Shift: "Shift", Alt: "Alt", Meta: "Meta" };
// Browsers keep these for themselves; a page never sees them.
const RESERVED = /^(Ctrl|Meta)\+(Shift\+)?Key[WTN]$/;

export class KeyMap {
  constructor() {
    this.listeners = [];
    this.layout = null;
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch { /* ignore */ }
    const map = { ...(saved.map || {}) };
    if (!saved.sticks && Object.entries(FIRST).every(([id, code]) => map[id] === code)) for (const id of Object.keys(FIRST)) delete map[id];
    if (map.reset === null) delete map.reset; // a flight ends with a reset: it gets its key back if that is free
    if ((saved.sticks || 0) < 3 && map.reset === "KeyR") delete map.reset; // the default was R at first
    this._fill(map, saved.feel || {});
    // Chrome and Edge know the letters of the keyboard layout (Z and Y are swapped on QWERTZ).
    const kb = navigator.keyboard;
    if (kb && kb.getLayoutMap) kb.getLayoutMap().then((m) => { this.layout = m; this._tell(); }).catch(() => {});
  }
  _fill(map, feel) {
    this.map = {};
    for (const id of Object.keys(ACTIONS)) if (map[id] === null || typeof map[id] === "string") this.map[id] = map[id];
    for (const [id, [, , code]] of Object.entries(ACTIONS)) { // new functions, unless the key is taken
      if (!(id in this.map)) this.map[id] = this.action(code) ? null : code;
    }
    this.feel = {};
    for (const [k, [def, lo, hi]] of Object.entries(FEEL)) this.feel[k] = feel[k] >= lo && feel[k] <= hi ? feel[k] : def;
  }
  _tell() { this.listeners.forEach((fn) => fn(this)); }
  _save() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify({ sticks: 3, map: this.map, feel: this.feel })); } catch { /* ignore */ }
    this._tell();
  }
  on(fn) { this.listeners.push(fn); fn(this); }

  // The place of a pressed key. Some programs and add-ons send letters without it: take the letter.
  static code(e) {
    if (e.code && e.code !== "Unidentified") return e.code;
    const k = e.key || "";
    if (/^[a-z]$/i.test(k)) return `Key${k.toUpperCase()}`;
    if (/^[0-9]$/.test(k)) return `Digit${k}`;
    return /^(Arrow(Up|Down|Left|Right)|Enter|Escape|Tab|Backspace|Delete|Insert|Home|End|Page(Up|Down)|F\d+)$/.test(k) ? k : k === " " ? "Space" : null;
  }

  // "Ctrl", "Shift", ... if the key is a modifier, else null.
  static modifier(code) { const m = /^(Control|Shift|Alt|Meta)(Left|Right)$/.exec(code || ""); return m && HELD[m[1]]; }
  // The pressed key with the modifiers that are held. A modifier by itself is a key like others.
  static combo(e) {
    const code = KeyMap.code(e);
    if (!code || KeyMap.modifier(code)) return code;
    const gr = !!e.getModifierState && e.getModifierState("AltGraph"); // Windows sends Ctrl + Alt with it
    const mods = Object.keys(MODIFIERS).filter((m) => e[MODIFIERS[m]] && !(gr && (m === "Ctrl" || m === "Alt")));
    return [...mods, code].join("+");
  }
  static reserved(combo) { return RESERVED.test(combo); }
  // Is this modifier part of an assigned combination?
  uses(modifier) { return Object.values(this.map).some((c) => c && c.split("+").slice(0, -1).includes(modifier)); }

  action(code) { return Object.keys(this.map).find((id) => this.map[id] === code) || null; }
  // The number pad's Enter works like Enter, unless it has a function of its own. Shift makes no
  // difference to a key, unless the combination has a function of its own.
  find(combo) {
    const plain = combo.replace(/^Shift\+/, "");
    return this.action(combo) || this.action(plain) || (plain === "NumpadEnter" ? this.action("Enter") : null);
  }
  // Give a key to a function. Returns the function that had it and has no key now.
  assign(id, code) {
    const before = this.action(code);
    if (before === id) return null;
    if (before) this.map[before] = null;
    this.map[id] = code;
    this._save();
    return before;
  }
  setFeel(key, value) { this.feel[key] = value; this._save(); }
  reset() { this._fill({}, {}); this._save(); }

  name(id) { return this.map[id] ? this.label(this.map[id]) : "–"; }
  label(combo) {
    const keys = combo.split("+"), code = keys.pop();
    return [...keys, this._label(code)].join(" + ");
  }
  _label(code) {
    if (NAMES[code]) return NAMES[code];
    const letter = this.layout && this.layout.get(code);
    if (letter && letter.trim()) return letter.length === 1 ? letter.toUpperCase() : letter;
    return code.replace(/^(Key|Digit)/, "").replace(/^Numpad/, "Num ");
  }
}
