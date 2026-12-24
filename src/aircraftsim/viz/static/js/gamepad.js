// RC transmitter (EdgeTX USB joystick) + keyboard input -> normalised ControlFrame.
//
// The browser Gamepad API is polled (no events for axis motion). EdgeTX enumerates
// as a HID gamepad (VID:PID 1209:4F54); in "Classic" mode the channels appear as
// axes in order (AETR default: CH1 ail, CH2 ele, CH3 thr, CH4 rud, CH5.., CH6..).
// Calibration stores min / centre / max per axis, which also removes EdgeTX's
// small centre asymmetry. Everything persists in localStorage.

const STORE_KEY = "aircraftsim.gamepad.v1";

export const FUNCTIONS = ["roll", "pitch", "yaw", "throttle", "mode", "arm", "brake", "flaps", "reset"];
const SWITCH_FUNCS = new Set(["mode", "arm", "brake", "flaps", "reset"]);

function defaultProfile() {
  return {
    map: {
      roll: { axis: 0, invert: false },
      pitch: { axis: 1, invert: true },   // EdgeTX: stick back = negative channel; our +pitch = pull back
      throttle: { axis: 2, invert: false },
      yaw: { axis: 3, invert: false },
      arm: { axis: -1, invert: false },    // -1 = not mapped (always armed)
      mode: { axis: -1, invert: false },
      brake: { axis: -1, invert: false },
      flaps: { axis: -1, invert: false },
      reset: { axis: -1, invert: false },
    },
    cal: {},            // axis -> {min, center, max}
    deadband: 0.02,
    expo: 0.3,
  };
}

export class Input {
  constructor() {
    this.profile = this.load();
    this.source = "auto";
    this.keys = new Set();
    this.kb = { throttle: 0, mode: 0, arm: 1, flaps: 0, trim: 0, roll: 0, pitch: 0, yaw: 0 };
    this.calibrating = null;
    this.pad = null;
    this.raw = [];
    this.out = null;
    this.onReset = null;
    this.onKey = null;
    this._resetLatch = false;
    addEventListener("keydown", (e) => this.keydown(e));
    addEventListener("keyup", (e) => this.keys.delete(e.code));
    addEventListener("blur", () => this.keys.clear());
  }

  load() {
    try {
      const p = JSON.parse(localStorage.getItem(STORE_KEY));
      if (p && p.map) return { ...defaultProfile(), ...p, map: { ...defaultProfile().map, ...p.map } };
    } catch { /* ignore */ }
    return defaultProfile();
  }
  save() { localStorage.setItem(STORE_KEY, JSON.stringify(this.profile)); }
  resetProfile() { this.profile = defaultProfile(); this.save(); }

  keydown(e) {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
    this.keys.add(e.code);
    const k = this.kb;
    switch (e.code) {
      case "Digit1": k.mode = 0; break;
      case "Digit2": k.mode = 1; break;
      case "KeyX": k.arm = k.arm ? 0 : 1; break;
      case "KeyF": k.flaps = k.flaps ? 0 : 1; break;
      case "KeyT": k.trim += 0.01; break;
      case "KeyG": k.trim -= 0.01; break;
      default: break;
    }
    if (this.onKey) this.onKey(e);
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(e.code)) e.preventDefault();
  }

  findPad() {
    const pads = (navigator.getGamepads ? navigator.getGamepads() : []).filter(Boolean);
    if (!pads.length) return null;
    const edge = pads.find((p) => /1209|4f54|edgetx|radiomaster|opentx/i.test(p.id));
    return edge || pads[0];
  }

  // ---- calibration
  startCalibration() { this.calibrating = {}; }
  finishCalibration() {
    if (!this.calibrating) return;
    for (const [i, c] of Object.entries(this.calibrating)) {
      const center = this.raw[i] ?? 0;
      if (c.max - c.min > 0.2) this.profile.cal[i] = { min: c.min, max: c.max, center };
    }
    this.calibrating = null;
    this.save();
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

  fn(name) {
    const m = this.profile.map[name];
    if (!m || m.axis < 0 || m.axis >= this.raw.length) return null;
    if (name === "throttle") {
      const t = this.norm(m.axis, false);
      return m.invert ? 1 - t : t;
    }
    let v = this.norm(m.axis, true);
    if (m.invert) v = -v;
    return v;
  }

  // ---- poll once per animation frame
  poll(dt) {
    const pad = this.source === "keyboard" ? null : this.findPad();
    this.pad = pad;
    this.raw = pad ? Array.from(pad.axes) : [];
    if (pad) {
      // Buttons appended as extra "axes" (-1 / +1) so they can be mapped like switches.
      pad.buttons.forEach((b) => this.raw.push(b.pressed ? 1 : -1));
    }
    if (this.calibrating) {
      this.raw.forEach((v, i) => {
        const c = (this.calibrating[i] ||= { min: v, max: v });
        c.min = Math.min(c.min, v); c.max = Math.max(c.max, v);
      });
    }
    const k = this.kb, K = this.keys;
    const spring = (cur, target, rate) => cur + Math.max(-rate * dt, Math.min(rate * dt, target - cur));
    k.roll = spring(k.roll, (K.has("ArrowRight") ? 1 : 0) - (K.has("ArrowLeft") ? 1 : 0), 3);
    k.pitch = spring(k.pitch, (K.has("ArrowDown") ? 1 : 0) - (K.has("ArrowUp") ? 1 : 0), 3);
    k.yaw = spring(k.yaw, (K.has("KeyD") ? 1 : 0) - (K.has("KeyA") ? 1 : 0), 3);
    if (K.has("KeyW")) k.throttle = Math.min(1, k.throttle + 0.6 * dt);
    if (K.has("KeyS")) k.throttle = Math.max(0, k.throttle - 0.6 * dt);
    const brakeKey = K.has("KeyB") ? 1 : 0;

    let out;
    if (pad) {
      const sw = (name, fallback) => {
        const v = this.fn(name);
        return v === null ? fallback : (v > 0.33 ? 1 : 0);
      };
      const modeV = this.fn("mode");
      out = {
        sticks: [this.shape(this.fn("roll") ?? 0), this.shape(this.fn("pitch") ?? 0),
                 this.shape(this.fn("yaw") ?? 0), this.fn("throttle") ?? 0],
        mode: modeV === null ? k.mode : (modeV > -0.33 ? 1 : 0),
        trim: [0, k.trim, 0],
        aux: [Math.max(sw("brake", 0), brakeKey), sw("flaps", k.flaps), sw("arm", 1), 0],
      };
      const r = this.fn("reset");
      const pressed = r !== null && r > 0.5;
      if (pressed && !this._resetLatch && this.onReset) this.onReset();
      this._resetLatch = pressed;
    } else {
      out = {
        sticks: [this.shape(k.roll), this.shape(k.pitch), this.shape(k.yaw), k.throttle],
        mode: k.mode,
        trim: [0, k.trim, 0],
        aux: [brakeKey, k.flaps, k.arm, 0],
      };
    }
    this.out = out;
    return out;
  }

  label() {
    if (this.pad) return this.pad.id.slice(0, 28);
    return "keyboard";
  }
}

export { SWITCH_FUNCS };
