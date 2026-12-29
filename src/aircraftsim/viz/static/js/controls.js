// The Controls window: page "Keyboard" (which key does what) and page "Controller" (which channel
// of the RC transmitter does what, calibration, response).
import { ACTIONS, FEEL, KeyMap } from "./keys.js";
import { FUNCTIONS } from "./gamepad.js";

const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// Stick seen from above: x right, y up, both -1..1.
function drawStick(canvas, x, y, dim) {
  const s = canvas.clientWidth, dpr = Math.min(devicePixelRatio, 2);
  if (!s) return;
  if (canvas.width !== Math.round(s * dpr)) canvas.width = canvas.height = Math.round(s * dpr);
  const g = canvas.getContext("2d"), m = s / 2, r = m - 13;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, s, s);
  g.strokeStyle = "#2c3442"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(m, 6); g.lineTo(m, s - 6); g.moveTo(6, m); g.lineTo(s - 6, m); g.stroke();
  const px = m + clamp(x, -1, 1) * r, py = m - clamp(y, -1, 1) * r;
  g.strokeStyle = dim ? "#4b566a" : "#4ea1ff"; g.lineWidth = 5; g.lineCap = "round";
  g.beginPath(); g.moveTo(m, m); g.lineTo(px, py); g.stroke();
  g.fillStyle = dim ? "#8b95a7" : "#e6e9ef";
  g.beginPath(); g.arc(px, py, 9, 0, 2 * Math.PI); g.fill();
}

function slider(label, [min, max, step], get, set, show) {
  const row = el("label", "slider"), input = el("input"), value = el("output");
  Object.assign(input, { type: "range", min, max, step });
  input.addEventListener("input", () => { set(Number(input.value)); value.textContent = show(get()); });
  row.append(el("span", "", label), input, value);
  row.refresh = () => { input.value = get(); value.textContent = show(get()); };
  row.refresh();
  return row;
}

export class ControlsWindow {
  constructor(input) {
    this.input = input;
    this.title = () => ""; // of the setup in use
    this.keys = input.keys;
    this.dialog = $("controls");
    this.page = null;
    this.rows = {};
    this.dialog.querySelectorAll("[data-page]").forEach((b) => b.addEventListener("click", () => this.show(b.dataset.page)));
    this.dialog.addEventListener("close", () => { this._stop(); input.testing(false); });
    this._keyboard();
    this._controller();
  }
  get isOpen() { return this.dialog.open; }
  open() {
    if (this.isOpen) return;
    this.input.testing(true);
    this.show(this.page || (this.input.pad ? "controller" : "keyboard"));
    this.dialog.showModal();
  }
  show(page) {
    this._stop();
    this.page = page;
    this.dialog.querySelectorAll("[data-page]").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
    for (const p of ["keyboard", "controller"]) $(`page-${p}`).classList.toggle("hidden", p !== page);
  }
  // Leave everything that waits for the pilot: a key, a moved stick, the calibration.
  _stop() {
    this._endCapture();
    this.input.learning = null;
    this.input.cancelCalibration();
    this._labels();
    this._calStep(0);
  }

  // ---------------------------------------------------------------- page Keyboard
  _keyboard() {
    const { keys } = this;
    this.caps = {};
    for (const [id, [group, name]] of Object.entries(ACTIONS)) {
      const cap = el("button", "keycap");
      cap.title = `${name}: click, then press the new key or keys`;
      cap.addEventListener("click", () => this._capture(id));
      const box = el("div", `keyrow ${id}`);
      box.append(cap, el("span", "", name));
      $(`keys-${group}`).append(box);
      this.caps[id] = cap;
    }
    const seconds = (v) => `${v.toFixed(2)} s`, feel = (k) => [FEEL[k].slice(1), () => keys.feel[k], (v) => keys.setFeel(k, v)];
    this.feel = [
      slider("Stick travel with a key held", ...feel("travel"), (v) => `${Math.round(v * 100)} %`),
      slider("Time from centre to full travel", ...feel("stick"), seconds),
      slider("Time from zero to full throttle", ...feel("throttle"), seconds),
    ];
    $("keys-feel").append(...this.feel);
    $("keys-reset").addEventListener("click", () => {
      this._endCapture();
      keys.reset();
      this.feel.forEach((s) => s.refresh());
      this._note("All keys are back to the defaults.");
    });
    // A click anywhere else gives up waiting for a key.
    this.dialog.addEventListener("pointerdown", (e) => { if (this.waiting && e.target !== this.caps[this.waiting]) this._endCapture(); });
    keys.on(() => this._names());
    // Which key press arrives here at all? An add-on may take one away.
    this.input.onKey = (combo) => {
      if (this.waiting || !this.dialog.open || this.page !== "keyboard" || performance.now() - (this.kept || 0) < 400) return;
      const id = this.keys.find(combo);
      this._note(`Arrived: ${this.keys.label(combo)}${id ? ` = “${ACTIONS[id][1]}”` : ", which has no function"}.`);
    };
  }
  _names() {
    for (const [id, cap] of Object.entries(this.caps)) {
      cap.textContent = this.keys.name(id);
      cap.classList.toggle("unset", !this.keys.map[id]);
    }
  }
  _note(text, warn = false) { $("keys-note").textContent = text; $("keys-note").classList.toggle("warn", warn); }
  _capture(id) {
    const again = this.waiting === id;
    this._endCapture();
    if (again) return;
    this.waiting = id;
    this.caps[id].textContent = "…";
    this.caps[id].classList.add("waiting");
    this._note(`Press the new key for “${ACTIONS[id][1]}”, alone or together with Ctrl, Shift, Alt or Meta. Click anywhere else to cancel.`);
    this.silence = setTimeout(() => this._note(`No key arrived. A browser add-on may be using it: try the page in a private window, where add-ons are off.`, true), 5000);
    this.input.capture = (code) => {
      this._endCapture();
      const before = this.keys.assign(id, code);
      this._note(before ? `${this.keys.name(id)} was “${ACTIONS[before][1]}”, which has no key now.`
        : `“${ACTIONS[id][1]}” is now ${this.keys.name(id)}.`, !!before);
      if (KeyMap.reserved(code)) this._note(`Most browsers keep ${this.keys.name(id)} for themselves: it closes or opens a tab and never reaches the game. Better take another one.`, true);
      this.kept = performance.now(); // the message stays when the keys are let go
    };
  }
  _endCapture() {
    clearTimeout(this.silence);
    if (!this.waiting) return;
    this.caps[this.waiting].classList.remove("waiting");
    this.waiting = this.input.capture = null;
    this._names();
    this._note("");
  }

  // ---------------------------------------------------------------- page Controller
  _controller() {
    const { input } = this;
    $("pad-source").value = input.profile.source;
    $("pad-source").addEventListener("change", (e) => { input.profile.source = e.target.value; input.save(); });
    $("pad-defaults").addEventListener("click", () => {
      input.learning = null; input.resetProfile(); this._table(); this.response.forEach((s) => s.refresh()); this._curve();
    });
    $("cal-start").addEventListener("click", () => { input.learning = null; this._labels(); input.startCalibration(); this._calStep(1); });
    $("cal-next").addEventListener("click", () => {
      if (this.cal === 1) return this._calStep(2);
      input.finishCalibration();
      this._calStep(0);
      $("cal-text").textContent = "Calibration saved.";
    });
    $("cal-cancel").addEventListener("click", () => { input.cancelCalibration(); this._calStep(0); });
    $("cal-clear").addEventListener("click", () => { input.clearCalibration(); this._calStep(0); });
    const set = (k) => (v) => { input.profile[k] = v; input.save(); this._curve(); };
    this.response = [
      slider("Dead zone around the centre", [0, 0.2, 0.01], () => input.profile.deadband, set("deadband"), (v) => `${Math.round(v * 100)} %`),
      slider("Expo (softer around the centre)", [0, 0.9, 0.05], () => input.profile.expo, set("expo"), (v) => `${Math.round(v * 100)} %`),
    ];
    $("pad-response").prepend(...this.response);
  }

  // One row per function: channel, Detect, reverse, live value. Rebuilt when the device changes.
  _table() {
    const { input } = this, pad = input.pad, axes = pad ? pad.axes.length : 8, n = Math.max(input.raw.length, axes);
    this.shape = `${pad ? pad.id : ""}/${axes}/${n}`;
    const channel = (i) => input.channelName(i);
    const titles = { sticks: "Sticks", switches: "Switches", free: "Free, for your own code or extra outputs", shortcuts: "Shortcuts" };
    const parts = [];
    let last = null;
    for (const [f, [group, name]] of Object.entries(FUNCTIONS)) {
      if (group !== last) parts.push(el("h3", "", titles[(last = group)]));
      const m = input.profile.map[f], row = el("div", "chan"), select = el("select"), detect = el("button", "small", "Detect");
      const rev = el("label", "chk"), box = el("input"), bar = el("div", "bar");
      const options = [[-1, "not used"], ...Array.from({ length: n }, (_, i) => [i, channel(i)])];
      if (m.axis >= n) options.push([m.axis, `Channel ${m.axis + 1} (missing)`]);
      for (const [v, text] of options) select.append(Object.assign(el("option", "", text), { value: v }));
      select.value = String(m.axis);
      const changed = () => { input._was = {}; input.save(); this._clashes(); };
      select.addEventListener("change", () => { input.profile.map[f].axis = Number(select.value); changed(); });
      Object.assign(box, { type: "checkbox", checked: m.invert });
      box.addEventListener("change", () => { input.profile.map[f].invert = box.checked; changed(); });
      rev.append(box, "Reverse");
      detect.addEventListener("click", () => this._detect(f));
      bar.append(el("div", "mid"), el("div", "fill"));
      row.append(el("b", "", name), select, detect, rev, bar);
      parts.push(row);
      this.rows[f] = { row, select, detect, fill: bar.lastChild, bar };
    }
    $("pad-channels").replaceChildren(...parts);
    this._clashes();
    this._curve();
  }
  // Two sticks on one channel are a mistake; switches may share one.
  _clashes() {
    const map = this.input.profile.map, sticks = Object.keys(FUNCTIONS).filter((f) => FUNCTIONS[f][0] === "sticks");
    const users = new Map(); // channel -> stick functions on it
    for (const f of sticks) if (map[f].axis >= 0) users.set(map[f].axis, [...(users.get(map[f].axis) || []), f]);
    for (const f of sticks) this.rows[f].select.classList.toggle("clash", (users.get(map[f].axis) || []).length > 1);
    if (this.input.learning) return;
    const twice = [...users.values()].filter((l) => l.length > 1).map((l) => l.map((f) => FUNCTIONS[f][1]).join(" and "));
    this._padNote(twice.length ? `On the same channel: ${twice.join("; ")}.` : "", true);
  }
  _padNote(text, warn = false) { $("pad-note").textContent = text; $("pad-note").classList.toggle("warn", warn); }
  _detect(f) {
    const again = this.input.learning && this.input.learning.name === f;
    this.input.learning = null;
    this._labels();
    if (again || !this.input.pad) return this._padNote(again ? "" : "Connect the controller first.", !again);
    this.input.learn(f, () => {
      this._table();
      const { select } = this.rows[f];
      if (!$("pad-note").textContent) this._padNote(`${FUNCTIONS[f][1]} is now on ${select.options[select.selectedIndex].text.toLowerCase()}.`);
    });
    this.rows[f].detect.textContent = "Cancel";
    this.rows[f].row.classList.add("waiting");
    this._padNote(`${FUNCTIONS[f][1]}: ${FUNCTIONS[f][2]}`);
  }
  _labels() {
    for (const { row, detect } of Object.values(this.rows)) { row.classList.remove("waiting"); detect.textContent = "Detect"; }
    this._padNote("");
    if (this.rows.roll) this._clashes();
  }

  _calStep(step) {
    this.cal = step;
    const done = Object.keys(this.input.profile.cal).length;
    $("cal-text").textContent = [
      done ? "This controller is calibrated." : "Not calibrated yet. It takes half a minute and makes centre and full travel exact.",
      "Step 1 of 2: move both sticks around their full range, and every switch and knob to both ends.",
      "Step 2 of 2: let the sticks go to the centre (the throttle can stay anywhere). Then save.",
    ][step];
    $("cal-start").classList.toggle("hidden", step > 0);
    $("cal-start").textContent = done ? "Calibrate again" : "Calibrate";
    $("cal-clear").classList.toggle("hidden", step > 0 || !done);
    $("cal-next").classList.toggle("hidden", !step);
    $("cal-next").textContent = step === 2 ? "Save" : "Next";
    $("cal-cancel").classList.toggle("hidden", !step);
  }

  // Stick position (across) against what the aircraft gets (up).
  _curve() {
    const c = $("pad-curve"), g = c.getContext("2d"), s = c.width, m = s / 2;
    g.clearRect(0, 0, s, s);
    g.strokeStyle = "#2c3442"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(m, 0); g.lineTo(m, s); g.moveTo(0, m); g.lineTo(s, m); g.stroke();
    g.strokeStyle = "#4ea1ff"; g.lineWidth = 4;
    g.beginPath();
    for (let i = 0; i <= 80; i++) { const x = i / 40 - 1; g.lineTo(m + x * (m - 4), m - this.input.shape(x) * (m - 4)); }
    g.stroke();
  }

  // Raw channels with the range seen so far (while calibrating) or the stored one.
  _raw() {
    const { input } = this, box = $("pad-raw"), axes = input.pad ? input.pad.axes.length : 0;
    if (box.children.length !== input.raw.length) {
      box.replaceChildren(...input.raw.map((_, i) => {
        const row = el("div", "axis"), bar = el("div", "bar");
        bar.append(el("div", "range"), el("div", "dot"));
        row.append(el("span", "", i < axes ? `Ch ${i + 1}` : `B ${i - axes + 1}`), bar, el("span", "v"));
        return row;
      }));
    }
    const at = (v) => `${50 + 50 * clamp(v, -1, 1)}%`;
    input.raw.forEach((v, i) => {
      const [, bar, num] = box.children[i].children, c = (input.calibrating || input.profile.cal)[i];
      bar.children[0].style.left = at(c ? c.min : 0);
      bar.children[0].style.right = `${50 - 50 * clamp(c ? c.max : 0, -1, 1)}%`;
      bar.children[1].style.left = at(v);
      num.textContent = i < axes ? v.toFixed(2) : v > 0 ? "on" : "off";
    });
  }

  // ---------------------------------------------------------------- live, once per frame
  update(out) {
    const { input } = this, [roll, pitch, yaw, thr] = out.sticks, pad = input.pad;
    if (this.page === "keyboard") {
      const k = input.kb;
      drawStick($("key-left"), k.yaw, 2 * thr - 1, false);
      drawStick($("key-right"), k.roll, -k.pitch, !!pad);
      for (const [id, cap] of Object.entries(this.caps)) cap.classList.toggle("down", input.pressed(id));
      $("keys-pad").classList.toggle("hidden", !pad);
      return;
    }
    if (!this.rows.roll || this.shape !== `${pad ? pad.id : ""}/${pad ? pad.axes.length : 8}/${Math.max(input.raw.length, pad ? pad.axes.length : 8)}`) this._table();
    $("pad-device").textContent = pad ? pad.id : input.profile.source === "keyboard" ? "The controller is switched off here." : "No controller found";
    $("pad-device").className = pad ? "good" : "";
    $("pad-help").classList.toggle("hidden", !!pad || input.profile.source === "keyboard");
    $("cal-start").disabled = !pad;
    drawStick($("pad-left"), yaw, 2 * thr - 1, !pad);
    drawStick($("pad-right"), roll, -pitch, !pad);
    for (const [f, { fill, bar }] of Object.entries(this.rows)) {
      const v = input.fn(f, input.profile.map[f]), stick = FUNCTIONS[f][0] === "sticks", centred = stick && f !== "throttle";
      const shown = v === null ? 0 : centred ? v : stick ? v : (v + 1) / 2;
      bar.classList.toggle("centred", centred);
      fill.style.left = centred ? `${50 + Math.min(0, shown) * 50}%` : "0";
      fill.style.width = `${Math.abs(shown) * (centred ? 50 : 100)}%`;
      fill.classList.toggle("on", !stick && !!input.isOn(f, input.profile.map[f]));
    }
    const own = Object.keys(input.routes).filter((f) => FUNCTIONS[f]).map((f) => FUNCTIONS[f][1]);
    $("pad-own").textContent = own.length ? `The control setup in use (${this.title()}) has its own channels for: ${own.join(", ")}. You find them under Control setups.` : "";
    this._raw();
  }
}
