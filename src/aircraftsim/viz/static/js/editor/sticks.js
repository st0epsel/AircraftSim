// "Try the sticks": the aircraft in the picture follows the transmitter, the keys or the mouse, and
// every function says where its command comes from and what it moves. With `routes` the channels
// can be changed, for this aircraft only.
import { FUNCTIONS } from "../gamepad.js";
import { button, h, section } from "./forms.js";
import { hingeAxis } from "./view.js";

// function: [name for aeroplanes, name for quads, left end, right end, keys]
const ROWS = {
  roll: ["Ailerons (roll)", "Roll", "left", "right", ["roll_left", "roll_right"]],
  pitch: ["Elevator (pitch)", "Pitch", "nose down", "nose up", ["pitch_down", "pitch_up"]],
  yaw: ["Rudder (yaw)", "Yaw", "left", "right", ["yaw_left", "yaw_right"]],
  throttle: ["Throttle", "Throttle", "off", "full", ["throttle_down", "throttle_up"]],
  flaps: ["Flaps", null, "in", "out", ["flaps"]],
};
const SWITCHES = { // function: [name, off, on, keys]
  mode: ["Flight mode", ["Manual", "Stabilised"], ["Acro", "Angle"], ["mode_manual", "mode_stable"]],
  arm: ["Arm", ["off", "motors on"], ["off", "motors on"], ["arm"]],
};
const COLUMN = { roll: 0, pitch: 1, yaw: 2, flaps: 3 }; // in `moves` of the server

const angle = (s, deg) => {
  const fin = Math.abs(hingeAxis(...s.hinge)[1]) <= 0.3, d = Math.round(deg);
  return `${s.name} ${Math.abs(d)}°${d ? (d > 0 ? (fin ? " right" : " down") : fin ? " left" : " up") : ""}`;
};
// What a function moves now, as text.
function moved(ed, key) {
  const { surfaces } = ed.doc, moves = ed.state.moves, motors = ed.state.motors || [], pct = (m) => `${m.name} ${Math.round(100 * (ed.speeds[m.id] || [0])[0])} %`;
  if (ed.doc.kind === "multirotor" && key !== "throttle") return ""; // all motors: listed once, with the throttle
  if (key === "throttle") return motors.length ? motors.map(pct).join(", ") : "no motor yet";
  const mine = surfaces.filter((s) => moves[s.id] && Math.abs(moves[s.id][COLUMN[key]]) > 0.05);
  return mine.length ? mine.map((s) => angle(s, ed.angles[s.id] || 0)).join(", ") : null;
}

// Where the command comes from now.
function source(input, key, keys) {
  const m = input.route(key), names = keys.map((k) => input.keys.name(k)).join(" ");
  if (!input.pad) return `keys ${names}`;
  return m.axis < 0 ? `no channel, keys ${names}` : `${input.channelName(m.axis)}${m.invert ? ", reversed" : ""}`;
}

export function sticks(ed, f, { title = "Try the sticks", routes = false, only = null, change = null } = {}) {
  const { input } = ed, quad = ed.doc.kind === "multirotor", rows = [];
  const text = (e, t) => { if (e.textContent !== t) e.textContent = t; };
  for (const [key, [plane, copter, low, high, keys]] of Object.entries(ROWS)) {
    const name = quad ? copter : plane;
    if (!name || (only && !only.includes(key))) continue;
    const slider = h("input", { type: "range", min: ["throttle", "flaps"].includes(key) ? 0 : -1, max: 1, step: 0.01, "aria-label": name });
    slider.addEventListener("input", () => { ed.mouse[key] = { value: +slider.value, down: true, at: ed.given[key] }; });
    // Sticks spring back; throttle and flaps stay until the transmitter or a key moves them.
    const back = () => { const m = ed.mouse[key]; if (m) { if (slider.min === "0") Object.assign(m, { down: false, at: ed.given[key] }); else delete ed.mouse[key]; } slider.blur(); };
    slider.addEventListener("change", back); slider.addEventListener("pointerup", back); slider.addEventListener("pointercancel", back);
    const from = h("span", { class: "from" }), what = h("p", { class: "moves" });
    rows.push(h("div", { class: "ed-chan" }, h("div", { class: "head" }, h("b", { text: name }), from),
      h("div", { class: "ed-stick" }, h("small", { text: low }), slider, h("small", { text: high })), what, routes ? route(ed, f, key) : null));
    f.frame(() => {
      if (!(ed.mouse[key] && ed.mouse[key].down)) slider.value = ed.live[key];
      text(from, source(input, key, keys));
      const t = moved(ed, key);
      text(what, t === null ? "moves nothing on this aircraft" : t);
      what.classList.toggle("none", t === null); what.classList.toggle("hidden", t === "");
    });
  }
  for (const [key, [name, plane, copter, keys]] of only ? [] : Object.entries(SWITCHES)) {
    const from = h("span", { class: "from" }), state = h("b", { class: "state" });
    rows.push(h("div", { class: "ed-chan" }, h("div", { class: "head" }, h("b", { text: name }), state, from), routes ? route(ed, f, key) : null));
    f.frame(() => { text(from, source(input, key, keys)); text(state, (quad ? copter : plane)[ed.live[key] ? 1 : 0]); state.classList.toggle("on", !!ed.live[key]); });
  }
  const device = h("p", { class: "hint" }), clash = h("p", { class: "hint warn" });
  f.frame(() => {
    text(device, input.pad ? `Transmitter: ${input.pad.id.slice(0, 40)}. The keys work, too.` : input.profile.source === "keyboard" ? "The transmitter is switched off in the controller settings. The keys work." : "No transmitter found: move one of its sticks to wake it up. The keys work, too.");
    if (!routes) return;
    const used = {};
    for (const key of ["roll", "pitch", "yaw", "throttle"]) { const { axis } = input.route(key); if (axis >= 0) (used[axis] ||= []).push(FUNCTIONS[key][1].toLowerCase()); }
    const twice = input.pad ? Object.entries(used).filter(([, l]) => l.length > 1).map(([i, l]) => `${l.join(" and ")} both on ${input.channelName(+i).toLowerCase()}`) : [];
    text(clash, twice.length ? `Please check: ${twice.join("; ")}.` : "");
  });
  return section(title, device, clash, ...rows, change);
}

// Channel, "Detect" and "Reverse" of one function, for this aircraft.
function route(ed, f, key) {
  const { input } = ed, select = h("select", { "aria-label": "Channel" }), rev = h("input", { type: "checkbox" }), detect = button("Detect", () => {
    const again = input.learning && input.learning.name === key;
    input.learning = null;
    if (!again && input.pad) input.learn(key, () => { shown = ""; }, ed.name);
  });
  const note = h("p", { class: "hint" });
  let shown = "";
  const set = (m) => { input.setRoute(key, m, ed.name); shown = ""; };
  select.addEventListener("change", () => { set(select.value === "all" ? null : { axis: +select.value, invert: input.isOwn(key, ed.name) ? input.route(key).invert : input.profile.map[key].invert }); select.blur(); });
  rev.addEventListener("change", () => { set({ axis: input.route(key).axis, invert: rev.checked }); rev.blur(); });
  f.frame(() => {
    const n = Math.max(input.raw.length, 8), m = input.route(key), all = input.profile.map[key], own = input.isOwn(key, ed.name), now = JSON.stringify([n, m, all, own, !!input.pad]);
    if (now !== shown && document.activeElement !== select) {
      shown = now;
      select.replaceChildren(h("option", { value: "all", text: `As usual: ${input.channelName(all.axis).toLowerCase()}` }), h("option", { value: "-1", text: "Not used" }),
        ...Array.from({ length: Math.max(n, m.axis + 1) }, (_, i) => h("option", { value: String(i), text: input.channelName(i) })));
      select.value = own ? String(m.axis) : "all";
      rev.checked = m.invert;
    }
    const learning = !!input.learning && input.learning.name === key;
    detect.textContent = learning ? "Cancel" : "Detect"; detect.disabled = !input.pad;
    if (note.textContent !== (learning ? FUNCTIONS[key][2] : "")) note.textContent = learning ? FUNCTIONS[key][2] : "";
  });
  return h("div", { class: "ed-route" }, select, detect, h("label", { class: "chk" }, rev, " Reverse"), note);
}

// How fast each motor turns at these commands, as a share of full speed. Quads: the thrust of a
// motor grows with the stick that needs it. In flight the controller decides that; here the first
// answer to a stick is shown.
export function motorShare(m, live, quad) {
  if (!live.arm) return 0;
  if (!quad) return live.throttle;
  const more = 0.3 * (m.mix[0] * live.roll + m.mix[1] * live.pitch + m.mix[2] * live.yaw);
  return Math.sqrt(Math.min(1, Math.max(0.01, live.throttle + more)));
}
