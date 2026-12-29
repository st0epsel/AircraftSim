// "Try the sticks": the aircraft in the picture follows the transmitter, the keys or the mouse, and
// every function says where its command comes from and what it moves. The channels are those of the
// control setup that is shown in the step Controls.
import { h, section } from "./forms.js";
import { hingeAxis } from "./view.js";

// function: [name with a wing, name without one, left end, right end, keys]
const ROWS = {
  roll: ["Ailerons (roll)", "Roll", "left", "right", ["roll_left", "roll_right"]],
  pitch: ["Elevator (pitch)", "Pitch", "nose down", "nose up", ["pitch_down", "pitch_up"]],
  yaw: ["Rudder (yaw)", "Yaw", "left", "right", ["yaw_left", "yaw_right"]],
  throttle: ["Throttle", "Throttle", "off", "full", ["throttle_down", "throttle_up"]],
  flaps: ["Flaps", null, "in", "out", ["flaps"]],
  transition: ["Transition", "Transition", "hover", "wing flight", ["transition"]],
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
  if (key === "transition") return Object.keys(ed.tilts).length ? ed.doc.parts.filter((p) => p.kind === "tilt").map((p) => `${p.name} ${Math.round(ed.tilts[p.id] || 0)}°`).join(", ") : "the lifting motors hand over to the wing";
  if (!ed.state.glides && key !== "throttle") return ""; // all motors: listed once, with the throttle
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

export function sticks(ed, f, { title = "Try the sticks", only = null, change = null } = {}) {
  const { input } = ed, quad = !ed.state.glides, rows = [];
  const text = (e, t) => { if (e.textContent !== t) e.textContent = t; };
  for (const [key, [plane, copter, low, high, keys]] of Object.entries(ROWS)) {
    const name = quad ? copter : plane;
    if (!name || (only && !only.includes(key)) || (key === "transition" && !(ed.state.hovers && ed.state.glides))) continue;
    const slider = h("input", { type: "range", min: ["throttle", "flaps", "transition"].includes(key) ? 0 : -1, max: 1, step: 0.01, "aria-label": name });
    slider.addEventListener("input", () => { ed.mouse[key] = { value: +slider.value, down: true, at: ed.given[key] }; });
    // Sticks spring back; throttle and flaps stay until the transmitter or a key moves them.
    const back = () => { const m = ed.mouse[key]; if (m) { if (slider.min === "0") Object.assign(m, { down: false, at: ed.given[key] }); else delete ed.mouse[key]; } slider.blur(); };
    slider.addEventListener("change", back); slider.addEventListener("pointerup", back); slider.addEventListener("pointercancel", back);
    const from = h("span", { class: "from" }), what = h("p", { class: "moves" });
    rows.push(h("div", { class: "ed-chan" }, h("div", { class: "head" }, h("b", { text: name }), from),
      h("div", { class: "ed-stick" }, h("small", { text: low }), slider, h("small", { text: high })), what));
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
    rows.push(h("div", { class: "ed-chan" }, h("div", { class: "head" }, h("b", { text: name }), state, from)));
    f.frame(() => { text(from, source(input, key, keys)); text(state, (ed.state.hovers ? copter : plane)[ed.live[key] ? 1 : 0]); state.classList.toggle("on", !!ed.live[key]); });
  }
  const device = h("p", { class: "hint" }), clash = h("p", { class: "hint warn" });
  f.frame(() => {
    text(device, input.pad ? `Transmitter: ${input.pad.id.slice(0, 40)}. The keys work, too.` : input.profile.source === "keyboard" ? "The transmitter is switched off in the controller settings. The keys work." : "No transmitter found: move one of its sticks to wake it up. The keys work, too.");
    const used = {};
    for (const key of ["roll", "pitch", "yaw", "throttle"]) { const { axis } = input.route(key); if (axis >= 0) (used[axis] ||= []).push(key); }
    const twice = input.pad ? Object.entries(used).filter(([, l]) => l.length > 1).map(([i, l]) => `${l.join(" and ")} both on ${input.channelName(+i).toLowerCase()}`) : [];
    text(clash, twice.length ? `Please check: ${twice.join("; ")}.` : "");
  });
  return section(title, device, clash, ...rows, change);
}

// How fast each motor turns at these commands, as a share of full speed. Quads: the thrust of a
// motor grows with the stick that needs it. In flight the controller decides that; here the first
// answer to a stick is shown.
// can: {hovers, glides}. With both the transition moves the work from the lifting motors to the
// forward ones.
export function motorShare(m, live, can) {
  if (!live.arm) return 0;
  const lifts = can.hovers ? (can.glides && !m.forward ? 1 - live.transition : m.forward && can.glides ? +(live.transition < 0.5) : 1) : 0;
  if (!can.hovers || !m.lift) return can.hovers && can.glides ? live.throttle * live.transition : live.throttle;
  if (!lifts) return m.forward ? live.throttle : 0;
  const more = 0.3 * (m.mix[0] * live.roll + m.mix[1] * live.pitch + m.mix[2] * live.yaw);
  return lifts * Math.sqrt(Math.min(1, Math.max(0.01, live.throttle + more)));
}
