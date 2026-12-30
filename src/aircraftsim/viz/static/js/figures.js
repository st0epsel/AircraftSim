// The key figures of an aircraft in the overview. Its type only chooses which ones are shown; what
// it can do follows from its parts (docs/concepts/aircraft-editor.md, section 1).
const mass = (kg) => (kg < 1 ? `${(kg * 1000).toFixed(0)} g` : `${kg.toFixed(kg < 100 ? 1 : 0)} kg`);
const size = (m) => (m < 1 ? `${(m * 100).toFixed(0)} cm` : `${m.toFixed(2)} m`);

// name in hangar/spec.py -> label, text, what it needs
export const FIGURES = {
  mass: ["Weight", (s) => mass(s.mass)],
  span: ["Wing span", (s) => size(s.span), "wing"],
  diagonal: ["Motor to motor", (s) => size(s.diagonal), "rotors"],
  cruise_speed: ["Cruise speed", (s) => `${s.cruise_speed.toFixed(0)} m/s`, "wing"],
  thrust_to_weight: ["Thrust / weight", (s) => s.thrust_to_weight.toFixed(1)],
  rotors: ["Rotors", (s) => `${s.rotors} × ${size(s.rotor_diameter)}`, "rotors"],
  length: ["Length", (s) => size(s.length), "wing"],
  wing_area: ["Wing area", (s) => `${s.wing_area.toFixed(s.wing_area < 10 ? 2 : 1)} m²`, "wing"],
  wing_loading: ["Wing loading", (s) => `${s.wing_loading.toFixed(1)} kg/m²`, "wing"],
  aspect_ratio: ["Aspect ratio", (s) => s.aspect_ratio.toFixed(1), "wing"],
  endurance: ["Battery lasts", (s) => `${(s.endurance / 60).toFixed(0)} min`],
};
export const TYPES = { fixed_wing: "Fixed-wing", hybrid: "Hybrid", drone: "Drone", custom: "Custom" };
export const PRESETS = { // the first three are on the start screen, too
  fixed_wing: ["mass", "span", "cruise_speed", "length", "wing_area", "wing_loading", "aspect_ratio", "endurance"],
  drone: ["mass", "diagonal", "thrust_to_weight", "rotors", "endurance"],
  hybrid: ["mass", "span", "thrust_to_weight", "cruise_speed", "rotors", "wing_area", "wing_loading", "length", "aspect_ratio", "endurance"],
};
// The type that fits what an aircraft can do.
export const suits = (v) => (v.hovers ? (v.glides ? "hybrid" : "drone") : "fixed_wing");
export const needs = (figure, v) => ({ wing: v.glides, rotors: v.hovers })[FIGURES[figure][2]] ?? true;
// Where it is listed: "custom" is no group of its own.
export const group = (v) => (v.type && v.type !== "custom" ? v.type : suits(v));
// [label, value] of an aircraft that flies. What doesn't exist for it is left out.
export function facts(v) {
  const s = v.stats;
  if (!s) return [];
  const wanted = v.type === "custom" ? v.figures || [] : PRESETS[v.type] || PRESETS[suits(v)];
  return wanted.filter((k) => FIGURES[k] && s[k] !== undefined && s[k] !== null).map((k) => [FIGURES[k][0], FIGURES[k][1](s)]);
}
