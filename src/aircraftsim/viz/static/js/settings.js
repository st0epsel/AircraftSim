// Display settings, shared by the start screen, the toolbar and the views. Kept in the browser.
const STORE_KEY = "aircraftsim.settings.v1";

export const OPTIONS = {
  hud: [
    ["classic", "Classic", "Artificial horizon, compass and rolling-number speed and altitude."],
    ["fpv", "FPV", "Green head-up display over the whole screen. Only with a camera that flies along: follow or cockpit."],
    ["light", "FPV light", "Bright and open: soft green scales, a radar with the course, throttle gauge. Only with follow or cockpit."],
  ],
  camera: [
    ["chase", "Follow", "Flies behind the aircraft."],
    ["ground", "Ground pilot", "Stands beside the runway, looks up and zooms in up to 5× when the aircraft gets small."],
    ["cockpit", "Cockpit", "Looks out of the nose."],
    ["orbit", "Free orbit", "Drag to look around the aircraft."],
  ],
  battery: [
    ["real", "Realistic", "It empties in flight, and the voltage falls with it. Reset gives you a full one."],
    ["endless", "Endless", "It never empties. The voltage still drops while you draw a lot of current."],
  ],
};

// Cameras that move with the aircraft. The FPV displays show the view from the aircraft, so they
// make no sense for a camera that stands still.
const MOVING = ["chase", "cockpit"];

export class Settings {
  constructor() {
    this.values = { hud: "classic", camera: "chase", battery: "real" };
    this.listeners = [];
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_KEY)) || {};
      for (const k of Object.keys(OPTIONS)) if (this.valid(k, saved[k])) this.values[k] = saved[k];
    } catch { /* ignore */ }
  }
  valid(key, value) { return OPTIONS[key].some(([v]) => v === value); }
  // Is an option available with the other settings?
  allowed(key, value) { return key !== "hud" || value === "classic" || MOVING.includes(this.values.camera); }
  // What is in effect. The choice itself is kept: FPV comes back with a camera that flies along.
  get(key) { return this.allowed(key, this.values[key]) ? this.values[key] : OPTIONS[key][0][0]; }
  get hud() { return this.get("hud"); }
  get camera() { return this.get("camera"); }
  get battery() { return this.get("battery"); }
  label(key) { return OPTIONS[key].find(([v]) => v === this.get(key))[1]; }
  on(fn) { this.listeners.push(fn); fn(this); }
  set(key, value) {
    if (!this.valid(key, value) || !this.allowed(key, value) || this.values[key] === value) return;
    this.values[key] = value;
    try { localStorage.setItem(STORE_KEY, JSON.stringify(this.values)); } catch { /* ignore */ }
    this.listeners.forEach((fn) => fn(this));
  }
  next(key) {
    const all = OPTIONS[key].map(([v]) => v);
    this.set(key, all[(all.indexOf(this.values[key]) + 1) % all.length]);
  }
}

// Fill a <select> with the options of a setting and keep both in step.
export function bindSelect(settings, key, select) {
  select.innerHTML = "";
  for (const [value, label, hint] of OPTIONS[key]) {
    const o = document.createElement("option");
    o.value = value; o.textContent = label; o.title = hint;
    select.appendChild(o);
  }
  select.addEventListener("change", () => { settings.set(key, select.value); select.blur(); });
  settings.on(() => {
    for (const o of select.options) o.disabled = !settings.allowed(key, o.value);
    select.value = settings.get(key);
  });
}

// The same settings as cards with a description (settings window).
export function buildChoices(settings, key, container) {
  const buttons = OPTIONS[key].map(([value, label, hint]) => {
    const b = document.createElement("button");
    b.className = "choice";
    b.dataset.value = value;
    b.innerHTML = `<b>${label}</b><span>${hint}</span>`;
    b.addEventListener("click", () => settings.set(key, value));
    container.appendChild(b);
    return b;
  });
  settings.on(() => buttons.forEach((b) => {
    b.disabled = !settings.allowed(key, b.dataset.value);
    b.classList.toggle("active", b.dataset.value === settings.get(key));
  }));
}
