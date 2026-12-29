// The start and pause window, and starting with the throttle stick (also after a flight).
const $ = (id) => document.getElementById(id);

// Throttle up over 50 % and back to zero. It has to rise while we watch: a stick that is still
// up from the flight, and is then let go, does not start anything.
export class ThrottleStart {
  constructor() { this.reset(); }
  reset() { this.step = 0; } // 0: has not been low yet, 1: low, 2: was up
  update(throttle) {
    if (this.step === 0 && throttle < 0.5) this.step = 1;
    else if (this.step === 1 && throttle > 0.5) this.step = 2;
    else if (this.step === 2 && throttle <= 0.05) { this.reset(); return true; }
    return false;
  }
}

// The gesture with its bar on the screen (.start-throttle).
export class ThrottleBar {
  constructor(element) {
    this.gesture = new ThrottleStart();
    this.up = element.querySelector(".up");
    this.fill = element.querySelector(".fill");
  }
  reset() { this.gesture.reset(); }
  // Once per frame while its window is in front. True: the gesture is complete.
  update(throttle) {
    const go = this.gesture.update(throttle);
    this.up.classList.toggle("done", this.gesture.step === 2);
    this.fill.style.width = `${Math.round(throttle * 100)}%`;
    return go;
  }
}

export class StartWindow {
  // actions: start(), reset(), controls(), settings(), menu()
  constructor(actions) {
    this.bar = new ThrottleBar($("start-window").querySelector(".start-throttle"));
    this.actions = actions;
    $("start-reset").addEventListener("click", () => actions.reset());
    $("start-controls").addEventListener("click", () => actions.controls());
    $("start-settings").addEventListener("click", () => actions.settings());
    $("start-menu").addEventListener("click", () => actions.menu());
  }
  // "ready" (at the start), "paused" (in flight) or null
  show(state) {
    this.bar.reset();
    $("start-window").classList.toggle("hidden", !state);
    if (!state) return;
    const paused = state === "paused";
    $("start-title").textContent = paused ? "PAUSED" : "READY";
    $("start-verb").textContent = paused ? "restart" : "start";
    $("start-note").textContent = paused ? "The flight goes on from here after a 3 s countdown." : "A 3 s countdown follows.";
    $("start-reset").classList.toggle("hidden", !paused);
  }
  // Once per frame while the window is in front.
  update(throttle) { if (this.bar.update(throttle)) this.actions.start(); }
}
