// Keeps 60 pictures per second by drawing fewer pixels when the graphics card can't follow.
export const middle = (a, q) => [...a].sort((x, y) => x - y)[Math.floor(q * (a.length - 1))];

export class Sharpness {
  constructor(renderer, most = Math.min(devicePixelRatio, 2)) { Object.assign(this, { renderer, most, now: most, on: true, frames: [], judged: 0, good: 0, last: null }); renderer.setPixelRatio(most); }
  set(ratio) { if (ratio !== this.now) { this.now = ratio; this.renderer.setPixelRatio(ratio); this.frames.length = 0; } }
  turn(on) { this.on = on; if (!on) this.set(this.most); this.frames.length = 0; this.last = null; }
  frame(now) { // once for each picture, with the time of it [ms]
    const ms = this.last === null ? 0 : now - this.last; this.last = now;
    if (!this.on || ms <= 0 || ms > 250) return; // a pause isn't a slow picture
    this.frames.push(ms); if (this.frames.length > 40) this.frames.shift();
    if (now - this.judged < 1000 || this.frames.length < 20) return;
    const usual = middle(this.frames.slice(-30), 0.6); this.judged = now; this.good = usual < 17.5 ? this.good + 1 : 0;
    const goal = usual > 19 ? Math.max(0.5, this.now * Math.max(0.75, Math.sqrt(16.7 / usual))) : this.good > 5 ? Math.min(this.most, this.now * 1.1) : this.now;
    if (Math.abs(goal - this.now) > 0.02) { this.good = 0; this.set(goal); }
  }
}
