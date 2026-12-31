// Real terrain in the live view. Its renderer (../landscape/, a copy from the map loader) can't
// work with the logarithmic depth of the other maps, so it has a canvas of its own. It lies
// behind the usual one, which stays there for the mouse, but see-through.
import * as THREE from "three";
import { Landscape } from "../landscape/index.js";

const SHARP = Math.min(devicePixelRatio, 2);

export class Land {
  constructor(scene, canvas) { this.scene = scene; this.front = canvas; this.info = null; this.key = null; this.land = null; this.sharp = SHARP; this.times = []; this.judged = 0; }
  get on() { return !!this.info; }

  set(info) { // {name, revision, lift} of the map, or null
    this.info = info || null;
    this.front.style.opacity = info ? 0 : "";
    if (this.canvas) for (const e of [this.canvas, this.note]) e.style.visibility = info ? "" : "hidden";
    if (this.land) this.land.group.visible = !!info && this.key === this._key(info);
    if (!info) { if (this.sky) [this.scene.background, this.scene.fog] = this.sky; return; }
    if (!this.renderer) this._start();
    this.scene.fog = null;
    if (this.key !== this._key(info)) this._load(info); else if (this.land) this.scene.background = null;
  }
  _key(info) { return `${info.name} ${info.revision}`; }

  _start() {
    this.sky = [this.scene.background, this.scene.fog];
    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText = "position: absolute; inset: 0; width: 100%; height: 100%; display: block;";
    this.note = document.createElement("div");
    this.note.style.cssText = "position: absolute; right: 10px; bottom: 6px; font-size: 11px; color: #fff; text-shadow: 0 1px 2px #000; pointer-events: none;";
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping; this.renderer.toneMappingExposure = 0.95;
  }

  async _load(info) {
    const key = this.key = this._key(info);
    if (this.land) { this.scene.remove(this.land.group); this.land.dispose(); this.land = null; }
    this.scene.background = this.sky[0];
    this.note.textContent = "Loading the landscape …";
    try {
      await this.busy; // one after the other: they share the light
      if (this.key !== key) return;
      this.busy = Landscape.load(this.renderer, (file) => fetch(`/landscapes/${info.name}/${file}?${info.revision}`), { lift: info.lift });
      const land = await this.busy;
      if (this.key !== key) return land.dispose(); // another map was chosen meanwhile
      this.land = land; this.scene.add(land.group); land.group.visible = this.on;
      if (this.on) this.scene.background = null;
      this.note.textContent = land.info.sources.join(" · "); // has to be shown
    } catch (e) {
      console.error(e);
      if (this.key === key) { this.key = null; this.note.textContent = `The landscape can't be shown: ${e.message}`; }
      this.busy = null;
    }
  }

  ground(x, z) { return this.on && this.land ? this.land.ground(x, z) : 0; }

  render(camera, dt, now) {
    const c = this.canvas, w = this.front.clientWidth, h = this.front.clientHeight;
    if (!w || !h) return;
    if (c.nextSibling !== this.front) { this.front.before(c); this.front.after(this.note); } // it moves between the pages
    this._adapt(now);
    if (this.size !== `${w} ${h} ${this.sharp}`) { this.size = `${w} ${h} ${this.sharp}`; this.renderer.setPixelRatio(this.sharp); this.renderer.setSize(w, h, false); }
    if (this.land) this.land.update(camera, dt);
    this.renderer.render(this.scene, camera);
  }

  // Fewer pixels when the graphics card can't follow, and more again when it can.
  _adapt(now) {
    const ms = now - this.last; this.last = now;
    if (ms > 0 && ms < 500) this.times.push(ms);
    if (now - this.judged < 1000 || this.times.length < 15) return;
    const t = this.times.sort((a, b) => a - b)[Math.floor(0.6 * this.times.length)];
    this.good = t < 17.5 ? (this.good || 0) + 1 : 0; this.judged = now; this.times = [];
    const goal = t > 19 ? Math.max(0.5, this.sharp * Math.max(0.75, Math.sqrt(16.7 / t))) : this.good > 5 ? Math.min(SHARP, this.sharp * 1.1) : this.sharp;
    if (Math.abs(goal - this.sharp) > 0.02) { this.sharp = goal; this.good = 0; }
  }
}
