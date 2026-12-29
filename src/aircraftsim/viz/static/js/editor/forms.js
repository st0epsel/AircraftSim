// Small helpers for forms whose fields are bound to the document being edited. A field reads its
// value again after every change, except the one the user is typing in.

export function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "text") e.textContent = v;
    else if (k in e && k !== "list") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter((x) => x !== null && x !== undefined && x !== false));
  return e;
}

export const gram = (kg) => (kg >= 10 ? `${kg.toFixed(1)} kg` : kg >= 1 ? `${kg.toFixed(2)} kg` : `${(kg * 1000).toFixed(kg < 0.1 ? 1 : 0)} g`);
export const metre = (m) => (Math.abs(m) >= 1 ? `${m.toFixed(2)} m` : `${(m * 1000).toFixed(0)} mm`);

export class Form {
  // edit(key, fn): changes the document; edits with the same key in a row are one undo step
  constructor(edit, readonly = false) { this.edit = edit; this.readonly = readonly; this.updaters = []; this.frames = []; }
  refresh() { for (const u of this.updaters) u(); }
  frame(fn) { this.frames.push(fn); } // called for every picture
  live(fn) { this.updaters.push(fn); fn(); }

  row(label, control, unit = "", hint = "") {
    return h("label", { class: "ed-row", title: hint }, h("span", { text: label }), control, h("small", { text: unit }));
  }

  // scale: document value × scale = shown value. empty: value for an empty field (else refused).
  number({ label, unit, key, get, set, scale = 1, digits = 1, min = -Infinity, max = Infinity, step, hint, empty, placeholder }) {
    const input = h("input", { type: "number", step: step ?? 10 ** -digits, disabled: this.readonly, placeholder: placeholder ?? "" });
    input.addEventListener("input", () => {
      const v = parseFloat(input.value), none = input.value === "" && empty !== undefined;
      const bad = !none && !(v >= min && v <= max);
      input.classList.toggle("bad", bad);
      if (!bad) this.edit(key, (doc) => set(none ? empty : v / scale, doc));
    });
    const show = () => {
      const v = get();
      if (document.activeElement !== input) input.value = v === null || v === undefined ? "" : String(+(v * scale).toFixed(digits));
    };
    input.addEventListener("blur", () => { input.classList.remove("bad"); show(); });
    this.live(show);
    return this.row(label, input, unit, hint);
  }

  text({ label, key, get, set, max = 80 }) {
    const input = h("input", { type: "text", maxLength: max, disabled: this.readonly });
    input.addEventListener("input", () => { if (input.value.trim()) this.edit(key, (doc) => set(input.value.trim(), doc)); });
    this.live(() => { if (document.activeElement !== input) input.value = get() ?? ""; });
    input.addEventListener("blur", () => { input.value = get() ?? ""; }); // a name can't be empty
    return label ? this.row(label, input) : input;
  }

  // options: [[value, label, group]] or a function that returns them
  select({ label, key, get, set, options, hint }) {
    const sel = h("select", { disabled: this.readonly });
    let shown = "";
    this.live(() => {
      const list = typeof options === "function" ? options() : options, now = JSON.stringify(list);
      if (now !== shown) {
        const groups = new Map();
        sel.replaceChildren(...list.flatMap(([v, text, group]) => {
          const o = h("option", { value: String(v), text });
          if (!group) return [o];
          if (groups.has(group)) { groups.get(group).append(o); return []; }
          groups.set(group, h("optgroup", { label: group }, o));
          return [groups.get(group)];
        }));
      }
      shown = now;
      sel.value = String(get());
    });
    sel.addEventListener("change", () => { this.edit(key, (doc) => set(sel.value, doc)); sel.blur(); });
    return label ? this.row(label, sel, "", hint) : sel;
  }

  check({ label, key, get, set, hint }) {
    const box = h("input", { type: "checkbox", disabled: this.readonly });
    box.addEventListener("change", () => this.edit(key, (doc) => set(box.checked, doc)));
    this.live(() => { box.checked = !!get(); });
    return h("label", { class: "chk", title: hint }, box, ` ${label}`);
  }

  // A line of text that follows the document or the server's report.
  output(label, fn, cls = "") {
    const b = h("b", {}), line = h("div", { class: `ed-out ${cls}` }, h("span", { text: label }), b);
    this.live(() => { const v = fn(); line.classList.toggle("hidden", v === null || v === undefined); b.textContent = v ?? ""; });
    return line;
  }
}

export function section(title, ...kids) { return h("section", { class: "ed-section" }, title ? h("h3", { text: title }) : null, ...kids); }
export function button(text, onclick, props = {}) { return h("button", { type: "button", class: "ed-button", onclick, text, ...props }); }
