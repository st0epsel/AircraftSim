// A grip to sort the rows of a list by: drag it, or focus it and use arrow up and down.
import { h } from "./editor/forms.js";

// list: the element that scrolls and holds the rows, row: the one that moves, done(byKey): called
// when the order has changed. Rows that must stay below all others have the class "fixed".
export function grip(list, row, done) {
  const g = h("button", { type: "button", class: "ed-grip", title: "Drag to sort", "aria-label": "Move up or down in the list", text: "≡", onclick: (e) => e.stopPropagation() });
  let held = false;
  const last = () => list.querySelector(":scope > .fixed");
  g.addEventListener("pointerdown", (e) => { if (e.button) return; e.preventDefault(); held = true; g.setPointerCapture(e.pointerId); row.classList.add("held"); });
  g.addEventListener("pointermove", (e) => {
    if (!held) return;
    const box = list.getBoundingClientRect();
    if (e.clientY < box.top + 20) list.scrollTop -= 8; else if (e.clientY > box.bottom - 20) list.scrollTop += 8;
    const before = [...list.children].find((x) => { const r = x.getBoundingClientRect(); return x !== row && !x.classList.contains("fixed") && e.clientY < r.top + r.height / 2; }) || last();
    if (before !== row.nextElementSibling) { list.insertBefore(row, before); if (!g.hasPointerCapture(e.pointerId)) g.setPointerCapture(e.pointerId); }
  });
  const drop = () => { if (held) { held = false; row.classList.remove("held"); done(false); } };
  for (const t of ["pointerup", "pointercancel"]) g.addEventListener(t, drop);
  g.addEventListener("keydown", (e) => {
    const other = { ArrowUp: row.previousElementSibling, ArrowDown: row.nextElementSibling }[e.key];
    if (!other || other.classList.contains("fixed")) return;
    e.preventDefault();
    if (e.key === "ArrowUp") other.before(row); else other.after(row);
    g.focus(); // moving it took the focus away
    done(true);
  });
  return g;
}
