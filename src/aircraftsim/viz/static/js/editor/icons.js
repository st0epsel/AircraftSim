// Small pictures of the kinds of components, 16 x 16, drawn with the colour of the text.
const NS = "http://www.w3.org/2000/svg";
const F = "fill", S = "stroke"; // filled or drawn as a line
const SHAPES = {
  battery: [[F, "M1.5 4.5h11v7h-11z"], [F, "M13.2 6.5h1.6v3h-1.6z"]],
  esc: [[S, "M4 4h8v8H4z"], [S, "M6 1.5V4M10 1.5V4M6 12v2.5M10 12v2.5M1.5 6H4M1.5 10H4M12 6h2.5M12 10h2.5"]],
  motor: [[F, "M3 4h8v8H3z"], [F, "M11.5 7h3.5v2h-3.5z"], [S, "M1.5 5.5v5"]],
  propeller: [[F, "M8 7C6.5 4.5 6.7 2 8 .8 9.3 2 9.5 4.5 8 7zM8 9c1.5 2.5 1.3 5 0 6.2C6.7 14 6.5 11.5 8 9z"], [S, "M8 6.7a1.3 1.3 0 1 0 .01 0z"]],
  thruster: [[F, "M2 4.5h6v7H2z"], [S, "M9.5 8h5M12 5.5 14.5 8 12 10.5"]],
  servo: [[F, "M2 6h9v8H2z"], [S, "M7.5 5.5V3.5M7.5 3.5 14 2"]],
  receiver: [[F, "M3 8.5h10V14H3z"], [S, "M5 8.5 3 2M11 8.5 13 2"]],
  ballast: [[F, "M4 6h8l2 8H2z"], [S, "M8 6a2 2 0 1 0-.01 0z"]],
  weight: [[S, "M8 5.5a2 2 0 1 0-.01 0z"], [S, "M4 6h8l2 8H2z"]],
  light: [[F, "M8 5a3 3 0 1 0 .01 0z"], [S, "M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.5 1.5M11.5 11.5 13 13M13 3l-1.5 1.5M4.5 11.5 3 13"]],
  camera: [[F, "M1.5 5h9v7h-9z"], [F, "M11.5 7.5 15 5.5v6l-3.5-2z"]],
  chase: [[S, "M1.5 4h8v6h-8z"], [S, "M9.5 6 13 4.5v5L9.5 8"], [S, "M3 13.5h10M5 12l-2 1.5L5 15"]],
};

// color: of this one component, instead of that of its kind (lights)
export function icon(kind, color = "") {
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16"); svg.setAttribute("class", `ico ${kind}`); svg.setAttribute("aria-hidden", "true");
  if (color) svg.style.color = color;
  for (const [how, d] of SHAPES[kind] || SHAPES.ballast) {
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", d); p.setAttribute("class", how);
    svg.append(p);
  }
  return svg;
}
