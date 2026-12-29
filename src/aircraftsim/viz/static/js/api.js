// Requests to the server's editor routes. Errors carry the server's readable message.
export async function api(path, { method = "GET", json, body } = {}) {
  const headers = { "X-AircraftSim": "1" }; // pages of other sites can't send this
  if (json !== undefined) headers["Content-Type"] = "application/json";
  let r;
  try {
    r = await fetch(`/api${path}`, { method, headers, body: json !== undefined ? JSON.stringify(json) : body });
  } catch { throw new Error("no connection to the simulator"); }
  if (r.ok) return r.json();
  let detail;
  try { detail = (await r.json()).detail; } catch { /* no JSON */ }
  throw new Error(typeof detail === "string" ? detail : `error ${r.status}`);
}
