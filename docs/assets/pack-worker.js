/* Runs one backpack's engine away from the page, so that a long job can be stopped. */
let mod;
const load = pack => mod ||= fetch(`engines/${pack}.wasm`).then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then(b => WebAssembly.compile(b));

onmessage = async ({ data: { pack, cmd, picture } }) => {
  let w;
  try { w = (await WebAssembly.instantiate(await load(pack))).exports; } catch (e) { mod = null; postMessage({ broken: String(e) }); return; }
  const put = b => { const at = w.pack_input(b.length); new Uint8Array(w.memory.buffer, at, b.length).set(b); };
  const out = n => { const at = w.pack_output(); return new Uint8Array(w.memory.buffer, at, n).slice(); };
  const text = new TextEncoder();
  try {
    if (picture) { put(new Uint8Array(picture)); w.pack_picture(); }
    put(text.encode(JSON.stringify(cmd)));
    const answer = JSON.parse(new TextDecoder().decode(out(w.pack_run())));
    const file = answer.view?.media.find(m => m.label === "sound" || m.label === "stl"), extra = {}, move = [];
    if (file) { put(text.encode(file.id)); const n = w.pack_media(), bytes = out(n); extra.name = file.name; if (file.label === "stl") { extra.mesh = mesh(bytes); move.push(extra.mesh.at.buffer, extra.mesh.dir.buffer); } extra.file = bytes.buffer; move.push(bytes.buffer); }
    postMessage({ ...answer, ...extra }, move);
  } catch (e) { postMessage({ result: { ok: false, error: "The engine failed on this command." } }); }
};

/* An STL has one direction for each triangle. Curved faces need one for each corner: the mean of its neighbors that nearly agree. */
function mesh(bytes) {
  const d = new DataView(bytes.buffer), n = d.getUint32(80, true), at = new Float32Array(n * 9), dir = new Float32Array(n * 9), face = new Float32Array(n * 3), area = new Float32Array(n), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 9; k++) { const v = at[i * 9 + k] = d.getFloat32(96 + i * 50 + k * 4, true), a = k % 3; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
    const p = i * 9, ux = at[p + 3] - at[p], uy = at[p + 4] - at[p + 1], uz = at[p + 5] - at[p + 2], vx = at[p + 6] - at[p], vy = at[p + 7] - at[p + 1], vz = at[p + 8] - at[p + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx, l = Math.hypot(x, y, z) || 1;
    face.set([x / l, y / l, z / l], i * 3); area[i] = l;
  }
  const size = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1, grid = 131000 / size, first = new Map(), next = new Int32Array(n * 3).fill(-1), key = new Float64Array(n * 3);
  for (let c = 0; c < n * 3; c++) { const k = key[c] = (Math.round((at[c * 3] - lo[0]) * grid) * 131072 + Math.round((at[c * 3 + 1] - lo[1]) * grid)) * 131072 + Math.round((at[c * 3 + 2] - lo[2]) * grid); next[c] = first.get(k) ?? -1; first.set(k, c); }
  for (let c = 0; c < n * 3; c++) {
    const f = (c / 3 | 0) * 3; let x = 0, y = 0, z = 0;
    for (let o = first.get(key[c]), max = 0; o >= 0 && max < 40; o = next[o], max++) { const g = (o / 3 | 0) * 3; if (face[f] * face[g] + face[f + 1] * face[g + 1] + face[f + 2] * face[g + 2] > .8) { const w = area[g / 3]; x += w * face[g]; y += w * face[g + 1]; z += w * face[g + 2]; } }
    const l = Math.hypot(x, y, z) || 1; dir.set([x / l, y / l, z / l], c * 3);
  }
  return { at, dir, lo, hi };
}
