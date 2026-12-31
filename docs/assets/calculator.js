/* The calculator of the CGRM page: turns lines of text into commands, and runs them in the CGRM engine. */
{
  const $ = s => document.querySelector(s), here = document.currentScript.src;
  const PRESETS = [
    ["A pendulum, with its uncertainty", "L = 145 ± 0.4 cm\n2*pi*sqrt(L/g_0)"],
    ["Is 73 × 89 + 14 equal to 6,510?", "73*89+14 == 6510"],
    ["Energy of 84.5 kg, moving and up high", "m = 84.5 kg\nv = 27.3 m/s\nh = 18.4 m\n0.5*m*v**2 + m*g_0*h"],
    ["Two huge numbers that nearly cancel", "999983*999979 - 999981**2 + 1/7"],
    ["5 m + 3 s", "d = 5 m\nt = 3 s\nd + t"],
    ["A gas at −300 °C", "T = -300 °C\nT"],
  ];
  $("#presets").innerHTML = PRESETS.map(([n], i) => `<button class="preset-btn" type="button" data-p="${i}">${n}</button>`).join("");

  let engine;
  const load = () => engine ||= fetch(new URL("engines/cgrm.wasm", here)).then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then(b => WebAssembly.compile(b)).catch(e => { engine = null; throw e; });
  const start = mod => {
    const w = new WebAssembly.Instance(mod).exports;
    return cmd => {
      const bytes = new TextEncoder().encode(JSON.stringify(cmd)), at = w.cgrm_input(bytes.length);
      new Uint8Array(w.memory.buffer, at, bytes.length).set(bytes);
      const n = w.cgrm_execute(), { latency_ms, ...out } = JSON.parse(new TextDecoder().decode(new Uint8Array(w.memory.buffer, w.cgrm_output(), n)));
      return out;
    };
  };
  const VALUE = /^([A-Za-z_]\w*)\s*=\s*([-−]?[\d.]+(?:e[-+]?\d+)?)\s*(?:(?:±|\+\/?-)\s*([\d.]+(?:e[-+]?\d+)?))?\s*((?:[A-Za-zµμΩ°%].*)?)$/i;
  const parse = text => text.split("\n").map(l => l.trim()).filter(Boolean).map(l => {
    const m = l.match(VALUE);
    if (!m) return { op: "eval", code: l.replace(/×/g, "*").replace(/−/g, "-").replace(/(\d),(?=\d{3})/g, "$1") };
    const c = { op: "assert", s: m[1], r: "value", o: Number(m[2].replace("−", "-")) };
    if (m[3]) c.err = Number(m[3]);
    if (m[4]) c.unit = m[4].replace(/°\s*C/, "degC").trim();
    return c;
  });
  const num = (x, o) => { const a = Math.abs(x); return (a && (a >= 1e12 || a < 1e-4) ? x.toExponential(6).replace(/\.?0+e/, "e") : x.toLocaleString("en-US", o)).replace("-", "−"); };
  const say = r => {
    if (!r.ok) return r.error.replace(/^ERR_\w+:\s*/, "").split(" | HINT:")[0];
    if (r.kind === "bool") return r.value ? "Yes" : "No";
    const u = r.unit ? " " + r.unit : "", e = r.err_rss ?? r.err;
    if (typeof r.value !== "number") return JSON.stringify(r.value);
    if (!e) return num(r.value, { maximumSignificantDigits: 10 }) + u;
    const d = Math.min(12, Math.max(0, -Math.floor(Math.log10(e)))), f = { minimumFractionDigits: d, maximumFractionDigits: d };
    return `${num(r.value, f)} ± ${num(e, f)}${u}`;
  };
  const run = async () => {
    const cmds = parse($("#calc").value), ans = $("#ans");
    if (!cmds.length) { ans.textContent = "Write a value or a formula first."; return; }
    let ex;
    try { ex = start(await load()); } catch { ans.textContent = "The engine didn’t load. Reload the page to try again."; return; }
    let r;
    for (const c of cmds) { try { r = ex(c); } catch { r = { ok: false, error: "The calculation needs more memory than this page allows." }; } if (!r.ok) break; }
    const hint = !r.ok && r.error.split(" | HINT: ")[1], from = Object.keys(r.error_budget || {});
    ans.textContent = say(r);
    ans.classList.toggle("refused", !r.ok);
    $("#why").textContent = hint || (r.notes || [])[0] || (from.length ? `The uncertainty comes from ${from.join(", ")}.` : "");
    $("#cmd").textContent = "[\n  " + cmds.map(c => JSON.stringify(c)).join(",\n  ") + "\n]";
    $("#raw").textContent = JSON.stringify(r, null, 2);
  };
  $("#presets").addEventListener("click", e => { const b = e.target.closest("[data-p]"); if (b) { $("#calc").value = PRESETS[b.dataset.p][1]; run(); } });
  $("#go").addEventListener("click", run);
  $("#calc").addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run(); });
  $("#cmd").textContent = "[\n  " + parse($("#calc").value).map(c => JSON.stringify(c)).join(",\n  ") + "\n]";


  document.querySelectorAll("#try details").forEach(d => d.addEventListener("toggle", () => { if (!$("#raw").textContent) run(); }));
}
