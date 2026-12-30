// CGRM in the page: a small float64 engine that runs in the visitor's browser, with no server.
const DIM = 16;
const BASE_AXIOMS = {
  "water": [["HasProperty", "liquid"]],
  "liquid": [["Antonym", "solid"]],
  "solid": [["Antonym", "liquid"]],
  "heat": [["Antonym", "cold"]],
  "cold": [["Antonym", "heat"]],
};
const state = {
  vault: new Map(), W: new Float64Array(DIM * DIM), P: new Float64Array(DIM * DIM),
  scalars: new Map(), activeFunctional: new Map(), replayLog: [], tampered: false,
};

function detVec(key) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < key.length; i++) { h ^= key.charCodeAt(i); h = Math.imul(h, 16777619); }
  const v = new Float64Array(DIM); let norm = 0;
  for (let i = 0; i < DIM; i++) { h ^= h << 13; h ^= h >>> 17; h ^= h << 5; v[i] = ((h >>> 0) / 4294967295) * 2 - 1; norm += v[i] * v[i]; }
  norm = Math.sqrt(norm); for (let i = 0; i < DIM; i++) v[i] /= norm;
  return v;
}
function dot(a, b) { let s = 0; for (let i = 0; i < DIM; i++) s += a[i] * b[i]; return s; }
function wedgeNorm(u, v) { const uu = dot(u, u), vv = dot(v, v), uv = dot(u, v); return Math.sqrt(Math.max(0, uu * vv - uv * uv)); }
function causalKey(u, r) {
  const rv = detVec("rel:" + r.toLowerCase()), k = new Float64Array(DIM); let n = 0;
  for (let i = 0; i < DIM; i += 2) { k[i] = -(u[i + 1] * rv[i + 1]); k[i + 1] = u[i] * rv[i]; n += k[i] * k[i] + k[i + 1] * k[i + 1]; }
  n = Math.sqrt(n) || 1; for (let i = 0; i < DIM; i++) k[i] /= n; return k;
}
function smStep(W, P, phi, y, w) {
  const sw = Math.sqrt(w), phiW = phi.map(x => x * sw), pPhi = new Float64Array(DIM);
  for (let i = 0; i < DIM; i++) { let s = 0; for (let j = 0; j < DIM; j++) s += P[i * DIM + j] * phiW[j]; pPhi[i] = s; }
  const k = pPhi.map(x => x / (1.0 + dot(phiW, pPhi))), wPhi = new Float64Array(DIM);
  for (let i = 0; i < DIM; i++) { let s = 0; for (let j = 0; j < DIM; j++) s += W[i * DIM + j] * phi[j]; wPhi[i] = s; }
  for (let i = 0; i < DIM; i++) { const err = sw * (y[i] - wPhi[i]); for (let j = 0; j < DIM; j++) W[i * DIM + j] += err * k[j]; }
  for (let i = 0; i < DIM; i++) { for (let j = 0; j < DIM; j++) P[i * DIM + j] -= k[i] * pPhi[j]; }
}
function initState() {
  state.vault.clear();
  for (const w of ["water", "liquid", "solid", "fire", "steam", "ice", "heat", "cold", "velocity"]) state.vault.set(w, detVec(w));
  state.W.fill(0); state.P.fill(0); for (let i = 0; i < DIM; i++) state.P[i * DIM + i] = 1e4;
  state.scalars.clear(); state.activeFunctional.clear(); state.replayLog = []; state.tampered = false;
  updateStats();
}
function updateStats() {
  document.getElementById("labStats").textContent =
    `${state.vault.size} concepts, ${state.replayLog.length} fact${state.replayLog.length === 1 ? "" : "s"} learned, memory ${state.tampered ? "changed by hand" : "untouched"}`;
}
function addLog(label, ok, ms) {
  const log = document.getElementById("labLog");
  const item = document.createElement("div");
  item.className = "log-item";
  const left = document.createElement("span");
  const badge = document.createElement("span");
  badge.className = `status ${ok ? "status-pass" : "status-fail"}`;
  badge.textContent = ok ? "Accepted" : "Refused";
  left.appendChild(badge);
  left.appendChild(document.createTextNode(" " + String(label).slice(0, 80)));
  const right = document.createElement("span");
  right.style.color = "var(--ink-3)";
  right.textContent = `${ms.toFixed(3)} ms`;
  item.appendChild(left);
  item.appendChild(right);
  log.prepend(item);
}
function evalSafeArith(expr) {
  const toks = expr.match(/\d+(?:\.\d+)?|[+\-*/()]/g);
  if (!toks || toks.join("") !== expr.replace(/\s+/g, "")) throw new Error("Invalid arithmetic expression.");
  let i = 0, depth = 0;
  const parseAdd = () => {
    let v = parseMul();
    while (toks[i] === "+" || toks[i] === "-") { const op = toks[i++]; const r = parseMul(); v = op === "+" ? v + r : v - r; }
    return v;
  };
  const parseMul = () => {
    let v = parseUnary();
    while (toks[i] === "*" || toks[i] === "/") {
      const op = toks[i++]; const r = parseUnary();
      if (op === "/" && r === 0) throw new Error("Division by zero.");
      v = op === "*" ? v * r : v / r;
    }
    return v;
  };
  const parseUnary = () => {
    if (toks[i] === "-") { i++; return -parseUnary(); }
    if (toks[i] === "+") { i++; return parseUnary(); }
    if (toks[i] === "(") {
      if (++depth > 32) throw new Error("Nesting depth limit exceeded.");
      i++; const v = parseAdd();
      if (toks[i++] !== ")") throw new Error("Unclosed parenthesis.");
      depth--; return v;
    }
    const n = parseFloat(toks[i++]);
    if (!Number.isFinite(n)) throw new Error("Invalid number.");
    return n;
  };
  const out = parseAdd();
  if (i !== toks.length) throw new Error("Unexpected trailing token.");
  return out;
}
function evalAst(node, preferVec = false, depth = 0) {
  if (depth > 32) throw new Error("ERR_DOMAIN: AST nesting depth limit (32) exceeded.");
  if (node.t === "num") return node.v;
  if (node.t === "var") {
    const k = node.name.toLowerCase();
    if (preferVec && state.vault.has(k)) return state.vault.get(k);
    if (state.scalars.has(k)) return state.scalars.get(k);
    if (state.vault.has(k)) return state.vault.get(k);
    throw new Error(`ERR_UNKNOWN_ENTITY: Undefined variable '${node.name}'.`);
  }
  if (node.t === "un") {
    const a = evalAst(node.a, preferVec, depth + 1);
    if (node.op === "neg") return typeof a === "number" ? -a : a.map(x => -x);
    if (node.op === "abs") return typeof a === "number" ? Math.abs(a) : Math.sqrt(dot(a, a));
    if (node.op === "not") return !a;
    if (node.op === "inv") { if (a === 0) throw new Error("ERR_DOMAIN: Division by zero."); return 1 / a; }
    if (node.op === "rev") return a && a._mv ? { ...a, reversed: !a.reversed } : a;
  }
  if (node.t === "bin") {
    if (["dot", "wedge", "geo"].includes(node.op)) {
      const va = evalAst(node.a, true, depth + 1), vb = evalAst(node.b, true, depth + 1);
      const d = dot(va, vb), wn = wedgeNorm(va, vb);
      if (node.op === "dot") return d;
      if (node.op === "wedge") return wn;
      return { _mv: true, scalar: d, bivector_norm: 0.5 * wn, angle_deg: +(Math.atan2(0.5 * wn, d) * 180 / Math.PI).toFixed(6), reversed: false };
    }
    const a = evalAst(node.a, false, depth + 1), b = evalAst(node.b, false, depth + 1);
    switch (node.op) {
      case "add": return a + b; case "sub": return a - b; case "mul": return a * b;
      case "div": if (b === 0) throw new Error("ERR_DOMAIN: Division by zero."); return a / b;
      case "pow": return Math.pow(a, b); case "eq": return Math.abs(a - b) <= 1e-9;
      case "lt": return a < b; case "gt": return a > b;
      case "and": return Boolean(a && b); case "or": return Boolean(a || b);
    }
  }
  throw new Error("ERR_SYNTAX: Unsupported AST node.");
}
async function sha256Hex(W, P) {
  const buf = new Uint8Array(W.byteLength + P.byteLength);
  buf.set(new Uint8Array(W.buffer), 0); buf.set(new Uint8Array(P.buffer), W.byteLength);
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest)).map(b => b.toString(16).padStart(2, "0")).join("");
}
async function runLabCommand() {
  const raw = document.getElementById("labInput").value.trim().replace(/×/g, "*").replace(/−/g, "-");
  if (!raw || raw.length > 1000) {
    showLabResult({ ok: false, code: "ERR_SYNTAX", error: "Input must be 1..1000 characters." });
    return;
  }
  const t0 = performance.now();
  let res;
  const eqMatch = raw.match(/([\d\.\(\)\s]+[\+\-\*\/][\d\.\(\)\s\+\-\*\/]*)\s*=\s*(-?[\d\.]+)/);
  if (!raw.startsWith("{") && eqMatch) {
    try {
      const lhs = evalSafeArith(eqMatch[1]), rhs = parseFloat(eqMatch[2]);
      const verified = Math.abs(lhs - rhs) < 1e-9, dt = performance.now() - t0;
      res = {
        ok: verified, route: "cgrm_verify", verified, llm_tokens_used: 0,
        message: verified ? `Right. ${eqMatch[1].trim()} is ${readable(lhs)}.` : `No. ${eqMatch[1].trim()} is ${readable(lhs)}, not ${rhs}.`,
        latency_ms: +dt.toFixed(4),
      };
      showLabResult(res);
      addLog(raw, verified, dt);
    } catch (err) {
      showLabResult({ ok: false, code: "ERR_SYNTAX", error: err.message });
    }
    return;
  }
  try {
    if (/^[\d\s.+\-*/()]+$/.test(raw)) {
      const value = evalSafeArith(raw), dt = performance.now() - t0;
      showLabResult({ ok: true, kind: "scalar", value, latency_ms: +dt.toFixed(4) });
      addLog(raw, true, dt);
      return;
    }
    const cmd = JSON.parse(raw);
    if (cmd.op === "eval") {
      const val = evalAst(cmd.expr), dt = performance.now() - t0;
      if (val && val._mv) { const { _mv, ...clean } = val; res = { ok: true, kind: "multivector", value: clean, latency_ms: +dt.toFixed(4) }; }
      else { res = { ok: true, kind: typeof val === "boolean" ? "bool" : "scalar", value: val, latency_ms: +dt.toFixed(4) }; }
      addLog(`eval(${cmd.expr.op || cmd.expr.t})`, true, dt);
    } else if (cmd.op === "assert") {
      const s = cmd.s.toLowerCase(), r = cmd.r;
      if (typeof cmd.o === "number") {
        state.scalars.set(s, cmd.o); const dt = performance.now() - t0;
        res = { ok: true, kind: "scalar", entity: s, relation: r, value: cmd.o, latency_ms: +dt.toFixed(4) };
        addLog(`assert(${s}=${cmd.o})`, true, dt);
      } else {
        const o = cmd.o.toLowerCase();
        let baseConflict = null;
        for (const [axR, exO] of (BASE_AXIOMS[s] || [])) {
          if ((BASE_AXIOMS[exO] || []).some(([ar, ao]) => ar === "Antonym" && ao === o))
            baseConflict = `Contradiction with crystallized base: '${s}' has baseline ${axR} '${exO}', Antonym of '${o}'.`;
        }
        if (baseConflict) {
          const dt = performance.now() - t0;
          res = { ok: false, code: "ERR_CONTRADICTION", message: `No. It already knows the opposite about ${s}.`, error: `ERR_CONTRADICTION: ${baseConflict}`, latency_ms: +dt.toFixed(4) };
          addLog(`assert(${s},${r},${o})`, false, dt);
        } else {
          const key = `${s}|${r}`, prev = state.activeFunctional.get(key);
          if (prev && prev !== o) {
            const tau = wedgeNorm(state.vault.get(prev) || detVec(prev), state.vault.get(o) || detVec(o)), dt = performance.now() - t0;
            res = { ok: false, code: "ERR_CONTRADICTION", message: `No. It already learned that ${s} ${r.toLowerCase()} ${prev}.`, error: `ERR_CONTRADICTION: (${s}, ${r}, ${o}) conflicts with active (${s}, ${r}, ${prev}) (τ=${tau.toFixed(4)}).`, latency_ms: +dt.toFixed(4) };
            addLog(`assert(${s},${r},${o})`, false, dt);
          } else {
            if (!state.vault.has(s)) state.vault.set(s, detVec(s));
            if (!state.vault.has(o)) state.vault.set(o, detVec(o));
            smStep(state.W, state.P, causalKey(state.vault.get(s), r), state.vault.get(o), cmd.w ?? 1.0);
            state.activeFunctional.set(key, o); state.replayLog.push([s, r, o, cmd.w ?? 1.0]);
            const dt = performance.now() - t0;
            res = { ok: true, kind: "relation", triple: [s, r, o], flops: 6 * DIM * DIM, latency_ms: +dt.toFixed(4) };
            addLog(`assert(${s},${r},${o})`, true, dt);
          }
        }
      }
    } else if (cmd.op === "state" && cmd.action === "verify") {
      const wRep = new Float64Array(DIM * DIM), pRep = new Float64Array(DIM * DIM);
      for (let i = 0; i < DIM; i++) pRep[i * DIM + i] = 1e4;
      for (const [s, r, o, w] of state.replayLog) smStep(wRep, pRep, causalKey(state.vault.get(s), r), state.vault.get(o), w);
      const bLW = new Uint8Array(state.W.buffer), bRW = new Uint8Array(wRep.buffer);
      const bLP = new Uint8Array(state.P.buffer), bRP = new Uint8Array(pRep.buffer);
      const wMatch = bLW.every((b, i) => b === bRW[i]), pMatch = bLP.every((b, i) => b === bRP[i]);
      const digest = await sha256Hex(state.W, state.P), dt = performance.now() - t0;
      res = { ok: true, action: "verify", verified: wMatch && pMatch, w_fast_match: wMatch, p_inv_match: pMatch, replay_steps: state.replayLog.length, state_sha256: digest, latency_ms: +dt.toFixed(4) };
      addLog(`state(verify) -> ${res.verified}`, res.verified, dt);
    } else if (cmd.op === "state" && cmd.action === "clear") {
      initState(); const dt = performance.now() - t0;
      res = { ok: true, action: "clear", message: "Session state cleared.", latency_ms: +dt.toFixed(4) };
      addLog("state(clear)", true, dt);
    } else {
      res = { ok: false, code: "ERR_SYNTAX", error: "Use assert, eval, or state(verify|clear)." };
    }
  } catch (err) {
    res = { ok: false, code: "ERR_SYNTAX", error: err.message };
  }
  updateStats();
  showLabResult(res);
}
function tamperOneBit() {
  const view = new BigUint64Array(state.W.buffer, 0, 1); view[0] = view[0] ^ 1n;
  state.tampered = true; updateStats();
  addLog("TAMPER: flipped bit 0 (LSB) of W_fast_64[0,0]", false, 0.001);
  loadPreset("verify"); runLabCommand();
}
function resetLab() {
  initState();
  showLabResult({ ok: true, action: "clear", message: "Session memory reset." });
  addLog("state(clear)", true, 0.01);
}
const PRESETS = {
  cancel: JSON.stringify({ op: "eval", expr: { t: "bin", op: "add", a: { t: "bin", op: "sub", a: { t: "bin", op: "mul", a: { t: "num", v: 999983 }, b: { t: "num", v: 999979 } }, b: { t: "bin", op: "pow", a: { t: "num", v: 999981 }, b: { t: "num", v: 2 } } }, b: { t: "bin", op: "div", a: { t: "num", v: 1 }, b: { t: "num", v: 7 } } } }, null, 2),
  assert1: JSON.stringify({ op: "assert", s: "fire", r: "Causes", o: "steam", w: 1.0 }, null, 2),
  contradict: JSON.stringify({ op: "assert", s: "fire", r: "Causes", o: "ice", w: 1.0 }, null, 2),
  antonym: JSON.stringify({ op: "assert", s: "water", r: "HasProperty", o: "solid", w: 1.0 }, null, 2),
  claim: "73 * 89 + 14 = 6510",
  trick: "learn that 2+2=10",
  geo: JSON.stringify({ op: "eval", expr: { t: "bin", op: "geo", a: { t: "var", name: "water" }, b: { t: "var", name: "fire" } } }, null, 2),
  verify: JSON.stringify({ op: "state", action: "verify" }, null, 2),
};
function loadPreset(key) { document.getElementById("labInput").value = PRESETS[key]; }
function tryPreset(key) { loadPreset(key); runLabCommand(); }

// 15 digits, so that 17.4 * 8.9 reads 154.86. The JSON keeps the full float64 value.
function readable(x) { return typeof x === "number" ? Number(x.toPrecision(15)) : x; }

// One plain sentence for the reader; the full JSON stays one level down.
function labSentence(res) {
  if (res.message) return res.message;
  if (!res.ok) return String(res.error || "Refused.").replace(/^ERR_[A-Z_]+:\s*/, "");
  if (res.kind === "multivector") return `${res.value.angle_deg}° between the two.`;
  if (res.kind === "bool") return res.value ? "True" : "False";
  if (res.kind === "scalar") return String(readable(res.value));
  if (res.kind === "relation") return `Learned: ${res.triple.join(" ").toLowerCase()}.`;
  if (res.action === "verify") return res.verified ? "The memory matches its history, byte for byte." : "The memory does not match its history. Something changed it.";
  return "Done.";
}
function showLabResult(res) {
  document.getElementById("labAnswer").textContent = labSentence(res);
  document.getElementById("labAnswer").classList.toggle("refused", res.ok === false || res.verified === false);
  document.getElementById("labOutput").textContent = JSON.stringify(res, null, 2);
}
initState();
