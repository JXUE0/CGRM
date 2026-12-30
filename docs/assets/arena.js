// Live comparison: the same model answers twice, alone and with CGRM (see worker/index.js).
const ARENA_PRESETS = {
  pendulum: "Pendulum L = 1.45 +/- 0.004, g = 9.80665 +/- 0.005. Compute T = 2 * 3.141592653589793 * sqrt(L / g) and its exact RSS uncertainty.",
  cancel: "Compute exactly ((9999991 * 9999989) - (9999990 ** 2)) + (sqrt(137) / log(7.5)) to 6 decimal places.",
  decay: "Radioactive decay N0 = 2500 +/- 15, lam = 0.087 +/- 0.0025, t = 14.3 +/- 0.08. Compute N = N0 * exp(-(lam * t)) and its RSS error.",
  bitwise: "For e = 0x510e527f, compute SHA-256 Sigma1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25) in 32-bit hex.",
  dipole: "Electric dipole with charges +1 and -1 at x = -0.55 and x = +0.55. Compute V = 1/sqrt((0.2 + 0.55)**2 + 0.3**2) - 1/sqrt((0.2 - 0.55)**2 + 0.3**2) at (0.2, 0.3), explain the equipotential contours briefly, and draw the potential on CGRM canvas.",
  wave: "Compute 0.5 + 0.25*(cos(28*0.35) + cos(28*0.35)), the brightness where two waves meet. Explain constructive interference briefly, and draw the interference pattern of two sources on CGRM canvas."
};
let turnstileToken = "";
function onTurnstileOk(token) {
  turnstileToken = token;
  document.getElementById("arenaStatus").textContent = "Ready to run.";
}
function onTurnstileExpired() {
  turnstileToken = "";
  document.getElementById("arenaStatus").textContent = "The human check expired. Please do it again.";
}
function cleanLatexForDisplay(txt) {
  return String(txt || "")
    .replace(/\\\[|\\\]|\\\(|\\\)/g, "")
    .replace(/\\times/g, "×").replace(/\\pm/g, "±").replace(/\\approx/g, "≈")
    .replace(/\\pi/g, "π").replace(/\\sqrt\{([^}]+)\}/g, "√($1)")
    .replace(/\\frac\{([^}]+)\}\{([^}]+)\}/g, "($1) / ($2)")
    .replace(/\\text\{([^}]+)\}/g, "$1")
    .trim();
}
// Safe zero-eval CGRM-Canvas AST renderer (16:9 float64 in-browser + WebCrypto SHA-256)
function parseCanvasDslBrowser(src) {
  const cleaned = String(src || "").split("\n").map((l) => l.replace(/(#|\/\/).*$/, "")).join("\n");
  const rx = /\s+|([;\n]+)|((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|(\*\*|==|!=|<=|>=|[+\-*/%<>(),=?:])|([A-Za-z_][A-Za-z0-9_]*)/g;
  const toks = []; let idx = 0;
  while (idx < cleaned.length) {
    rx.lastIndex = idx; const m = rx.exec(cleaned);
    if (!m || m.index !== idx) throw new Error("Canvas DSL syntax near " + cleaned.slice(idx, idx + 14));
    idx = rx.lastIndex;
    if (m[1]) toks.push({ t: "SEP", v: ";" });
    else if (m[2]) toks.push({ t: "NUM", v: parseFloat(m[2]) });
    else if (m[3]) toks.push({ t: "OP", v: m[3] });
    else if (m[4]) toks.push({ t: ["and", "or", "not"].includes(m[4]) ? "KW" : "ID", v: m[4] });
  }
  if (toks.length > 700) throw new Error("Canvas DSL token limit exceeded.");
  toks.push({ t: "EOF", v: "" });
  let pos = 0, depth = 0;
  const peek = (o = 0) => toks[pos + o] || { t: "EOF", v: "" };
  const eat = () => toks[pos++];
  const expectOp = (v) => { const t = eat(); if (t.t !== "OP" || t.v !== v) throw new Error("Expected " + v); };
  const DECL_KW = new Set(["let", "var", "const", "float", "double"]);
  const isAssignStart = () => (
    (peek(0).t === "ID" && peek(1).t === "OP" && peek(1).v === "=") ||
    (peek(0).t === "ID" && DECL_KW.has(peek(0).v.toLowerCase()) && peek(1).t === "ID" && peek(2).t === "OP" && peek(2).v === "=")
  );
  const pStmt = () => {
    if (peek(0).t === "ID" && DECL_KW.has(peek(0).v.toLowerCase()) && peek(1).t === "ID" && peek(2).t === "OP" && peek(2).v === "=") eat();
    if (peek(0).t === "ID" && peek(1).t === "OP" && peek(1).v === "=") { const tgt = eat().v; eat(); return { tgt: tgt.toLowerCase(), expr: pTernary() }; }
    return { tgt: null, expr: pTernary() };
  };
  const pTernary = () => {
    let n = pOr();
    if (peek().t === "OP" && peek().v === "?") {
      eat(); const tr = pTernary(); expectOp(":"); const fl = pTernary();
      return { k: "ter", op: "cond", a: n, b: tr, c: fl };
    }
    return n;
  };
  const pOr = () => { let n = pAnd(); while (peek().t === "KW" && peek().v === "or") { eat(); n = { k: "bin", op: "or", a: n, b: pAnd() }; } return n; };
  const pAnd = () => { let n = pCmp(); while (peek().t === "KW" && peek().v === "and") { eat(); n = { k: "bin", op: "and", a: n, b: pCmp() }; } return n; };
  const pCmp = () => { let n = pAdd(); while (peek().t === "OP" && ["==", "!=", "<", ">", "<=", ">="].includes(peek().v)) { const op = eat().v; n = { k: "bin", op, a: n, b: pAdd() }; } return n; };
  const pAdd = () => { let n = pMul(); while (peek().t === "OP" && (peek().v === "+" || peek().v === "-")) { const op = eat().v; n = { k: "bin", op, a: n, b: pMul() }; } return n; };
  const pMul = () => { let n = pUn(); while (peek().t === "OP" && (peek().v === "*" || peek().v === "/" || peek().v === "%")) { const op = eat().v; n = { k: "bin", op, a: n, b: pUn() }; } return n; };
  const pUn = () => {
    const t = peek();
    if (t.t === "OP" && t.v === "-") { eat(); return { k: "un", op: "neg", a: pUn() }; }
    if (t.t === "OP" && t.v === "+") { eat(); return pUn(); }
    if (t.t === "KW" && t.v === "not") { eat(); return { k: "un", op: "not", a: pUn() }; }
    return pPow();
  };
  const pPow = () => { const b = pPrim(); if (peek().t === "OP" && peek().v === "**") { eat(); return { k: "bin", op: "**", a: b, b: pUn() }; } return b; };
  const pPrim = () => {
    if (++depth > 28) throw new Error("Canvas nesting depth exceeded.");
    try {
      const t = eat();
      if (t.t === "NUM") return { k: "num", v: t.v };
      if (t.t === "OP" && t.v === "(") { const n = pTernary(); expectOp(")"); return n; }
      if (t.t === "ID") {
        const low = t.v.toLowerCase();
        if (["__proto__", "prototype", "constructor"].includes(low)) throw new Error("Forbidden id");
        if (peek().t === "OP" && peek().v === "(") {
          eat(); const args = [];
          if (!(peek().t === "OP" && peek().v === ")")) { args.push(pTernary()); while (peek().t === "OP" && peek().v === ",") { eat(); args.push(pTernary()); } }
          expectOp(")");
          if (["sqrt", "sin", "cos", "tan", "exp", "log", "abs", "inv", "floor", "ceil", "fract", "sign", "round"].includes(low) && args.length === 1) return { k: "un", op: low, a: args[0] };
          if (["pow", "atan2", "mod", "step", "hypot", "length"].includes(low) && args.length === 2) return { k: "bin", op: low, a: args[0], b: args[1] };
          if (["min", "max"].includes(low) && args.length >= 2) return args.slice(1).reduce((acc, x) => ({ k: "bin", op: low, a: acc, b: x }), args[0]);
          if (["clamp", "smoothstep", "mix"].includes(low) && args.length === 3) return { k: "ter", op: low, a: args[0], b: args[1], c: args[2] };
          throw new Error("Unsupported canvas function " + t.v);
        }
        return { k: "var", name: low };
      }
      throw new Error("Unexpected canvas token " + t.v);
    } finally { depth--; }
  };
  const stmts = [];
  while (peek().t === "SEP") eat();
  while (peek().t !== "EOF") {
    if (stmts.length >= 48) throw new Error("Too many canvas statements.");
    stmts.push(pStmt());
    if (peek().t === "SEP" || (peek().t === "OP" && peek().v === ",")) {
      while (peek().t === "SEP" || (peek().t === "OP" && peek().v === ",")) eat();
    } else if (isAssignStart()) {
      continue;
    } else if (peek().t !== "EOF") {
      throw new Error("Expected ';' in canvas DSL near '" + peek().v + "'.");
    }
  }
  return stmts;
}

function evalCanvasNode(n, env) {
  if (n.k === "num") return n.v;
  if (n.k === "var") return n.name === "pi" ? Math.PI : (n.name === "tau" ? 2 * Math.PI : (n.name === "e" ? Math.E : (env[n.name] ?? 0)));
  if (n.k === "un") {
    const a = evalCanvasNode(n.a, env);
    switch (n.op) {
      case "neg": return -a; case "not": return a === 0 ? 1 : 0; case "abs": return Math.abs(a);
      case "sqrt": return Math.sqrt(a > 0 ? a : 0); case "sin": return Math.sin(a); case "cos": return Math.cos(a);
      case "tan": return Math.tan(a); case "exp": return Math.exp(Math.max(-80, Math.min(80, a)));
      case "log": return Math.log(a > 1e-15 ? a : 1e-15); case "inv": return 1 / (a === 0 ? 1e-15 : a);
      case "floor": return Math.floor(a); case "ceil": return Math.ceil(a); case "round": return Math.round(a);
      case "fract": return a - Math.floor(a); case "sign": return a > 0 ? 1 : (a < 0 ? -1 : 0);
    }
  }
  if (n.k === "bin") {
    const a = evalCanvasNode(n.a, env), b = evalCanvasNode(n.b, env);
    switch (n.op) {
      case "+": return a + b; case "-": return a - b; case "*": return a * b;
      case "/": return a / (b === 0 ? 1e-15 : b);
      case "%": case "mod": { const d = b === 0 ? 1e-15 : b; return a - d * Math.floor(a / d); }
      case "**": case "pow": return (Math.trunc(b) === b) ? Math.pow(a, b) : Math.pow(a > 0 ? a : 0, b);
      case "<": return a < b ? 1 : 0; case ">": return a > b ? 1 : 0;
      case "<=": return a <= b ? 1 : 0; case ">=": return a >= b ? 1 : 0;
      case "==": return Math.abs(a - b) <= 1e-9 ? 1 : 0;
      case "!=": return Math.abs(a - b) > 1e-9 ? 1 : 0;
      case "and": return (a !== 0 && b !== 0) ? 1 : 0; case "or": return (a !== 0 || b !== 0) ? 1 : 0;
      case "min": return Math.min(a, b); case "max": return Math.max(a, b); case "atan2": return Math.atan2(a, b);
      case "step": return b >= a ? 1 : 0;
      case "hypot": case "length": return Math.hypot(a, b);
    }
  }
  if (n.k === "ter") {
    if (n.op === "cond") return evalCanvasNode(n.a, env) !== 0 ? evalCanvasNode(n.b, env) : evalCanvasNode(n.c, env);
    const a = evalCanvasNode(n.a, env), b = evalCanvasNode(n.b, env), c = evalCanvasNode(n.c, env);
    if (n.op === "clamp") return Math.min(Math.max(a, b), c);
    if (n.op === "mix") return a * (1 - c) + b * c;
    if (n.op === "smoothstep") { const d = (b === a ? 1e-15 : b - a); const t = Math.max(0, Math.min(1, (c - a) / d)); return t * t * (3 - 2 * t); }
  }
  return 0;
}

async function renderSafeMathCanvas(code, canvasEl) {
  const t0 = performance.now();
  const stmts = parseCanvasDslBrowser(code);
  const w = canvasEl.width, h = canvasEl.height, aspect = w / h;
  const ctx = canvasEl.getContext("2d");
  const img = ctx.createImageData(w, h);
  const rgba = img.data;
  const rgb = new Uint8Array(w * h * 3);
  const env = Object.create(null);
  env.aspect = aspect;
  let p4 = 0, p3 = 0;
  for (let py = 0; py < h; py++) {
    env.y = -1.0 + (2.0 * py) / (h - 1);
    for (let px = 0; px < w; px++) {
      env.x = -aspect + (2.0 * aspect * px) / (w - 1);
      let last = 0;
      for (let s = 0; s < stmts.length; s++) {
        last = evalCanvasNode(stmts[s].expr, env);
        if (stmts[s].tgt) env[stmts[s].tgt] = last;
      }
      const rv = Number.isFinite(env.r) ? env.r : last;
      const gv = Number.isFinite(env.g) ? env.g : last;
      const bv = Number.isFinite(env.b) ? env.b : last;
      const r8 = Math.floor(Math.max(0, Math.min(1, rv)) * 255 + 0.5);
      const g8 = Math.floor(Math.max(0, Math.min(1, gv)) * 255 + 0.5);
      const b8 = Math.floor(Math.max(0, Math.min(1, bv)) * 255 + 0.5);
      rgba[p4++] = r8; rgba[p4++] = g8; rgba[p4++] = b8; rgba[p4++] = 255;
      rgb[p3++] = r8; rgb[p3++] = g8; rgb[p3++] = b8;
    }
  }
  ctx.putImageData(img, 0, 0);
  const digest = await crypto.subtle.digest("SHA-256", rgb);
  const sha = Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
  return { ms: +(performance.now() - t0).toFixed(1), sha };
}

const withUnit = (text, unit) => (unit ? `${text} ${unit}` : text);
const shortNumber = (x) => (typeof x === "number" ? String(Number(x.toPrecision(6))) : String(x));

// A fit, a test or a list as one line per value; null for a single number or a yes or no.
function resultLines(answer) {
  if (["dual", "scalar", "bool"].includes(answer.kind)) return null;
  if (Array.isArray(answer.value)) {
    const all = answer.value.map((v, i) => shortNumber(v) + (answer.err_rss ? ` ± ${shortNumber(answer.err_rss[i])}` : ""));
    return [withUnit(all.join(", "), answer.unit)];
  }
  // A result with a name, such as f = fit_line(x, y), has its values in bound_vars.
  const about = new Set(["ok", "kind", "unit", "notes", "bound_vars", "iterations", "entity", "relation"]);
  const own = Object.entries(answer).filter(([name]) => !about.has(name));
  return (own.length ? own : Object.entries(answer.bound_vars || {})).map(([name, field]) => {
    if (typeof field !== "object" || field === null) return withUnit(`${name} = ${shortNumber(field)}`, name === "n" ? "" : answer.unit);
    const err = field.err_rss === undefined ? "" : ` ± ${shortNumber(field.err_rss)}`;
    return withUnit(`${name} = ${shortNumber(field.value)}${err}`, field.unit);
  });
}

function renderCgrmCard(cgrm) {
  const container = document.getElementById("arenaCgrmCard");
  container.textContent = "";
  const results = cgrm.results || [];
  const last = cgrm.answer || results[results.length - 1];
  const canvasRes = results.find((r) => r && r.ok && r.kind === "canvas" && r.code);
  const explainRes = results.find((r) => r && r.ok && r.kind === "explain" && r.text);
  const usedOps = Array.isArray(cgrm.used_ops)
    ? cgrm.used_ops
    : [...(last && last.ok && (last.kind === "dual" || last.kind === "scalar" || last.kind === "bool") ? ["math"] : []), ...(canvasRes ? ["canvas"] : [])];
  const cgrmUsed = typeof cgrm.used === "boolean" ? cgrm.used : usedOps.length > 0;

  // Explicit status badge: clearly informs whether CGRM was actually invoked, truncated, or bypassed
  const statusRow = document.createElement("div");
  statusRow.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:10px;";
  const badge = document.createElement("span");
  badge.className = "status " + (cgrmUsed ? "status-pass" : "status-fail");
  const opsLabel = usedOps.map((o) => o === "math" ? "calculation" : (o === "canvas" ? "drawing" : o)).join(" + ");
  badge.textContent = cgrmUsed
    ? `CGRM was used: ${opsLabel}`
    : (cgrm.parse_error ? "The model's command was cut off" : "CGRM was not used");
  const cmdNote = document.createElement("span");
  cmdNote.className = "mono";
  cmdNote.style.cssText = "font-size:0.74rem;color:var(--ink-3);";
  cmdNote.textContent = cgrmUsed
    ? `${(cgrm.commands || []).length} command${(cgrm.commands || []).length === 1 ? "" : "s"} executed`
    : (cgrm.parse_error ? "It ran out of room before finishing" : "The model did not ask for a calculation");
  statusRow.appendChild(badge);
  statusRow.appendChild(cmdNote);
  container.appendChild(statusRow);

  if (last && last.kind !== "canvas" && last.kind !== "explain") {
    const hero = document.createElement("div");
    hero.className = "arena-answer-hero";
    const lbl = document.createElement("div");
    lbl.className = "arena-answer-label";
    const valEl = document.createElement("div");
    valEl.className = "arena-answer-value";
    const metaEl = document.createElement("div");
    metaEl.className = "arena-answer-meta";

    const lines = last.ok ? resultLines(last) : null;
    if (!last.ok) {
      lbl.textContent = "No answer";
      valEl.textContent = last.error || "No executable commands";
    } else if (lines) {
      lbl.textContent = last.kind === "fit" ? "The fit" : last.kind === "test" ? "The test" : "Answer";
      valEl.style.cssText = "font-size:18px;line-height:1.4;letter-spacing:0;white-space:pre-line;";
      valEl.textContent = lines.join("\n");
    } else if (last.kind === "dual") {
      lbl.textContent = "Answer, with its uncertainty";
      valEl.textContent = withUnit(`${Number(last.value).toPrecision(10)} ± ${Number(last.err_rss).toPrecision(6)}`, last.unit);
      const items = [];
      if (last.rel_err !== null && last.rel_err !== undefined) items.push(`Rel. err: ${(last.rel_err * 100).toFixed(4)}%`);
      if (last.err_max !== undefined) items.push(`Max bound: ±${Number(last.err_max).toPrecision(5)}`);
      if (last.error_budget && Object.keys(last.error_budget).length) {
        const dom = Object.entries(last.error_budget).sort((a, b) => b[1] - a[1])[0];
        items.push(`Dominant source: ${dom[0]} (±${Number(dom[1]).toPrecision(4)})`);
      }
      items.forEach((txt) => { const s = document.createElement("span"); s.textContent = txt; metaEl.appendChild(s); });
    } else if (last.hex) {
      lbl.textContent = "Answer, 32-bit";
      valEl.textContent = last.hex;
      const s = document.createElement("span");
      s.textContent = `uint32: ${Math.trunc(last.value)}`;
      metaEl.appendChild(s);
    } else {
      lbl.textContent = "Answer";
      const text = typeof last.value === "number" ? Number(last.value).toPrecision(12).replace(/\.?0+$/, "") : String(last.value);
      valEl.textContent = withUnit(text, last.unit);
    }
    (last.notes || []).forEach((txt) => { const s = document.createElement("span"); s.textContent = txt; metaEl.appendChild(s); });
    hero.appendChild(lbl); hero.appendChild(valEl);
    if (metaEl.childNodes.length) hero.appendChild(metaEl);
    container.appendChild(hero);
  } else if (!canvasRes && !explainRes) {
    const hero = document.createElement("div");
    hero.className = "arena-answer-hero";
    hero.style.cssText = "background:var(--surface);border-color:var(--border-strong);";
    const lbl = document.createElement("div");
    lbl.className = "arena-answer-label";
    lbl.style.color = "var(--red)";
    lbl.textContent = cgrm.parse_error ? "The command could not be read" : "The model wrote no command";
    const msg = document.createElement("div");
    msg.style.cssText = "font-size:0.86rem;color:var(--ink-2);margin-top:4px;";
    msg.textContent = cgrm.parse_error
      ? `${cgrm.parse_error} The raw text is below.`
      : "Try the larger model, or ask for a formula, a measurement or a drawing.";
    hero.appendChild(lbl);
    hero.appendChild(msg);
    container.appendChild(hero);
  }

  [
    cgrm.first_mistake && `This is the model's second try. CGRM could not run the first one: ${cgrm.first_mistake}`,
    cgrm.cut_drawing && "The model ran out of room before finishing its drawing or explanation, so that part is missing.",
  ].filter(Boolean).forEach((text) => {
    const note = document.createElement("div");
    note.style.cssText = "font-size:0.86rem;color:var(--ink-2);margin-bottom:10px;";
    note.textContent = text;
    container.appendChild(note);
  });

  if (explainRes) {
    const ex = document.createElement("div");
    ex.className = "arena-prose";
    ex.style.cssText = "min-height:auto;max-height:none;margin-bottom:10px;background:var(--surface);border:1px solid var(--border);";
    ex.textContent = explainRes.text;
    container.appendChild(ex);
  }

  if (canvasRes) {
    const cWrap = document.createElement("div");
    cWrap.style.cssText = "background:#161616;padding:10px;margin-bottom:12px;";
    const cEl = document.createElement("canvas");
    cEl.width = 480; cEl.height = 270;
    cEl.style.cssText = "width:100%;height:auto;display:block;";
    const cBar = document.createElement("div");
    cBar.className = "mono";
    cBar.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-top:8px;font-size:0.74rem;color:#c9d1d9;";
    const cInfo = document.createElement("span");
    cInfo.textContent = "Rendering CGRM-Canvas float64 (480×270)...";
    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = "preset-btn";
    dlBtn.textContent = "Download PNG";
    dlBtn.onclick = () => {
      const a = document.createElement("a");
      a.href = cEl.toDataURL("image/png");
      a.download = "cgrm-canvas-480x270.png";
      a.click();
    };
    cBar.appendChild(cInfo); cBar.appendChild(dlBtn);
    cWrap.appendChild(cEl); cWrap.appendChild(cBar);
    container.appendChild(cWrap);
    renderSafeMathCanvas(canvasRes.code, cEl)
      .then((r) => { cInfo.textContent = `CGRM-Canvas 480×270 · ${r.ms} ms · ${canvasRes.bytes} B DSL · SHA-256 ${r.sha.slice(0, 14)}...`; })
      .catch((err) => { cInfo.textContent = `Canvas DSL error: ${err.message}`; });
  }

  const dslCmds = (cgrm.commands || []).filter((c) => (c.op === "eval" || c.op === "canvas") && c.code).map((c) => `[${c.op}] ${c.code}`);
  const asserts = (cgrm.commands || []).filter((c) => c.op === "assert").map((c) => withUnit(`${c.s} = ${Array.isArray(c.o) ? c.o.join(", ") : c.o}${c.err ? " ± " + c.err : ""}`, c.unit));
  const d1 = document.createElement("details");
  d1.className = "arena-details";
  d1.open = !canvasRes;
  const s1 = document.createElement("summary");
  s1.textContent = `What the model asked CGRM (${(cgrm.commands || []).length} command${(cgrm.commands || []).length === 1 ? "" : "s"})`;
  const p1 = document.createElement("pre");
  p1.textContent = [...asserts, ...dslCmds].join("\n") || JSON.stringify(cgrm.commands, null, 2);
  d1.appendChild(s1); d1.appendChild(p1);
  container.appendChild(d1);

  const d2 = document.createElement("details");
  d2.className = "arena-details";
  const s2 = document.createElement("summary");
  s2.textContent = cgrm.parse_error ? "Raw text and full record" : "Full record";
  const p2 = document.createElement("pre");
  p2.textContent = JSON.stringify({
    ...(cgrm.parse_error ? { parse_error: cgrm.parse_error, raw_compiler: cgrm.raw_compiler } : {}),
    commands: cgrm.commands,
    results: cgrm.results,
  }, null, 2);
  d2.appendChild(s2); d2.appendChild(p2);
  container.appendChild(d2);
}

function updateArenaCount() {
  const el = document.getElementById("arenaPrompt");
  const cnt = document.getElementById("arenaCharCount");
  if (!el || !cnt) return;
  cnt.textContent = `${el.value.length} / 400`;
}
function setArenaPreset(key) {
  document.getElementById("arenaPrompt").value = ARENA_PRESETS[key];
  updateArenaCount();
}
function clearArena() {
  document.getElementById("arenaPrompt").value = "";
  updateArenaCount();
  document.getElementById("arenaSummary").classList.remove("show");
  document.getElementById("arenaSoloMeta").textContent = "";
  document.getElementById("arenaCgrmMeta").textContent = "";
  document.getElementById("arenaSoloOut").textContent = "The model's own answer appears here.";
  const card = document.getElementById("arenaCgrmCard");
  card.textContent = "";
  const ph = document.createElement("div");
  ph.className = "arena-prose";
  ph.style.color = "var(--ink-3)";
  ph.textContent = "The answer that CGRM calculated appears here.";
  card.appendChild(ph);
  document.getElementById("arenaStatus").textContent = "Ready. Up to 3 runs a minute.";
}
const ARENA_HIST_KEY = "cgrm_arena_history_v1";
function loadArenaHistory() {
  try { const arr = JSON.parse(localStorage.getItem(ARENA_HIST_KEY) || "[]"); return Array.isArray(arr) ? arr : []; }
  catch { return []; }
}
function renderArenaHistory() {
  const items = loadArenaHistory();
  const panel = document.getElementById("arenaHistoryPanel");
  const list = document.getElementById("arenaHistoryList");
  list.textContent = "";
  if (!items.length) { panel.style.display = "none"; return; }
  panel.style.display = "block";
  items.forEach((h) => {
    const row = document.createElement("div");
    row.className = "log-item";
    row.style.cursor = "pointer";
    row.title = "Use this question again";
    row.onclick = () => {
      document.getElementById("arenaPrompt").value = h.prompt;
      updateArenaCount();
    };
    const left = document.createElement("span");
    const b = document.createElement("span");
    b.className = "status status-pass";
    b.textContent = h.ans;
    left.appendChild(b);
    left.appendChild(document.createTextNode(" " + h.prompt.slice(0, 72) + (h.prompt.length > 72 ? "..." : "")));
    const right = document.createElement("span");
    right.className = "mono";
    right.style.color = "var(--ink-3)";
    right.style.fontSize = "0.76rem";
    right.textContent = `${h.soloS}s vs ${h.cgrmS}s · ${h.model}`;
    row.appendChild(left);
    row.appendChild(right);
    list.appendChild(row);
  });
}
function saveArenaHistory(entry) {
  const items = [entry, ...loadArenaHistory()].slice(0, 10);
  try { localStorage.setItem(ARENA_HIST_KEY, JSON.stringify(items)); } catch {}
  renderArenaHistory();
}
function clearArenaHistory() {
  try { localStorage.removeItem(ARENA_HIST_KEY); } catch {}
  renderArenaHistory();
}
updateArenaCount();
renderArenaHistory();

async function runArena() {
  const prompt = document.getElementById("arenaPrompt").value.trim();
  const model = document.getElementById("arenaModel").value;
  const btn = document.getElementById("arenaRunBtn");
  const status = document.getElementById("arenaStatus");
  if (!prompt) { status.textContent = "Write a problem or pick an example first."; return; }
  if (!turnstileToken) { status.textContent = "Waiting for the human check to finish."; return; }
  btn.disabled = true; btn.textContent = "Running...";
  document.getElementById("arenaSummary").classList.remove("show");
  status.textContent = "Asking the same model twice, once alone and once with CGRM.";
  document.getElementById("arenaSoloOut").textContent = "Thinking on its own.";
  const card = document.getElementById("arenaCgrmCard");
  card.textContent = "";
  const loading = document.createElement("div");
  loading.className = "arena-prose";
  loading.textContent = "Writing the calculation for CGRM.";
  card.appendChild(loading);
  try {
    const resp = await fetch("/api/arena", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, model, turnstile_token: turnstileToken })
    });
    const data = await resp.json();
    if (window.turnstile) { window.turnstile.reset(); turnstileToken = ""; }
    if (!resp.ok || !data.ok) {
      status.textContent = `Blocked (${resp.status}): ${data.error || "Request rejected"}`;
      document.getElementById("arenaSoloOut").textContent = data.error || "Error";
      return;
    }
    status.textContent = `Done, with ${data.model.split("/").pop()}. Up to 3 runs a minute.`;
    const soloTok = data.solo.tokens ? `${data.solo.tokens.estimated ? "~" : ""}${data.solo.tokens.out} out tok` : "";
    const cgrmTok = data.cgrm.tokens ? `${data.cgrm.tokens.estimated ? "~" : ""}${data.cgrm.tokens.out} out tok` : "";
    document.getElementById("arenaSoloMeta").textContent = `${(data.solo.latency_ms / 1000).toFixed(2)} s${soloTok ? " · " + soloTok : ""}`;
    document.getElementById("arenaSoloOut").textContent = cleanLatexForDisplay(data.solo.reply) || "(empty response)";
    const cgrmTotal = data.cgrm.llm_ms + data.cgrm.cgrm_ms;
    document.getElementById("arenaCgrmMeta").textContent = `${(cgrmTotal / 1000).toFixed(2)} s${cgrmTok ? " · " + cgrmTok : ""} (kernel ${data.cgrm.cgrm_ms} ms)`;
    renderCgrmCard(data.cgrm);

    const cgrmUsed = Boolean(data.cgrm.used);
    const speedup = cgrmTotal > 0 ? (data.solo.latency_ms / cgrmTotal).toFixed(2) : "";
    const sav = cgrmUsed && typeof data.token_savings_pct === "number"
      ? ` · Tokens: ${soloTok} vs ${cgrmTok} (${data.token_savings_pct >= 0 ? "-" : "+"}${Math.abs(data.token_savings_pct).toFixed(1)}%)`
      : ` · Tokens: ${soloTok} vs ${cgrmTok} (${data.cgrm.parse_error ? "compiler truncated" : "CGRM not used"})`;
    const modelShort = data.model.split("/").pop();
    document.getElementById("arenaVerdict").textContent = cgrmUsed
      ? `CGRM was used, with ${modelShort}`
      : (data.cgrm.parse_error ? `The command was cut off, with ${modelShort}` : `CGRM was not used, with ${modelShort}`);
    document.getElementById("arenaDelta").textContent = cgrmUsed
      ? `${(data.solo.latency_ms / 1000).toFixed(2)} s vs ${(cgrmTotal / 1000).toFixed(2)} s (${speedup}×)${sav}`
      : `${(data.solo.latency_ms / 1000).toFixed(2)} s vs ${(cgrmTotal / 1000).toFixed(2)} s${sav}`;
    document.getElementById("arenaSummary").classList.add("show");
    const answer = data.cgrm.answer;
    const hasCanvasOk = (data.cgrm.results || []).some((r) => r && r.ok && r.kind === "canvas");
    const shortAns = answer
      ? (!answer.ok ? "refused" : answer.hex || withUnit(
        answer.kind === "dual" ? `${Number(answer.value).toPrecision(5)}±${Number(answer.err_rss).toPrecision(3)}`
          : typeof answer.value === "number" ? answer.value.toPrecision(6)
            : typeof answer.value === "boolean" ? String(answer.value) : answer.kind,
        answer.unit,
      ))
      : (hasCanvasOk ? "drawing" : (data.cgrm.parse_error ? "cut off" : "not used"));
    saveArenaHistory({
      prompt,
      ans: shortAns,
      soloS: (data.solo.latency_ms / 1000).toFixed(1),
      cgrmS: (cgrmTotal / 1000).toFixed(1),
      model: data.model.split("/").pop(),
    });
  } catch (err) {
    status.textContent = `Network error: ${err.message}`;
  } finally {
    btn.disabled = false; btn.textContent = "Ask both";
  }
}

// The live comparison needs this site's server, so elsewhere it links back here.
if (!["cgrm.xuestudios.com", "localhost", "127.0.0.1"].includes(location.hostname)) {
  document.getElementById("arenaLive").hidden = true;
  document.getElementById("arenaAway").hidden = false;
}
