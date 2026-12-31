// Reads and evaluates a CGRM-Canvas formula, without eval(). The live comparison and the Canvas page use it.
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
