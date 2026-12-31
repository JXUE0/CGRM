/* The example of the Logic, 3D, Audio and Inverse pages: it shows the parts of a command, and runs the engine in a worker. */
{
  const p = JSON.parse(document.getElementById("examples").textContent), root = document.getElementById("try"), here = document.currentScript.src;
  const $ = s => root.querySelector(s), press = i => root.querySelectorAll("[data-e]").forEach(b => b.setAttribute("aria-pressed", b.dataset.e == i));
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

  const MATERIALS = ["pla", "petg", "abs", "aluminum_6061", "steel_304", "titanium_ti64", "copper", "brass", "carbon_fiber", "oak_wood", "glass", "water", "silicon"];
  const word = (kind, key) => WORDS[kind + "_" + key] || key.replace(/_/g, " "), cap = t => t.charAt(0).toUpperCase() + t.slice(1);
  const clone = x => JSON.parse(JSON.stringify(x));
  const at = (o, path) => path.split("/").slice(1).reduce((v, k) => v?.[k], o), put = (o, path, v) => { const k = path.split("/").slice(1), l = k.pop(); k.reduce((x, y) => x[y], o)[l] = v; };
  let cmd, worker, clock, turn = 0, stop = () => {}, drop = () => {}, picture = null;

  /* ---- ask the engine ---- */
  const ask = (job, done) => {
    if (clock) { worker.terminate(); worker = null; } // the last job is no longer wanted
    clearTimeout(clock);
    const mine = ++turn, end = a => { clearTimeout(clock); clock = 0; if (mine === turn) done(a); };
    const dead = () => { worker?.terminate(); worker = null; end({ broken: true }); };
    try { worker ||= new Worker(new URL("pack-worker.js", here)); } catch { return dead(); }
    worker.onmessage = e => end(e.data); worker.onerror = e => { e.preventDefault?.(); dead(); };
    clock = setTimeout(() => { worker.terminate(); worker = null; end({ result: { ok: false, error: "It took more than 40 seconds, so it was stopped. Make it smaller." } }); }, 40000);
    worker.postMessage({ pack: p.id, ...job });
  };
  const clean = c => { const d = clone(c); for (const k in d) if (Array.isArray(d[k]) && d[k].every(x => typeof x === "string")) d[k] = d[k].filter(x => x.trim()); return d; };
  const run = async () => {
    stop();
    const box = $(".answer"); box.classList.remove("refused"); box.classList.add("wait"); box.textContent = "Working…"; $(".why").textContent = "";
    const pic = picture && await picture.arrayBuffer();
    ask({ cmd: clean(cmd), picture: pic }, show);
  };

  /* ---- the parts that can be changed ---- */
  const fields = list => {
    const form = $(".fields"), had = document.activeElement?.closest(".fields") && document.activeElement.id; form.replaceChildren();
    if (p.id === "inverse") return;
    const all = list.map(f => ({ ...f }));
    if (p.id === "solid") {
      const walk = (n, path, name) => { if (!n || typeof n !== "object") return; if (Array.isArray(n.translate)) n.translate.forEach((v, i) => v && all.push({ path: `${path}/translate/${i}`, label: "moved in " + "xyz"[i], of: name || (n.op || "").replace(/_/g, " "), value: String(v), number: true })); (n.children || []).forEach((c, i) => walk(c, `${path}/children/${i}`, name)); };
      if (cmd.parts) cmd.parts.forEach((q, i) => { all.push({ path: `/parts/${i}/material`, label: "material", of: q.name, value: q.material, pick: 1 }); walk(q.root, `/parts/${i}/root`, q.name); });
      else { all.unshift({ path: "/material", label: "material", of: "", value: cmd.material ?? "pla", pick: 1 }); walk(cmd.root, "/root", ""); }
    }
    if (p.id === "audio" && at(cmd, "/engine")) all.push({ path: "/engine", label: "sound made by", of: "", value: cmd.engine, pick: ["subtractive", "fm", "karplus", "percussion"] });
    if (cmd.inputs && !Array.isArray(cmd.inputs)) for (const k in cmd.inputs) cmd.inputs[k].forEach((v, i) => all.push({ path: `/inputs/${k}/${i}`, label: (i ? "up to" : "from"), of: k, value: String(v), number: true }));
    let small;
    all.forEach((f, i) => {
      const id = `${p.id}-f${i}`, name = cap(((f.of ? f.of + ", " : "") + word("l", f.label)).trim());
      let input;
      if (f.pick) { const opts = f.pick === 1 ? MATERIALS : f.pick; input = el("select", { id }, ...[...new Set([...opts, f.value])].map(m => el("option", { value: m, textContent: m.replace(/_/g, " "), selected: m === f.value }))); }
      else if (f.number) input = el("input", { id, type: "text", inputMode: "decimal", value: f.value });
      else input = el("textarea", { id, value: f.value, rows: Math.min(6, Math.max(1, Math.ceil(f.value.length / 42))), spellcheck: false, autocapitalize: "off", className: "code" });
      input.addEventListener(f.pick ? "change" : "input", () => { const n = Number(input.value.replace(",", ".")); put(cmd, f.path, f.number && input.value.trim() && Number.isFinite(n) ? n : input.value); whole(); if (f.pick) run(); });
      input.dataset.path = f.path;
      const cellv = el("div", { className: f.number || f.pick ? "small" : "" }, el("label", { htmlFor: id, textContent: name }), input);
      if (f.number || f.pick) { if (!small) form.append(small = el("div", { className: "smalls" })); small.append(cellv); } else { small = null; form.append(cellv); }
      const list = f.path.match(/^\/(\w+)\/(\d+)$/), nx = all[i + 1]?.path.match(/^\/(\w+)\/(\d+)$/);
      if (!f.number && list && nx?.[1] !== list[1]) form.append(el("button", { type: "button", className: "add", textContent: "Add another " + (f.label === "ensures" ? "promise" : word("l", f.label).toLowerCase()), onclick: () => { cmd[list[1]].push(""); const path = `/${list[1]}/${cmd[list[1]].length - 1}`; all.splice(i + 1, 0, { ...f, path, value: "" }); fields(pure(all)); $(`[data-path="${path}"]`).focus(); } }));
    });
    if (had) document.getElementById(had)?.focus();
  };
  const pure = all => all.filter(f => !f.pick && !/^(moved in|up to|from)/.test(f.label));
  const whole = () => { const t = $(".whole"); if (t) t.value = JSON.stringify(cmd, null, 2); };

  /* ---- the answer ---- */
  const headline = (r, v) => {
    if (p.id === "solid" && r.contacts?.length === 1 && r.parts.length === 2) { const c = r.contacts[0], g = c.gap.value; return c.contact === "clearance" ? `They don’t touch. The gap is ${g} mm` : c.contact === "touching" ? "They touch" : "They collide"; }
    if (v.main) return `${p.id === "audio" ? "Loudest at " : ""}${v.main[1]} ${v.main[2]}`;
    if (p.id === "inverse") return r.verdict === "picture_rough" ? word("v", r.verdict) : `${r.shapes_in_total} ${r.shapes_in_total === 1 ? "shape" : "shapes"}`;
    return word("v", v.verdict);
  };
  const show = a => {
    const box = $(".answer"), why = $(".why"), facts = $(".facts"), more = $(".more"), view = $(".show"), r = a.result, v = a.view;
    drop(); drop = stop = () => {}; box.classList.remove("wait"); facts.replaceChildren(); more.replaceChildren(); if (p.id !== "inverse") view.replaceChildren();
    if (a.broken) { box.classList.add("refused"); box.textContent = "The engine didn’t load"; why.textContent = "Reload the page to try again."; return; }
    const fold = (t, x) => more.append(el("details", {}, el("summary", { textContent: t }), el("pre", { textContent: x })));
    if (!r.ok) { box.classList.add("refused"); box.textContent = "Refused"; why.textContent = r.error; if (r.usage) fold("The right form", r.usage); if (!$(".fields").children.length) fields(guess()); return; }
    box.classList.toggle("refused", v.verdict === "breaks" || v.verdict === "solid_collides");
    box.textContent = headline(r, v); why.textContent = (p.id === "logic" && v.verdict !== "derived" && WORDS["w_" + v.verdict]) || v.says;
    const fact = (k, x) => facts.append(el("dt", { textContent: k }), el("dd", {}, ...[].concat(x)));
    if (v.detail) fact({ broken: "What fails", tried: "Cases tried", clash: "In conflict", fails_first: "Fails first" }[v.detail[0]] || cap(v.detail[0]), v.detail[1]);
    v.values.forEach(g => g.items.forEach(([k, x]) => { if (p.id === "inverse" || k === "peak" || (k === v.main?.[0] && p.id === "solid" && !r.contacts)) return; x = x.replace(/^-(?=\d)/, "−"); fact(g.label === "measured" ? word("m", k) : g.label === "inputs" ? k : g.label === "found" ? "Found" : g.items.length === 1 && (!k || k === "result") ? word("l", g.label) : k.replace(/_/g, " "), x === "true" ? "Yes" : x === "false" ? "No" : x); }));
    if (p.id === "inverse") {
      r.shapes.forEach((s, i) => { const c = el("i", { className: "dot" }); c.style.background = s.color; fact(`${i + 1}. ${word("m", s.shape)}`, [c, ` ${s.color}, at ${s.x}, ${s.y}. ${s.area_pct}% of the picture`]); });
      fact("Background", r.background); marks(r);
    }
    if (v.table?.label === "contacts" && v.table.rows.length > 1) v.table.rows.forEach(([x, y, c, g]) => fact(`${x} and ${y}`, `${word("m", c)}, ${g} mm`));
    r.warnings?.forEach(t => fact("Warning", t));
    if (p.id === "logic" && v.steps.length && v.verdict === "derived") v.steps.slice(-3).forEach(s => fact("Because", s.from.length ? s.from.join(" and ") : s.text));
    fold("The engine’s full answer", JSON.stringify(r, null, 2));
    fields(v.fields);
    if (a.mesh) solid(view, a.mesh); else if (a.file) stop = sound(view, a.file);
    if (a.file) save(view, a);
  };
  const guess = () => { // the engine only lists the parts of a command that it accepts
    const out = [], add = (path, label, of = "") => { const x = at(cmd, path); if (typeof x === "string" || typeof x === "number") out.push({ path, label, of, value: String(x), number: typeof x === "number" }); };
    if (p.id === "audio") { add("/math_code", "sound_formula"); add("/pattern", "notes"); add("/bpm", "bpm"); add("/duration_s", "duration"); }
    if (p.id === "solid" && cmd.root) ["diameter", "radius", "height"].forEach(k => add("/root/" + k, k, (cmd.root.op || "").replace(/_/g, " ")));
    return out;
  };

  /* ---- choose ---- */
  const pick = i => {
    const e = p.ex[i]; press(i); stop();
    cmd = e.cmd ? clone(e.cmd) : { op: "picture" };
    $(".q").textContent = e.q; $(".fields").replaceChildren(); whole();
    if (p.id === "inverse") draw(e.shapes); else run();
  };
  root.addEventListener("click", e => { const b = e.target.closest("[data-e]"); if (b) pick(b.dataset.e); });
  $(".go")?.addEventListener("click", run);
  $(".whole")?.addEventListener("input", e => { try { cmd = JSON.parse(e.target.value); e.target.setCustomValidity(""); $(".bad").textContent = ""; } catch (x) { $(".bad").textContent = "This isn’t a complete command yet."; } });
  root.addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey || e.target.matches(".small input"))) { e.preventDefault(); run(); } });

  /* ---- pictures ---- */
  let url;
  const frame = (blob, w, h) => { picture = blob; URL.revokeObjectURL(url); url = URL.createObjectURL(blob); $(".show").replaceChildren(el("div", { className: "seen" }, el("img", { src: url, alt: "The picture that is read" }))); $(".seen").style.maxWidth = Math.max(280, w) + "px"; run(); };
  const draw = ([w, h, ground, shapes]) => {
    const c = el("canvas", { width: w, height: h }), x = c.getContext("2d"), u = h / 2; x.fillStyle = ground; x.fillRect(0, 0, w, h);
    shapes.forEach(([k, cx, cy, a, b, color]) => { x.fillStyle = color; const px = w / 2 + cx * u, py = h / 2 + cy * u; if (k === "circle") { x.beginPath(); x.arc(px, py, a * u, 0, 7); x.fill(); } else x.fillRect(px - a * u, py - b * u, 2 * a * u, 2 * b * u); });
    c.toBlob(b => frame(b, w, h), "image/png");
  };
  const marks = r => { const [w, h] = r.size_px; r.shapes.forEach((s, i) => { const m = el("span", { textContent: i + 1 }); m.style.left = 50 + 50 * s.x * h / w + "%"; m.style.top = 50 + 50 * s.y + "%"; $(".seen")?.append(m); }); };
  $(".file")?.addEventListener("change", e => {
    const f = e.target.files[0]; if (!f) return; press(-1); $(".q").textContent = "What is in this picture?";
    if (f.type !== "image/png" || f.size > 12e6) { picture = null; turn++; $(".show").replaceChildren(); show({ result: { ok: false, error: f.type !== "image/png" ? "It opens PNG pictures only." : "The picture is larger than 12 MB. Make it smaller first." } }); return; }
    frame(f, 1000, 1);
  });

  /* ---- sound: the file that the engine made ---- */
  function sound(box, wav) {
    const d = new DataView(wav); let o = 12; while (d.getUint32(o, false) !== 0x64617461) o += 8 + d.getUint32(o + 4, true); // "data"
    const rate = d.getUint32(24, true), n = d.getUint32(o + 4, true) / 4, N = 120, bars = []; o += 8;
    for (let b = 0; b < N; b++) { let m = 0; for (let i = Math.floor(b * n / N); i < Math.floor((b + 1) * n / N); i += 3) m = Math.max(m, Math.abs(d.getInt16(o + i * 4, true)), Math.abs(d.getInt16(o + i * 4 + 2, true))); bars.push(m / 32768); }
    const top = Math.max(...bars, .01);
    box.innerHTML = `<svg class="wave" viewBox="0 0 600 170" role="img" aria-label="How loud the sound is, from start to end">${bars.map((m, b) => { const h = Math.max(3, m / top * 150); return `<rect x="${b * 5}" y="${(85 - h / 2).toFixed(1)}" width="3" height="${h.toFixed(1)}"/>`; }).join("")}</svg><div class="row" style="margin-top:12px"><button class="btn main play" type="button">Play it</button><span class="quiet"></span></div>`;
    const btn = box.querySelector("button"), rects = box.querySelectorAll("rect"), src = URL.createObjectURL(new Blob([wav], { type: "audio/wav" })), au = new Audio(src); let raf;
    const end = () => { cancelAnimationFrame(raf); au.pause(); au.currentTime = 0; btn.textContent = "Play it"; rects.forEach(r => r.removeAttribute("class")); };
    au.onended = end; au.volume = .7;
    btn.onclick = () => {
      if (btn.textContent === "Stop") return end();
      btn.textContent = "Stop"; const tick = () => { const k = au.currentTime / (n / rate) * N; rects.forEach((r, i) => i <= k && r.setAttribute("class", "on")); raf = requestAnimationFrame(tick); };
      Promise.resolve(au.play()).then(tick, () => { end(); btn.nextElementSibling.textContent = "Your browser didn’t let it play."; });
    };
    drop = () => { end(); URL.revokeObjectURL(src); };
    return end;
  }

  /* ---- solid: the mesh that the engine made ---- */
  function solid(box, m) {
    box.innerHTML = `<div class="stage solid"><canvas width="960" height="720" tabindex="0" role="img" aria-label="The piece in 3D. Use the arrow keys or drag to turn it"></canvas></div><p class="quiet">The file for the printer, as the engine made it. Drag it to turn it.</p>`;
    const cv = box.querySelector("canvas"), gl = cv.getContext("webgl", { antialias: true, preserveDrawingBuffer: true });
    if (!gl) { box.replaceChildren(); return; }
    const VS = `attribute vec3 p;attribute vec3 n;uniform vec3 C;uniform float Z;uniform vec2 A;varying vec3 v;
void main(){float cx=cos(A.x),sx=sin(A.x),cy=cos(A.y),sy=sin(A.y);vec3 F=vec3(-sx*cy,-sy,-cx*cy),X=vec3(cx,0.,-sx),Y=cross(X,F);vec3 q=p-C;v=vec3(dot(n,X),dot(n,Y),dot(n,F));gl_Position=vec4(dot(q,X)/Z*.75,dot(q,Y)/Z,dot(q,F)/Z*.5,1.);}`;
    const FS = `precision mediump float;varying vec3 v;void main(){float k=dot(normalize(v),normalize(vec3(-.45,.8,-.55)));gl_FragColor=vec4(k>.62?vec3(1.):k>.22?vec3(.76,.79,.82):vec3(.086),1.);}`;
    const pr = gl.createProgram();
    for (const [t, c] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) { const h = gl.createShader(t); gl.shaderSource(h, c); gl.compileShader(h); gl.attachShader(pr, h); }
    gl.linkProgram(pr); if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) { box.replaceChildren(); return; }
    gl.useProgram(pr);
    for (const [k, data] of [["p", m.at], ["n", m.dir]]) { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); const l = gl.getAttribLocation(pr, k); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0); }
    const U = k => gl.getUniformLocation(pr, k), half = m.hi.map((h, i) => (h - m.lo[i]) / 2);
    gl.uniform3f(U("C"), ...m.hi.map((h, i) => (h + m.lo[i]) / 2)); gl.uniform1f(U("Z"), Math.max(Math.hypot(...half) * 1.08, 1e-6)); gl.enable(gl.DEPTH_TEST); gl.clearColor(.929, .702, .18, 1);
    let a = .6, b = .5, wait = 0;
    const go = () => { wait = 0; b = Math.max(-1.5, Math.min(1.5, b)); gl.uniform2f(U("A"), a, b); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.drawArrays(gl.TRIANGLES, 0, m.at.length / 3); }, ask = () => { wait ||= requestAnimationFrame(go); };
    cv.onpointerdown = e => cv.setPointerCapture(e.pointerId);
    cv.onpointermove = e => { if (!e.buttons) return; a -= e.movementX * .01; b += e.movementY * .01; ask(); };
    cv.onkeydown = e => { const d = { ArrowLeft: [.12, 0], ArrowRight: [-.12, 0], ArrowUp: [0, .12], ArrowDown: [0, -.12] }[e.key]; if (d) { e.preventDefault(); a += d[0]; b += d[1]; ask(); } };
    go();
    drop = () => gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  /* ---- keep the file ---- */
  function save(box, a) {
    const url = URL.createObjectURL(new Blob([a.file])), before = drop;
    drop = () => { before(); URL.revokeObjectURL(url); };
    const link = el("a", { className: "btn", href: url, download: a.name, textContent: a.mesh ? "Save the STL" : "Save the WAV" });
    const row = box.querySelector(".row"); row ? row.querySelector("button").after(link) : box.append(el("div", { className: "row" }, link));
  }

  /* ---- the engine is up to 0.7 MB, so it loads when the example comes near ---- */
  if ("IntersectionObserver" in window) {
    const near = new IntersectionObserver(([x]) => { if (x.isIntersecting) { near.disconnect(); if (!cmd) pick(0); } }, { rootMargin: "400px" });
    near.observe(root);
  } else pick(0);
}
