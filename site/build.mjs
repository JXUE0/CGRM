// Writes the pages of docs/ from content.mjs. Run it after changing a text: node site/build.mjs
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { CGRM_KINDS, PAGES, SIX } from "./content.mjs";

const docs = new URL("../docs/", import.meta.url);
const SITE = "https://cgrm.xuestudios.com/", CODE = "https://github.com/Xue-Studios/";
const GNOMON = '<path fill="#161616" d="M5 36L29 2L41 12.4L26.6 32.8L44.6 48.4L35 62Z"/><path fill="#1D49B0" d="M35.24 31.52L45.8 16.56L59 28L48.44 42.96Z"/>';
const LOGO = `<svg viewBox="0 0 64 64" aria-hidden="true">${GNOMON}</svg>`;
const END = `<svg class="end" viewBox="0 0 64 64" aria-hidden="true">${GNOMON}</svg>`;

const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
const art = (p, up, lazy) => p.img
  ? `<img src="${up}assets/plates/${p.img}" width="1000" height="1250" alt="${esc(p.alt)}"${lazy ? ' loading="lazy"' : ""}>`
  : `<svg class="pl" viewBox="0 0 1000 1250" role="img" aria-label="${esc(p.alt)}">${p.svg}</svg>`;
const plate = (p, up, lazy) => `<div class="plate">${art(p, up, lazy)}${p.big ? `<b aria-hidden="true"${p.dark ? ' style="color:#161616"' : ""}>${p.big}</b>` : ""}</div>`;
/** The mark closes the sentence and never starts a line alone. */
const marked = (t) => { const i = t.lastIndexOf(" "); return `${t.slice(0, i)} <span>${t.slice(i + 1)}${END}</span>`; };
const presets = (names) => names.map((n, i) => `<button class="preset-btn" type="button" data-e="${i}" aria-pressed="${!i}">${n}</button>`).join("");
/** JSON inside a <script>, where "</script>" would end it. */
const data = (x) => `<script type="application/json" id="examples">${JSON.stringify(x).replace(/</g, "\\u003c")}</script>`;

function page({ path, title, about, nav, main, foot, scripts = [], head = "", ld }) {
  const up = path ? "../" : "./";
  return `<!DOCTYPE html>
<!-- Written by site/build.mjs. Change site/content.mjs or site/build.mjs, not this file. -->
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<meta name="description" content="${esc(about)}">
<meta name="robots" content="index, follow, max-image-preview:large">
<link rel="canonical" href="${SITE}${path}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Xue Studios">
<meta property="og:url" content="${SITE}${path}">
<meta property="og:title" content="${title}">
<meta property="og:description" content="${esc(about)}">
<meta property="og:image" content="${SITE}assets/social.png">
<meta property="og:image:alt" content="The CGRM mark beside the words: The math backpack for your AI model">
<meta name="twitter:card" content="summary_large_image">
${ld ? `<script type="application/ld+json">${JSON.stringify(ld)}</script>\n` : ""}<link rel="icon" type="image/svg+xml" href="${up}assets/favicon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=GFS+Neohellenic&family=Host+Grotesk:wght@400;500;600&display=swap" rel="stylesheet">
<link href="${up}assets/site.css" rel="stylesheet">
${head}</head>
<body>
<header class="wrap nav">
<a class="brand" href="${up}">${LOGO}${nav[0]}</a>
${nav.slice(1).join("\n")}
</header>
<main>
${main.trim()}
</main>
<footer><div class="wrap"><span>${foot[0]}, by Xue Studios</span>${foot.slice(1).join("")}</div></footer>
${scripts.map((s) => (s.startsWith("<") ? s : `<script src="${up}assets/${s}"></script>`)).join("\n")}
</body>
</html>
`;
}
const link = (href, text, wide) => `<a${wide ? ' class="wide"' : ""} href="${href}">${text}</a>`;

/* ---- home ---- */
const HOME = "Six small programs that do what an AI model gets wrong alone: calculate, check an argument, measure a solid, make a sound, draw a formula, and read a picture. Open source, by Xue Studios.";
const install = readFileSync(new URL("install.html", import.meta.url), "utf8").trim();
const home = page({
  path: "",
  title: "CGRM: backpacks for your AI model",
  about: HOME,
  ld: { "@context": "https://schema.org", "@type": "SoftwareApplication", name: "CGRM", alternateName: "Clifford Geometric Relational Model", applicationCategory: "DeveloperApplication", operatingSystem: "Web, Windows, Linux", url: SITE, description: HOME, offers: { "@type": "Offer", price: "0", priceCurrency: "USD" }, creator: { "@type": "Organization", name: "Xue Studios LLC", url: "https://xuestudios.com/" } },
  // The sections of the old single page now live in cgrm/. Links to them are out there.
  head: `<script>if (/^#(checks|benchmarks|verifier|arena|algebra)$/.test(location.hash)) location.replace("cgrm/" + location.hash);</script>\n`,
  nav: ["CGRM", link("#backpacks", "Backpacks"), link("#install", "Get it"), link(CODE, "GitHub")],
  foot: ["CGRM", link(CODE, "Source code"), link(`${CODE}CGRM-Lab`, "CGRM-Lab, the desktop app"), link(`${CODE}CGRM-Sci-LoRA`, "CGRM-Sci-LoRA, a model trained for them"), link("https://huggingface.co/XueStudios/CGRM-Sci-LoRA", "The model on Hugging Face")],
  main: `
<div class="wrap top">
<h1>Backpacks for your AI model</h1>
<div>
<p class="lead">Each backpack is a small program that does one kind of work a model gets wrong alone. The model writes a short command. The backpack returns the result, or the reason there isn’t one.</p>
<div class="row"><a class="btn main" href="cgrm/#try">Try a calculation</a><a class="btn" href="#install">Get it</a></div>
</div>
</div>
<section class="wrap six" id="backpacks" aria-label="The six backpacks">
${SIX.map((p) => `<a href="${p.path}">${plate(p, "./")}<h2>${p.name}</h2><p class="statement">${p.say}</p></a>`).join("\n")}
</section>
${install}`,
  scripts: ["copy.js"],
});

/* ---- a list of the kinds of question in a test ---- */
const kinds = (list) => `<ul class="asks">${list.map(([, name, n, q]) => `<li><h3>${name}</h3><p>${n} ${n === 1 ? "question" : "questions"}</p><q>${esc(q)}</q></li>`).join("\n")}</ul>`;
const limits = (list) => `<section class="wrap" id="limits">
<h2>What it can’t do yet</h2>
<div class="lims">${list.map(([h, t]) => `<div><h3>${h}</h3><p>${t}</p></div>`).join("\n")}</div>
</section>`;
const cases = (title, list, up) => `<section class="wrap" id="checks">
<h2 style="max-width:11em">${title}</h2>
<div class="caps">${list.map((c) => `<div>${plate(c, up, true)}<p class="statement">${c.say}</p><dl class="asked"><dt>Asked</dt><dd>${c.ask}</dd><dt>Returned</dt><dd>${c.ret}</dd></dl></div>`).join("\n")}</div>
</section>`;
const hero = (h1, lead, picture, say, up) => `<div class="wrap hero">
<div><h1>${h1}</h1><p class="lead">${lead}</p><div class="row"><a class="btn main" href="#try">Try it</a><a class="btn" href="#tests">See its tests</a></div></div>
${plate(picture, up)}
<p class="statement">${marked(say)}</p>
</div>`;
const nav = (name) => [name, link("#try", "Try it"), link("#tests", "Tests"), link("#limits", "Limits"), link("../", "All backpacks", true)];

/* ---- CGRM ---- */
const cgrm = page({
  path: "cgrm/",
  title: "CGRM: the math backpack for your AI model",
  about: "CGRM does the math for your AI model. It calculates, checks the units, and returns the number, or the reason there isn’t one. Open source, by Xue Studios.",
  head: readFileSync(new URL("turnstile.html", import.meta.url), "utf8"),
  nav: nav("CGRM"),
  foot: ["CGRM", link(`${CODE}CGRM`, "Source code"), link(`${CODE}CGRM/tree/main/benchmarks`, "Benchmark scripts"), link("../", "All backpacks")],
  main: `
${hero("CGRM does the calculation", "Your model reads the question and writes the formula. CGRM calculates it, checks the units, carries the uncertainty, and refuses what has no answer.", SIX[0], "Someone said 73 × 89 + 14 is 6,510, and the model agreed. CGRM counted one more.", "../")}
<section class="wrap" id="try"><span id="verifier"></span>
<h2>Give it something to calculate</h2>
<p class="lead">This is the real engine, running in your browser. Write what you know, one value to a line, and then the formula.</p>
<div class="tool split">
<div>
<div class="presets" id="presets"></div>
<label for="calc" style="margin-top:18px">Your values and your formula</label>
<textarea id="calc" rows="5" maxlength="1000" spellcheck="false" autocapitalize="off">L = 145 ± 0.4 cm
2*pi*sqrt(L/g_0)</textarea>
<div class="row" style="margin-top:10px"><button class="btn main" type="button" id="go">Calculate</button></div>
</div>
<div>
<div class="answer" id="ans" role="status">2.416 ± 0.003 s</div>
<p class="quiet" id="why" style="margin-top:10px">The uncertainty comes from L.</p>
<details><summary>The command a model would write</summary><pre id="cmd"></pre></details>
<details><summary>The engine’s full answer</summary><pre id="raw"></pre></details>
</div>
</div>
</section>
${cases("It checks the question before it answers", [
    { img: "length-and-time.png", alt: "A white bar above a black clock face with one white slice", say: "A length and a time have no sum.", ask: "5 m + 3 s", ret: "Refused, and it says why" },
    { img: "absolute-zero.png", alt: "A red disc below a white line, with a scale of marks above it", say: "Nothing is colder than −273.15&nbsp;°C.", ask: "A gas at −300 °C", ret: "Refused before any calculation" },
    { img: "pendulum.png", alt: "A pendulum swinging over a wide white band", say: "If the length is uncertain, so is the time.", ask: "The swing of a pendulum of 145 ± 0.4 cm", ret: "2.416 ± 0.003 s" },
  ], "../")}
<section class="wrap" id="tests"><span id="benchmarks"></span>
<h2>Its own tests</h2>
<p class="lead">160 questions about numbers, in English and Spanish. An answer is right when the value and the unit are, or when it refuses what has no answer.</p>
${kinds(CGRM_KINDS)}
</section>
${readFileSync(new URL("arena.html", import.meta.url), "utf8").trim()}
${limits([
    ["Know what you meant", "If the model picks the wrong formula, CGRM calculates the wrong formula correctly."],
    ["Work with letters", "It returns numbers. It doesn’t simplify expressions or prove theorems."],
    ["See a very thin spike", "An integral can miss a peak much narrower than its interval, without a warning."],
    ["Tell a torque from an energy", "Both have the same SI unit, so 5 N at 2 m comes back as 10 J."],
  ])}
<section class="wrap" id="algebra">
<h2>The idea behind the name</h2>
<div class="idea">
<figure><svg viewBox="0 0 64 64" role="img" aria-label="Two arrows from one point and the area between them"><path fill="#EDB32E" d="M5 36L29 2L59 28L35 62Z"/><path stroke="#fff" stroke-width="1.8" d="M5 36L25.83 6.49"/><path fill="#fff" d="M29 2L28.61 8.45L23.05 4.53Z"/><path stroke="#fff" stroke-width="1.8" d="M5 36L30.84 58.40"/><path fill="#fff" d="M35 62L28.62 60.97L33.07 55.83Z"/></svg></figure>
<div class="points">
<div><h3>A product you can draw</h3><p>CGRM stands for Clifford Geometric Relational Model. In William Clifford’s algebra, two arrows multiply into an area. CGRM uses that area to notice when two claims about a concept pull apart.</p></div>
<div><h3>The numbers are ordinary</h3><p>Sums, units and uncertainties follow the usual rules of arithmetic and of measurement. Nothing here is new science.</p></div>
<div><h3>The mark</h3><p>Euclid called the L-shaped piece around an area a gnomon. The Greek word means “one that knows or examines”.</p></div>
</div>
</div>
</section>`,
  scripts: ["calculator.js", "canvas-formula.js", "arena.js"],
});

/* ---- the other five ---- */
const GO = { logic: "Check it", solid: "Build it", audio: "Make it" };
const tool = (p) => p.live
  ? `<p class="lead">Your browser draws it as you ask. x and y are the place of each point, with 0 in the center, and r, g and b are its color.</p>
<div class="tool split">
<div>
<div class="presets">${presets(p.live.map(([n]) => n))}</div>
<label for="formula" style="margin-top:18px">The formula</label>
<textarea id="formula" class="code" rows="6" maxlength="1500" spellcheck="false" autocapitalize="off">${esc(p.live[0][1])}</textarea>
<div class="row" style="margin-top:10px"><button class="btn main" type="button" id="paint">Draw it</button></div>
</div>
<div><div class="stage"><canvas id="pic" width="640" height="480" role="img" aria-label="The picture that the formula draws"></canvas></div><p class="oops" id="oops" role="status"></p></div>
</div>
${data(p.live)}`
  : `<p class="lead">This is the real engine, running in your browser. ${p.id === "inverse" ? "Your picture stays on your device." : "Each example is a command, like the ones a model writes. Change any part and run it again."}</p>
<div class="tool split">
<div>
<div class="presets">${presets(p.ex.map((e) => e.n))}</div>
<p class="statement q">${esc(p.ex[0].q)}</p><div class="fields"></div>
${p.id === "inverse"
    ? `<div class="own"><label for="own-png">Or read a PNG of yours</label><input class="file" id="own-png" type="file" accept="image/png"></div>`
    : `<div class="row" style="margin-top:16px"><button class="btn main go" type="button">${GO[p.id]}</button></div>
<details><summary>The whole command</summary><textarea class="whole code" rows="10" maxlength="15000" spellcheck="false" autocapitalize="off" aria-label="The whole command"></textarea><p class="oops bad" role="status"></p></details>`}
</div>
<div><div class="answer wait" role="status">The engine loads here</div><p class="why"></p><div class="show"></div><dl class="asked facts"></dl><div class="more"></div></div>
</div>
${data({ id: p.id, ex: p.ex })}`;

const packs = PAGES.map((p) => [`${p.path}`, page({
  path: p.path,
  title: `${p.name}: ${p.title}`,
  about: p.about,
  nav: nav(p.name),
  foot: [p.name, link(`${CODE}${p.repo}`, "Source code"), link("../", "All backpacks")],
  main: `
${hero(p.h1, p.lead, SIX[p.six], p.say, "../")}
<section class="wrap" id="try">
<h2>${p.tryH}</h2>
${tool(p)}
</section>
${cases(p.capsH, p.caps.map((c) => ({ ...c, svg: c.p })), "../")}
<section class="wrap" id="tests">
<h2>Its own tests</h2>
<p class="lead">${p.testLead}</p>
${kinds(p.kinds)}
</section>
${limits(p.lims)}`,
  scripts: p.live ? ["canvas-formula.js", "canvas-page.js"] : ["words.js", "examples.js"],
})]);

/* ---- write ---- */
export const files = Object.fromEntries([["", home], ["cgrm/", cgrm], ...packs].map(([path, html]) => [`${path}index.html`, html]));
files["sitemap.xml"] = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${["", "cgrm/", ...PAGES.map((p) => p.path)].map((path) => `  <url><loc>${SITE}${path}</loc></url>`).join("\n")}
</urlset>
`;
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  for (const [name, text] of Object.entries(files)) {
    const at = new URL(name, docs);
    mkdirSync(new URL(".", at), { recursive: true });
    writeFileSync(at, text);
  }
  console.log(`docs/: ${Object.keys(files).join(", ")}`);
}
