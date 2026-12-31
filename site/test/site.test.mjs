// The pages in docs/ are the ones that site/build.mjs writes, their links work, and their examples run.
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";
import { files } from "../build.mjs";
import { PAGES } from "../content.mjs";

const docs = new URL("../../docs/", import.meta.url);
const read = (name) => readFileSync(new URL(name, docs));
const pages = Object.keys(files).filter((f) => f.endsWith(".html"));

test("docs/ holds what build.mjs writes", () => {
  for (const [name, text] of Object.entries(files)) assert.ok(read(name).toString() === text, `docs/${name} is not up to date: run node site/build.mjs`);
});

test("the CGRM page runs the engine of the Worker", () => {
  assert.ok(read("assets/engines/cgrm.wasm").equals(readFileSync(new URL("../../worker/cgrm_engine.wasm", import.meta.url))), "run node worker/build.mjs");
});

test("every link inside the site goes somewhere", () => {
  const ids = Object.fromEntries(pages.map((p) => [p, new Set([...files[p].matchAll(/ id="([^"]+)"/g)].map((m) => m[1]))]));
  for (const page of pages) {
    for (const [, target] of files[page].matchAll(/ (?:href|src)="([^"]+)"/g)) {
      const url = new URL(target, `https://cgrm.xuestudios.com/${page}`);
      if (url.origin !== "https://cgrm.xuestudios.com") continue;
      let file = url.pathname.slice(1);
      if (!file || file.endsWith("/")) file += "index.html";
      assert.ok(existsSync(new URL(file, docs)) && statSync(new URL(file, docs)).isFile(), `${page}: ${target}`);
      if (url.hash) assert.ok(ids[file].has(url.hash.slice(1)), `${page}: ${target} has no such section`);
    }
  }
});

test("the sections of the old page still open", () => {
  const home = files["index.html"], cgrm = files["cgrm/index.html"];
  for (const id of ["install", "mcp", "rust", "lab"]) assert.match(home, new RegExp(` id="${id}"`));
  for (const id of ["checks", "benchmarks", "verifier", "arena", "algebra"]) {
    assert.match(cgrm, new RegExp(` id="${id}"`));
    assert.match(home, new RegExp(`[(|]${id}[|)]`));
  }
});

/** These examples show how a backpack refuses. */
const REFUSED = ["A rod in “bronze”", "A “guitar”", "A formula with a mistake"];
const ENGINE = { logic: "logic", solid: "solid", audio: "audio" };
for (const page of PAGES.filter((p) => ENGINE[p.id])) {
  test(`the ${page.name} examples have an answer`, async () => {
    const module = await WebAssembly.compile(read(`assets/engines/${ENGINE[page.id]}.wasm`));
    assert.deepEqual(WebAssembly.Module.imports(module), []);
    for (const example of page.ex) {
      const w = (await WebAssembly.instantiate(module)).exports;
      const text = new TextEncoder().encode(JSON.stringify(example.cmd));
      const at = w.pack_input(text.length);
      new Uint8Array(w.memory.buffer, at, text.length).set(text);
      const length = w.pack_run() >>> 0, out = w.pack_output();
      const answer = JSON.parse(new TextDecoder().decode(new Uint8Array(w.memory.buffer, out, length)));
      assert.equal(answer.result.ok, !REFUSED.includes(example.n), `${example.n}: ${answer.result.error}`);
      assert.ok(answer.view || answer.result.error, example.n);
    }
  });
}

test("the Canvas examples and the waves plate are formulas that the page can read", () => {
  const box = vm.createContext({});
  vm.runInContext(`${read("assets/canvas-formula.js")};globalThis.parse = parseCanvasDslBrowser; globalThis.value = evalCanvasNode;`, box);
  const all = [...PAGES.find((p) => p.id === "canvas").live, ["waves", JSON.parse(read("assets/plates/formulas.json")).plates.waves]];
  for (const [name, formula] of all) {
    const env = { x: 0.1, y: -0.2, aspect: 0.8 };
    const draw = () => { for (const s of box.parse(formula)) env[s.tgt] = box.value(s.expr, env); };
    if (REFUSED.includes(name)) {
      assert.throws(draw);
      continue;
    }
    draw();
    for (const k of "rgb") assert.ok(Number.isFinite(Number(env[k])), `${name}: ${k}`);
  }
});
