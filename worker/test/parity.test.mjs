// The website's engine must agree with the program: same results, same errors.
// CGRM_BIN points to the program (default: the release build in cgrm-rs/target).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import "./wasm-imports.mjs";
import { cases, randomFormulas } from "./cases.mjs";

const { createEngine } = await import("../engine.js");
const program = process.env.CGRM_BIN ?? fileURLToPath(new URL("../../cgrm-rs/target/release/cgrm", import.meta.url));

const inProgram = (commands) =>
  JSON.parse(execFileSync(program, ["exec", JSON.stringify(commands)], { cwd: tmpdir(), encoding: "utf8" }))
    .map(({ latency_ms: _latency, ...result }) => result);

const inWeb = (commands) => {
  const engine = createEngine();
  return commands.map((command) => engine.execute(command));
};

// WebAssembly has its own sin, exp and similar, which may round the last digit differently.
const NUMBER = /-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/g;
let widest = 0;

// `size` is the err_rss of a result that was recalculated at many points: next to it, a mean near zero is only rounding.
function agree(web, native, path, size = 0) {
  if (typeof web === "number" && typeof native === "number") {
    const gap = web === native ? 0 : Math.abs(web - native) / Math.max(Math.abs(web), Math.abs(native), size);
    widest = Math.max(widest, gap);
    assert.ok(gap <= 1e-12, `${path}: ${web} on the web, ${native} in the program`);
  } else if (web && native && typeof web === "object" && typeof native === "object") {
    assert.deepEqual(Object.keys(web).sort(), Object.keys(native).sort(), path);
    for (const key of Object.keys(web)) agree(web[key], native[key], `${path}.${key}`, key === "nonlinear" ? native.err_rss : size);
  } else if (typeof web === "string" && typeof native === "string" && web !== native) {
    assert.equal(web.replace(NUMBER, "#"), native.replace(NUMBER, "#"), path);
  } else {
    assert.equal(web, native, path);
  }
}

// The cases that the Python and Rust tests already share: published datasets, fits, tests, functions and past faults.
const read = (file) => JSON.parse(readFileSync(new URL(`../../tests/${file}`, import.meta.url), "utf8"));
const files = ["data_cases.json", "engine_cases.json", "uncertainty_cases.json", "laws_cases.json"];
for (const { name, setup = [], code, command, repeat } of files.flatMap(read)) {
  cases[`shared: ${name}`] = [...setup, command ?? { op: "eval", code, ...(repeat ? { repeat } : {}) }];
}
cases["shared: standard atomic weights"] = Object.keys(read("atomic_weights.json")).map((symbol) => ({
  op: "eval", code: `molar_mass(${symbol})`,
}));

// The website has a limit of work, so it may answer without checking the err of a long formula. It must say so.
const unchecked = (result) => (result.notes ?? []).some((note) => note.includes("too long to check"));
const longCases = new Set(["shared: A double integral with an uncertain bound"]);

for (const [name, commands] of Object.entries(cases)) {
  test(`same as the program: ${name}`, () => {
    const [web, native] = [inWeb(commands), inProgram(commands)];
    commands.forEach((command, i) => {
      const path = JSON.stringify(command).slice(0, 160);
      if (longCases.has(name) && unchecked(web[i])) agree(web[i].value, native[i].value, path);
      else agree(web[i], native[i], path);
    });
  });
}

test("same as the program: 400 random formulas", (t) => {
  const commands = randomFormulas(400);
  const [web, native] = [inWeb(commands), inProgram(commands)];
  commands.forEach((command, i) => agree(web[i], native[i], JSON.stringify(command)));
  const identical = web.filter((r, i) => JSON.stringify(r) === JSON.stringify(native[i])).length;
  t.diagnostic(`${identical} of ${web.length} results identical in every digit, ${web.filter((r) => r.ok).length} not errors`);
  t.diagnostic(`widest relative difference in all cases: ${widest}`);
});
