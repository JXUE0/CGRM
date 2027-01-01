// The same questions to a local model, with and without the library of laws.
//
//   node worker/build.mjs
//   node benchmarks/laws/run.mjs --url http://127.0.0.1:8080/v1 --groups library,outside --out answers.jsonl
//
// Both sides get the same instructions and examples, the same engine and the same tries. The side with the library gets
// one more piece: what `guide::laws_for` finds for the question, which is also what the website gives.
// The answer is the last result of the engine, compared with the truth of questions.json. Every reply is saved.
import { appendFileSync, readFileSync } from "node:fs";
import "../../worker/test/wasm-imports.mjs";

const { createEngine } = await import("../../worker/engine.js");
const option = (name, or) => {
  const at = process.argv.indexOf(`--${name}`);
  return at < 0 ? or : process.argv[at + 1];
};
const url = option("url", "http://127.0.0.1:8080/v1");
const groups = option("groups", "library,outside").split(",");
const sides = option("sides", "without,with").split(",");
const [part, parts] = option("part", "0/1").split("/").map(Number);
const out = option("out", "");
const TRIES = 3;
const MAX_TOKENS = 1200;

// What CGRM-Lab tells a small model today, with its example of a line. Lab is where these models are used.
const RULES = `Declare each quantity of the question with assert, then write one eval with its formula for each result that it asks for. The last eval is the answer.
- Copy numbers and units as the question gives them. CGRM converts them, so NEVER write a conversion factor such as 1000, 60 or 3600.
- "err" only when the question gives an uncertainty. CGRM adds the uncertainty to every result, so NEVER write a formula for it.
- "unit" only when the question gives one. Leave it out for plain numbers, counts and money.
- Write the calculation even when the units do not match. CGRM refuses it with the reason.
- A name has letters, digits and _, so write T_half and not t1/2. Powers are **, and ^ is the bitwise xor.`;
const LINES = `- A formula takes a whole list, as in y2 = y**2. There are no loops.
- A line to y against x, in Spanish "y frente a x", is fit_line(x, y).
- What a slope is equal to depends on the law. Before the fit, write in an explain step the law of MY question as y = (...)*x, with the y and the x of the fit and all its constants. What multiplies x is the slope: solve it for what I ask. The formula of an example is only for its own law.
- g_0 is a constant of CGRM, so a gravity that you calculate is g.`;
const EXAMPLES = [
  ["A block of 20 +/- 0.5 g takes up 8 +/- 0.1 cm^3. Find its density in kg/m^3.",
    '[{"op":"assert","s":"m","r":"v","o":20,"err":0.5,"unit":"g"},{"op":"assert","s":"V","r":"v","o":8,"err":0.1,"unit":"cm^3"},{"op":"eval","code":"m/V"}]'],
  ["A colony of 90 cells triples every 40 min. How many cells are there after 2 h?",
    '[{"op":"assert","s":"N0","r":"v","o":90},{"op":"assert","s":"step","r":"v","o":40,"unit":"min"},{"op":"assert","s":"t","r":"v","o":2,"unit":"h"},{"op":"eval","code":"N0*3**(t/step)"}]'],
];
const LINE_EXAMPLE = ["A string d = 0.6 m long sounds at nu = 83, 118, 144, 167 Hz, each +/- 1 Hz, when a force F = 20, 40, 60, 80 N stretches it. Fit a line to nu**2 against F and find its linear density mu.",
  '[{"op":"explain","text":"nu**2 against F: nu**2 = (1/(4*d**2*mu))*F, so slope = 1/(4*d**2*mu), and mu = 1/(4*d**2*slope)"},{"op":"assert","s":"d","r":"v","o":0.6,"unit":"m"},{"op":"assert","s":"F","r":"v","o":[20,40,60,80],"unit":"N"},{"op":"assert","s":"nu","r":"v","o":[83,118,144,167],"unit":"Hz","err":1},{"op":"eval","code":"nu2 = nu**2; f = fit_line(F, nu2)"},{"op":"eval","code":"mu = 1/(4*d**2*f_slope)"}]'];

function instructions(guide, side) {
  const examples = guide.data_commands ? [...EXAMPLES, LINE_EXAMPLE] : EXAMPLES;
  return [
    "You write commands for CGRM, an exact calculator that checks units and uncertainty. You NEVER calculate anything yourself.",
    "Answer with one JSON array of commands and nothing else.",
    guide.commands,
    guide.data_commands,
    guide.data_commands ? `${RULES}\n${LINES}` : RULES,
    ...examples.map(([question, commands]) => `Question: ${question}\n${commands}`),
    side === "with" && guide.laws ? `${guide.laws}\nExample with a law: ${guide.law_example}` : null,
  ].filter(Boolean).join("\n\n");
}

async function ask(messages) {
  const started = Date.now();
  const response = await fetch(`${url}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: option("model", "local"), messages, temperature: 0, max_tokens: MAX_TOKENS, chat_template_kwargs: { enable_thinking: false } }),
    signal: AbortSignal.timeout(900_000),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(JSON.stringify(body));
  return { text: body.choices[0].message.content ?? "", usage: body.usage, seconds: (Date.now() - started) / 1000 };
}

function commandsOf(text) {
  const found = text.replace(/<think>[\s\S]*?<\/think>/g, "").match(/\[[\s\S]*\]/);
  try {
    const list = JSON.parse(found[0]);
    return Array.isArray(list) ? list : null;
  } catch {
    return null;
  }
}

const near = (got, want, within) => typeof got === "number" && Math.abs(got / want - 1) <= within;

async function answer(question, side) {
  const engine = createEngine();
  const messages = [{ role: "system", content: instructions(engine.guide(question.question), side) }, { role: "user", content: question.question }];
  const rounds = [];
  let value = null;
  for (let i = 0; i < TRIES; i++) {
    const reply = await ask(messages);
    const commands = commandsOf(reply.text)?.filter((c) => c && ["assert", "eval"].includes(c.op));
    const results = (commands ?? []).map((c) => engine.execute(c.op === "assert" ? { r: "v", ...c } : c));
    rounds.push({ ...reply, results });
    const refused = results.find((r) => !r.ok);
    const last = results.findLast((r, k) => commands[k].op === "eval");
    value = last?.ok && typeof last.value === "number" ? last.value : null;
    if (commands?.length && !refused) break;
    const why = commands?.length
      ? results.map((r, k) => (r.ok ? null : `${JSON.stringify(commands[k])}\n${r.error}`)).filter(Boolean).join("\n")
      : "That was not a valid JSON array of commands.";
    messages.push({ role: "assistant", content: reply.text }, { role: "user", content: `${why}\nWrite the whole JSON array again, corrected.` });
  }
  // A law in the answer may be used, refused or left aside. All three are worth knowing.
  const used = rounds.at(-1).text.match(/law\(\s*"?([^,")]+)/)?.[1] ?? null;
  return { id: question.id, group: question.group, law: question.law, side, right: [question.truth, question.also].some((truth) => truth !== undefined && near(value, truth, question.within)), value, truth: question.truth, used, tries: rounds.length, rounds };
}

const questions = JSON.parse(readFileSync(new URL("questions.json", import.meta.url), "utf8"))
  .filter((q) => groups.includes(q.group))
  .filter((_, i) => i % parts === part);
for (const question of questions) {
  for (const side of question.group === "next" ? ["without"] : sides) {
    let line;
    try {
      line = await answer(question, side);
    } catch (error) {
      line = { id: question.id, group: question.group, law: question.law, side, right: false, error: String(error) };
    }
    console.log(`ANSWER ${JSON.stringify(line)}`);
    if (out) appendFileSync(out, `${JSON.stringify(line)}\n`);
  }
}
