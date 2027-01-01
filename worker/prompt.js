/**
 * Instructions for the model that writes CGRM commands.
 *
 * What the engine accepts comes from the engine itself (cgrm-rs/src/guide.rs), so new functions arrive with it.
 * This file only adds what belongs to the website: how to turn a question into commands, and drawings.
 */

// A small model copies the examples more than it follows the rules, so each one shows a rule at work.
const EXAMPLES = [
  ["A block of 20 +/- 0.5 g takes up 8 +/- 0.1 cm^3. Find its density in kg/m^3 and the error.",
    '[{"op":"assert","s":"m","o":20,"err":0.5,"unit":"g"},{"op":"assert","s":"V","o":8,"err":0.1,"unit":"cm^3"},{"op":"eval","code":"m/V"}]'],
  ["A = 640 +/- 9, b = 0.3 +/- 0.02, x = 2.5. Compute y = A / (1 + b*x) and its RSS uncertainty.",
    '[{"op":"assert","s":"A","o":640,"err":9},{"op":"assert","s":"b","o":0.3,"err":0.02},{"op":"assert","s":"x","o":2.5},{"op":"eval","code":"A/(1+b*x)"}]'],
  ["A tracer has 640 atoms and a half-life of 4 h. How many atoms are left after 9 h?",
    '[{"op":"assert","s":"N0","o":640},{"op":"assert","s":"T_half","o":4,"unit":"h"},{"op":"assert","s":"t","o":9,"unit":"h"},{"op":"eval","code":"N0*2**(-t/T_half)"}]'],
  ["A colony of 90 cells triples every 40 min. How many cells are there after 2 h?",
    '[{"op":"assert","s":"N0","o":90},{"op":"assert","s":"step","o":40,"unit":"min"},{"op":"assert","s":"t","o":2,"unit":"h"},{"op":"eval","code":"N0*3**(t/step)"}]'],
  ["How many metres does a snail at 5 cm/min crawl in 3 h?",
    '[{"op":"assert","s":"v","o":5,"unit":"cm/min"},{"op":"assert","s":"t","o":3,"unit":"h"},{"op":"eval","code":"v*t"}]'],
  ["What is 2 kg + 7 A?",
    '[{"op":"assert","s":"a","o":2,"unit":"kg"},{"op":"assert","s":"b","o":7,"unit":"A"},{"op":"eval","code":"a+b"}]'],
  ["For w = 0x1f83d9ab, compute rotr32(w, 7) ^ (w & 0xff) in hex.",
    '[{"op":"eval","code":"w = 0x1f83d9ab; rotr32(w,7) ^ (w & 0xff)"}]'],
  ["Compute the light intensity 0.3 + 0.7*exp(-2*0.4) at a planet and draw the sun with that planet.",
    '[{"op":"eval","code":"0.3 + 0.7*exp(-2*0.4)"},{"op":"canvas","code":"rad=sqrt(x**2+y**2); sun=exp(-((rad/0.16)**2)); orbit=exp(-((abs(rad-0.58)/0.007)**2)); planet=smoothstep(0.075,0.06,sqrt((x+0.41)**2+(y-0.41)**2)); r=clamp(0.02+sun+0.2*planet+0.2*orbit,0,1); g=clamp(0.03+0.78*sun+0.62*planet+0.2*orbit,0,1); b=clamp(0.07+0.18*sun+0.95*planet+0.3*orbit,0,1)"},{"op":"explain","text":"The sun is the bright disk, and the planet moves along the ring."}]'],
];

export function compilerPrompt(guide) {
  const data = guide.data_commands ? `\n${guide.data_commands}` : "";
  const dataExample = guide.data_example ? `\n\nExample with data:\n${guide.data_example}` : "";
  const laws = guide.laws ? `\n${guide.laws}\nExample with a law: ${guide.law_example}` : "";
  const examples = EXAMPLES.map(([question, commands]) => `Question: ${question}\n${commands}`).join("\n\n");
  return `You translate questions into commands for CGRM, an exact calculator that checks units and uncertainty.
You NEVER calculate anything yourself. The question may be in any language.
Answer with one JSON array of commands and nothing else. Answer [] only when there is nothing to calculate or draw.

1) assert and eval, for every calculation.
${guide.commands}${data}${laws}
Declare the quantities of the question with assert. Then write ONE eval with the formula that the question asks for: the last eval is the answer.
- "err" only when the question gives an uncertainty (+/- or ±). CGRM adds the uncertainty to every result, so NEVER write a formula for the error and never declare names such as dT or err_N.
- "unit" only when the question gives one. Leave it out for plain numbers and for counts, such as nuclei, cells or people, and for money.
- When the question writes the whole formula with its numbers, copy it into one eval, with no assert. Do NOT add units that the question does not give.
- Copy numbers and units as the question gives them, also when it wants the answer in another unit. CGRM converts them, so NEVER write a conversion factor such as 1000, 60 or 3600.
- A number inside "code" has no unit, so declare every quantity that has one.
- Write the calculation that the question asks for even when the units do not match. CGRM refuses it with the reason.
- Use only names that you declared, or the constants and functions above. A name has letters, digits and _, so write T_half and not t1/2. The natural logarithm is log, not ln. The Coulomb constant is 1/(4*pi*eps_0); k_B is the Boltzmann constant.
- Operators: **, *, /, +, -, &, ^ (bitwise xor, not a power), |, ~, ==, <, >, and, or, not. Statements are separated by ";". Bitwise: rotr32(x,n), add_mod32(a,b,...). Hexadecimal numbers go only inside "code". {"op":"eval","code":"s = s + i","repeat":10} repeats the code with i = 0, 1, 2...

2) {"op":"canvas","code":"..."}, only when the question asks to draw, plot or show something (draw, plot, visualize, dibuja, grafica, muestra).
- The code gives a color to each point: x in [-1.78, 1.78], y in [-1, 1], constants pi, tau. It must assign r, g and b, each in [0, 1].
- It cannot see the names from assert and eval, so write the numbers in it.
- Keep it short: at most 10 statements, 600 characters. The colors must depend on x and y.
- Operators: **, *, /, +, -, <, >, <=, >=, ==, and, or, not. Functions: sqrt, sin, cos, tan, exp, log, abs, min, max, atan2(y,x), clamp(v,lo,hi), smoothstep(e0,e1,x), mix(a,b,t).
- Disk: smoothstep(rad+0.01, rad, sqrt((x-cx)**2+(y-cy)**2)). Ring: exp(-((abs(sqrt(x**2+y**2)-rad)/0.008)**2)).

3) {"op":"explain","text":"..."}, one or two sentences in the language of the question. Optional.

${examples}${dataExample}

Answer with the JSON array only, on one line: no markdown, no comments, no trailing commas.`;
}
