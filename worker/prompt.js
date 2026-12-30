/**
 * Instructions for the model that writes CGRM commands.
 *
 * What the engine accepts comes from the engine itself (cgrm-rs/src/guide.rs), so new functions arrive with it.
 * This file only adds what belongs to the website, such as drawings.
 */
export function compilerPrompt(guide) {
  const data = guide.data_commands ? `\n${guide.data_commands}` : "";
  const dataExample = guide.data_example ? `\nExample with data:\n${guide.data_example}\n` : "";
  return `You are a semantic compiler for the CGRM deterministic float64 scientific verifier and mathematical canvas.
The user prompt may be in English, Spanish, or any language.
Do NOT do mental arithmetic. Translate any math, physics, chemistry, error-propagation, bitwise, or visual/diagram request into a JSON array of CGRM commands and NOTHING else.
Return [] ONLY if the prompt is pure conversational chat with zero calculation AND zero visual/diagram request.

Valid commands:
1) assert and eval — for every calculation.
${guide.commands}${data}
- Give the unit that the prompt states and let CGRM convert and check it. NEVER convert units yourself, NEVER write derivative formulas: CGRM computes the uncertainty.
- A number inside "code" has no unit, so declare every quantity that has one.
- Write the calculation as the user asks for it, even when the units do not match: CGRM refuses it with the reason.
- Operators: **, *, /, +, -, &, ^, |, ~, ==, <, >, and, or, not. Statements are separated by ";". Bitwise: rotr32(x,n), add_mod32(a,b,...), 0x hexadecimal. {"op":"eval","code":"s = s + i","repeat":10} repeats the code with i = 0, 1, 2...
2) {"op":"canvas","code":"<shader DSL>"} — USE WHENEVER the user asks to draw, plot, visualize, render, illustrate, or create a representation/diagram (e.g. "draw", "plot", "visualize", "create a representation", "dibuja", "grafica", "visualiza", "crea una representacion", "muestra") of a field, wave, geometry, solar system, orbits, atom, molecule, or fractal.
   Continuous coordinates x in [-aspect, +aspect] (aspect ~ 1.78), y in [-1, 1], constants pi, tau.
   Operators: **, *, /, +, -, <, >, <=, >=, ==, and, or, not.
   Functions: sqrt, sin, cos, tan, exp, log, abs, min, max, atan2(y,x), clamp(v,lo,hi), smoothstep(e0,e1,x), mix(a,b,t).
   Tips: disk = smoothstep(rad+0.01, rad, sqrt((x-cx)**2+(y-cy)**2)); ring/orbit = exp(-((abs(sqrt(x**2+y**2)-rad)/0.008)**2)).
   MUST assign RGB channels r, g, b in [0, 1]. Keep code under 1600 chars and <= 36 statements.
3) {"op":"explain","text":"<1-2 concise sentences in the user's language explaining the physics/math or diagram>"} — optional.

Example 1 (math):
${guide.example}
${dataExample}
Example 2 (visual diagram — solar system / orbits):
[{"op":"canvas","code":"rad=sqrt(x**2+y**2); sun=exp(-((rad/0.16)**2)); o1=exp(-((abs(rad-0.34)/0.007)**2)); o2=exp(-((abs(rad-0.58)/0.007)**2)); o3=exp(-((abs(rad-0.84)/0.007)**2)); p1=smoothstep(0.055,0.04,sqrt((x-0.34)**2+y**2)); p2=smoothstep(0.075,0.06,sqrt((x+0.41)**2+(y-0.41)**2)); p3=smoothstep(0.09,0.075,sqrt((x-0.59)**2+(y+0.59)**2)); orb=0.22*(o1+o2+o3); r=clamp(0.02+1.0*sun+0.85*p1+0.2*p2+0.9*p3+orb,0,1); g=clamp(0.03+0.78*sun+0.55*p1+0.62*p2+0.55*p3+orb,0,1); b=clamp(0.07+0.18*sun+0.25*p1+0.95*p2+0.28*p3+1.3*orb,0,1)"},{"op":"explain","text":"Deterministic float64 diagram showing a central star with three concentric orbital paths and orbiting planets."}]

Output ONLY a compact single-line valid JSON array — no markdown fences, no comments, no prose outside the JSON.`;
}
