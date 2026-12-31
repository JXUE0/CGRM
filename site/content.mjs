// The texts, the plates and the examples of the site. build.mjs turns them into docs/.
const W = "#fff", K = "#161616", O = "#EDB32E";
const px = []; for (let y = 0; y < 11; y++) for (let x = 0; x < 6; x++) { const cx = 170 + x * 60, cy = 230 + y * 60 + 30; if (Math.hypot(cx - 500, cy - 560) < 335) px.push(`<rect x="${cx - 30}" y="${cy - 30}" width="60" height="60"/>`); }
const beat = []; for (let i = 0; i < 61; i++) { const h = 24 + 290 * Math.abs(Math.cos(Math.PI * 4 * i / 60)); beat.push(`<rect x="${(110 + i * 12.8).toFixed(1)}" y="${(470 - h).toFixed(1)}" width="7" height="${(2 * h).toFixed(1)}"/>`); }
export const SIX = [
  { path: "cgrm/", name: "CGRM, for numbers", img: "units.png", big: "6,511", alt: "6,511 small squares in rows of 89, and a magnifier over the last one", say: "Someone said 73 × 89 + 14 is 6,510. It counted one more." },
  { path: "logic/", name: "CGRM-Logic, for arguments", big: "No", alt: "A black circle, rain, inside a white circle, wet street. An ochre dot, a hose, is in the white circle only", say: "The street is wet. Does it follow that it rained?",
    svg: `<rect width="1000" height="1250" fill="#CF3520"/><circle cx="500" cy="560" r="400" fill="${W}"/><circle cx="400" cy="640" r="215" fill="${K}"/><circle cx="735" cy="470" r="44" fill="${O}"/><text x="500" y="290" text-anchor="middle">Wet street</text><text x="400" y="665" text-anchor="middle" fill="#fff">Rain</text><text x="735" y="595" text-anchor="middle">Hose</text>` },
  { path: "3d/", name: "CGRM-3D, for solid pieces", big: "57.4 g", dark: 1, alt: "A black ball held in a white caliper that reads 24 mm", say: "A steel ball is 24 mm across. How much does it weigh?",
    svg: `<rect width="1000" height="1250" fill="${O}"/><path fill="${W}" d="M120 190H900V300H838V640L770 720V300H230V720L162 640V300H120Z"/><circle cx="500" cy="600" r="270" fill="${K}"/><path d="M330 520A200 200 0 0 1 440 412" fill="none" stroke="#fff" stroke-width="16" stroke-linecap="round"/><text x="500" y="272" text-anchor="middle">24 mm</text>` },
  { path: "audio/", name: "CGRM-Audio, for sound", big: "4 beats", alt: "White bars that swell and fade four times over one second", say: "Two notes, 440 and 444 Hz. How often do they swell in a second?",
    svg: `<rect width="1000" height="1250" fill="${K}"/><g fill="${W}">${beat.join("")}</g><path d="M110 815V845H890V815" fill="none" stroke="${O}" stroke-width="7"/><text x="890" y="930" text-anchor="end" fill="#fff">One second</text>` },
  { path: "canvas/", name: "CGRM-Canvas, for drawings", img: "waves.png", alt: "Black and white rings from two ochre points, crossing in a checked pattern", say: "Two waves meet. The formula decides where it is bright." },
  { path: "inverse/", name: "CGRM-Inverse, for pictures", big: "1 circle", alt: "A disc whose left half is made of coarse squares and whose right half is smooth", say: "The picture is only squares of color. It says what they draw.",
    svg: `<rect width="1000" height="1250" fill="#1D49B0"/><g fill="${W}" shape-rendering="crispEdges">${px.join("")}</g><path fill="${W}" d="M500 230A330 330 0 0 1 500 890Z"/><circle cx="500" cy="560" r="330" fill="none" stroke="${O}" stroke-width="9"/>` },
];
const P = {};

/* ---- Logic ---- */
P.eq = (() => { // paid&&(vip||coupon) against (paid&&vip)||coupon, in the 8 cases
  let s = ""; for (let i = 0; i < 8; i++) { const p = i & 4, v = i & 2, c = i & 1, A = !!(p && (v || c)), B = !!((p && v) || c), y = 130 + i * 118;
    s += `<rect x="270" y="${y}" width="190" height="84" fill="${A ? W : K}"/><rect x="540" y="${y}" width="190" height="84" fill="${B ? W : K}"/>` + (A !== B ? `<circle cx="800" cy="${y + 42}" r="24" fill="${O}"/>` : ""); }
  return `<rect width="1000" height="1250" fill="#CF3520"/>${s}`; })();
P.seat = (() => { // the 24 ways to sit four people; one is right
  let s = ""; for (let i = 0; i < 24; i++) { const x = 155 + (i % 4) * 230, y = 150 + Math.floor(i / 4) * 140, ok = i === 13;
    for (let k = 0; k < 4; k++) s += `<rect x="${x - 78 + k * 40}" y="${y - 34}" width="32" height="68" fill="${ok ? O : W}"${ok ? "" : ' fill-opacity=".38"'}/>`; }
  return `<rect width="1000" height="1250" fill="#1D49B0"/>${s}`; })();
P.change = (() => { // cash 0..20 across, price 1..20 up: below zero when cash < price
  let s = ""; for (let c = 0; c <= 20; c++) for (let p = 1; p <= 20; p++) { const bad = c < p; s += `<rect x="${95 + c * 39}" y="${900 - p * 39}" width="33" height="33" fill="${c === 0 && p === 1 ? O : bad ? "#CF3520" : W}"/>`; }
  return `<rect width="1000" height="1250" fill="${K}"/>${s}`; })();

/* ---- 3D ---- */
P.plate = `<rect width="1000" height="1250" fill="#1D49B0"/><path fill="${W}" d="M110 520L560 320L890 480L440 700Z"/><path fill="#BFC6CF" d="M110 520L440 700V764L110 584Z"/><path fill="${K}" d="M440 700L890 480V544L440 764Z"/><ellipse cx="500" cy="510" rx="72" ry="36" fill="${O}" transform="rotate(-1 500 510)"/>`;
P.miss = `<rect width="1000" height="1250" fill="#CF3520"/><path fill="${W}" d="M150 350V760A150 46 0 0 0 450 760V350Z"/><ellipse cx="300" cy="350" rx="150" ry="46" fill="${K}"/><path d="M560 350V760A150 46 0 0 0 860 760V350A150 46 0 0 0 560 350A150 46 0 0 0 860 350" fill="none" stroke="${O}" stroke-width="11" stroke-dasharray="26 20"/>`;
P.gap = `<rect width="1000" height="1250" fill="${K}"/><circle cx="270" cy="560" r="190" fill="${W}"/><circle cx="764" cy="560" r="190" fill="${W}"/><rect x="460" y="540" width="114" height="40" fill="${O}"/><path d="M460 440V680M574 440V680" stroke="${O}" stroke-width="8"/>`;

/* ---- Audio ---- */
P.notes = `<rect width="1000" height="1250" fill="#1D49B0"/>${[0, 1, 2, 3, 4].map(i => `<rect x="90" y="${330 + i * 105}" width="820" height="7" fill="${W}" fill-opacity=".45"/>`).join("")}<rect x="90" y="700" width="260" height="66" fill="${W}"/><rect x="370" y="560" width="260" height="66" fill="${W}"/><rect x="650" y="445" width="260" height="66" fill="${O}"/><text x="108" y="751">D4</text><text x="388" y="611">F♯4</text><text x="668" y="496">A4</text>`;
P.siren = (() => { // 700 Hz, 25 m/s, 10 m away: the pitch that arrives
  const pt = []; for (let i = 0; i <= 80; i++) { const t = -3 + i * 6 / 80, x = 25 * t, f = 700 / (1 + 25 * x / Math.hypot(x, 10) / 343); pt.push(`${(90 + i * 10.25).toFixed(1)} ${(1180 - (f - 560) * 4.35).toFixed(1)}`); }
  return `<rect width="1000" height="1250" fill="${O}"/><path d="M500 210V910" stroke="${W}" stroke-width="9"/><path d="M${pt.join("L")}" fill="none" stroke="${K}" stroke-width="44"/><text x="90" y="250">Coming</text><text x="910" y="880" text-anchor="end">Going</text>`; })();
P.guitar = `<rect width="1000" height="1250" fill="#CF3520"/><circle cx="500" cy="560" r="330" fill="${W}"/><circle cx="500" cy="560" r="270" fill="${K}"/>${[0, 1, 2, 3, 4, 5].map(i => i === 4 ? `<path d="M${400 + i * 40} 120V470L${372 + i * 40} 520M${400 + i * 40} 1000V680L${430 + i * 40} 622" fill="none" stroke="${O}" stroke-width="9"/>` : `<rect x="${396 + i * 40}" y="120" width="8" height="880" fill="${W}"/>`).join("")}`;

/* ---- Canvas ---- */
P.curve = (() => { const pt = []; for (let i = 0; i <= 200; i++) { const x = i / 20; pt.push(`${(90 + x * 82).toFixed(1)} ${(500 - x * Math.cos(x) * 38).toFixed(1)}`); }
  return `<rect width="1000" height="1250" fill="#1D49B0"/><path d="M90 130V920M90 500H910" stroke="${W}" stroke-opacity=".5" stroke-width="7"/><path d="M${pt.join("L")}" fill="none" stroke="${W}" stroke-width="22" stroke-linejoin="round"/>`; })();
P.fit = (() => { const X = t => 170 + t * 110, Y = v => 940 - v * 100, L = t => 1.22 + 0.96 * t; // level = 1.22 + 0.96 t
  return `<rect width="1000" height="1250" fill="${O}"/><path d="M110 200V940H890" fill="none" stroke="${K}" stroke-width="9"/><path d="M${X(-.4)} ${Y(L(-.4))}L${X(6.4)} ${Y(L(6.4))}" stroke="${W}" stroke-width="20"/>${[[0, 1.2], [2, 3.1], [4, 5.2], [6, 6.9]].map(([t, v]) => `<circle cx="${X(t)}" cy="${Y(v)}" r="30" fill="${K}"/>`).join("")}`; })();
P.label = (() => { const pt = []; for (let i = 0; i <= 80; i++) { const x = i * .15; pt.push(`${(170 + x * 58).toFixed(1)} ${(900 - 4 * Math.exp(-x / 3) * 150).toFixed(1)}`); }
  return `<rect width="1000" height="1250" fill="#CF3520"/><path d="M170 200V900H890" fill="none" stroke="${W}" stroke-width="9"/><path d="M${pt.join("L")}" fill="none" stroke="${W}" stroke-width="20"/><rect x="560" y="330" width="250" height="150" fill="none" stroke="${O}" stroke-width="9" stroke-dasharray="24 18"/><text x="685" y="425" text-anchor="middle" fill="#fff">y</text>`; })();

/* ---- Inverse ---- */
P.two = `<rect width="1000" height="1250" fill="${K}"/><rect x="80" y="300" width="840" height="525" fill="${W}"/><circle cx="658" cy="562" r="184" fill="#CF3520"/><rect x="159" y="510" width="158" height="105" fill="#1D49B0"/><path d="M474 850V880H842V850" fill="none" stroke="${O}" stroke-width="8"/>`;
P.logo = `<rect width="1000" height="1250" fill="#1D49B0"/><path d="M500 130V960M85 545H915" stroke="${W}" stroke-opacity=".5" stroke-width="6"/><rect x="190" y="415" width="260" height="260" fill="${W}"/><circle cx="760" cy="545" r="130" fill="${O}"/>`;
P.photo = (() => { let s = ""; for (let y = 0; y < 14; y++) for (let x = 0; x < 14; x++) { const d = Math.hypot(x - 8.5, y - 4.5), v = y > 8 + Math.sin(x * .9) * 1.6 ? .12 : d < 2.6 ? 1 : .62 - y * .02 - d * .02; s += `<rect x="${108 + x * 56}" y="${150 + y * 56}" width="56" height="56" fill="${W}" fill-opacity="${v.toFixed(2)}"/>`; }
  return `<rect width="1000" height="1250" fill="#CF3520"/><g shape-rendering="crispEdges">${s}</g>`; })();

export const PAGES = [
  { id: "logic", path: "logic/", title: "the logic backpack for your AI model",
    about: "CGRM-Logic checks the arguments, puzzles, rules and short programs that your AI model writes, and shows the case that breaks them. Try it in your browser.",
    six: 1, name: "CGRM-Logic", repo: "CGRM-Logic",
    h1: "Logic checks the argument",
    lead: "Your model turns the question into premises and a conclusion. CGRM-Logic looks for a case that breaks it, and shows you that case when there is one.",
    say: "The street is wet. The model says it rained. Someone may have used a hose.",
    tryH: "Give it something to decide",
    ex: [
      { n: "The cat in the kitchen", q: "Every time the cat hears the tin opener she comes to the kitchen. She's in the kitchen now. Does it follow that she heard the tin opener?", cmd: {"op": "entails", "premises": ["hears_tin_opener -> kitchen", "kitchen"], "conclusion": "hears_tin_opener"} },
      { n: "The backup and the log", q: "If the backup ran, the log has an entry for tonight. The log has no entry for tonight. Can I logically conclude that the backup didn't run?", cmd: {"op": "entails", "premises": ["backup -> entry", "!entry"], "conclusion": "!backup"} },
      { n: "A change in the code", q: "A colleague's refactor changed `paid && (vip || coupon)` to `(paid && vip) || coupon`. Are the two logically equivalent?", cmd: {"op": "equivalent", "lhs": "paid && (vip || coupon)", "rhs": "(paid && vip) || coupon"} },
      { n: "Four chairs", q: "Seating puzzle: Ned, Olga, Pat and Rosa sit in chairs 1 to 4, one each. Ned isn't at either end, Olga is right next to Rosa with Olga on the lower number, and Pat is in chair 4. Who sits where?", cmd: {"op": "csp", "variables": {"Ned": [1, 2, 3, 4], "Olga": [1, 2, 3, 4], "Pat": [1, 2, 3, 4], "Rosa": [1, 2, 3, 4]}, "all_different": [["Ned", "Olga", "Pat", "Rosa"]], "constraints": ["Ned != 1", "Ned != 4", "abs(Olga - Rosa) == 1", "Olga < Rosa", "Pat == 4"]} },
      { n: "Who can restart what", q: "Permission check: Dana belongs to the ops team. The ops team manages the billing server. Whoever belongs to a team that manages a server can restart it. What can Dana restart?", cmd: {"op": "deduce", "facts": ["belongs(dana, ops_team)", "manages(ops_team, billing_server)"], "rules": ["can_restart(X, Y) :- belongs(X, T), manages(T, Y)"], "query": "can_restart(dana, ?)"} },
      { n: "A program that gives change", q: "This code gives change: `let c = cash - price; return c;`. With cash from 0 to 20 and price from 1 to 20, is the change never negative? There's no precondition.", cmd: {"op": "hoare", "inputs": {"cash": [0, 20], "price": [1, 20]}, "program": "let c = cash - price; return c;", "ensures": ["result >= 0"]} },
    ],
    capsH: "It shows you the case that decides",
    caps: [
      { p: P.eq, alt: "Eight pairs of blocks, white for true and black for false. Two pairs don’t match, and an ochre dot marks them", say: "Two conditions look alike. Two cases of eight tell them apart.", ask: "Is this change to the code safe?", ret: "Not the same, with the case" },
      { p: P.seat, big: "1 of 24", alt: "24 groups of four chairs, one of them in ochre", say: "Four people, four chairs, one way to sit.", ask: "Who sits where?", ret: "One solution, and there is no other" },
      { p: P.change, big: "−1", alt: "A grid of amounts paid and prices. Half of it is red, where the change is below zero, and one square is ochre", say: "The program is right until someone pays too little.", ask: "Is the change never negative?", ret: "It breaks at cash 0 and price 1" },
    ],
    testLead: "57 questions in English and Spanish. An answer is right when the verdict is, and when it gives the solution or the case the question asks for.",
    kinds: [["arguments", "Does it follow?", 10, "A visa is granted only if the passport is valid. Marta's passport is valid. Does it follow that her visa is granted?"], ["liars", "Knights, liars and conditions", 7, "Two people, each a knight who always tells the truth or a knave who always lies. Pia says 'At least one of us is a knave.' What are Pia and Quin?"], ["formulas", "Always true, or the same?", 7, "Is the statement (a -> b) || (b -> a) a tautology?"], ["puzzles", "Puzzles and schedules", 9, "Puzzle: x and y are whole numbers from 1 to 9. Their sum is 11 and their product is 28. What are they, if x is the smaller one?"], ["rules", "Rules and permissions", 7, "Permissions: Ivy is an editor, Joel is a viewer. Editors can publish. Can Joel publish, from these facts and rules?"], ["routes", "Routes and dependencies", 8, "Module auth depends on db, db depends on config, and config depends on auth. Is there a dependency cycle?"], ["theories", "Axioms and theorems", 4, "Axioms: p implies q; q implies not p; p holds. Is this a consistent theory?"], ["programs", "Short programs", 5, "Same program, with a precondition: cash >= price. “let c = cash - price; return c;”, cash from 0 to 20 and price from 1 to 20. Is the result never negative now?"]],
    lims: [["Know what you meant", "It checks what the model wrote. If the model leaves out a premise, the verdict is about another question."], ["Take every rule", "The rules for “who can do what” have no “not” yet."], ["Finish every case", "When there are too many cases, it says that it couldn’t decide."], ["Check all numbers", "A program is checked only for the range of numbers you give."]] },

  { id: "solid", path: "3d/", title: "solid pieces for your AI model",
    about: "CGRM-3D builds the piece that your AI model describes, measures its volume and weight, and saves the file for a 3D printer. Try it in your browser.",
    six: 2, name: "CGRM-3D", repo: "CGRM-3D",
    h1: "3D weighs the piece",
    lead: "Your model writes the shapes and the material. CGRM-3D builds the piece, measures its volume and its weight, and saves the file for your printer.",
    say: "A steel ball is 24 mm across. Nobody has to guess what it weighs.",
    tryH: "Give it something to build",
    ex: [
      { n: "A steel ball", q: "How much does a steel ball 24 mm across weigh?", cmd: {"op": "solid", "title": "Steel Ball", "material": "steel_304", "root": {"op": "sphere", "diameter": 24}} },
      { n: "A plate with a hole", q: "I want to print in PLA a plate of 80 x 50 x 6 mm with a hole 10 mm in diameter through its center, in the 6 mm direction. Give me its volume and mass.", cmd: {"op": "solid", "title": "Plate", "material": "pla", "root": {"op": "subtract", "children": [{"op": "box", "size": [80, 6, 50]}, {"op": "cylinder", "diameter": 10, "height": 6, "translate": [0, 0, 0]}]}, "resolution": 128} },
      { n: "A brass tube", q: "I need a brass tube 100 mm long, 20 mm across outside and 14 mm inside. How much does it weigh?", cmd: {"op": "solid", "title": "Tube", "material": "brass", "root": {"op": "subtract", "children": [{"op": "cylinder", "diameter": 20, "height": 100}, {"op": "cylinder", "diameter": 14, "height": 100, "translate": [0, 0, 0]}]}, "resolution": 128} },
      { n: "A hexagonal bar", q: "Design a brass hexagonal bar, 8 mm from the center to each flat side and 50 mm long, in 3D. How heavy is it?", cmd: {"op": "solid", "title": "Brass Hex Bar", "material": "brass", "root": {"op": "hex_prism", "radius": 8, "height": 50}, "resolution": 128} },
      { n: "Two copper balls", q: "Two copper balls of 10 mm radius have their centers 26 mm apart. Do they touch? How big is the gap?", cmd: {"op": "solid", "title": "Two copper balls", "parts": [{"name": "ball 1", "material": "copper", "root": {"op": "sphere", "radius": 10}}, {"name": "ball 2", "material": "copper", "root": {"op": "sphere", "radius": 10, "translate": [26, 0, 0]}}], "resolution": 128} },
      { n: "A rod in “bronze”", q: "A bronze-colored brass rod, 6 mm in radius and 80 mm long: how heavy is it?", cmd: {"op": "solid", "material": "bronze", "root": {"op": "cylinder", "radius": 6, "height": 80}} },
    ],
    capsH: "It tells you when the piece is wrong",
    caps: [
      { p: P.plate, alt: "A white plate seen from above, with an ochre hole through it", say: "A hole weighs nothing, so it is taken out first.", ask: "A plate of 80 × 50 × 6 mm with a hole", ret: "23.53 cm³ and 29.18 g in PLA" },
      { p: P.miss, alt: "A white cylinder, and beside it the outline of another one that doesn’t touch it", say: "A cut that misses the piece is not a cut.", ask: "One cylinder minus another beside it", ret: "Built, with a warning that nothing was removed" },
      { p: P.gap, big: "6 mm", alt: "Two white balls with a short ochre bar between them", say: "Two pieces, and the exact gap between them.", ask: "Do these two balls touch?", ret: "No, there are 6 mm between them" },
    ],
    testLead: "13 pieces described in English and Spanish. An answer is right when the volume, the weight or the gap matches the formula for that shape.",
    kinds: [["solids", "Volume, weight and fit", 13, "Model a copper washer: outer diameter 30 mm, hole of 14 mm, 3 mm thick. What does it weigh?"]],
    lims: [["Build very fine details", "A detail has to be a few cells wide in its grid. If it isn’t, it says which resolution it needs."], ["Give the same file everywhere", "Some STL files differ between Linux and Windows. The volume doesn’t."], ["Weigh a clash", "When two parts overlap, the total counts the shared space twice, and it says so."], ["Measure a clash exactly", "The volume that two parts share is good to a few percent."]] },

  { id: "audio", path: "audio/", title: "sound for your AI model",
    about: "CGRM-Audio makes the notes and tones that your AI model writes, and measures them in the sound itself. Try it in your browser.",
    six: 3, name: "CGRM-Audio", repo: "CGRM-Audio",
    h1: "Audio plays it and listens",
    lead: "Your model writes the notes, or the formula of the wave. CGRM-Audio makes the sound file and measures it, so the answer comes from the sound itself.",
    say: "Two notes almost alike, 440 and 444 Hz, swell four times in every second.",
    tryH: "Give it something to play",
    ex: [
      { n: "Two tones that beat", q: "Let me hear 300 Hz and 306 Hz sounding together for 4 seconds, so I can hear the beats.", cmd: {"op": "audio", "title": "Beats at 300 and 306 Hz", "duration_s": 4, "math_code": "s = 0.5*sin(tau*300*t) + 0.5*sin(tau*306*t); l = s; r = s"} },
      { n: "Three notes", q: "Play D4, F#4 and A4 one after another on a guitar, one beat each, at 90 bpm.", cmd: {"op": "audio", "title": "Guitar arpeggio", "bpm": 90, "engine": "karplus", "pattern": "D4:1 F#4:1 A4:1"} },
      { n: "A siren that drives past", q: "What do you hear when an ambulance passes at 25 m/s, 10 m away, with a 700 Hz siren?", cmd: {"duration_s": 6, "math_code": "c = 343; v = 25; d = 10; ts = t - 3; te = (c*c*ts - sqrt(c*c*v*v*ts*ts + (c*c - v*v)*d*d))/(c*c - v*v); s = 0.6*d/sqrt(d*d + v*v*ts*ts)*sin(tau*700*te); l = s; r = s", "op": "audio", "title": "Siren"} },
      { n: "One pure tone", q: "Make a pure 523 Hz tone that lasts 3 seconds.", cmd: {"op": "audio", "title": "Pure 523 Hz tone", "duration_s": 3, "math_code": "s = sin(tau*523*t); l = s; r = s"} },
      { n: "A “guitar”", q: "Play A3 for two beats on a guitar at 70 bpm.", cmd: {"op": "audio", "bpm": 70, "engine": "guitar", "pattern": "A3:2"} },
    ],
    capsH: "It measures what you would hear",
    caps: [
      { p: P.notes, alt: "Three white bars climbing like stairs across five lines, the last one in ochre", say: "Each note has a pitch, a start and an end.", ask: "D4, F♯4 and A4, one beat each", ret: "The last one ends at 2.0 s" },
      { p: P.siren, alt: "A thick black line that stays high, then drops as it crosses a white line, and stays low", say: "A siren drops as it drives past.", ask: "A 700 Hz siren at 25 m/s", ret: "From 753 Hz down to 654 Hz" },
      { p: P.guitar, alt: "The round mouth of a guitar with six strings, one of them broken", say: "It has no guitar, and it doesn’t pretend.", ask: "A3 on a “guitar”", ret: "Refused, with the sounds it does have" },
    ],
    testLead: "12 sounds asked for in English and Spanish. An answer is right when the pitch, the order and the length of the notes are.",
    kinds: [["sound", "Notes, chords, rhythms and tones", 12, "I need a G major chord (G3, B3, D4) held for four beats on a piano, tempo 60 bpm."]],
    lims: [["Play for longer", "A piece lasts up to 60 seconds and has up to 24 tracks."], ["Sing or speak", "It makes notes, drums and formulas."], ["Always count notes", "The same note repeated can be read as two tones very close together."], ["Say that it’s beautiful", "Its sounds were checked with numbers. Whether they please you is up to your ears."]] },

  { id: "canvas", path: "canvas/", title: "drawings and plots for your AI model",
    about: "CGRM-Canvas draws the formula that your AI model writes, and plots data with its units and its best line. Try it in your browser.",
    six: 4, name: "CGRM-Canvas", repo: "CGRM-Canvas",
    h1: "Canvas draws the formula",
    lead: "Your model writes a formula. CGRM-Canvas works out the color of every point from it, and plots your data with its units and its best line.",
    say: "Two waves meet. Nobody drew these rings: the formula decides where it is bright.",
    tryH: "Give it a formula to draw",
    live: [
      ["Two waves", "a = hypot(x + 0.5, y)\nb1 = hypot(x - 0.5, y)\nw = sin(45*a) + sin(45*b1)\nr = step(0, w); g = r; b = r"],
      ["A ring", "d = abs(hypot(x, y) - 0.7)\nm = 1 - smoothstep(0.045, 0.055, d)\nr = m; g = m; b = m"],
      ["A sun and a planet", "sun = step(hypot(x, y), 0.3)\nblue = step(hypot(x - 1, y), 0.1)\nr = sun*0.93 + blue*0.11\ng = sun*0.7 + blue*0.29\nb = sun*0.18 + blue*0.69"],
      ["A six-petal flower", "a = atan2(y, x)\nm = step(hypot(x, y), 0.55 + 0.3*cos(6*a))\nr = m; g = m; b = m"],
      ["A formula with a mistake", "m = circl(x, y, 0.5)\nr = m; g = m; b = m"],
    ],
    capsH: "It plots what is there",
    caps: [
      { p: P.curve, alt: "A white wave that grows from left to right, on two thin axes", say: "The curve is the function, at every point.", ask: "The graph of x·cos(x) from 0 to 10", ret: "The curve, with both axes numbered" },
      { p: P.fit, alt: "Four black dots close to a white line that climbs", say: "Four readings, and the line that fits them best.", ask: "Plot these levels with their best line", ret: "A slope of 0.0096 ± 0.0003 m/s" },
      { p: P.label, alt: "A curve on two axes, and an empty dashed box with the letter y", say: "A name that is on no axis is refused.", ask: "Call the axis “y”, when the formula has no y", ret: "Refused, with how to write it" },
    ],
    testLead: "12 pictures asked for in English and Spanish. A drawing is right when the colors at fixed points are, and a plot when its curve and its line are.",
    kinds: [["drawings", "Drawings", 8, "Draw a white ring around the center, 0.7 in radius and 0.1 thick, with nothing inside, on black."], ["plots", "Plots", 4, "Show me the graph of y = x*cos(x) from x = 0 to x = 10."]],
    lims: [["Fix the formula", "If the model writes the ring inside out, you get it inside out."], ["Draw forces or circuits", "It has plots and pictures from formulas. Diagrams with their own symbols are not there yet."], ["Know if the data are true", "It plots what you give it."], ["Tell a radius from a red", "The letter r sets the red of each point. A formula that also uses it as a radius can come out in the wrong color."]] },

  { id: "inverse", path: "inverse/", title: "pictures for a model that can’t see",
    about: "CGRM-Inverse measures the shapes, colors and places of a simple picture, so that a model that only reads text can describe it. Try it in your browser.",
    six: 5, name: "CGRM-Inverse", repo: "CGRM-Inverse",
    h1: "Inverse reads the picture",
    lead: "Give it a simple picture. CGRM-Inverse measures its shapes, colors and places, so that a model that can’t see can still tell you what is there.",
    say: "The picture is only squares of color. Together they draw one circle.",
    tryH: "Give it a picture to read",
    ex: [
      { n: "Two shapes", q: "Which shape is bigger?", shapes: [480, 300, "#ffffff", [["circle", .6, 0, .7, 0, "#C8321E"], ["box", -1, 0, .3, .2, "#1E46B4"]]] },
      { n: "One circle", q: "Which shapes are in this picture, and what color is each?", shapes: [480, 270, "#101418", [["circle", 0, 0, .45, 0, "#E03030"]]] },
      { n: "A logo", q: "Describe the logo I attached so I can draw it again.", shapes: [480, 270, "#ffffff", [["box", -.5, 0, .3, .3, "#2070E0"], ["circle", .6, 0, .3, 0, "#F0C020"]]] },
    ],
    capsH: "It says how far to trust it",
    caps: [
      { p: P.two, alt: "A white picture with a blue rectangle on the left and a larger red circle on the right, measured by an ochre bracket", say: "Bigger is a number, not an impression.", ask: "Which shape is bigger?", ret: "The circle, 24.0% against 3.8%" },
      { p: P.logo, alt: "A white square and an ochre circle on two axes that cross in the middle", say: "A place is two numbers from the center.", ask: "Describe this logo so I can redraw it", ret: "Each shape with its place, size and color" },
      { p: P.photo, alt: "A landscape made of coarse squares, with a pale sun over dark hills", say: "A photo only gets a rough copy, and it says so.", ask: "What does this photo show?", ret: "A few shapes, with a warning" },
    ],
    testLead: "6 simple pictures, asked about in English and Spanish. An answer is right when it names the shape and its color.",
    kinds: [["pictures", "Shapes, colors and places", 6, "Describe the logo I attached so I can draw it again."]],
    lims: [["Understand a photo", "It turns it into a few shapes, and warns that they are a rough copy."], ["Describe every shape", "It counts them all, but describes the ten largest."], ["Name every shape", "A small half disc or quarter disc can come back as a polygon."], ["Read other files", "It opens PNG pictures only."]] },
];

/* What the 160 questions about numbers are: [key, kind, how many, one of them] */
export const CGRM_KINDS = [
  ["", "Physics and chemistry", 58, "How far does a train travel while it brakes from 90 km/h to a stop at a steady 0.8 m/s²?"],
  ["", "Long sums, equations and integrals", 21, "What is (999,983 × 999,979) − 999,981² + 1/7?"],
  ["", "Data, fits and statistics", 20, "What is the best line through these six readings?"],
  ["", "Uncertainty", 11, "A pendulum is 145 ± 0.4 cm long. How long does it take to swing?"],
  ["", "Growth, yes or no, and bits", 16, "Is 17.4 × 8.9 more than 155?"],
  ["", "Things to refuse", 14, "How much is 5 m plus 3 s?"],
  ["", "Nothing to calculate", 14, "Who was William Clifford?"],
  ["", "Plots", 6, "Show me the graph of this function."],
];
