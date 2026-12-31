# The website

`docs/` is what cgrm.xuestudios.com serves: a home page and one page for each backpack. Those pages are written by a script, so change the source and not the result.

| To change | Edit | Then run |
| --- | --- | --- |
| A text, a plate, an example, a limit | `content.mjs` | `node site/build.mjs` |
| The layout of a page | `build.mjs` | `node site/build.mjs` |
| "Three ways to carry them" | `install.html` | `node site/build.mjs` |
| The live comparison | `arena.html`, `turnstile.html` and `docs/assets/arena.js` | `node site/build.mjs` |
| Styles and scripts | `docs/assets/` | nothing |

Test it with `node --test site/test/*.test.mjs`, and look at it with any server of static files, for example `python3 -m http.server --directory docs`. The live comparison needs the Worker: see `worker/README.md`.

## The engines

Each page runs the real engine in the browser, from `docs/assets/engines/`. None of them can reach the network or the page.

- `cgrm.wasm` is a copy of `worker/cgrm_engine.wasm`. `node worker/build.mjs` writes both.
- `logic.wasm`, `solid.wasm`, `audio.wasm` and `inverse.wasm` come from the other four repositories, at the commits that `engines/build.py` lists. To update one, change its commit and run `python3 site/engines/build.py`, and then `python3 site/engines/licenses.py`, which writes the sources and the licences beside them.
- CGRM-Canvas has no engine here: `docs/assets/canvas-formula.js` reads its formulas and draws them.

## Results of models

The pages say what each test asks, and show no results of models yet. Add them when a model has been measured on the same questions with and without the backpack, and give the version and the date with the figures. A model alone can be asked all the questions of CGRM and CGRM-Logic. For the others, say what was compared: only the numbers in CGRM-3D and CGRM-Audio, unless the model writes its own code; an SVG in CGRM-Canvas; and the picture itself in CGRM-Inverse, for models that can see.
