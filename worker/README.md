# Website Worker

`index.js` serves `/api/arena`, the live comparison at [cgrm.xuestudios.com](https://cgrm.xuestudios.com/cgrm/#arena). Everything else is the static site in `docs/`.

It has no calculation rules of its own. `cgrm_engine.wasm` is the Rust engine in `cgrm-rs`, the same one as in the `cgrm` program and its MCP server. The model's instructions take what the engine accepts from it too (`cgrm-rs/src/guide.rs`), so a new function needs no change here.

## What the model writes

- `prompt.js` tells the model how to turn a question into commands. Small models copy its examples, so change them with care and try the site's own examples again.
- When the commands could not run because of how they were written (broken JSON or syntax, a name that was never declared, a unit that the model made up), the model gets the reason and one second try. The page says so.
- A question that CGRM refuses gets no second try: units that do not match, a temperature below absolute zero, a division by zero, or a unit in the question that CGRM does not know. A second try that drops or changes a unit is not used.
- When the answer runs out of room inside a drawing, the finished calculation still counts, and the page says that the drawing is missing.

## Deploy

```bash
git pull
npx wrangler deploy
```

This needs Node, not Rust: the built engine is in the repository. When a change to `cgrm-rs` reaches `main`, the workflow **Website engine** builds it again, tests it and commits it. Deploy after that workflow finishes.

## Build and test by hand

```bash
rustup target add wasm32-unknown-unknown
node worker/build.mjs
cargo build --release --manifest-path cgrm-rs/Cargo.toml
node --test worker/test/*.test.mjs
```

The tests need Node 22.15 or later. They compare the website's engine with the program, and run the Worker with a stand-in for the language model.
