# Website Worker

`index.js` serves `/api/arena`, the live comparison at [cgrm.xuestudios.com](https://cgrm.xuestudios.com/#arena). Everything else is the static site in `docs/`.

It has no calculation rules of its own. `cgrm_engine.wasm` is the Rust engine in `cgrm-rs`, the same one as in the `cgrm` program and its MCP server. The model's instructions take what the engine accepts from it too (`cgrm-rs/src/guide.rs`), so a new function needs no change here.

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
