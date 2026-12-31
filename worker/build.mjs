// Compile cgrm-rs to worker/cgrm_engine.wasm, and copy it for the calculator of the CGRM page.
import { execFileSync } from "node:child_process";
import { copyFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";

const path = (relative) => fileURLToPath(new URL(relative, import.meta.url));
const target = "wasm32-unknown-unknown";

execFileSync(
  "cargo",
  ["rustc", "--lib", "--crate-type", "cdylib", "--profile", "web", "--target", target, "--locked",
    // 32 MiB of memory at most, a quarter of what Cloudflare gives a Worker.
    "--manifest-path", path("../cgrm-rs/Cargo.toml"), "--", "-C", `link-arg=--max-memory=${32 * 1024 * 1024}`],
  { stdio: "inherit" },
);
copyFileSync(path(`../cgrm-rs/target/${target}/web/cgrm.wasm`), path("./cgrm_engine.wasm"));
copyFileSync(path("./cgrm_engine.wasm"), path("../docs/assets/engines/cgrm.wasm"));
console.log(`worker/cgrm_engine.wasm: ${statSync(path("./cgrm_engine.wasm")).size} bytes`);
