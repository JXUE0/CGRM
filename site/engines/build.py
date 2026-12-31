"""Builds docs/assets/engines/{logic,solid,audio,inverse}.wasm, the engines that the site runs in the browser.

It gets each engine at the commit below, and CGRM-Lab's readers of their answers, and compiles them together.
It changes only what a page can't do: wasm has no clock, the pictures of the reports are not shown, and a picture
comes from the page and not from a file.

    python3 site/engines/build.py [--from FOLDER] [logic solid audio inverse]

It needs Rust with `rustup target add wasm32-unknown-unknown`. With --from, it takes the repositories from a folder
that has them already, and not from GitHub.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

COMMITS = {
    "CGRM-Logic": "f43cc7b16894da6b191a3ee587104e32d43eadea",
    "CGRM-3D": "ba82f8cd079a44a0553d35448ee71d7744c34cad",
    "CGRM-Audio": "edffb2542d980686aa80085fb2144af8bd2a9dde",
    "CGRM-Inverse": "7c02aa950112254bb4cc6955640f0cc90e0ff5d3",
    "CGRM-Lab": "e66c62c5eae113c7a5ae56bd6be138745e6393ca",
}
PACKS = ["logic", "solid", "audio", "inverse"]
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE / "build"
OUT = ROOT / "docs/assets/engines"


def change(path, old, new, times=1):
    text = path.read_text()
    if text.count(old) != times:
        sys.exit(f"{path.name}: expected {times} of {old!r} and found {text.count(old)}. The engine changed: update build.py.")
    path.write_text(text.replace(old, new))


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True)


def fetch(source):
    for name, commit in COMMITS.items():
        repo = WORK / name
        repo.mkdir(parents=True)
        git(repo, "init", "--quiet")
        git(repo, "fetch", "--quiet", "--depth", "1", str(source / name) if source else f"https://github.com/Xue-Studios/{name}", commit)
        git(repo, "checkout", "--quiet", "FETCH_HEAD")


def adapt():
    clock = (ROOT / "cgrm-rs/src/clock.rs").read_text()
    for name in list(COMMITS)[:4]:
        source = WORK / name / "src"
        (source / "main.rs").unlink()
        for path in source.glob("*.rs"):
            text = path.read_text().replace("use std::time::Instant;", "use crate::clock::Instant;")
            if path.name == "lib.rs":
                text = re.sub(r"(?m)^pub mod ", "mod clock;\npub mod ", text, count=1)
            path.write_text(text)
        (source / "clock.rs").write_text(clock)
        manifest = WORK / name / "Cargo.toml"
        manifest.write_text(re.sub(r"\[\[bin\]\][^\[]*", "", manifest.read_text()))

    lab, source = WORK / "CGRM-Lab/src", WORK / "src"
    source.mkdir()
    shutil.copy(HERE / "src/lib.rs", source)
    for name in ["logic_pack", "solid_pack", "audio_pack", "picture_pack", "backpack", "media"]:
        (source / f"{name}.rs").write_text((lab / f"{name}.rs").read_text().split("#[cfg(test)]")[0])

    # Lab runs each command in a thread of its own; here the page's worker does that.
    path = source / "backpack.rs"
    text = path.read_text()
    path.write_text(re.sub(r"(?m)^/// The engines read formulas.*\nconst STACK_BYTES.*\n", "", text[: text.index("/// Runs a command away from the app")]))
    change(path, "use std::sync::{mpsc, Arc};\nuse std::thread;\n", "")
    change(path, "use crate::coprocessor::{Coprocessor, TurnContext};\n", "")
    change(path, "const MAX_COMMAND_BYTES", "pub const MAX_COMMAND_BYTES")

    change(source / "solid_pack.rs", "build_scene(&spec, true)", "build_scene(&spec, false)", 2)
    path = source / "audio_pack.rs"
    change(path, "render_audio, render_audio_viz_png, AudioSpec", "render_audio, AudioSpec")
    change(path, "        let sheet = render_audio_viz_png(&sound.left, &sound.right, sound.sample_rate, d).map_err(refuse)?;\n", "")
    change(path, '            keep(Kind::Picture, "wave", file_name(&spec.title, "png"), sheet),\n', "")

    path = source / "picture_pack.rs"
    text = path.read_text()
    text = text[: text.index("const MAX_BYTES")] + text[text.index("/// The warnings that take away") :]
    text, found = re.subn(r'        let path = command\["id"\].*\n        let png = fs::read.*\n', "        let _ = command;\n        let png = crate::picture();\n", text)
    if found != 1:
        sys.exit("picture_pack.rs changed: update build.py.")
    path.write_text(text)
    change(path, "use std::fs;\nuse std::path::PathBuf;\n", "")
    change(path, "use sha2::{Digest, Sha256};\n", "")
    change(path, "use crate::storage::app_data_dir;\n", "")


def build(packs):
    for name in ["Cargo.toml", "Cargo.lock"]:
        shutil.copy(HERE / name, WORK)
    home = os.environ.get("CARGO_HOME") or Path.home() / ".cargo"
    # No folder of this computer stays in the files, so that two computers build the same ones.
    env = {**os.environ, "RUSTFLAGS": f"--remap-path-prefix={home}=/cargo --remap-path-prefix={WORK}=/engines"}
    OUT.mkdir(parents=True, exist_ok=True)
    for pack in packs:
        # 16 MiB of stack for deep formulas, and 1 GiB of memory at most.
        link = ["-C", "link-arg=-zstack-size=16777216", "-C", f"link-arg=--max-memory={1024**3}"]
        subprocess.run(["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--profile", "web", "--locked", "--target", "wasm32-unknown-unknown", "--no-default-features", "--features", pack, "--", *link], check=True, cwd=WORK, env=env)
        shutil.copyfile(WORK / "target/wasm32-unknown-unknown/web/cgrm_packs.wasm", OUT / f"{pack}.wasm")
        print(f"{pack}.wasm: {(OUT / f'{pack}.wasm').stat().st_size} bytes")


if __name__ == "__main__":
    args = sys.argv[1:]
    source = Path(args[args.index("--from") + 1]).resolve() if "--from" in args else None
    packs = [a for a in args if a in PACKS] or PACKS
    if WORK.exists():
        shutil.rmtree(WORK)
    fetch(source)
    adapt()
    build(packs)
