"""Builds the six programs, each from the commit that the questions were checked with, and leaves them in programs/.

    python source/build_programs.py

It needs Rust (https://rustup.rs) and git. The Windows package already has them built.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CLOUD = Path(__file__).resolve().parent.parent
OWNER = "https://github.com/Xue-Studios/"
PINS = {
    "cgrm": ("CGRM", "b195796f64deacda94a4e5d73416fc4c5bf4e1bc"),
    "cgrm-figure": ("CGRM-Canvas", "f519b0728d6b6f85407587cdc75d1233d1b2c2ca"),
    "cgrm-logic": ("CGRM-Logic", "f43cc7b16894da6b191a3ee587104e32d43eadea"),
    "cgrm-audio": ("CGRM-Audio", "edffb2542d980686aa80085fb2144af8bd2a9dde"),
    "cgrm-3d": ("CGRM-3D", "ba82f8cd079a44a0553d35448ee71d7744c34cad"),
    "cgrm-inverse": ("CGRM-Inverse", "7c02aa950112254bb4cc6955640f0cc90e0ff5d3"),
}


def main() -> None:
    work = CLOUD / "programs" / "work"
    env = {**os.environ, "CARGO_TARGET_DIR": str(work / "target")}
    for name, (repo, rev) in PINS.items():
        subprocess.run(["cargo", "install", "--locked", "--quiet", "--git", OWNER + repo, "--rev", rev, "--bin", name, "--root", str(work), name],
                       check=True, env=env)
        built = next(p for p in (work / "bin").iterdir() if p.stem == name)
        shutil.copy2(built, CLOUD / "programs" / built.name)
        print(f"{name}  {repo} {rev[:7]}", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    built_from = {name: f"{repo}@{rev}" for name, (repo, rev) in PINS.items()}
    if os.environ.get("GITHUB_SHA"):
        built_from["benchmark"] = f"CGRM@{os.environ['GITHUB_SHA']}"
    (CLOUD / "build.json").write_text(json.dumps(built_from, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
