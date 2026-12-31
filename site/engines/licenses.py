"""Writes docs/assets/engines/LICENSES.txt: the source and the licences of what the five engines contain.

Run it after build.py: python3 site/engines/licenses.py
"""
import json
import subprocess
from pathlib import Path

from build import COMMITS, HERE, OUT, PACKS, ROOT, WORK

TARGET = "wasm32-unknown-unknown"


def linked(folder, *flags):
    """The crates that end inside the file. Macros run while it compiles, and are not in it."""
    tree = subprocess.run(["cargo", "tree", "--locked", "--target", TARGET, "-e", "normal,no-proc-macro", "--prefix", "none", "-f", "{p}", *flags], cwd=folder, check=True, capture_output=True, text=True).stdout
    return {(line.split()[0], line.split()[1][1:]) for line in tree.splitlines() if line.strip()}


crates, where = {}, {}
for folder, flags in [(ROOT / "cgrm-rs", [])] + [(WORK, ["--no-default-features", "--features", p]) for p in PACKS]:
    meta = json.loads(subprocess.run(["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", TARGET, *(["--all-features"] if folder == WORK else [])], cwd=folder, check=True, capture_output=True, text=True).stdout)
    for p in meta["packages"]:
        where[p["name"], p["version"]] = p
    crates.update({key: where[key] for key in linked(folder, *flags) if where[key]["source"]})

texts = {}
for (name, version), package in sorted(crates.items()):
    folder = Path(package["manifest_path"]).parent
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(("LICEN", "COPYING", "UNLICENSE", "NOTICE")))
    # Where a crate offers a choice, MIT is the one taken.
    if "MIT" in package["license"] and "AND" not in package["license"]:
        files = [f for f in files if "MIT" in f.name.upper()] or files
    if not files:
        raise SystemExit(f"{name} {version} has no licence file")
    for f in files:
        texts.setdefault(f.read_text().strip(), []).append(f"{name} {version}")

out = f"""The engines of cgrm.xuestudios.com
Copyright 2026 Xue Studios LLC. Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0

cgrm.wasm      https://github.com/Xue-Studios/CGRM, folder cgrm-rs, at the commit of this file
""" + "".join(f"{file + '.wasm':<14} https://github.com/Xue-Studios/{repo}/tree/{COMMITS[repo]}\n" for file, repo in zip(PACKS, COMMITS)) + f"""
The last four also contain the readers of their answers from
https://github.com/Xue-Studios/CGRM-Lab/tree/{COMMITS['CGRM-Lab']}
and the changes that site/engines/build.py makes, in the CGRM repository.

They contain the Rust standard library (MIT or Apache 2.0) and the libraries below.
"""
for text, names in sorted(texts.items(), key=lambda x: x[1]):
    out += f"\n{'-' * 78}\n{', '.join(names)}\n{'-' * 78}\n\n{text}\n"
(OUT / "LICENSES.txt").write_text(out)
print(f"LICENSES.txt: {len(crates)} libraries, {len(texts)} texts")
