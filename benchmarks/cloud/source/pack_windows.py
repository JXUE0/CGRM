"""Puts together the folder for Windows: the test, the programs, the licences and a Python that needs no installation.

    python source/pack_windows.py FOLDER
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from build_programs import PINS

CLOUD = Path(__file__).resolve().parent.parent
REPO = CLOUD.parent.parent
PYTHON = "3.13."
INDEX = "https://www.python.org/ftp/python/index-windows.json"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main() -> None:
    target = Path(sys.argv[1])
    skip = shutil.ignore_patterns("__pycache__", "results", "gemini-key.txt", "package", "work")
    shutil.copytree(CLOUD, target / "benchmarks" / "cloud", ignore=skip)
    shutil.copy2(REPO / "benchmarks" / "grading.py", target / "benchmarks")
    for name in ("START.bat", "LEEME.txt"):
        shutil.copy2(CLOUD / "package" / name, target)

    # The official list has the SHA-256 of each file.
    listed = json.loads(fetch(INDEX))["versions"]
    small = [v for v in listed if "embed" in v["id"].lower() and v["url"].endswith("amd64.zip")]
    builds = [v for v in small if v["sort-version"].startswith(PYTHON)]
    if not builds:
        raise SystemExit(f"No Python {PYTHON} in the list, only {[v['url'] for v in small or listed[:20]]}")
    newest = max(builds, key=lambda v: [int(n) for n in v["sort-version"].split(".") if n.isdigit()])
    data = fetch(newest["url"])
    if hashlib.sha256(data).hexdigest() != newest["hash"]["sha256"]:
        raise SystemExit("The file of Python is not the one in the list.")
    zipfile.ZipFile(io.BytesIO(data)).extractall(target / "python")
    print("Python", newest["sort-version"])

    for repo, rev in PINS.values():
        folder = target / "licenses" / repo
        folder.mkdir(parents=True)
        for name in ("LICENSE", "NOTICE"):
            (folder / name).write_bytes(fetch(f"https://raw.githubusercontent.com/Xue-Studios/{repo}/{rev}/{name}"))
    # The fonts of the drawings have another licence. Python brings its own in its folder.
    canvas, rev = PINS["cgrm-figure"]
    for name in ("OFL-GFSNeohellenic.txt", "OFL-HostGrotesk.txt"):
        (target / "licenses" / canvas / name).write_bytes(fetch(f"https://raw.githubusercontent.com/Xue-Studios/{canvas}/{rev}/figure/fonts/{name}"))
    print(sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) // 2**20, "MB")


if __name__ == "__main__":
    main()
