"""Compile what Windows shows about cgrm.exe: who made it, its version, and that it asks for no privileges.

    python scripts/windows_resource.py cgrm.res

Link the result with `cargo rustc --release --bin cgrm -- -C link-arg=cgrm.res`. Needs the Windows SDK.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

CRATE = Path(__file__).resolve().parent.parent / "cgrm-rs"
VERSION = re.search(r'^version = "(.+?)"', (CRATE / "Cargo.toml").read_text(encoding="utf-8"), re.M).group(1)
NUMBERS = ",".join(VERSION.split(".") + ["0"])
MANIFEST = (CRATE / "windows" / "cgrm.manifest").as_posix()

SCRIPT = f"""
1 VERSIONINFO
FILEVERSION {NUMBERS}
PRODUCTVERSION {NUMBERS}
FILEOS 0x40004
FILETYPE 1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "CompanyName", "Xue Studios LLC"
      VALUE "FileDescription", "CGRM, the calculator for AI models"
      VALUE "FileVersion", "{VERSION}"
      VALUE "InternalName", "cgrm"
      VALUE "LegalCopyright", "Copyright 2026 Xue Studios LLC. Apache License 2.0"
      VALUE "OriginalFilename", "cgrm.exe"
      VALUE "ProductName", "CGRM"
      VALUE "ProductVersion", "{VERSION}"
      VALUE "Comments", "https://github.com/Xue-Studios/CGRM"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
1 24 "{MANIFEST}"
"""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    compilers = sorted(Path("C:/Program Files (x86)/Windows Kits/10/bin").glob("10.*/x64/rc.exe"))
    if not compilers:
        sys.exit("rc.exe not found. Install the Windows SDK.")
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "cgrm.rc"
        source.write_text(SCRIPT, encoding="utf-8")
        subprocess.run([compilers[-1], "/nologo", "/fo", str(Path(sys.argv[1]).resolve()), str(source)], check=True)


if __name__ == "__main__":
    main()
