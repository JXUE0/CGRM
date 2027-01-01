"""Writes questions.json and the pictures. Run it again after changing a question: python source/make_questions.py [--check]

It needs only Python, and it uses neither CGRM nor any model. `checks.json` has, for each question, one request that a backpack should
be able to answer. It is for check_programs.py and no model ever sees it.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q_audio  # noqa: E402
import q_cgrm  # noqa: E402
import q_figure  # noqa: E402
import q_logic  # noqa: E402
import q_picture  # noqa: E402
import q_solid  # noqa: E402

CLOUD = Path(__file__).resolve().parent.parent


def rounded(x):
    """Twelve digits, so that another computer's last digit doesn't change the file."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else x


def build(pictures: Path) -> dict[str, str]:
    every = [*q_cgrm.questions(), *q_figure.questions(), *q_logic.questions(), *q_audio.questions(), *q_solid.questions(), *q_picture.questions(pictures)]
    assert len({q["id"] for q in every}) == len(every)
    checks = {q["id"]: q.pop("check") for q in every if "check" in q}
    lines = ",\n".join(json.dumps(rounded(q), ensure_ascii=False) for q in every)
    return {"questions.json": '{"questions": [\n' + lines + "\n]}\n",
            "source/checks.json": "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in checks.items()) + "\n}\n"}


def main() -> int:
    check = "--check" in sys.argv
    with tempfile.TemporaryDirectory() as folder:
        files = build(Path(folder))
        made = {**{k: v.encode() for k, v in files.items()}, **{f"pictures/{p.name}": p.read_bytes() for p in Path(folder).iterdir()}}
        for name, data in made.items():
            if check and name.endswith(".png"):
                same = (CLOUD / name).exists()  # zlib can pack the same picture in another way
            else:
                same = (CLOUD / name).exists() and (CLOUD / name).read_bytes().replace(b"\r\n", b"\n") == data
            if check and not same:
                print(f"{name} is not what source/ gives. Run python source/make_questions.py")
                return 1
            if not check:
                (CLOUD / name).parent.mkdir(exist_ok=True)
                (CLOUD / name).write_bytes(data)
    print(f"{len(files['questions.json'].splitlines()) - 2} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
