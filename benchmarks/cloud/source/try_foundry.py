"""Tries the test against Microsoft's Foundry Local, the engine that Atomic Chat runs its ONNX models with. For the workflow only.

    python source/try_foundry.py [MODEL]

It needs the package foundry-local-sdk and downloads a small model of the same family as the one that people use.
"""
from __future__ import annotations

import sys
from pathlib import Path

from foundry_local_sdk import Configuration, FoundryLocalManager

CLOUD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CLOUD))
from providers import WAYS, KeepsThinking, Message, OpenAIStyle  # noqa: E402


def main() -> int:
    FoundryLocalManager.initialize(Configuration(app_name="cgrm-benchmark"))
    manager = FoundryLocalManager.instance
    for m in manager.catalog.list_models():
        if "qwen3" in m.alias:
            print(m.alias, [getattr(v, "id", "") for v in getattr(m, "variants", [])])
    model = manager.catalog.get_model(sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b")
    model.download()
    model.load()
    manager.start_web_service()
    url = manager.urls[0].rstrip("/") + "/v1"
    print("Foundry Local at", url, "with", model.id)
    provider = OpenAIStyle(model.id, url)
    puzzle = [Message("user", "A farmer has 17 sheep. All but 9 run away. How many are left? Think about it with care.")]
    for way in ("", *WAYS):  # the first one shows whether this model thinks when nobody tells it anything
        provider.quiet = way
        try:
            r = provider.ask("You are a helpful assistant.", list(puzzle), 150)
            print(f"{way or 'no order'}: thinking {len(r.thinking)} letters, answer {len(r.text)} letters, {r.tokens_in} tokens in, {r.tokens_out} out, cut {r.cut}: {r.text[:120]!r}")
        except Exception as e:  # noqa: BLE001
            print(f"{way or 'no order'}: {type(e).__name__} {e}")
    try:
        provider.stop_thinking(list(WAYS))
        print("The order that works:", provider.details["thinking_turned_off_with"])
    except KeepsThinking as e:
        print("It goes on thinking:", e)
        return 1
    # A conversation of two turns, as the ones with a backpack are.
    talk = [Message("user", "Write the word red and nothing else.")]
    talk += [Message("model", provider.ask("You are a helpful assistant.", talk, 200).text), Message("user", "Now write the word blue and nothing else.")]
    print("Second turn:", repr(provider.ask("You are a helpful assistant.", talk, 200).text[:80]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
