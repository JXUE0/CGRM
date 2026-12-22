"""Export cgrm_brain_weights.pt into pickle-free binary + JSON files for cgrm-rs."""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
PT_PATH = ROOT / "cgrm_brain_weights.pt"
BIN_PATH = ROOT / "cgrm_vault.bin"
META_PATH = ROOT / "cgrm_meta.json"


def export_checkpoint(
    pt_path: Path = PT_PATH,
    bin_path: Path = BIN_PATH,
    meta_path: Path = META_PATH,
) -> dict:
    t0 = time.perf_counter()
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    dim = int(ckpt["dim"])
    vault: dict[str, torch.Tensor] = ckpt["vault"]
    rotors: dict[str, torch.Tensor] = ckpt.get("rotors", {})
    axioms_index: dict[str, list[tuple[str, str]]] = ckpt.get("axioms_index", {})

    vocab = list(vault.keys())
    rotor_names = list(rotors.keys())

    # Binary layout (little-endian):
    #   magic:   b"CGRM" (4 bytes)
    #   version: u32 = 1
    #   dim:     u32
    #   n_vocab: u32
    #   n_rot:   u32
    #   vault:   n_vocab * dim * f32 (contiguous row-major)
    #   rotors:  n_rot * dim * dim * f64 (contiguous row-major)
    vault_tensor = (
        torch.stack([vault[k].to(dtype=torch.float32) for k in vocab]).contiguous()
        if vocab
        else torch.empty((0, dim), dtype=torch.float32)
    )
    rotors_tensor = (
        torch.stack([rotors[r].to(dtype=torch.float64) for r in rotor_names]).contiguous()
        if rotor_names
        else torch.empty((0, dim, dim), dtype=torch.float64)
    )

    with open(bin_path, "wb") as f:
        f.write(b"CGRM")
        f.write(struct.pack("<IIII", 1, dim, len(vocab), len(rotor_names)))
        f.write(vault_tensor.numpy().tobytes())
        f.write(rotors_tensor.numpy().tobytes())

    meta = {
        "dim": dim,
        "vocab": vocab,
        "rotor_names": rotor_names,
        "axioms_index": axioms_index,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "dim": dim,
        "n_vocab": len(vocab),
        "n_rotors": len(rotor_names),
        "bin_bytes": bin_path.stat().st_size,
        "meta_bytes": meta_path.stat().st_size,
        "elapsed_ms": round(dt_ms, 1),
    }


def main() -> None:
    info = export_checkpoint()
    print(
        f"Exported CGRM for Rust in {info['elapsed_ms']} ms: "
        f"vault={info['n_vocab']:,}x{info['dim']} ({info['bin_bytes']/1e6:.2f} MB), "
        f"rotors={info['n_rotors']}, meta={info['meta_bytes']/1e6:.2f} MB"
    )


if __name__ == "__main__":
    main()
