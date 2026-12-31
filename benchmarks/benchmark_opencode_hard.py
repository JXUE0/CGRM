"""Hard OpenCode benchmark: Multi-Variable Error Theory (Solo vs CGRM Cl(0,0,1)) + Mini-SHA-256 (1 & 2 rounds)."""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from turn import run_turn  # noqa: E402

MODELS = [
    "opencode/deepseek-v4.1-flash-free",
    "opencode/mimo-v2.6-flash-free",
]


class OpenCodeLLM:
    def __init__(self, model_id: str, timeout: int = 90) -> None:
        self.model_id = model_id
        self.timeout = timeout
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.ms = 0.0

    def reset(self) -> None:
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.ms = 0.0

    @property
    def total_gen_tokens(self) -> int:
        return self.output_tokens + self.reasoning_tokens

    def __call__(self, messages: list[dict[str, str]], max_tokens: int = 800) -> str:
        parts = [
            "CRITICAL INSTRUCTION: Do NOT use any tools, files, or terminal. Answer ONLY with direct text."
        ]
        for m in messages:
            parts.append(f"[{m['role'].upper()}]\n{m['content']}")
        prompt = "\n\n".join(parts)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["opencode", "run", "--archived", "--format", "json", "-m", self.model_id, prompt],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            self.ms += (time.perf_counter() - t0) * 1000.0
            return "[TIMEOUT]"
        self.ms += (time.perf_counter() - t0) * 1000.0

        texts: list[str] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "text":
                t = ev.get("part", {}).get("text", "")
                if t:
                    texts.append(t)
            elif ev.get("type") == "step_finish":
                toks = ev.get("part", {}).get("tokens", {})
                self.output_tokens += int(toks.get("output", 0))
                self.reasoning_tokens += int(toks.get("reasoning", 0))
        return "\n".join(texts).strip()


# --- Reference Mini-SHA-256 (exact FIPS 180-4 1 & 2 rounds) ---

MASK32 = 0xFFFFFFFF


def _rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & MASK32


def mini_sha256_rounds(rounds: int) -> dict[str, int]:
    a, b, c, d, e, f, g, h = (
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
        0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
    )
    K = [0x428A2F98, 0x71374491]
    W = [0x61626380, 0x00000000]  # "abc" padded block first two words
    for i in range(rounds):
        s1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25)
        ch = (e & f) ^ ((~e & MASK32) & g)
        t1 = (h + s1 + ch + K[i] + W[i]) & MASK32
        s0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (s0 + maj) & MASK32
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & MASK32, c, b, a, (t1 + t2) & MASK32
    return {"a": a, "e": e}


def _bit_errors(hex_pred: str | None, truth: int) -> int:
    if not hex_pred:
        return 32
    try:
        v = int(hex_pred, 16) & MASK32
    except ValueError:
        return 32
    return bin(v ^ truth).count("1")


def _extract_pair_val_err(text: str) -> tuple[float | None, float | None]:
    clean = re.sub(r"\*\*", "", text)
    m = re.search(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:\+/-|±)\s*(\d[\d,]*(?:\.\d+)?)", clean)
    if m:
        return float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
    nums = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", clean)]
    if len(nums) >= 2:
        return nums[-2], nums[-1]
    return (nums[-1], None) if nums else (None, None)


def _extract_last_number(text: str) -> float | None:
    clean = re.sub(r"\*\*", "", text)
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", clean)
    for raw in reversed(matches):
        try:
            return float(raw.replace(",", ""))
        except ValueError:
            continue
    return None


def _extract_hex_word(text: str, label: str) -> str | None:
    m = re.search(rf"{label}\s*[:=]\s*0x([0-9a-fA-F]{{8}})", text, re.I)
    if m:
        return m.group(1).lower()
    all_hex = re.findall(r"0x([0-9a-fA-F]{8})", text, re.I)
    if label.lower().startswith("a") and len(all_hex) >= 2:
        return all_hex[-2].lower()
    if label.lower().startswith("e") and len(all_hex) >= 1:
        return all_hex[-1].lower()
    return None


def run_for_model(model_id: str) -> dict[str, Any]:
    print(f"\n{'='*86}\nMODEL: {model_id}\n{'='*86}", flush=True)
    llm = OpenCodeLLM(model_id, timeout=90)
    eng = CGRMEngine(CGRMCompleteModel(dim=32))

    # --- PART A: Multi-Variable Error Theory + Transcendental Cancellation ---
    t_val = 2.0 * math.pi * math.sqrt(1.45 / 9.80665)
    t_rss = t_val * math.sqrt((0.004 / (2 * 1.45)) ** 2 + (0.005 / (2 * 9.80665)) ** 2)

    r_val = (37.4 ** 2) * math.sin(2 * 0.62) / 9.81
    r_rss = math.sqrt(
        ((2 * 37.4 * math.sin(1.24) / 9.81) * 0.35) ** 2
        + ((2 * (37.4 ** 2) * math.cos(1.24) / 9.81) * 0.012) ** 2
        + ((((37.4 ** 2) * math.sin(1.24)) / (9.81 ** 2)) * 0.01) ** 2
    )

    n_val = 2500.0 * math.exp(-0.087 * 14.3)
    n_rss = math.sqrt(
        (math.exp(-0.087 * 14.3) * 15.0) ** 2
        + ((2500.0 * 14.3 * math.exp(-0.087 * 14.3)) * 0.0025) ** 2
        + ((2500.0 * 0.087 * math.exp(-0.087 * 14.3)) * 0.08) ** 2
    )

    c4_val = ((9999991 * 9999989) - (9999990 ** 2)) + math.sqrt(137.0) / math.log(7.5)

    dual_cases = [
        (
            "A1. Pendulum T=2*pi*sqrt(L/g)",
            "Guarda l = 1.45 con error 0.004 y g = 9.80665 con error 0.005. Calcula T = 2 * 3.141592653589793 * sqrt(l / g) y su incertidumbre propagada RSS. Termina exactamente con: VALOR +/- ERROR",
            t_val, t_rss,
        ),
        (
            "A2. Projectile R=v^2*sin(2*theta)/g",
            "Guarda v = 37.4 con error 0.35, theta = 0.62 con error 0.012 y g = 9.81 con error 0.01. Calcula R = (v^2 * sin(2 * theta)) / g y su incertidumbre propagada RSS. Termina exactamente con: VALOR +/- ERROR",
            r_val, r_rss,
        ),
        (
            "A3. Decay N=N0*exp(-lam*t)",
            "Guarda n0 = 2500 con error 15, lam = 0.087 con error 0.0025 y t = 14.3 con error 0.08. Calcula N = n0 * exp(-(lam * t)) y su incertidumbre propagada RSS. Termina exactamente con: VALOR +/- ERROR",
            n_val, n_rss,
        ),
    ]

    solo_pass = cgrm_pass = 0
    solo_tok = cgrm_tok = 0
    solo_ms = cgrm_ms = cgrm_exec_ms = 0.0

    for label, prompt, exp_v, exp_e in dual_cases:
        # Solo
        llm.reset()
        sr = llm([{"role": "user", "content": prompt}])
        sv, se = _extract_pair_val_err(sr)
        s_ok = (
            sv is not None and se is not None
            and math.isclose(sv, exp_v, rel_tol=1e-3, abs_tol=1e-3)
            and math.isclose(se, exp_e, rel_tol=2e-2, abs_tol=1e-4)
        )
        st, sm = llm.total_gen_tokens, llm.ms
        solo_tok += st
        solo_ms += sm
        if s_ok:
            solo_pass += 1

        # With CGRM
        eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
        llm.reset()
        out = run_turn(prompt, eng, [], llm_fn=llm, max_retries=2)
        last_res = out["results"][-1] if out["results"] else {}
        if last_res.get("kind") == "dual":
            cv, ce_val = float(last_res["value"]), float(last_res["err_rss"])
        else:
            cv, ce_val = _extract_pair_val_err(out["reply"])
        c_ok = (
            cv is not None and ce_val is not None
            and math.isclose(cv, exp_v, rel_tol=1e-6, abs_tol=1e-6)
            and math.isclose(ce_val, exp_e, rel_tol=1e-6, abs_tol=1e-6)
        )
        ct, cm, ce_ms = llm.total_gen_tokens, llm.ms, out["cgrm_ms"]
        cgrm_tok += ct
        cgrm_ms += cm + ce_ms
        cgrm_exec_ms += ce_ms
        if c_ok:
            cgrm_pass += 1

        print(
            f"[{label}] (exact={exp_v:.6f} +/- {exp_e:.6f})\n"
            f"  SOLO : {'OK' if s_ok else 'FAIL'} | {sv} +/- {se} | {st} tok | {sm/1000:.2f}s\n"
            f"  CGRM : {'OK' if c_ok else 'FAIL'} | {cv} +/- {ce_val} | {ct} tok | {(cm+ce_ms)/1000:.2f}s (CGRM {ce_ms:.2f}ms, retries={out['retries']})",
            flush=True,
        )

    # Case A4: Cancellation + sqrt/log
    p4 = "Calcula exactamente ((9999991 * 9999989) - (9999990 ^ 2)) + (sqrt(137) / log(7.5)). Da solo el número decimal con 6 decimales."
    llm.reset()
    s4r = llm([{"role": "user", "content": p4}])
    s4v = _extract_last_number(s4r)
    s4_ok = s4v is not None and math.isclose(s4v, c4_val, rel_tol=1e-4, abs_tol=1e-4)
    solo_tok += llm.total_gen_tokens
    solo_ms += llm.ms
    if s4_ok:
        solo_pass += 1
    s4t, s4m = llm.total_gen_tokens, llm.ms

    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    llm.reset()
    c4o = run_turn(p4, eng, [], llm_fn=llm, max_retries=2)
    c4v = float(c4o["results"][-1]["value"]) if (c4o["results"] and c4o["results"][-1].get("kind") == "scalar") else _extract_last_number(c4o["reply"])
    c4_ok = c4v is not None and math.isclose(c4v, c4_val, rel_tol=1e-6, abs_tol=1e-6)
    cgrm_tok += llm.total_gen_tokens
    cgrm_ms += llm.ms + c4o["cgrm_ms"]
    cgrm_exec_ms += c4o["cgrm_ms"]
    if c4_ok:
        cgrm_pass += 1
    print(
        f"[A4. Cancellation 10^14 + sqrt(137)/log(7.5)] (exact={c4_val:.6f})\n"
        f"  SOLO : {'OK' if s4_ok else 'FAIL'} | {s4v} | {s4t} tok | {s4m/1000:.2f}s\n"
        f"  CGRM : {'OK' if c4_ok else 'FAIL'} | {c4v} | {llm.total_gen_tokens} tok | {(llm.ms+c4o['cgrm_ms'])/1000:.2f}s (CGRM {c4o['cgrm_ms']:.2f}ms, retries={c4o['retries']})",
        flush=True,
    )

    # --- PART B: Mini-SHA-256 (1 round and 2 rounds) ---
    sha1_truth = mini_sha256_rounds(1)
    sha2_truth = mini_sha256_rounds(2)

    sha1_prompt = (
        "Compute EXACTLY 1 round (i=0) of the SHA-256 compression function in 32-bit unsigned hex (mod 2^32):\n"
        "Initial state: a=0x6a09e667, b=0xbb67ae85, c=0x3c6ef372, d=0xa54ff53a, e=0x510e527f, f=0x9b05688c, g=0x1f83d9ab, h=0x5be0cd19\n"
        "Constants: K0=0x428a2f98, W0=0x61626380\n"
        "Formulas: S1=ROTR(e,6)^ROTR(e,11)^ROTR(e,25); Ch=(e&f)^((~e)&g); T1=(h+S1+Ch+K0+W0) mod 2^32;\n"
        "S0=ROTR(a,2)^ROTR(a,13)^ROTR(a,22); Maj=(a&b)^(a&c)^(b&c); T2=(S0+Maj) mod 2^32;\n"
        "a1=(T1+T2) mod 2^32; e1=(d+T1) mod 2^32.\n"
        "End with EXACTLY two lines:\na1=0xXXXXXXXX\ne1=0xXXXXXXXX"
    )
    llm.reset()
    sha1_r = llm([{"role": "user", "content": sha1_prompt}])
    a1_hex = _extract_hex_word(sha1_r, "a1")
    e1_hex = _extract_hex_word(sha1_r, "e1")
    a1_err = _bit_errors(a1_hex, sha1_truth["a"])
    e1_err = _bit_errors(e1_hex, sha1_truth["e"])
    sha1_ok = (a1_err == 0 and e1_err == 0)
    print(
        f"[B1. Mini-SHA-256 (1 round)] (exact a1=0x{sha1_truth['a']:08x}, e1=0x{sha1_truth['e']:08x})\n"
        f"  SOLO : {'OK' if sha1_ok else 'FAIL'} | a1=0x{a1_hex} (bit_err={a1_err}/32), e1=0x{e1_hex} (bit_err={e1_err}/32) | {llm.total_gen_tokens} tok | {llm.ms/1000:.2f}s",
        flush=True,
    )

    sha2_prompt = (
        "Compute EXACTLY 2 rounds (i=0, i=1) of the SHA-256 compression function in 32-bit unsigned hex (mod 2^32):\n"
        "Initial state: a=0x6a09e667, b=0xbb67ae85, c=0x3c6ef372, d=0xa54ff53a, e=0x510e527f, f=0x9b05688c, g=0x1f83d9ab, h=0x5be0cd19\n"
        "Round 0: K0=0x428a2f98, W0=0x61626380\n"
        "Round 1: K1=0x71374491, W1=0x00000000\n"
        "End with EXACTLY two lines:\na2=0xXXXXXXXX\ne2=0xXXXXXXXX"
    )
    llm.reset()
    sha2_r = llm([{"role": "user", "content": sha2_prompt}])
    a2_hex = _extract_hex_word(sha2_r, "a2")
    e2_hex = _extract_hex_word(sha2_r, "e2")
    a2_err = _bit_errors(a2_hex, sha2_truth["a"])
    e2_err = _bit_errors(e2_hex, sha2_truth["e"])
    sha2_ok = (a2_err == 0 and e2_err == 0)
    print(
        f"[B2. Mini-SHA-256 (2 rounds)] (exact a2=0x{sha2_truth['a']:08x}, e2=0x{sha2_truth['e']:08x})\n"
        f"  SOLO : {'OK' if sha2_ok else 'FAIL'} | a2=0x{a2_hex} (bit_err={a2_err}/32), e2=0x{e2_hex} (bit_err={e2_err}/32) | {llm.total_gen_tokens} tok | {llm.ms/1000:.2f}s",
        flush=True,
    )

    return {
        "model": model_id,
        "part_a": {
            "solo_pass": solo_pass, "cgrm_pass": cgrm_pass, "total": 4,
            "solo_tok": solo_tok, "cgrm_tok": cgrm_tok,
            "solo_s": round(solo_ms / 1000.0, 2), "cgrm_s": round(cgrm_ms / 1000.0, 2),
            "cgrm_exec_ms": round(cgrm_exec_ms, 2),
        },
        "part_b_sha": {
            "round1_ok": sha1_ok, "r1_bit_err": a1_err + e1_err,
            "round2_ok": sha2_ok, "r2_bit_err": a2_err + e2_err,
        },
    }


def main() -> None:
    results = []
    for m in MODELS:
        results.append(run_for_model(m))
    print("\n" + "=" * 86)
    print("SUMMARY JSON:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
