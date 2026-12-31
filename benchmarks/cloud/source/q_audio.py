"""Measures of a sound given by its formula or its score. The right answers come from sampling it in Python."""
from __future__ import annotations

import cmath
import json
import math
from collections.abc import Callable

TAU = 2 * math.pi
Wave = Callable[[float], float]


def samples(f: Wave, seconds: float, rate: int = 44100) -> list[float]:
    return [f(i / rate) for i in range(round(seconds * rate))]


def level(x: list[float]) -> float:
    return 20 * math.log10(math.sqrt(math.fsum(v * v for v in x) / len(x)))


def strength(x: list[float], hz: float, rate: int = 44100) -> float:
    """Amplitude of one frequency, with a Hann window so that its neighbours don't leak into it."""
    n, turn = len(x), cmath.exp(-1j * TAU * hz / rate)
    total, spin = 0j, 1 + 0j
    for i, v in enumerate(x):
        if i % 1024 == 0:
            spin = cmath.exp(-1j * TAU * hz * i / rate)
        total += v * (0.5 - 0.5 * math.cos(TAU * i / n)) * spin
        spin *= turn
    return 4 * abs(total) / n


def strongest(x: list[float], where: list[float], rate: int = 44100) -> float:
    """The strongest of the frequencies that a formula can give. The second one has to be clearly weaker."""
    order = sorted(((strength(x, hz, rate), hz) for hz in where), reverse=True)
    assert order[0][0] > 1.15 * order[1][0], order[:3]
    return order[0][1]


def math_track(code: str, seconds: float, rate: int = 44100) -> str:
    return json.dumps({"title": "Check", "sample_rate": rate, "duration_s": seconds, "reverb": 0,
                       "tracks": [{"name": "f", "synth": {"engine": "math"}, "math_code": code, "gain": 1.0, "pan": 0.0}]})


def questions() -> list[dict]:
    out = []

    def add(name, text, truth, request, at, **k):
        out.append({"id": f"audio-{name}", "pack": "audio", "kind": "number", "text": text, "truth": truth, "tol": 0.01,
                    "check": {"request": request, "at": at}, **k})

    sin, exp, pi = math.sin, math.exp, math.pi
    both = "The sound is mono, the same in both ears, and full scale is 1."

    f = lambda t: 0.31 * sin(TAU * 211 * t) + 0.27 * sin(TAU * 317.5 * t + 1.1) + 0.22 * sin(TAU * 529.3 * t + 2.3)
    add("peak-three-tones",
        f"{both} For 0 <= t < 0.05 s it is s(t) = 0.31*sin(2*pi*211*t) + 0.27*sin(2*pi*317.5*t + 1.1) + 0.22*sin(2*pi*529.3*t + 2.3), "
        "and after that, until 1 s, it is silent. What is the largest absolute value that s(t) reaches?",
        max(map(abs, samples(f, 0.05))),
        math_track("s = (0.31*sin(tau*211*t) + 0.27*sin(tau*317.5*t+1.1) + 0.22*sin(tau*529.3*t+2.3))*(t < 0.05); l = s; r = s", 1), "peak_linear")

    f = lambda t: 0.9 * sin(TAU * 180 * t) * exp(-1.7 * t) * (0.6 + 0.4 * sin(TAU * 3 * t))
    add("tremolo-level",
        f"{both} It lasts 3 s and is s(t) = 0.9*sin(2*pi*180*t)*exp(-1.7*t)*(0.6 + 0.4*sin(2*pi*3*t)). What is its RMS level over the "
        "whole 3 s, in dB relative to full scale, where a constant value of 1 is 0 dB?", level(samples(f, 3)),
        math_track("s = 0.9*sin(tau*180*t)*exp(-1.7*t)*(0.6+0.4*sin(tau*3*t)); l = s; r = s", 3), "rms_db", tol=0, abs=0.15)

    f = lambda t: 0.8 * sin(TAU * 1210 * t + 3.4 * sin(TAU * 137 * t))
    x = samples(f, 1)
    add("fm-below",
        f"{both} It lasts 4 s and is s(t) = 0.8*sin(2*pi*1210*t + 3.4*sin(2*pi*137*t)). Among the frequencies below 1210 Hz in its "
        "spectrum, which one is the strongest, in Hz?", strongest(x, [1210 - 137 * k for k in range(1, 8)]),
        math_track("s = 0.8*sin(tau*1210*t + 3.4*sin(tau*137*t)); l = s; r = s", 4), "peak_below_1210", tol=0.003)

    f = lambda t: 0.85 * math.tanh(2.6 * sin(TAU * 110 * t) + 0.7)
    add("valve-offset",
        f"{both} A distortion pedal gives s(t) = 0.85*tanh(2.6*sin(2*pi*110*t) + 0.7) for 5 s. What is the average value of s(t), its DC "
        "offset?", math.fsum(samples(f, 1)) / 44100,
        math_track("a = 2.6*sin(tau*110*t)+0.7; e = exp(a); g = exp(-a); s = 0.85*(e-g)/(e+g); l = s; r = s", 5), "dc_offset_l", tol=0.015)

    left = lambda t: 0.5 * sin(TAU * 200 * t) + 0.3 * sin(TAU * 350 * t)
    right = lambda t: 0.45 * sin(TAU * 200 * t + 0.9) + 0.35 * sin(TAU * 350 * t + 2.0)
    a, b = samples(left, 1), samples(right, 1)
    add("stereo",
        "A stereo sound lasts 4 s. Left: 0.5*sin(2*pi*200*t) + 0.3*sin(2*pi*350*t). Right: 0.45*sin(2*pi*200*t + 0.9) + "
        "0.35*sin(2*pi*350*t + 2.0). What is the correlation of the two channels, sum(L*R)/sqrt(sum(L^2)*sum(R^2))?",
        math.fsum(u * v for u, v in zip(a, b)) / math.sqrt(math.fsum(u * u for u in a) * math.fsum(v * v for v in b)),
        math_track("l = 0.5*sin(tau*200*t)+0.3*sin(tau*350*t); r = 0.45*sin(tau*200*t+0.9)+0.35*sin(tau*350*t+2.0)", 4), "stereo_corr",
        tol=0.02)

    # A square wave of 3.1 kHz cut at 22.05 kHz: the harmonics above the limit fold back.
    f = lambda t: 0.8 if (t * 3100) % 1 < 0.3 else -0.8
    x = samples(f, 1, 22050)
    fold = lambda hz: abs((hz + 11025) % 22050 - 11025)
    add("alias",
        "At 22050 samples per second I record, with no filter before it, a pulse wave of 3100 Hz: each cycle is +0.8 for its first 30 % and "
        "-0.8 for the rest. Harmonics above half the sampling rate come back as other frequencies. Leaving out the harmonics that "
        "are where they should be, which false frequency is the strongest, in Hz?",
        strongest(x, sorted({fold(3100 * k) for k in range(4, 16)}), 22050),
        math_track("p = (t*3100) % 1; s = 0.8*((p < 0.3)*2 - 1); l = s; r = s", 4, 22050), "peak_false", tol=0.003)

    f = lambda t: max(0.0, 0.7 * sin(TAU * 95 * t)) * exp(-0.4 * t) + 0.2 * sin(TAU * 260 * t)
    add("rectified-level",
        f"{both} It lasts 4 s and is s(t) = max(0, 0.7*sin(2*pi*95*t))*exp(-0.4*t) + 0.2*sin(2*pi*260*t). What is its RMS level over the 4 s, "
        "in dB relative to full scale, where a constant value of 1 is 0 dB?", level(samples(f, 4)),
        math_track("s = max(0, 0.7*sin(tau*95*t))*exp(-0.4*t) + 0.2*sin(tau*260*t); l = s; r = s", 4), "rms_db", tol=0, abs=0.15)

    beats = [1.5, 0.5, 0.75, 0.25, 1, 2, 0.5, 0.5, 1.5, 0.75, 0.75, 1, 3, 0.25, 0.25, 0.5, 1.25, 2.75]
    notes = ["E4", "G4", "A4", "B4", "D5", "B4", "~", "A4", "G4", "E4", "F#4", "G4", "A4", "~", "D4", "E4", "G4", "E4"]
    pattern = " ".join(f"{n}:{b}" for n, b in zip(notes, beats))
    bpm, turns = 132, 3
    add("score-length",
        f"A melody at {bpm} beats per minute has these notes and rests, each with its length in beats, and ~ is a rest: {pattern}. It is "
        f"played {turns} times in a row, and it enters after 5 beats of silence. How many seconds pass from the beginning of the "
        "silence to the end of the last note?", (5 + turns * sum(beats)) * 60 / bpm,
        json.dumps({"title": "Check", "bpm": bpm, "tracks": [{"name": "m", "synth": {"engine": "fm"}, "pattern": pattern, "start_beat": 5,
                                                              "repeat": turns}]}), "score_end_s", tol=0.002)

    f = lambda t: 0.95 * abs(sin(TAU * 61 * t) * sin(TAU * 74 * t)) - 0.3
    add("ring-offset",
        f"{both} It lasts 6 s and is s(t) = 0.95*|sin(2*pi*61*t)*sin(2*pi*74*t)| - 0.3. What is the average value of s(t), its DC offset?",
        math.fsum(samples(f, 1)) / 44100,
        math_track("s = 0.95*abs(sin(tau*61*t)*sin(tau*74*t)) - 0.3; l = s; r = s", 6), "dc_offset_l", tol=0.015)

    f = lambda t: (lambda v: 0.5 * v + 0.45 * v**3 - 0.4 * v**2)(sin(TAU * 430 * t) * 0.6 + sin(TAU * 610 * t) * 0.8)
    x = samples(f, 1)
    where = sorted({abs(a * 430 + b * 610) for a in range(-3, 4) for b in range(-3, 4) if 1 <= abs(a) + abs(b) <= 3})
    add("intermodulation",
        f"{both} An amplifier turns v(t) = 0.6*sin(2*pi*430*t) + 0.8*sin(2*pi*610*t) into s = 0.5*v - 0.4*v^2 + 0.45*v^3, for 4 s. Above "
        "1000 Hz, which frequency is the strongest in s, in Hz?",
        strongest(x, [hz for hz in where if hz > 1000]),
        math_track("v = 0.6*sin(tau*430*t)+0.8*sin(tau*610*t); s = 0.6*(0.5*v - 0.4*v*v + 0.45*v*v*v); l = s; r = s", 4), "peak_above_1000", tol=0.003)

    f = lambda t: 0.6 * exp(-((t - 1.3) / 0.35) ** 2) * sin(TAU * (240 * t + 55 * t * t)) + 0.25 * sin(TAU * 900 * t) * (t > 1.1)
    add("chirp-level",
        f"{both} For 0 <= t < 2.5 s it is s(t) = 0.6*exp(-((t - 1.3)/0.35)^2)*sin(2*pi*(240*t + 55*t^2)), and from t = 1.1 s on "
        "0.25*sin(2*pi*900*t) is added. What is the RMS level of the whole 2.5 s, in dB relative to full scale, where a constant "
        "value of 1 is 0 dB?", level(samples(f, 2.5)),
        math_track("w = (t-1.3)/0.35; s = 0.6*exp(-w*w)*sin(tau*(240*t+55*t*t)) + 0.25*sin(tau*900*t)*(t > 1.1); l = s; r = s", 2.5), "rms_db",
        tol=0, abs=0.15)

    f = lambda t: 0.4 * sin(TAU * 300 * t) + 0.4 * sin(TAU * 302.5 * t + 0.8) - 0.15 * sin(TAU * 600 * t)
    add("beats-peak",
        f"{both} It lasts 0.1 s and is s(t) = 0.4*sin(2*pi*300*t) + 0.4*sin(2*pi*302.5*t + 0.8) - 0.15*sin(2*pi*600*t), followed by silence "
        "until 1 s. What is the largest absolute value that s(t) reaches?", max(map(abs, samples(f, 0.1))),
        math_track("s = (0.4*sin(tau*300*t)+0.4*sin(tau*302.5*t+0.8)-0.15*sin(tau*600*t))*(t < 0.1); l = s; r = s", 1), "peak_linear")

    out.append({"id": "audio-control", "pack": "audio", "control": True, "kind": "number", "exact": True, "truth": 20.0,
                "text": "How many semitones are there from E3 up to C5?"})
    return out


if __name__ == "__main__":
    for q in questions():
        print(q["id"], q["truth"], q["text"][:300], "\n")
