#!/usr/bin/env python3
"""Deterministic synthetic recordings with exact ground truth, for CI e2e tests and agent evals.

A fixture is a short melody rendered with a simple additive "flute-like" tone (fundamental plus
decaying harmonics, soft attack, light vibrato-free sustain). It is not realistic audio; it is a
known-answer input, so the pipeline and agent runs can be graded objectively (note F1, meter, key)
without committing private or copyrighted recordings.

    tools/.venv/bin/python tools/synth_fixture.py waltz-in-g ingest/   # writes WAV + <name>.truth.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SR = 44100

# (midi, beats) per note; rests are midi None.
FIXTURES: dict[str, dict[str, Any]] = {
    "waltz-in-g": {
        "meter": "3/4",
        "key_written": "G",
        "bpm": 96.0,
        "instrument": "flute",
        "melody": [
            (79, 1), (81, 1), (83, 1),   # G5 A5 B5
            (84, 2), (83, 1),            # C6 B5
            (81, 1), (79, 1), (78, 1),   # A5 G5 F#5
            (79, 3),                     # G5
            (74, 1), (76, 1), (78, 1),   # D5 E5 F#5
            (79, 2), (81, 1),            # G5 A5
            (83, 1), (81, 1), (78, 1),   # B5 A5 F#5
            (79, 3),                     # G5
        ],
    },
    "piano-waltz-in-g": {
        "meter": "3/4",
        "key_written": "G",
        "bpm": 96.0,
        "instrument": "piano",
        "tone": "pluck",
        "melody": [
            (67, 1), (69, 1), (71, 1),
            (72, 2), (71, 1),
            (69, 1), (67, 1), (66, 1),
            (67, 3),
            (62, 1), (64, 1), (66, 1),
            (67, 2), (69, 1),
            (71, 1), (69, 1), (66, 1),
            (67, 3),
        ],
    },
    "march-in-d": {
        "meter": "4/4",
        "key_written": "D",
        "bpm": 104.0,
        "instrument": "flute",
        "melody": [
            (74, 1), (78, 1), (81, 1), (78, 1),
            (79, 1), (83, 1), (81, 2),
            (78, 1), (76, 1), (74, 1), (76, 1),
            (78, 2), (74, 2),
            (81, 1), (79, 1), (78, 1), (76, 1),
            (74, 4),
        ],
    },
}


def _tone(midi: int, dur: float, sr: int = SR, kind: str = "flute") -> np.ndarray:
    """'flute': soft attack, slow decay. 'pluck': 3 ms attack, fast decay (piano/guitar-like onsets)."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    partials = ((1, 1.0), (2, 0.35), (3, 0.15), (4, 0.06)) if kind == "flute" else ((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12), (5, 0.06))
    sig = np.zeros(n)
    for h, amp in partials:
        if f0 * h < sr / 2:
            decay = 0.8 if kind == "flute" else 2.5 + 0.8 * h
            sig += amp * np.sin(2 * np.pi * f0 * h * t) * np.exp(-decay * t)
    attack = min(n, int((0.015 if kind == "flute" else 0.003) * sr))
    release = min(n - attack, int(0.06 * sr))
    env = np.ones(n)
    env[:attack] = np.linspace(0.0, 1.0, attack)
    if release > 0:
        env[n - release:] = np.linspace(1.0, 0.0, release)
    return sig * env


def render_fixture(name: str, lead_in: float = 0.25, tail: float = 0.5) -> tuple[np.ndarray, dict[str, Any]]:
    spec = FIXTURES[name]
    beat = 60.0 / float(spec["bpm"])
    total_beats = sum(b for _, b in spec["melody"])
    audio = np.zeros(int((lead_in + total_beats * beat + tail) * SR))
    notes = []
    t = lead_in
    for midi, beats in spec["melody"]:
        dur = beats * beat
        if midi is not None:
            seg = _tone(int(midi), dur * 0.92, kind=str(spec.get("tone", "flute")))
            i0 = int(t * SR)
            audio[i0:i0 + len(seg)] += seg
            notes.append({"start": round(t, 4), "end": round(t + dur * 0.92, 4), "midi": int(midi)})
        t += dur
    audio = 0.6 * audio / (np.max(np.abs(audio)) + 1e-9)
    truth = {
        "fixture": name,
        "meter": spec["meter"],
        "key_written": spec["key_written"],
        "bpm": spec["bpm"],
        "instrument": spec["instrument"],
        "lead_in_sec": lead_in,
        "notes": notes,
    }
    return audio.astype(np.float32), truth


def write_fixture(name: str, out_dir: Path) -> tuple[Path, Path]:
    import soundfile as sf

    audio, truth = render_fixture(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"{name}.wav"
    sf.write(str(wav), audio, SR)
    truth_path = out_dir / f"{name}.truth.json"
    truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return wav, truth_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Write a deterministic synthetic fixture recording + ground truth")
    p.add_argument("name", choices=sorted(FIXTURES))
    p.add_argument("out_dir", help="Directory for <name>.wav and <name>.truth.json (e.g. ingest/)")
    ns = p.parse_args(argv)
    wav, truth = write_fixture(ns.name, Path(ns.out_dir))
    print(json.dumps({"wav": str(wav), "truth": str(truth)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
