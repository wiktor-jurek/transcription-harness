#!/usr/bin/env python3
"""Visual opening A/B overlay (`renders/<slug>_opening_ab.png`).

Text-only or image-only agents cannot listen to `opening_ab.mp3`. This image shows the same
evidence a listener checks in the opening seconds:

1. Onset envelopes of the original (blue) and rendered (orange) audio on one time axis, with the
   transcription's bar lines. A start offset, double-time tempo, or wrong meter shows up as onsets
   drifting off the bar grid or the two envelopes peaking at different times.
2. Chromagrams (12 pitch classes) of original vs rendered. A capo/transposition error shows up as
   the bright rows shifted vertically between the two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ORIG_RGB = (40, 110, 220)
REND_RGB = (230, 120, 30)
BAR_RGB = (120, 120, 120)

WIDTH = 1400
LEFT = 70
RIGHT = 20
ONSET_H = 220
CHROMA_H = 180
GAP = 34
TOP = 40


def _features(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    import librosa

    hop = 512
    onset = librosa.onset.onset_strength(y=y.astype(np.float32), sr=sr, hop_length=hop)
    onset = onset / (float(np.max(onset)) + 1e-8)
    chroma = librosa.feature.chroma_cqt(y=y.astype(np.float32), sr=sr, hop_length=hop)
    return onset, chroma, hop / sr


def _x(t: float, dur: float) -> int:
    return LEFT + int(round((WIDTH - LEFT - RIGHT) * (t / max(dur, 1e-6))))


def _draw_envelope(draw: ImageDraw.ImageDraw, env: np.ndarray, frame_sec: float, dur: float, y0: int, rgb: tuple[int, int, int]) -> None:
    pts = [(_x(i * frame_sec, dur), y0 + ONSET_H - int(v * (ONSET_H - 10))) for i, v in enumerate(env) if i * frame_sec <= dur]
    if len(pts) >= 2:
        draw.line(pts, fill=rgb, width=2)


def _draw_chroma(img: Image.Image, chroma: np.ndarray, frame_sec: float, dur: float, y0: int, rgb: tuple[int, int, int]) -> None:
    n_frames = min(chroma.shape[1], int(dur / frame_sec) + 1)
    if n_frames <= 0:
        return
    c = chroma[:, :n_frames]
    c = c / (np.max(c, axis=0, keepdims=True) + 1e-8)
    row_h = CHROMA_H / 12.0
    draw = ImageDraw.Draw(img)
    for pc in range(12):
        ytop = y0 + int(CHROMA_H - (pc + 1) * row_h)
        ybot = y0 + int(CHROMA_H - pc * row_h)
        for f in range(n_frames):
            v = float(c[pc, f])
            if v < 0.05:
                continue
            col = tuple(int(255 - v * (255 - ch)) for ch in rgb)
            draw.rectangle([_x(f * frame_sec, dur), ytop, _x((f + 1) * frame_sec, dur), ybot], fill=col)


def write_opening_overlay(
    seg_orig: np.ndarray,
    seg_rend: np.ndarray,
    sr: int,
    out_png: Path,
    bar_times: list[float] | None = None,
    title: str = "",
) -> Path:
    dur = min(len(seg_orig), len(seg_rend)) / float(sr)
    on_o, ch_o, fs = _features(seg_orig, sr)
    on_r, ch_r, _ = _features(seg_rend, sr)

    height = TOP + ONSET_H + GAP + CHROMA_H + GAP + CHROMA_H + 40
    img = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((LEFT, 10), title or "Opening A/B overlay", fill="black", font=font)
    draw.text((WIDTH - 420, 10), "original = blue | rendered = orange | grey = bar lines", fill="black", font=font)

    # Panel 1: onset envelopes + bar grid
    y1 = TOP
    draw.rectangle([LEFT, y1, WIDTH - RIGHT, y1 + ONSET_H], outline=(200, 200, 200))
    for t in bar_times or []:
        if 0.0 <= t <= dur:
            draw.line([(_x(t, dur), y1), (_x(t, dur), y1 + ONSET_H)], fill=BAR_RGB, width=1)
    _draw_envelope(draw, on_o, fs, dur, y1, ORIG_RGB)
    _draw_envelope(draw, on_r, fs, dur, y1, REND_RGB)
    draw.text((6, y1 + ONSET_H // 2), "onsets", fill="black", font=font)

    # Panels 2-3: chroma
    y2 = y1 + ONSET_H + GAP
    y3 = y2 + CHROMA_H + GAP
    for y0, chroma, rgb, label in ((y2, ch_o, ORIG_RGB, "orig"), (y3, ch_r, REND_RGB, "render")):
        draw.rectangle([LEFT, y0, WIDTH - RIGHT, y0 + CHROMA_H], outline=(200, 200, 200))
        _draw_chroma(img, chroma, fs, dur, y0, rgb)
        draw.text((6, y0 - 14), label, fill="black", font=font)
        for pc, name in enumerate(PITCH_CLASSES):
            yy = y0 + int(CHROMA_H - (pc + 0.5) * CHROMA_H / 12.0) - 5
            draw.text((LEFT - 24, yy), name, fill="black", font=font)
        for t in bar_times or []:
            if 0.0 <= t <= dur:
                draw.line([(_x(t, dur), y0), (_x(t, dur), y0 + CHROMA_H)], fill=(170, 170, 170), width=1)

    # Time axis
    ya = y3 + CHROMA_H + 6
    for s in range(int(dur) + 1):
        draw.line([(_x(s, dur), ya), (_x(s, dur), ya + 5)], fill="black")
        draw.text((_x(s, dur) - 4, ya + 8), f"{s}s", fill="black", font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def bar_times_from_quantized(quant: dict[str, Any]) -> list[float]:
    return [float(m["start_sec"]) for m in quant.get("measures", []) if m.get("start_sec") is not None]
