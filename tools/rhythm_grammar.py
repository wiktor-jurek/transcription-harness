#!/usr/bin/env python3
"""Beat-level rhythm grammar: swing ratio detection and triplet/tuplet classification.

Complements the binary 1/8 and 1/16 slot grids in ``extract_notes.py`` by scoring each beat
against candidate subdivisions (straight 8th, straight 16th, triplet 8th, swing 8th) with a
notation-parsimony prior (a la PM2S / Nakamura rhythm HMM).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Normalized onset templates inside a single quarter-note beat [0.0, 1.0)
GRID_TEMPLATES: dict[str, tuple[float, ...]] = {
    "straight_8": (0.0, 0.5),
    "straight_16": (0.0, 0.25, 0.5, 0.75),
    "triplet_8": (0.0, 1.0 / 3.0, 2.0 / 3.0),
    "swing_8": (0.0, 2.0 / 3.0),
}

# Parsimony priors (in normalized residual units): prefer simpler notation unless the
# finer/triplet grid explains the beat's onsets decisively better.
GRID_PARSIMONY_COST: dict[str, float] = {
    "straight_8": 0.0,
    "straight_16": 0.035,
    "triplet_8": 0.045,
    "swing_8": 0.025,
}


def classify_beat_subdivision(
    rel_onsets: list[float],
    *,
    allow_swing: bool = False,
) -> dict[str, Any]:
    """Classify a single beat's normalized onset positions in [0, 1) into the best rhythm grid.

    Returns ``{"grid": ..., "mean_err": ..., "scores": {...}, "triplet_slots": [...]}``.
    """
    pts = [float(x) for x in rel_onsets if -0.08 <= float(x) < 1.0]
    if not pts:
        return {"grid": "straight_8", "mean_err": 0.0, "scores": {}, "triplet_slots": []}

    cands = ["straight_8", "straight_16", "triplet_8"]
    if allow_swing:
        cands.append("swing_8")

    scores: dict[str, float] = {}
    raw_errs: dict[str, float] = {}
    for name in cands:
        tpl = np.asarray(GRID_TEMPLATES[name], dtype=float)
        errs = [float(np.min(np.abs(tpl - max(0.0, p)))) for p in pts]
        mean_err = float(np.mean(errs))
        raw_errs[name] = round(mean_err, 4)
        scores[name] = round(mean_err + GRID_PARSIMONY_COST[name], 4)

    # Triplet requires at least 2 onsets in the beat and at least one landing near 1/3 or 2/3
    has_triplet_interior = any(abs(p - 1.0 / 3.0) <= 0.11 or abs(p - 2.0 / 3.0) <= 0.11 for p in pts)
    if len(pts) < 2 or not has_triplet_interior:
        scores["triplet_8"] = 999.0

    best_grid = min(cands, key=lambda k: scores[k])
    triplet_slots = [int(round(max(0.0, p) * 3.0)) % 3 for p in pts] if best_grid == "triplet_8" else []
    return {
        "grid": best_grid,
        "mean_err": raw_errs[best_grid],
        "scores": scores,
        "triplet_slots": triplet_slots,
    }


def detect_swing_feel(
    onset_times: list[float],
    beat_times: list[float],
    min_offbeats: int = 8,
) -> dict[str, Any]:
    """Estimate swing ratio from off-beat onset positions inside quarter-note beats.

    Straight 8ths sit around 0.50 of the beat; jazz/blues swing 8ths cluster around 0.62–0.70.
    """
    offbeat_fracs: list[float] = []
    if len(beat_times) < 4 or not onset_times:
        return {"is_swing": False, "swing_ratio": 1.0, "median_offbeat_frac": 0.5, "sample_count": 0}

    onsets = np.asarray(sorted(onset_times), dtype=float)
    for b0, b1 in zip(beat_times[:-1], beat_times[1:]):
        dur = float(b1 - b0)
        if dur <= 0.15 or dur >= 2.0:
            continue
        in_beat = onsets[(onsets >= b0 + 0.30 * dur) & (onsets <= b0 + 0.80 * dur)]
        if in_beat.size == 1:
            # Single interior onset in the beat -> likely the off-beat 8th
            offbeat_fracs.append(float((in_beat[0] - b0) / dur))

    if len(offbeat_fracs) < min_offbeats:
        return {
            "is_swing": False,
            "swing_ratio": 1.0,
            "median_offbeat_frac": 0.5,
            "sample_count": len(offbeat_fracs),
        }

    arr = np.asarray(offbeat_fracs, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    ratio = med / max(1.0 - med, 1e-3)
    # Require consistent late off-beat clustering (>= 0.59 of beat, tight spread <= 0.08)
    is_swing = bool(0.59 <= med <= 0.74 and mad <= 0.08)
    return {
        "is_swing": is_swing,
        "swing_ratio": round(ratio, 3),
        "median_offbeat_frac": round(med, 3),
        "mad": round(mad, 3),
        "sample_count": len(offbeat_fracs),
    }


def analyze_rhythm_grammar(
    onset_times: list[float],
    beat_times: list[float],
    beats_per_bar: int = 4,
) -> dict[str, Any]:
    """Analyze every beat for triplet/straight/swing grammar across the full piece."""
    swing = detect_swing_feel(onset_times, beat_times)
    if len(beat_times) < 2 or not onset_times:
        return {"swing": swing, "triplet_beats": [], "grid_counts": {}}

    onsets = np.asarray(sorted(onset_times), dtype=float)
    grid_counts: dict[str, int] = {}
    triplet_beats: list[dict[str, Any]] = []
    for idx, (b0, b1) in enumerate(zip(beat_times[:-1], beat_times[1:])):
        dur = float(b1 - b0)
        if dur <= 0.12:
            continue
        in_beat = onsets[(onsets >= b0 - 0.04 * dur) & (onsets < b1 - 0.04 * dur)]
        rels = [float((t - b0) / dur) for t in in_beat]
        res = classify_beat_subdivision(rels, allow_swing=swing["is_swing"])
        g = res["grid"]
        grid_counts[g] = grid_counts.get(g, 0) + 1
        if g == "triplet_8":
            triplet_beats.append(
                {
                    "measure": (idx // max(1, beats_per_bar)) + 1,
                    "beat": (idx % max(1, beats_per_bar)) + 1,
                    "beat_index": idx,
                    "mean_err": res["mean_err"],
                    "triplet_slots": res["triplet_slots"],
                }
            )
    return {
        "swing": swing,
        "triplet_beats": triplet_beats,
        "grid_counts": grid_counts,
    }
