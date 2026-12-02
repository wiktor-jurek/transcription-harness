#!/usr/bin/env python3
"""Playable Viterbi DP left-hand / right-hand splitter for piano grand staff engraving.

Replaces naive fixed Middle-C (MIDI 60) splitting with a smooth ergonomic hand assignment:
- Prefers playable hand spans (<= 12 semitones; penalizes > 10, forbids > 16 when alternatives exist)
- Keeps LH below RH (no unnecessary hand crossing)
- Penalizes abrupt hand-centroid leaps across consecutive slots so arpeggios and melodies
  crossing Middle C remain in the hand that is already playing them.
"""

from __future__ import annotations

from typing import Any


def _enumerate_partitions(notes: list[dict[str, Any]]) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Return ordered (LH, RH) split candidates by split index k in 0..len(notes).

    Because notes are sorted ascending by ``written_midi``, every non-crossing hand split
    assigns ``notes[:k]`` to LH and ``notes[k:]`` to RH.
    """
    ordered = sorted(notes, key=lambda n: int(n["written_midi"]))
    return [(ordered[:k], ordered[k:]) for k in range(len(ordered) + 1)]


def _hand_span_cost(hand_notes: list[dict[str, Any]]) -> float:
    if len(hand_notes) <= 1:
        return 0.0
    pitches = [int(n["written_midi"]) for n in hand_notes]
    span = max(pitches) - min(pitches)
    if span <= 9:
        return 0.0
    if span <= 12:
        return (span - 9) * 1.2
    if span <= 15:
        return 3.6 + (span - 12) * 5.0
    return 20.0 + (span - 15) * 12.0


def _register_prior_cost(lh: list[dict[str, Any]], rh: list[dict[str, Any]]) -> float:
    cost = 0.0
    for n in lh:
        p = int(n["written_midi"])
        # LH comfortable up to ~F4 (65); penalize pushing high into treble
        if p > 64:
            cost += (p - 64) * 1.4
        elif p > 60:
            cost += (p - 60) * 0.35
    for n in rh:
        p = int(n["written_midi"])
        # RH comfortable down to ~G3 (55); penalize pushing deep into bass
        if p < 55:
            cost += (55 - p) * 1.4
        elif p < 60:
            cost += (60 - p) * 0.35
    # Slight preference to avoid 5+ notes in a single hand when a split is possible
    if len(lh) > 5:
        cost += (len(lh) - 5) * 8.0
    if len(rh) > 5:
        cost += (len(rh) - 5) * 8.0
    return cost


def _centroid(hand_notes: list[dict[str, Any]]) -> float | None:
    if not hand_notes:
        return None
    return sum(int(n["written_midi"]) for n in hand_notes) / len(hand_notes)


def split_piano_hands_viterbi(
    slots: list[dict[str, Any]],
    init_lh_center: float = 48.0,
    init_rh_center: float = 69.0,
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    """Assign each slot's notes to (rh_slots, lh_slots) via Viterbi DP over playable splits."""
    n_slots = len(slots)
    rh_out: list[list[dict[str, Any]]] = [[] for _ in range(n_slots)]
    lh_out: list[list[dict[str, Any]]] = [[] for _ in range(n_slots)]

    active_indices = [i for i, sl in enumerate(slots) if sl.get("notes")]
    if not active_indices:
        return rh_out, lh_out

    states_per_step: list[list[tuple[list[dict[str, Any]], list[dict[str, Any]], float, float, float]]] = []
    for idx in active_indices:
        parts = _enumerate_partitions(slots[idx]["notes"])
        step_states = []
        for lh, rh in parts:
            emit = _hand_span_cost(lh) + _hand_span_cost(rh) + _register_prior_cost(lh, rh)
            c_lh = _centroid(lh)
            c_rh = _centroid(rh)
            step_states.append((lh, rh, emit, -1.0 if c_lh is None else c_lh, -1.0 if c_rh is None else c_rh))
        states_per_step.append(step_states)

    # Forward DP
    dp: list[list[float]] = []
    back: list[list[int]] = []
    # Step 0 anchored softly to init centers
    s0_costs = []
    for lh, rh, emit, c_lh, c_rh in states_per_step[0]:
        c = emit
        if c_lh >= 0:
            c += 0.12 * abs(c_lh - init_lh_center)
        if c_rh >= 0:
            c += 0.12 * abs(c_rh - init_rh_center)
        s0_costs.append(c)
    dp.append(s0_costs)
    back.append([-1] * len(s0_costs))

    for t in range(1, len(states_per_step)):
        cur_states = states_per_step[t]
        prev_states = states_per_step[t - 1]
        step_dp: list[float] = []
        step_back: list[int] = []
        for lh, rh, emit, c_lh, c_rh in cur_states:
            best_val = 1e18
            best_p = 0
            for p_idx, (_, _, _, p_lh, p_rh) in enumerate(prev_states):
                trans = 0.0
                if c_lh >= 0 and p_lh >= 0:
                    trans += 0.28 * abs(c_lh - p_lh)
                if c_rh >= 0 and p_rh >= 0:
                    trans += 0.28 * abs(c_rh - p_rh)
                val = dp[t - 1][p_idx] + emit + trans
                if val < best_val:
                    best_val = val
                    best_p = p_idx
            step_dp.append(best_val)
            step_back.append(best_p)
        dp.append(step_dp)
        back.append(step_back)

    # Backtrack
    chosen = [0] * len(states_per_step)
    chosen[-1] = min(range(len(dp[-1])), key=lambda k: dp[-1][k])
    for t in range(len(states_per_step) - 2, -1, -1):
        chosen[t] = back[t + 1][chosen[t + 1]]

    for step_i, slot_idx in enumerate(active_indices):
        lh, rh, _, _, _ = states_per_step[step_i][chosen[step_i]]
        rh_out[slot_idx] = list(rh)
        lh_out[slot_idx] = list(lh)

    return rh_out, lh_out
