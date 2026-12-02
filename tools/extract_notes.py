#!/usr/bin/env python3
"""Polyphonic note extraction (Basic Pitch ONNX) with:
- Automatic A4=440Hz tuning/capo calibration
- Dual-band bass recovery pass for quiet acoustic thumb bass
- Phrase-local DP elastic beat grid (fixes human tempo drift) + rubato mode
- Per-note CQT onset-energy confidence, soft key prior, and pitch-bend/legato articulation tags
- Global Viterbi dynamic-programming guitar fret solver
- Krumhansl-Schmuckler key candidates & bar-level section suggestions
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict
from scipy.signal import butter, sosfiltfilt

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import policy
from backends import BACKENDS, run_backend
from verification_evidence import fingerprint
from manifest import (
    VALID_BACKENDS,
    compute_stage_hash,
    emit_error,
    emit_json,
    load_manifest,
    record_stage,
    save_manifest,
)
from music_theory import (
    NOTE_NAMES_SHARP,
    TUNINGS,
    beat_group_slots,
    diatonic_pitch_classes,
    estimate_key_candidates,
    midi_to_name,
    parse_meter,
    resolve_instrument_profile,
    resolve_tuning,
    slots_per_measure,
)
from fingering_model import MODEL_ID as FINGERING_MODEL_ID
from fingering_model import fingering_logprobs, fingering_regret, tuning_is_trusted
from rhythm_grammar import analyze_rhythm_grammar
from score_ir import render_compact_view


def calibrate_audio_tuning(
    y: np.ndarray,
    sr: int,
    threshold_cents: float = 15.0,
) -> tuple[np.ndarray, float, bool]:
    """Estimate tuning deviation from A4=440Hz and pitch-shift analysis audio if |cents| >= threshold."""
    if len(y) < sr // 4 or float(np.max(np.abs(y))) < 1e-6:
        return y, 0.0, False
    offset_semitones = float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=12))
    cents = round(offset_semitones * 100.0, 1)
    if abs(cents) >= threshold_cents:
        y_cal = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=-offset_semitones)
        return y_cal.astype(np.float32), cents, True
    return y, cents, False


def build_phrase_local_grid(
    clustered_onsets: list[float],
    anchor_t: float,
    slot_sec: float,
    bar_slots: int,
    duration_sec: float,
    pause_gaps: list[dict[str, float]] | None = None,
) -> tuple[list[float], list[float], float, float, bool]:
    """Track smooth per-bar human tempo drift via DP phase-locking, with phase resets across long pauses.

    Returns (slot_times, bar_offsets_sec, global_std_ms, local_std_ms, active).
    """
    bar_dur = slot_sec * bar_slots
    num_bars = max(1, int(np.ceil((duration_sec - anchor_t + bar_dur) / bar_dur)) + 1)

    if len(clustered_onsets) < 8 or num_bars < 2:
        linear = [anchor_t + i * slot_sec for i in range(num_bars * bar_slots)]
        return linear, [0.0] * num_bars, 0.0, 0.0, False

    arr = np.array(clustered_onsets, dtype=float)
    glob_res = ((arr - anchor_t + 0.5 * slot_sec) % slot_sec) - 0.5 * slot_sec
    global_std_ms = round(float(np.std(glob_res) * 1000.0), 1)

    # Candidate per-bar timing drift offsets in seconds.
    # Allow up to +/- 1.2s (or +/- 6 slots) cumulative drift while maintaining fine ~12ms state resolution
    # so both gentle human tempo drift and larger rubato/pause shifts track accurately.
    max_drift = min(1.2, max(0.45, 6.0 * slot_sec))
    n_states = max(61, min(161, int(round((2.0 * max_drift) / 0.014)) + 1))
    offsets = np.linspace(-max_drift, max_drift, n_states)
    max_bar_step = min(0.16, max(0.08, 0.95 * slot_sec))  # Max smooth change from bar m-1 to bar m

    # Identify bars spanning an interior pause/take-restart gap where phase may jump freely
    gap_bars: set[int] = set()
    for g in (pause_gaps or []):
        g_mid = 0.5 * (float(g["start_sec"]) + float(g["end_sec"]))
        m_idx = int(round((g_mid - anchor_t) / max(bar_dur, 1e-3)))
        for k in (m_idx, m_idx + 1):
            if 1 <= k < num_bars:
                gap_bars.add(k)

    # Precompute emission score for each bar m and offset state j
    emit = np.zeros((num_bars, n_states), dtype=float)
    sigma = 0.19 * slot_sec
    for m in range(num_bars):
        b0 = anchor_t + m * bar_dur - 0.5 * slot_sec
        b1 = anchor_t + (m + 1) * bar_dur + 0.5 * slot_sec
        for j, d in enumerate(offsets):
            bar_onsets = arr[(arr >= b0 + d) & (arr <= b1 + d)]
            if bar_onsets.size == 0:
                emit[m, j] = -0.02 * (d / max(slot_sec, 1e-3)) ** 2
                continue
            res = ((bar_onsets - (anchor_t + d) + 0.5 * slot_sec) % slot_sec) - 0.5 * slot_sec
            emit[m, j] = float(np.sum(np.exp(-0.5 * (res / sigma) ** 2))) - 0.015 * (d / max(slot_sec, 1e-3)) ** 2

    # DP forward pass maximizing alignment score minus smooth transition cost
    dp = np.full((num_bars, n_states), -1e9, dtype=float)
    back = np.zeros((num_bars, n_states), dtype=int)
    # Anchor bar 0 gently near 0 offset
    dp[0] = emit[0] - 0.8 * (offsets / slot_sec) ** 2

    diff_mat = np.abs(offsets[:, None] - offsets[None, :])  # [cur, prev]
    step_allowed = diff_mat <= max_bar_step + 1e-9
    trans_pen = 2.4 * (diff_mat / slot_sec) ** 2

    for m in range(1, num_bars):
        if m in gap_bars:
            # Allow clean phase re-lock after an interior pause/silence gap
            best_prev_global = int(np.argmax(dp[m - 1]))
            prev_best_val = float(dp[m - 1, best_prev_global])
            for j in range(n_states):
                dp[m, j] = emit[m, j] + prev_best_val - 0.05 * (offsets[j] / slot_sec) ** 2
                back[m, j] = best_prev_global
            continue
        for j in range(n_states):
            valid_prev = np.where(step_allowed[j])[0]
            scores = dp[m - 1, valid_prev] - trans_pen[j, valid_prev]
            best_local = int(np.argmax(scores))
            best_p = int(valid_prev[best_local])
            dp[m, j] = emit[m, j] + float(scores[best_local])
            back[m, j] = best_p

    # Backtrack optimal bar offsets
    chosen = [0] * num_bars
    chosen[-1] = int(np.argmax(dp[-1]))
    for m in range(num_bars - 2, -1, -1):
        chosen[m] = int(back[m + 1, chosen[m + 1]])

    bar_offsets = [round(float(offsets[idx]), 4) for idx in chosen]

    # Interpolate smooth slot times across each bar from bar_offsets[m] -> bar_offsets[m+1]
    slot_times: list[float] = []
    for m in range(num_bars):
        t_start = anchor_t + m * bar_dur + bar_offsets[m]
        next_off = bar_offsets[m + 1] if m + 1 < num_bars else bar_offsets[m]
        t_end = anchor_t + (m + 1) * bar_dur + next_off
        if t_end <= t_start + 0.25 * bar_dur:
            t_end = t_start + bar_dur
        for s in range(bar_slots):
            slot_times.append(t_start + (t_end - t_start) * (s / bar_slots))

    st_arr = np.array(slot_times, dtype=float)
    nearest_idx = np.argmin(np.abs(st_arr[:, None] - arr[None, :]), axis=0)
    local_res = arr - st_arr[nearest_idx]
    local_std_ms = round(float(np.std(local_res) * 1000.0), 1)

    # Activate local elastic grid when it meaningfully improves onset alignment
    active = local_std_ms < global_std_ms * 0.93 and (global_std_ms - local_std_ms) >= 2.5
    if not active:
        linear = [anchor_t + i * slot_sec for i in range(num_bars * bar_slots)]
        return linear, [0.0] * num_bars, global_std_ms, local_std_ms, False
    return slot_times, bar_offsets, global_std_ms, local_std_ms, True


def enumerate_chord_voicings(
    written_pitches: list[int],
    open_strings: list[int],
    max_fret: int = 12,
    max_span: int = 5,
    max_voicings: int = 12,
    *,
    phrase_context: bool = False,
) -> list[tuple[list[tuple[int, int, int]], float, float]]:
    """Enumerate top playable (pitch, string_num, fret) assignments for simultaneous pitches."""
    if not written_pitches:
        return [([], 0.0, 0.0)]

    pitches = sorted(set(written_pitches))
    n_strings = len(open_strings)
    candidates: list[list[tuple[int, int]]] = []
    for p in pitches:
        opts = []
        for idx, open_midi in enumerate(open_strings):
            fret = p - open_midi
            if 0 <= fret <= max_fret:
                string_num = n_strings - idx
                opts.append((string_num, fret))
        candidates.append(opts)

    if any(not opts for opts in candidates):
        return []

    results: list[tuple[list[tuple[int, int, int]], float, float]] = []

    def search(i: int, used_strings: set[int], chosen: list[tuple[int, int, int]], cost: float) -> None:
        if i == len(pitches):
            fretted = [f for (_, _, f) in chosen if f > 0]
            span_pen = 0.0
            if len(fretted) >= 2:
                span = max(fretted) - min(fretted)
                if span > max_span:
                    return
                span_pen = (span - 4) * 12.0 if span > 4 else span * 0.45
            hand_pos = float(np.mean(fretted)) if fretted else 0.0
            results.append((list(chosen), cost + span_pen, hand_pos))
            return

        for string_num, fret in candidates[i]:
            if string_num in used_strings:
                continue
            # Position is a transition cost in the phrase solver. Repeated notes at
            # fret 7 do not require a new shift at every attack.
            fretted_cost = 1.0 if phrase_context else 1.4 + 0.32 * fret
            step_cost = fretted_cost if fret else 0.0
            used_strings.add(string_num)
            chosen.append((pitches[i], string_num, fret))
            search(i + 1, used_strings, chosen, cost + step_cost)
            chosen.pop()
            used_strings.remove(string_num)

    search(0, set(), [], 0.0)
    results.sort(key=lambda item: item[1])
    if phrase_context:
        return results
    return results[:max_voicings]


def assign_guitar_frets(
    written_pitches: list[int],
    open_strings: list[int],
    max_fret: int = 12,
    prev_pos: float = 2.0,
) -> list[dict[str, int]]:
    """Single-slot guitar fret assignment (backward-compatible API)."""
    voicings = enumerate_chord_voicings(written_pitches, open_strings, max_fret=max_fret, max_span=5, max_voicings=32)
    if not voicings:
        return []
    best = min(
        voicings,
        key=lambda v: v[1] + (0.4 * abs(v[2] - prev_pos) if v[2] > 0 else 0.0),
    )
    return [{"written_midi": p, "string": s, "fret": f} for (p, s, f) in best[0]]


def video_position_priors(
    observations: list[dict[str, Any]],
    n_slots: int,
    slot_time: Any,
    half_window_sec: float = 0.45,
) -> list[tuple[int, float] | None] | None:
    """Map recorded video hand-position observations (``position_check.py``) onto global slot indices."""
    usable = [o for o in observations or [] if not o.get("unclear") and o.get("index_fret") is not None]
    if not usable or n_slots <= 0:
        return None
    weights = {"high": 6.0, "medium": 3.5, "low": 1.5}
    priors: list[tuple[int, float] | None] = [None] * n_slots
    for g in range(n_slots):
        t = float(slot_time(g))
        best: tuple[float, dict[str, Any]] | None = None
        for o in usable:
            tc = float(o["time_sec"])
            win = o.get("window_sec")
            if (
                o.get("source") == "mediapipe_video_tracker"
                and isinstance(win, (list, tuple))
                and len(win) == 2
                and (float(win[0]) - 0.15) <= t <= (float(win[1]) + 0.15)
            ):
                d = abs(t - tc)
                if best is None or d < best[0]:
                    best = (d, o)
            elif abs(t - tc) <= half_window_sec:
                d = abs(t - tc)
                if best is None or d < best[0]:
                    best = (d, o)
        if best is not None:
            o = best[1]
            # Auto-tracked observations use gentler weights so manual checkpoints always dominate
            w = weights.get(str(o.get("confidence")), 1.5)
            if o.get("source") == "mediapipe_video_tracker":
                w *= 0.65
            priors[g] = (int(o["index_fret"]), w)
    return priors


def assign_guitar_frets_viterbi(
    slot_event_lists: list[list[dict[str, Any]]],
    open_strings: list[int],
    max_fret: int = 12,
    max_span: int = 5,
    initial_pos: float = 2.0,
    position_priors: list[tuple[int, float] | None] | None = None,
    fingering_dists: list[dict[int, dict[tuple[int, int], float]]] | None = None,
    fingering_weight: float = 0.6,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, int]]]:
    """Global Viterbi / Dynamic Programming guitar fret optimizer across all active slots.

    ``position_priors[t] = (index_fret, weight)`` (from video position checks) adds a cost for each fretted
    note outside the observed hand box ``[index_fret - 1, index_fret + 4]``.
    ``fingering_dists[t] = {midi: {(string, fret): log_prob}}`` (neural fingering model) adds
    ``fingering_weight * regret`` per note, steering towards idiomatic shapes while the DP keeps playability.

    Key guitar-idiom properties:
    - Transitions directly between *active* (non-empty) slots so short rests don't erase hand position.
    - Strongly prefers <= 4-fret chord spans, falling back to 5-fret spans only when unavoidable.
    - Penalizes unforced same-pitch string hopping within a local phrase window and rapid fret whiplash.
    - Preserves ringing strings across adjacent slots.
    """
    pruned_slots: list[list[dict[str, Any]]] = []
    voicing_lattice: list[list[tuple[list[tuple[int, int, int]], float, float]]] = []

    pref_span = min(4, max_span)
    for events in slot_event_lists:
        dedup = list(events)
        pitches = [e["written_midi"] for e in dedup]
        # Prefer comfortable <=4-fret voicings first
        voicings = enumerate_chord_voicings(pitches, open_strings, max_fret=max_fret, max_span=pref_span, phrase_context=True)
        # Before resorting to an awkward 5-fret stretch, check if dropping a weak inner octave-doubled
        # overtone (e.g. F#3 doubling F#2 inside F#m7) yields a clean <=4-fret guitar shape.
        if not voicings and len(dedup) >= 3:
            lowest_m = min(int(e["written_midi"]) for e in dedup)
            ot_cands = [
                e for e in dedup
                if int(e["written_midi"]) - lowest_m in (12, 19)
                and float(e.get("amplitude", 1.0)) < 0.62
                and int(e["written_midi"]) != max(int(x["written_midi"]) for x in dedup)
            ]
            if ot_cands:
                weakest_ot = min(ot_cands, key=lambda x: float(x.get("amplitude", 1.0)))
                trial = [e for e in dedup if e is not weakest_ot]
                trial_v = enumerate_chord_voicings([e["written_midi"] for e in trial], open_strings, max_fret=max_fret, max_span=pref_span, phrase_context=True)
                if trial_v:
                    dedup = trial
                    pitches = [e["written_midi"] for e in dedup]
                    voicings = trial_v
        if not voicings and max_span > pref_span:
            voicings = enumerate_chord_voicings(pitches, open_strings, max_fret=max_fret, max_span=max_span, phrase_context=True)
        while len(dedup) > 1 and not voicings:
            if len(dedup) > 2:
                drop_cand = min(dedup[1:-1], key=lambda x: x["amplitude"])
            else:
                drop_cand = min(dedup, key=lambda x: x["amplitude"])
            dedup = [e for e in dedup if e is not drop_cand]
            pitches = [e["written_midi"] for e in dedup]
            voicings = enumerate_chord_voicings(pitches, open_strings, max_fret=max_fret, max_span=pref_span, phrase_context=True)
            if not voicings and max_span > pref_span:
                voicings = enumerate_chord_voicings(pitches, open_strings, max_fret=max_fret, max_span=max_span, phrase_context=True)

        if not voicings:
            voicings = [([], 50.0, initial_pos)]

        prior = position_priors[len(pruned_slots)] if position_priors and len(pruned_slots) < len(position_priors) else None
        if prior is not None:
            obs_fret, weight = prior
            lo, hi = obs_fret - 1, obs_fret + 4
            voicings = [
                (asgn, cost + weight * sum(max(0, lo - f, f - hi) for (_, _, f) in asgn if f > 0), hpos)
                for asgn, cost, hpos in voicings
            ]

        dists = fingering_dists[len(pruned_slots)] if fingering_dists and len(pruned_slots) < len(fingering_dists) else None
        if dists:
            voicings = [
                (
                    asgn,
                    cost + fingering_weight * sum(fingering_regret(dists.get(p, {}), s_, f_) for (p, s_, f_) in asgn),
                    hpos,
                )
                for asgn, cost, hpos in voicings
            ]

        pruned_slots.append(dedup)
        voicing_lattice.append(voicings)

    n = len(voicing_lattice)
    if n == 0:
        return [], []

    # Run DP over active (non-empty) slots so rests don't break position continuity or hide string hops
    active_indices = [t for t in range(n) if pruned_slots[t]]
    if not active_indices:
        return pruned_slots, []

    dp_cost: list[list[float]] = []
    dp_back: list[list[int]] = []
    dp_hand: list[list[float]] = []

    t0 = active_indices[0]
    c0: list[float] = []
    h0: list[float] = []
    for _asgn, static_cost, hpos in voicing_lattice[t0]:
        eff_pos = hpos if hpos > 0 else initial_pos
        shift_pen = 0.45 * abs(hpos - initial_pos) if hpos > 0 else 0.0
        c0.append(static_cost + shift_pen)
        h0.append(eff_pos)
    dp_cost.append(c0)
    dp_back.append([-1] * len(c0))
    dp_hand.append(h0)

    for ai in range(1, len(active_indices)):
        t = active_indices[ai]
        prev_t = active_indices[ai - 1]
        slot_gap = t - prev_t
        prev_voicings = voicing_lattice[prev_t]
        prev_events = pruned_slots[prev_t]
        ringing_pitches = {
            e["written_midi"]
            for e in prev_events
            if int(e.get("dur_slots", e.get("dur_eighths", 1))) > slot_gap
        }
        cur_voicings = voicing_lattice[t]
        cur_costs: list[float] = []
        cur_back: list[int] = []
        cur_hand: list[float] = []

        for asgn, static_cost, hpos in cur_voicings:
            cur_strings = {s for (_, s, _) in asgn}
            cur_by_pitch = {p: (s, f) for (p, s, f) in asgn}
            cur_by_str = {s: p for (p, s, _) in asgn}
            has_open = any(f == 0 for (_, _, f) in asgn)
            best_total = float("inf")
            best_prev = 0
            best_pos = initial_pos

            for pi, (p_asgn, _, p_hpos) in enumerate(prev_voicings):
                prev_pos = dp_hand[ai - 1][pi]
                if hpos > 0:
                    jump = abs(hpos - prev_pos)
                    # Smooth shift cost + bounded whiplash penalty only between two *fretted* shapes
                    # (an open string frees the left hand to relocate cleanly to a high fret).
                    shift = 0.55 * jump
                    if p_hpos > 0 and slot_gap <= 3 and jump >= 5.5:
                        shift += min(12.0, 0.9 * (jump - 4.5) ** 2)
                else:
                    # Slight friction against dropping to open strings mid-neck during rapid runs
                    shift = 0.45 if (has_open and prev_pos >= 5.0 and slot_gap <= 2) else 0.0

                sustain_pen = 0.0
                if ringing_pitches and cur_strings:
                    for (pp, ps, _) in p_asgn:
                        if pp in ringing_pitches and ps in cur_by_str and cur_by_str[ps] != pp:
                            sustain_pen += 2.2

                # Same-pitch string consistency: penalize jumping the same note to another string nearby
                hop_pen = 0.0
                if slot_gap <= 8:
                    prev_strings = {ps for (_, ps, _) in p_asgn}
                    for (pp, ps, pf) in p_asgn:
                        if pp in cur_by_pitch:
                            cs, cf = cur_by_pitch[pp]
                            if (cs, cf) != (ps, pf):
                                forced = (ps in cur_strings) or (cs in prev_strings)
                                if not forced:
                                    hop_pen += 2.8

                cand_total = dp_cost[ai - 1][pi] + static_cost + shift + sustain_pen + hop_pen
                if cand_total < best_total:
                    best_total = cand_total
                    best_prev = pi
                    best_pos = hpos if hpos > 0 else prev_pos

            cur_costs.append(best_total)
            cur_back.append(best_prev)
            cur_hand.append(best_pos)

        dp_cost.append(cur_costs)
        dp_back.append(cur_back)
        dp_hand.append(cur_hand)

    chosen_active = [0] * len(active_indices)
    chosen_active[-1] = int(np.argmin(dp_cost[-1]))
    for ai in range(len(active_indices) - 2, -1, -1):
        chosen_active[ai] = dp_back[ai + 1][chosen_active[ai + 1]]

    chosen_map = {active_indices[ai]: chosen_active[ai] for ai in range(len(active_indices))}

    final_frets: list[dict[str, int]] = []
    for t in range(n):
        if t not in chosen_map:
            continue
        asgn, _, _ = voicing_lattice[t][chosen_map[t]]
        lookup = {p: (s, f) for (p, s, f) in asgn}
        for e in pruned_slots[t]:
            sf = lookup.get(e["written_midi"])
            e["string"] = sf[0] if sf else None
            e["fret"] = sf[1] if sf else None
            if sf:
                final_frets.append({"written_midi": e["written_midi"], "string": sf[0], "fret": sf[1]})

    return pruned_slots, final_frets


def snap_prefer_eighth(
    idx: int,
    t: float,
    slot_times: np.ndarray | None,
    anchor: float,
    slot_sec: float,
    subdivision: int,
    tolerance: float,
) -> tuple[int, bool]:
    """Readability prior for 1/16 grids: keep an off-8th (odd) slot only when the onset sits clearly on it.

    Human 8th-note playing is rarely exact; early/late offbeats and strum spread land roughly halfway
    between a 16th and an 8th position, and nearest-slot snapping then spawns dotted-8th/16th clutter.
    An onset keeps its 16th slot only if it lies within ``tolerance`` x slot length of it; otherwise it
    moves to the nearer 8th neighbour. Returns ``(index, demoted)``.
    """
    if subdivision != 16 or idx % 2 == 0 or tolerance <= 0:
        return idx, False

    def _time(k: int) -> float:
        if slot_times is not None and slot_times.size > 0:
            k_c = min(max(k, 0), slot_times.size - 1)
            return float(slot_times[k_c])
        return anchor + k * slot_sec

    t_k = _time(idx)
    local = abs(_time(idx + 1) - _time(idx - 1)) / 2.0 if idx >= 1 else slot_sec
    local = local if local > 1e-6 else slot_sec
    if abs(t - t_k) <= tolerance * local:
        return idx, False
    return (idx - 1 if t < t_k else idx + 1), True


def detect_legato_articulations(optimized_slots: list[list[dict[str, Any]]]) -> None:
    """Tag rapid weak same-string transitions as hammer-on or pull-off."""
    last_on_string: dict[int, dict[str, Any]] = {}
    for slot_notes in optimized_slots:
        for n in slot_notes:
            s = n.get("string")
            if s is None:
                continue
            prev = last_on_string.get(s)
            if prev is not None and not n.get("articulation"):
                dt = float(n.get("start", 0.0)) - float(prev.get("start", 0.0))
                dp = int(n["written_midi"]) - int(prev["written_midi"])
                if 0.04 <= dt <= 0.17 and 1 <= abs(dp) <= 3 and float(n["amplitude"]) < float(prev["amplitude"]) * 0.78:
                    n["articulation"] = "hammer_on" if dp > 0 else "pull_off"
            last_on_string[s] = n


def detect_parallel_slides(optimized_slots: list[list[dict[str, Any]]], max_gap_slots: int = 6) -> int:
    """Tag chord-shape slides: a chord whose shape reappears 1-2 frets higher/lower on the same strings
    within ~a beat (e.g. sliding into Em7 from the D#m7 shape a fret below).

    The approach chord stays (it is real audio), but its notes are tagged ``slide_approach`` and the
    destination notes get ``articulation="slide"`` so the score draws slide lines instead of presenting
    an unexplained out-of-key chord. Returns the number of slide pairs tagged.
    """
    tagged = 0
    onset_idx = [i for i, sl in enumerate(optimized_slots) if len(sl) >= 2]
    for a, b in zip(onset_idx[:-1], onset_idx[1:]):
        if b - a > max_gap_slots:
            continue
        # Only consecutive onsets: nothing may sound between the two chords.
        if any(optimized_slots[k] for k in range(a + 1, b)):
            continue
        src, dst = optimized_slots[a], optimized_slots[b]
        by_string = {n.get("string"): n for n in dst if n.get("string") is not None}
        pairs = []
        shifts = set()
        for x in src:
            y = by_string.get(x.get("string"))
            if y is None or x.get("fret") is None or y.get("fret") is None:
                continue
            df = int(y["fret"]) - int(x["fret"])
            if 1 <= abs(df) <= 2 and int(y["written_midi"]) - int(x["written_midi"]) == df:
                pairs.append((x, y))
                shifts.add(df)
        if len(pairs) >= 2 and len(shifts) == 1 and len(pairs) >= 0.67 * len(src):
            for x, y in pairs:
                x["slide_approach"] = True
                if not y.get("articulation"):
                    y["articulation"] = "slide"
            tagged += 1
    # An identical chord re-struck right before a tagged approach chord (e.g. a 16th anticipation) is part
    # of the same approach gesture.
    for a, b in zip(reversed(onset_idx[:-1]), reversed(onset_idx[1:])):
        if b - a > 2:
            continue
        src, dst = optimized_slots[a], optimized_slots[b]
        if not any(n.get("slide_approach") for n in dst):
            continue
        dst_pitches = {int(n["written_midi"]) for n in dst if n.get("slide_approach")}
        if dst_pitches and {int(n["written_midi"]) for n in src} <= {int(n["written_midi"]) for n in dst}:
            for n in src:
                if int(n["written_midi"]) in dst_pitches:
                    n["slide_approach"] = True
    return tagged


def compute_cqt_confidences(
    notes: list[dict[str, Any]],
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Attach per-note CQT onset-energy confidence (0..1) and return (cqt_mag, frame_times)."""
    if len(y) == 0:
        return np.zeros((84, 1)), np.zeros(1)
    fmin = float(librosa.midi_to_hz(24))  # C1
    cqt = np.abs(librosa.cqt(y=y, sr=sr, hop_length=hop_length, fmin=fmin, n_bins=84, bins_per_octave=12))
    frame_times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop_length)
    global_p95 = float(np.percentile(cqt, 95)) + 1e-8

    for n in notes:
        midi_bin = int(n["sounding_midi"]) - 24
        if not (0 <= midi_bin < cqt.shape[0]):
            n["cqt_confidence"] = round(float(n["amplitude"]), 3)
            n["low_confidence"] = n["amplitude"] < 0.42
            continue
        t0 = max(0.0, float(n["start"]) - 0.03)
        t1 = min(float(frame_times[-1]), float(n["start"]) + min(0.18, max(0.06, float(n["duration"]))))
        f0 = int(np.searchsorted(frame_times, t0))
        f1 = max(f0 + 1, int(np.searchsorted(frame_times, t1)))
        f1 = min(f1, cqt.shape[1])
        win = cqt[midi_bin, f0:f1]
        energy = float(np.max(win)) if win.size else 0.0
        local_med = float(np.median(cqt[:, f0:f1])) + 1e-8 if f1 > f0 else 1e-8
        snr_score = min(1.0, (energy / local_med) / 6.0)
        abs_score = min(1.0, energy / (global_p95 * 1.25))
        conf = round(0.45 * float(n["amplitude"]) + 0.35 * snr_score + 0.20 * abs_score, 3)
        n["cqt_confidence"] = conf
        n["low_confidence"] = conf < 0.38

    return cqt, frame_times


def _pitch_attack_ratio(
    cqt: np.ndarray,
    frame_times: np.ndarray,
    sounding_midi: int,
    t_onset: float,
    cqt_base_midi: int = 24,
) -> float:
    """Measure pitch-specific CQT attack jump (post-onset max / pre-onset median) around t_onset."""
    midi_bin = int(sounding_midi) - cqt_base_midi
    if cqt.size == 0 or not (0 <= midi_bin < cqt.shape[0]) or len(frame_times) < 4:
        return 2.0
    pre0 = int(np.searchsorted(frame_times, max(0.0, t_onset - 0.065)))
    mid = int(np.searchsorted(frame_times, t_onset))
    post1 = min(cqt.shape[1], max(mid + 1, int(np.searchsorted(frame_times, t_onset + 0.065))))
    if mid <= pre0 or post1 <= mid:
        return 2.0
    pre_val = float(np.median(cqt[midi_bin, pre0:mid])) + 1e-8
    post_val = float(np.max(cqt[midi_bin, mid:post1]))
    return post_val / pre_val


def merge_sustain_retriggers(
    notes: list[dict[str, Any]],
    cqt: np.ndarray,
    frame_times: np.ndarray,
    max_gap_sec: float = 0.085,
    attack_ratio_thresh: float = 1.42,
) -> tuple[list[dict[str, Any]], int]:
    """Merge false same-pitch sustain re-triggers (frame probability dips) lacking a real pluck attack."""
    if len(notes) < 2:
        return list(notes), 0

    by_pitch: dict[int, list[dict[str, Any]]] = {}
    for n in sorted(notes, key=lambda x: (float(x["start"]), -float(x["amplitude"]))):
        by_pitch.setdefault(int(n["sounding_midi"]), []).append(dict(n))

    merged_all: list[dict[str, Any]] = []
    merged_count = 0
    for _midi, seq in by_pitch.items():
        out: list[dict[str, Any]] = []
        for cur in seq:
            if not out:
                out.append(cur)
                continue
            prev = out[-1]
            gap = float(cur["start"]) - float(prev["end"])
            if gap <= max_gap_sec:
                atk = _pitch_attack_ratio(cqt, frame_times, int(cur["sounding_midi"]), float(cur["start"]))
                # Merge if decaying tail (no sharp pitch-bin re-attack) and not dramatically louder
                if atk < attack_ratio_thresh and float(cur["amplitude"]) <= float(prev["amplitude"]) * 1.18:
                    new_end = max(float(prev["end"]), float(cur["end"]))
                    prev["end"] = round(new_end, 4)
                    prev["duration"] = round(new_end - float(prev["start"]), 4)
                    prev["amplitude"] = round(max(float(prev["amplitude"]), float(cur["amplitude"])), 4)
                    if "cqt_confidence" in cur and "cqt_confidence" in prev:
                        prev["cqt_confidence"] = round(max(float(prev["cqt_confidence"]), float(cur["cqt_confidence"])), 3)
                    merged_count += 1
                    continue
            out.append(cur)
        merged_all.extend(out)

    merged_all.sort(key=lambda x: (float(x["start"]), -int(x["sounding_midi"])))
    return merged_all, merged_count


def prune_slide_tail_glitches(
    notes: list[dict[str, Any]],
    y: np.ndarray,
    sr: int,
    diatonic_pcs: set[int] | None = None,
    max_tail_dur: float = 0.145,
) -> tuple[list[dict[str, Any]], int]:
    """Suppress short out-of-key semitone slide/bend tail artifacts right after a stronger diatonic note.

    Uses broadband onset strength (rather than single-bin CQT jump) to distinguish a fresh pick attack
    from a continuous pitch-bend/release drift into an adjacent semitone.
    """
    if len(notes) < 2 or not diatonic_pcs:
        return list(notes), 0

    hop = 512
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop) if len(y) > hop * 4 else np.ones(10)
    oenv_times = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=hop)

    def _onset_peak(t_sec: float) -> float:
        i0 = int(np.searchsorted(oenv_times, max(0.0, t_sec - 0.035)))
        i1 = min(len(oenv), max(i0 + 1, int(np.searchsorted(oenv_times, t_sec + 0.035))))
        return float(np.max(oenv[i0:i1])) if i1 > i0 else 0.0

    ordered = sorted((dict(n) for n in notes), key=lambda x: (float(x["start"]), -float(x["amplitude"])))
    drop_indices: set[int] = set()
    for i, b in enumerate(ordered):
        if float(b["duration"]) > max_tail_dur:
            continue
        if (int(b["written_midi"]) % 12) in diatonic_pcs:
            continue
        # Look backwards for a stronger diatonic parent note 1 semitone away ending right as b starts
        for j in range(i - 1, -1, -1):
            if j in drop_indices:
                continue
            a = ordered[j]
            if float(b["start"]) - float(a["end"]) > 0.045:
                continue
            if float(a["start"]) > float(b["start"]):
                continue
            if abs(int(b["written_midi"]) - int(a["written_midi"])) != 1:
                continue
            if (int(a["written_midi"]) % 12) not in diatonic_pcs:
                continue
            if float(a["duration"]) < float(b["duration"]) * 1.4:
                continue
            gap = float(b["start"]) - float(a["end"])
            if -0.04 <= gap <= 0.045:
                oa = _onset_peak(float(a["start"]))
                ob = _onset_peak(float(b["start"]))
                # Suppress if b lacks a strong independent pluck transient vs a
                if oa <= 1e-6 or ob < oa * 0.65:
                    drop_indices.add(i)
                    if not a.get("articulation"):
                        a["articulation"] = "slide_or_bend"
                    break

    kept = [n for idx, n in enumerate(ordered) if idx not in drop_indices]
    return kept, len(drop_indices)


def prune_slot_semitone_bleed(
    slot_events: list[dict[str, Any]],
    diatonic_pcs: set[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Resolve simultaneous minor-2nd bleed on fretted guitar slots by dropping the clearly weaker artifact."""
    if len(slot_events) < 2:
        return slot_events, 0

    notes = sorted(slot_events, key=lambda x: int(x["written_midi"]))

    def _note_strength(n: dict[str, Any]) -> float:
        amp = float(n.get("amplitude", 0.5))
        conf = float(n.get("cqt_confidence", amp))
        dia = 1.18 if (diatonic_pcs is None or (int(n["written_midi"]) % 12) in diatonic_pcs) else 0.85
        return amp * max(0.25, conf) * dia

    dropped: set[int] = set()
    for i in range(len(notes) - 1):
        if i in dropped:
            continue
        a, b = notes[i], notes[i + 1]
        if int(b["written_midi"]) - int(a["written_midi"]) == 1:
            sa, sb = _note_strength(a), _note_strength(b)
            if sa < sb * 0.82:
                dropped.add(i)
            elif sb < sa * 0.82:
                dropped.add(i + 1)

    kept = [n for idx, n in enumerate(notes) if idx not in dropped]
    return kept, len(dropped)


def deduplicate_slot_notes(
    events: list[dict[str, Any]],
    *,
    is_monophonic: bool = False,
    is_fretted_layout: bool = False,
    diatonic_pcs: set[int] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate notes that quantize into the same rhythmic slot.

    For monophonic backends (voice, whistle, flute, fiddle, sax, etc.), enforce single-note
    dominance per slot so brief pitch scoops/ornaments never stack into simultaneous chords
    or semitone crunches.
    """
    by_pitch: dict[int, dict[str, Any]] = {}
    for ev in events:
        wp = int(ev["written_midi"])
        prev = by_pitch.get(wp)
        if prev is None or float(ev.get("amplitude", 0.0)) > float(prev.get("amplitude", 0.0)):
            by_pitch[wp] = ev
    slot_list = sorted(by_pitch.values(), key=lambda x: int(x["written_midi"]))
    if not slot_list:
        return [], 0

    if is_monophonic and len(slot_list) >= 2:
        best = max(
            slot_list,
            key=lambda n: (
                int(n.get("dur_slots", 1)),
                float(n.get("duration", 0.0)),
                float(n.get("cqt_confidence", n.get("amplitude", 0.0))),
                float(n.get("amplitude", 0.0)),
            ),
        )
        return [best], 0

    semitone_pruned = 0
    if is_fretted_layout and len(slot_list) >= 2:
        slot_list, semitone_pruned = prune_slot_semitone_bleed(slot_list, diatonic_pcs=diatonic_pcs)
    return slot_list, semitone_pruned


def refret_quantized_measures(
    quant_payload: dict[str, Any],
    manifest: dict[str, Any],
    *,
    open_strings: list[int],
    max_fret: int,
    capo: int,
    meter_num: int,
    meter_den: int,
    subdivision: int,
    fingering_model: str = "auto",
    fingering_weight: float = 0.6,
) -> tuple[dict[str, Any], bool]:
    """Re-solve guitar/bass frets on existing quantized_measures.json without re-running audio extraction."""
    measures = quant_payload.get("measures", [])
    flat_slots: list[list[dict[str, Any]]] = []
    slot_times: list[float] = []
    for m in measures:
        for sl in m.get("slots", []):
            notes_copy: list[dict[str, Any]] = []
            for n in sl.get("notes", []):
                ev = dict(n)
                if "start" not in ev and "start_sec" in ev:
                    ev["start"] = float(ev["start_sec"])
                if "start" not in ev:
                    ev["start"] = float(sl.get("time_sec", 0.0))
                if "duration" not in ev:
                    ev["duration"] = 0.25
                notes_copy.append(ev)
            flat_slots.append(notes_copy)
            slot_times.append(float(sl.get("time_sec", m.get("start_sec", 0.0))))

    priors = video_position_priors(
        (manifest.get("video_positions") or {}).get("observations", []),
        len(flat_slots),
        lambda g: slot_times[min(max(g, 0), len(slot_times) - 1)] if slot_times else 0.0,
    )
    fingering_dists = None
    if fingering_model == "on" or (fingering_model == "auto" and tuning_is_trusted(list(open_strings))):
        fingering_dists = fingering_logprobs(
            flat_slots, list(open_strings), capo, beat_group_slots(meter_num, meter_den, subdivision)
        )
    fingering_model_used = fingering_dists is not None

    optimized_slots, _ = assign_guitar_frets_viterbi(
        flat_slots,
        open_strings,
        max_fret=max_fret,
        max_span=5,
        position_priors=priors,
        fingering_dists=fingering_dists,
        fingering_weight=float(fingering_weight),
    )
    detect_legato_articulations(optimized_slots)
    detect_parallel_slides(optimized_slots)

    idx = 0
    new_measures: list[dict[str, Any]] = []
    for m in measures:
        new_m = dict(m)
        new_slots: list[dict[str, Any]] = []
        for sl in m.get("slots", []):
            new_sl = dict(sl)
            opt_notes = optimized_slots[idx] if idx < len(optimized_slots) else []
            orig_notes = sl.get("notes", [])
            updated_notes: list[dict[str, Any]] = []
            for orig_n, opt_n in zip(orig_notes, opt_notes):
                un = dict(orig_n)
                un["string"] = opt_n.get("string")
                un["fret"] = opt_n.get("fret")
                un["articulation"] = opt_n.get("articulation")
                un["slide_approach"] = bool(opt_n.get("slide_approach", False))
                updated_notes.append(un)
            new_sl["notes"] = updated_notes
            new_slots.append(new_sl)
            idx += 1
        new_m["slots"] = new_slots
        new_measures.append(new_m)

    new_analysis = dict(quant_payload.get("analysis", {}))
    new_analysis["max_fret"] = max_fret
    new_analysis["capo"] = capo
    new_analysis["fingering_model"] = FINGERING_MODEL_ID if fingering_model_used else None
    return {"analysis": new_analysis, "measures": new_measures}, fingering_model_used


def detect_pause_gaps(
    notes: list[dict[str, Any]],
    min_gap_sec: float = 0.70,
) -> list[dict[str, float]]:
    """Detect interior pauses / silence gaps between contiguous note clusters (e.g., multi-take breaks)."""
    if len(notes) < 2:
        return []
    ordered = sorted(notes, key=lambda n: float(n["start"]))
    gaps: list[dict[str, float]] = []
    running_end = float(ordered[0]["end"])
    for n in ordered[1:]:
        st = float(n["start"])
        if st - running_end >= min_gap_sec:
            gaps.append(
                {
                    "start_sec": round(running_end, 3),
                    "end_sec": round(st, 3),
                    "duration_sec": round(st - running_end, 3),
                }
            )
        running_end = max(running_end, float(n["end"]))
    return gaps


def recommend_best_take(
    notes: list[dict[str, Any]],
    pause_gaps: list[dict[str, float]],
    duration_sec: float,
    beat_times: list[float] | None = None,
) -> dict[str, Any] | None:
    """When interior pause gaps split a recording into multiple takes, rank contiguous takes by steadiness.

    A note-free stretch is only a take boundary when the pulse actually breaks there. If a beat
    tracker keeps a steady beat straight through the gap (held chord, rest, or a missed quiet
    passage), it is a musical rest and must not be used to discard the surrounding performance.
    """
    long_gaps = [g for g in pause_gaps if float(g["duration_sec"]) >= 0.90]
    if beat_times is not None and len(beat_times) >= 6:
        bt = np.array(sorted(beat_times), dtype=float)
        med = float(np.median(np.diff(bt)))
        kept_gaps = []
        for g in long_gaps:
            g0, g1 = float(g["start_sec"]), float(g["end_sec"])
            inside = bt[(bt >= g0 - med) & (bt <= g1 + med)]
            iois = np.diff(inside) if inside.size >= 2 else np.array([g1 - g0 + 2 * med])
            pulse_continuous = inside.size >= 2 and float(np.max(iois)) <= 1.6 * med and inside[0] <= g0 and inside[-1] >= g1
            if not pulse_continuous:
                kept_gaps.append(g)
        long_gaps = kept_gaps
    if not long_gaps or not notes:
        return None

    ordered = sorted(notes, key=lambda n: float(n["start"]))
    boundaries = [0.0]
    for g in long_gaps:
        boundaries.append(float(g["start_sec"]))
        boundaries.append(float(g["end_sec"]))
    boundaries.append(duration_sec)

    takes: list[dict[str, Any]] = []
    for i in range(0, len(boundaries), 2):
        t0, t1 = boundaries[i], boundaries[i + 1]
        seg_notes = [n for n in ordered if t0 - 0.05 <= float(n["start"]) <= t1 + 0.05]
        if len(seg_notes) < 12 or (t1 - t0) < 5.0:
            continue
        actual_start = max(0.0, float(seg_notes[0]["start"]) - 0.15)
        # Trim isolated leading hand-settle / breath notes (> 0.25s before the real rhythmic groove starts)
        if i > 0 and len(seg_notes) >= 6:
            for k in range(min(3, len(seg_notes) - 2)):
                if float(seg_notes[k + 1]["start"]) - float(seg_notes[k]["start"]) >= 0.28:
                    actual_start = max(0.0, float(seg_notes[k + 1]["start"]) - 0.08)
                    seg_notes = seg_notes[k + 1 :]
                    break
        actual_end = min(duration_sec, max(float(n["end"]) for n in seg_notes) + 0.25)
        # Measure rhythmic steadiness via clustered IOI dispersion & micro-hesitation count
        starts = sorted(float(n["start"]) for n in seg_notes if float(n.get("amplitude", 0.5)) >= 0.35)
        clust: list[float] = []
        for s in starts:
            if not clust or (s - clust[-1]) > 0.045:
                clust.append(s)
        iois = np.diff(clust) if len(clust) > 2 else np.array([0.25])
        micro_hesitations = int(np.sum(iois > 0.55))
        valid_iois = iois[(iois >= 0.09) & (iois <= 0.45)]
        # Estimate best local eighth-note step residual std for this take
        if len(valid_iois) >= 4:
            step = float(np.median(valid_iois))
            arr_c = np.array(clust)
            best_std = 999.0
            for ph in np.linspace(0.0, step, 16, endpoint=False):
                res = ((arr_c - ph + 0.5 * step) % step) - 0.5 * step
                std_ms = float(np.std(res) * 1000.0)
                if std_ms < best_std:
                    best_std = std_ms
        else:
            best_std = 60.0
        # Lower score is cleaner: penalize jitter and interior hesitations, slightly reward healthy density
        density = len(clust) / max(1.0, actual_end - actual_start)
        penalty = best_std + 6.0 * micro_hesitations - min(8.0, density * 1.2)
        takes.append(
            {
                "take_index": len(takes) + 1,
                "start_sec": round(actual_start, 2),
                "end_sec": round(actual_end, 2),
                "duration_sec": round(actual_end - actual_start, 2),
                "note_count": len(seg_notes),
                "micro_hesitations": micro_hesitations,
                "timing_std_ms": round(best_std, 1),
                "cleanliness_rank_score": round(penalty, 2),
            }
        )

    if len(takes) < 2:
        return None
    best = min(takes, key=lambda x: float(x["cleanliness_rank_score"]))
    return {"takes": takes, "best_take": best}


def detect_key_mismatch(
    written_pc: Counter[str],
    configured_key: str,
) -> dict[str, Any] | None:
    """Check if another diatonic key signature covers significantly more notes than configured_key."""
    total = sum(written_pc.values())
    if total < 20 or not configured_key:
        return None
    try:
        cfg_pcs = diatonic_pitch_classes(configured_key)
    except ValueError:
        return None

    pc_counts = {NOTE_NAMES_SHARP.index(k): int(v) for k, v in written_pc.items() if k in NOTE_NAMES_SHARP}
    cfg_hits = sum(v for pc, v in pc_counts.items() if pc in cfg_pcs)
    cfg_cov = cfg_hits / total

    best_key: str | None = None
    best_hits = cfg_hits
    for maj_key in ("C", "G", "D", "A", "E", "B", "F#", "F", "Bb", "Eb", "Ab", "Db"):
        pcs = diatonic_pitch_classes(maj_key)
        hits = sum(v for pc, v in pc_counts.items() if pc in pcs)
        if hits > best_hits:
            best_hits = hits
            best_key = maj_key

    if best_key is None:
        return None
    best_cov = best_hits / total
    if (best_hits - cfg_hits) >= 4 and (best_cov - cfg_cov) >= 0.035:
        rel_minor_map = {
            "C": "Am", "G": "Em", "D": "Bm", "A": "F#m", "E": "C#m", "B": "G#m",
            "F#": "D#m", "F": "Dm", "Bb": "Gm", "Eb": "Cm", "Ab": "Fm", "Db": "Bbm",
        }
        best_pcs = diatonic_pitch_classes(best_key)
        gained = [NOTE_NAMES_SHARP[p] for p in sorted(best_pcs - cfg_pcs)]
        lost = [NOTE_NAMES_SHARP[p] for p in sorted(cfg_pcs - best_pcs)]
        return {
            "configured_key": configured_key,
            "configured_coverage": round(cfg_cov, 3),
            "suggested_key": best_key,
            "suggested_relative_minor": rel_minor_map.get(best_key, ""),
            "suggested_coverage": round(best_cov, 3),
            "gained_pitch_classes": {p: written_pc.get(p, 0) for p in gained},
            "lost_pitch_classes": {p: written_pc.get(p, 0) for p in lost},
        }
    return None


def run_dual_band_bass_pass(
    y: np.ndarray,
    sr: int,
    existing_notes: list[dict[str, Any]],
    min_sounding_midi: int,
    max_bass_midi: int,
    capo: int,
    cqt: np.ndarray,
    frame_times: np.ndarray,
) -> list[dict[str, Any]]:
    """Run a zero-phase low-pass Basic Pitch pass to recover quiet acoustic bass fundamentals."""
    if len(y) < sr // 2:
        return []
    cutoff_hz = min(380.0, float(librosa.midi_to_hz(max_bass_midi + 2)))
    sos = butter(4, cutoff_hz / (0.5 * sr), btype="lowpass", output="sos")
    y_lp = sosfiltfilt(sos, y).astype(np.float32)

    min_freq = float(librosa.midi_to_hz(max(21, min_sounding_midi - 1)))
    max_freq = float(librosa.midi_to_hz(max_bass_midi + 1))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        sf.write(str(tmp_wav), y_lp, sr)
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, bass_events = predict(
                str(tmp_wav),
                model_or_model_path=ICASSP_2022_MODEL_PATH,
                onset_threshold=0.34,
                frame_threshold=0.28,
                minimum_note_length=85.0,
                minimum_frequency=min_freq,
                maximum_frequency=max_freq,
                melodia_trick=True,
            )
    finally:
        tmp_wav.unlink(missing_ok=True)

    # Confirm candidates against full-band CQT energy & ensure not duplicating existing notes
    bass_p90 = float(np.percentile(cqt[max(0, min_sounding_midi - 24) : max(1, max_bass_midi - 23)], 90)) + 1e-8
    recovered: list[dict[str, Any]] = []
    for start_t, end_t, pitch_midi, amplitude, bends in bass_events:
        p_int = int(round(pitch_midi))
        if p_int < min_sounding_midi or p_int > max_bass_midi:
            continue
        if amplitude < 0.35:
            continue
        # Check if already present in main pass (within +/- 110ms at same pitch or +/-12 sub-octave ghost)
        dup = False
        for ex in existing_notes:
            if abs(ex["start"] - float(start_t)) <= 0.11 and ex["sounding_midi"] == p_int:
                dup = True
                break
        if dup:
            continue

        # Verify acoustic fundamental energy in CQT (must be strong vs neighboring semitones & bass p90)
        midi_bin = p_int - 24
        if not (1 <= midi_bin < cqt.shape[0] - 1):
            continue
        f0 = int(np.searchsorted(frame_times, max(0.0, float(start_t) - 0.02)))
        f1 = min(cqt.shape[1], max(f0 + 1, int(np.searchsorted(frame_times, float(start_t) + 0.16))))
        energy = float(np.max(cqt[midi_bin, f0:f1])) if f1 > f0 else 0.0
        nbr = max(
            float(np.max(cqt[midi_bin - 1, f0:f1])) if f1 > f0 else 0.0,
            float(np.max(cqt[midi_bin + 1, f0:f1])) if f1 > f0 else 0.0,
        )
        # Require clear local pitch peak AND appreciable absolute bass energy
        if energy < bass_p90 * 0.45 or energy < nbr * 1.15:
            continue

        w_midi = p_int - capo
        note_obj: dict[str, Any] = {
            "start": round(float(start_t), 4),
            "end": round(float(end_t), 4),
            "duration": round(float(end_t - start_t), 4),
            "sounding_midi": p_int,
            "sounding_name": midi_to_name(p_int),
            "written_midi": w_midi,
            "written_name": midi_to_name(w_midi),
            "amplitude": round(float(amplitude), 4),
            "source_pass": "bass_dual_band",
        }
        if bends is not None and len(bends) >= 2 and (max(bends) - min(bends)) >= 3:
            note_obj["articulation"] = "slide_or_bend"
        recovered.append(note_obj)

    return recovered


def track_beats_neural(y: np.ndarray, sr: int) -> dict[str, list[float]] | None:
    """Run the optional ``beat_this`` (CPJKU, ISMIR 2024) beat + downbeat tracker.

    Unlike librosa's constant-tempo DP tracker, it follows rubato and tempo changes between
    sections/restarts. Returns ``{"beats", "downbeats"}`` in seconds, or ``None`` when the
    package (``uv pip install beat-this``) or its checkpoint is unavailable.
    """
    try:
        import torch  # noqa: F401
        from beat_this.inference import Audio2Beats
    except Exception:
        return None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            tracker = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
            beats, downbeats = tracker(np.asarray(y, dtype=np.float32), sr)
    except Exception:
        return None
    return {"beats": [float(b) for b in beats], "downbeats": [float(d) for d in downbeats]}


def clean_beat_sequence(beats: list[float]) -> list[float]:
    """Drop spurious near-duplicate beats and fill dropped beats by interpolation."""
    if len(beats) < 4:
        return list(beats)
    arr = sorted(float(b) for b in beats)
    med = float(np.median(np.diff(arr)))
    if med <= 0:
        return arr
    kept = [arr[0]]
    for b in arr[1:]:
        if b - kept[-1] >= 0.6 * med:
            kept.append(b)
    out = [kept[0]]
    for b in kept[1:]:
        gap = b - out[-1]
        n_missing = int(round(gap / med)) - 1
        if n_missing >= 1 and gap >= 1.55 * med:
            start = out[-1]
            out.extend(start + gap * k / (n_missing + 1) for k in range(1, n_missing + 1))
        out.append(b)
    return out


def downbeat_evidence(
    beats: list[float],
    notes: list[dict[str, Any]],
    neural_downbeats: list[float] | None = None,
    bass_ceiling_midi: int = 52,
) -> list[float]:
    """Per-beat downbeat evidence: bass-register chord roots landing on the beat + neural downbeat votes."""
    arr = np.array(beats, dtype=float)
    ev = [0.0] * len(beats)
    if arr.size < 2:
        return ev
    med = float(np.median(np.diff(arr)))
    ordered = sorted(notes, key=lambda n: float(n["start"]))
    clusters: list[list[dict[str, Any]]] = []
    for n in ordered:
        if clusters and float(n["start"]) - float(clusters[-1][0]["start"]) <= 0.06:
            clusters[-1].append(n)
        else:
            clusters.append([n])
    for cl in clusters:
        low = min(cl, key=lambda n: int(n.get("written_midi", n.get("sounding_midi", 127))))
        midi = int(low.get("written_midi", low.get("sounding_midi", 127)))
        if midi > bass_ceiling_midi:
            continue
        t = float(low["start"])
        i = int(np.argmin(np.abs(arr - t)))
        if abs(arr[i] - t) / max(med, 1e-3) > 0.25:
            continue
        ev[i] += float(low.get("amplitude", 0.5)) * (1.0 + 0.5 * min(1.0, float(low.get("duration", 0.2)) / med))
    for d in neural_downbeats or []:
        i = int(np.argmin(np.abs(arr - d)))
        if abs(arr[i] - d) <= 0.08:
            ev[i] += 0.35
    return ev


def align_downbeats_dp(
    beats: list[float],
    evidence: list[float],
    beats_per_bar: int,
    irregular_penalty: float = 1.3,
) -> tuple[list[int], list[int]]:
    """Choose downbeat beat indices by DP, preferring regular bars but allowing ±1-beat bars.

    Human performers often stretch a bar by a beat (a held chord, a breath before a new phrase).
    A fixed-phase grid then shifts every later chord off beat 1. This DP lets a bar absorb one
    extra/missing beat when the harmonic-root evidence clearly demands it. Returns
    ``(downbeat_indices, bar_lengths_in_beats)``.
    """
    n = len(beats)
    if beats_per_bar <= 1 or n < beats_per_bar * 2:
        return list(range(0, n, max(1, beats_per_bar))), []
    lengths = sorted({beats_per_bar, max(2, beats_per_bar - 1), beats_per_bar + 1})
    neg = -1e9
    best = [neg] * n
    back = [-1] * n
    for j in range(min(beats_per_bar, n)):
        best[j] = evidence[j]
    for j in range(n):
        for L in lengths:
            i = j - L
            if i < 0 or best[i] <= neg / 2:
                continue
            pen = 0.0 if L == beats_per_bar else irregular_penalty
            cand = best[i] + evidence[j] - pen
            if cand > best[j]:
                best[j] = cand
                back[j] = i
    end_candidates = range(max(0, n - beats_per_bar - 1), n)
    j = max(end_candidates, key=lambda k: best[k])
    path = [j]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    path.reverse()
    return path, [b - a for a, b in zip(path[:-1], path[1:])]


def regularize_bar_beats(
    beats: list[float],
    downbeats: list[int],
    beats_per_bar: int,
    onsets: list[float],
) -> list[float]:
    """Return a beat list where every bar between chosen downbeats has exactly ``beats_per_bar`` beats.

    Long bars drop the interior beat with the fewest nearby onsets (the extra time becomes rubato on
    the surrounding beat); short bars split their longest beat interval.
    """
    arr_on = np.array(sorted(onsets), dtype=float)
    out: list[float] = list(beats[: downbeats[0]]) if downbeats else list(beats)
    for a, b in zip(downbeats[:-1], downbeats[1:]):
        bar = list(beats[a:b])
        while len(bar) > beats_per_bar:
            med = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
            counts = []
            for k in range(1, len(bar)):
                near = int(np.sum(np.abs(arr_on - bar[k]) <= 0.2 * med)) if arr_on.size else 0
                counts.append((near, k))
            _, k_drop = min(counts)
            bar.pop(k_drop)
        while len(bar) < beats_per_bar:
            nxt = beats[b] if b < len(beats) else bar[-1] + (bar[-1] - bar[-2] if len(bar) > 1 else 0.5)
            ext = bar + [nxt]
            gaps = [(ext[k + 1] - ext[k], k) for k in range(len(bar))]
            _, k_split = max(gaps)
            bar.insert(k_split + 1, 0.5 * (ext[k_split] + ext[k_split + 1]))
        out.extend(bar)
    if downbeats:
        out.extend(beats[downbeats[-1] :])
    return out


def build_neural_beat_grid(
    neural: dict[str, list[float]],
    notes: list[dict[str, Any]],
    meter_num: int,
    meter_den: int,
    subdivision: int,
    duration_sec: float,
) -> dict[str, Any] | None:
    """Build a downbeat-aligned elastic slot grid from neural beats (one slot list, slot 0 = a downbeat)."""
    compound = meter_den == 8 and meter_num % 3 == 0
    beats_per_bar = meter_num // 3 if compound else max(1, int(round(meter_num * 4 / meter_den)))
    slots_per_beat = beat_group_slots(meter_num, meter_den, subdivision)
    if slots_per_beat * beats_per_bar != slots_per_measure(meter_num, meter_den, subdivision):
        return None
    beats = clean_beat_sequence(neural.get("beats", []))
    if len(beats) < 2 * beats_per_bar + 2:
        return None
    med = float(np.median(np.diff(beats)))
    beat_bpm = 60.0 / med
    if not 40.0 <= beat_bpm <= 220.0:
        return None
    first_onset = min((float(n["start"]) for n in notes), default=beats[0])
    head = list(beats)
    # Extend backwards with the local beat period until we cover the first onset.
    local = float(np.median(np.diff(head[: min(len(head), 6)])))
    while head[0] > first_onset - 0.3 * local and head[0] - local > -0.5 * local:
        head.insert(0, head[0] - local)
    evidence = downbeat_evidence(head, notes, neural.get("downbeats"))
    downbeats, bar_lengths = align_downbeats_dp(head, evidence, beats_per_bar)
    onsets = [float(n["start"]) for n in notes]
    head = regularize_bar_beats(head, downbeats, beats_per_bar, onsets)[downbeats[0] :]
    if head and first_onset < head[0] - 0.3 * local:
        # first note clearly precedes the first downbeat: prepend one full (pickup-padded) bar
        head = [head[0] - local * (k + 1) for k in range(beats_per_bar)][::-1] + head
    tail_local = float(np.median(np.diff(head[-6:])))
    while head[-1] < duration_sec + tail_local:
        head.append(head[-1] + tail_local)
    slot_times: list[float] = []
    for b0, b1 in zip(head[:-1], head[1:]):
        for k in range(slots_per_beat):
            slot_times.append(b0 + (b1 - b0) * k / slots_per_beat)
    return {
        "slot_times": slot_times,
        "anchor_t": float(head[0]),
        "beat_sec": med,
        "beats_per_bar": beats_per_bar,
        "irregular_bars": [
            {"bar_index": i, "performed_beats": L} for i, L in enumerate(bar_lengths) if L != beats_per_bar
        ],
    }


def estimate_harmonic_cycle(
    y: np.ndarray,
    sr: int,
    min_lag_sec: float = 3.0,
    max_lag_sec: float = 20.0,
) -> dict[str, float] | None:
    """Find the dominant harmonic repetition period (e.g. a 4-bar chord cycle) via chroma autocorrelation.

    Returns ``{"cycle_sec", "strength_z"}`` where ``strength_z`` is the peak height in standard
    deviations above the median autocorrelation across candidate lags, or ``None`` when the clip is too
    short to observe at least ~2 repetitions.
    """
    from scipy.signal import find_peaks

    duration = float(len(y) / sr) if sr > 0 else 0.0
    hi_sec = min(max_lag_sec, duration / 2.2)
    if hi_sec <= min_lag_sec + 1.0:
        return None
    hop = 512
    fps = sr / hop
    try:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    except Exception:
        return None
    chroma = librosa.util.normalize(chroma, axis=0)
    lags = np.arange(int(min_lag_sec * fps), int(hi_sec * fps))
    if lags.size < 8 or chroma.shape[1] <= int(lags[-1]) + 4:
        return None
    ac = np.array([float(np.mean(np.sum(chroma[:, :-lag] * chroma[:, lag:], axis=0))) for lag in lags])
    peaks, _ = find_peaks(ac, distance=max(1, int(fps * 0.3)))
    if peaks.size == 0:
        return None
    best = int(peaks[np.argmax(ac[peaks])])
    z = (ac[best] - float(np.median(ac))) / (float(np.std(ac)) + 1e-9)
    return {"cycle_sec": round(float(lags[best] / fps), 3), "strength_z": round(float(z), 2)}


def reconcile_step_with_cycle(
    eighth_sec: float,
    cycle_sec: float,
    bar_eighths: float,
    tolerance: float = 0.06,
    max_ratio: float = 1.33,
) -> float | None:
    """Return a corrected eighth-note step when the harmonic cycle is not a power-of-two number of bars.

    A strongly repeating chord cycle in steady music spans 1, 2, 4 or 8 bars. If the onset-fitted
    tempo implies e.g. 4.4 bars per cycle, the grid has locked onto a swing/triplet artifact pulse and
    every downstream bar line drifts against the harmony. Returns ``None`` when the step is consistent.
    """
    if eighth_sec <= 0 or cycle_sec <= 0 or bar_eighths <= 0:
        return None
    bars = cycle_sec / (bar_eighths * eighth_sec)
    counts = (1, 2, 4, 8, 16)
    if min(abs(bars - c) / c for c in counts) <= tolerance:
        return None
    cands = [cycle_sec / (bar_eighths * c) for c in counts]
    cands = [s for s in cands if 1.0 / max_ratio <= s / eighth_sec <= max_ratio]
    if not cands:
        return None
    return float(min(cands, key=lambda s: abs(np.log(s / eighth_sec))))


def estimate_rhythm_grid(
    notes: list[dict[str, Any]],
    y: np.ndarray,
    sr: int,
    meter_num: int,
    meter_den: int,
    subdivision: int = 8,
    feel: str = "steady",
    override_eighth_sec: float = 0.0,
    enable_local_tracking: bool = True,
    pause_gaps: list[dict[str, float]] | None = None,
    harmonic_cycle: dict[str, float] | None = None,
    min_cycle_strength_z: float = 3.5,
    neural_beats: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Estimate pulse, eighth-note duration, anchor, phrase-local elastic grid, and rubato fallback."""
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo_arr, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    raw_bpm = float(np.atleast_1d(tempo_arr)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    starts = sorted([n["start"] for n in notes if n["amplitude"] >= 0.35])
    clustered: list[float] = []
    for t in starts:
        if not clustered or (t - clustered[-1]) > 0.045:
            clustered.append(t)

    iois = np.diff(clustered) if len(clustered) > 1 else np.array([0.2])
    valid_iois = iois[(iois >= 0.09) & (iois <= 0.45)]

    if override_eighth_sec > 0:
        best_step = float(override_eighth_sec)
        arr_clustered = np.array(clustered) if clustered else np.array([0.0])
        best_offset = float(arr_clustered[0] % best_step)
        best_score = -1.0
        for ph in np.linspace(0.0, best_step, 40, endpoint=False):
            residuals = np.abs(((arr_clustered - ph + 0.5 * best_step) % best_step) - 0.5 * best_step) / best_step
            score = float(np.sum(np.exp(-0.5 * (residuals / 0.16) ** 2)))
            if score > best_score:
                best_score = score
                best_offset = float(ph)
    else:
        if len(valid_iois) >= 5:
            hist, edges = np.histogram(valid_iois, bins=np.linspace(0.10, 0.35, 51))
            peak_bin = int(np.argmax(hist))
            eighth_sec = float(0.5 * (edges[peak_bin] + edges[peak_bin + 1]))
        else:
            eighth_sec = (60.0 / max(raw_bpm, 60.0)) / (3.0 if meter_den == 8 else 2.0)

        best_step = eighth_sec
        best_offset = clustered[0] if clustered else 0.0
        best_score = -1.0
        search_steps = np.linspace(max(0.11, eighth_sec * 0.85), min(0.35, eighth_sec * 1.15), 61)
        arr_clustered = np.array(clustered) if clustered else np.array([0.0])

        for step in search_steps:
            phases = np.linspace(0.0, step, 20, endpoint=False)
            for ph in phases:
                residuals = np.abs(((arr_clustered - ph + 0.5 * step) % step) - 0.5 * step) / step
                score = float(np.sum(np.exp(-0.5 * (residuals / 0.16) ** 2)))
                if score > best_score:
                    best_score = score
                    best_step = float(step)
                    best_offset = float(ph)

        # Tempo octave guard: prevent double-time (e.g. 250 BPM) or 3:2x (183 BPM) picks on simple meters
        # when a natural 70..155 BPM quarter-note pulse (2 * best_step or librosa beat) fits cleanly.
        cand_q_bpm = 60.0 / (best_step * 2.0)
        if meter_den == 4 and cand_q_bpm > 168.0 and 65.0 <= raw_bpm <= 155.0:
            half_step = best_step * 2.0
            lib_step = (60.0 / raw_bpm) / 2.0
            # Pick whichever candidate lands closer to librosa's natural pulse in [0.19s..0.42s]
            cands = [s for s in (half_step, lib_step) if 0.18 <= s <= 0.45]
            if cands:
                best_step = min(cands, key=lambda s: abs(s - lib_step))
                # Re-optimize phase for folded step
                best_ph_score = -1.0
                for ph in np.linspace(0.0, best_step, 40, endpoint=False):
                    residuals = np.abs(((arr_clustered - ph + 0.5 * best_step) % best_step) - 0.5 * best_step) / best_step
                    sc = float(np.sum(np.exp(-0.5 * (residuals / 0.16) ** 2)))
                    if sc > best_ph_score:
                        best_ph_score = sc
                        best_offset = float(ph)

    # Harmonic-cycle tempo guard: swung / triplet-feel playing can pull the onset-IOI fit onto a
    # non-musical pulse (e.g. 123 BPM for a 110 BPM tune). A strong chord-cycle repeat must span a
    # power-of-two number of bars; if it doesn't, snap the step so it does and re-run beat tracking.
    cycle_correction: dict[str, Any] | None = None
    if (
        override_eighth_sec <= 0
        and harmonic_cycle
        and float(harmonic_cycle.get("strength_z", 0.0)) >= min_cycle_strength_z
    ):
        bar_eighths = meter_num * (8.0 / meter_den)
        fixed = reconcile_step_with_cycle(best_step, float(harmonic_cycle["cycle_sec"]), bar_eighths)
        if fixed is not None:
            arr_clustered = np.array(clustered) if clustered else np.array([0.0])
            fine_best = (-1.0, fixed, best_offset)
            for step in np.linspace(fixed * 0.985, fixed * 1.015, 13):
                for ph in np.linspace(0.0, step, 40, endpoint=False):
                    residuals = np.abs(((arr_clustered - ph + 0.5 * step) % step) - 0.5 * step) / step
                    sc = float(np.sum(np.exp(-0.5 * (residuals / 0.16) ** 2)))
                    if sc > fine_best[0]:
                        fine_best = (sc, float(step), float(ph))
            cycle_correction = {
                "from_quarter_bpm": round(60.0 / (best_step * 2.0), 2),
                "to_quarter_bpm": round(60.0 / (fine_best[1] * 2.0), 2),
                "cycle_sec": float(harmonic_cycle["cycle_sec"]),
                "strength_z": float(harmonic_cycle["strength_z"]),
            }
            best_step, best_offset = fine_best[1], fine_best[2]
            beat_sec = best_step * (3.0 if (meter_den == 8 and meter_num % 3 == 0) else 2.0)
            tempo_arr, beat_frames = librosa.beat.beat_track(
                onset_envelope=onset_env, sr=sr, bpm=60.0 / beat_sec, tightness=400
            )
            beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    if clustered:
        first_t = clustered[0]
        k = round((first_t - best_offset) / best_step)
        anchor_t = best_offset + k * best_step
    else:
        anchor_t = 0.0

    slot_sec = best_step / (subdivision / 8.0)
    bar_slots = slots_per_measure(meter_num, meter_den, subdivision)
    duration_sec = float(len(y) / sr) if sr > 0 else 0.0

    if clustered:
        arr_c = np.array(clustered)
        res_sec = ((arr_c - anchor_t + 0.5 * slot_sec) % slot_sec) - 0.5 * slot_sec
        global_std_ms = round(float(np.std(res_sec) * 1000.0), 1)
    else:
        global_std_ms = 0.0

    dynamic_slot_times: list[float] | None = None
    local_std_ms = global_std_ms
    bar_offsets_sec: list[float] = []
    grid_mode = "linear"

    if feel == "rubato" and len(beat_times) >= 4:
        slots_per_beat = beat_group_slots(meter_num, meter_den, subdivision)
        med_beat_ioi = float(np.median(np.diff(beat_times)))
        expected_beat_ioi = slot_sec * slots_per_beat
        if 0.65 * expected_beat_ioi <= med_beat_ioi <= 1.55 * expected_beat_ioi:
            dyn: list[float] = []
            ext_beats = list(beat_times)
            while ext_beats[0] - med_beat_ioi > max(0.0, anchor_t - 0.5 * slot_sec):
                ext_beats.insert(0, ext_beats[0] - med_beat_ioi)
            while ext_beats[-1] < duration_sec + med_beat_ioi:
                ext_beats.append(ext_beats[-1] + med_beat_ioi)
            for b0, b1 in zip(ext_beats[:-1], ext_beats[1:]):
                for sub_i in range(slots_per_beat):
                    dyn.append(b0 + (b1 - b0) * (sub_i / slots_per_beat))
            dynamic_slot_times = dyn
            grid_mode = "rubato_beat_track"
    elif enable_local_tracking and len(clustered) >= 8:
        slot_times, bar_offsets_sec, global_std_ms, local_std_ms, local_active = build_phrase_local_grid(
            clustered, anchor_t, slot_sec, bar_slots, duration_sec, pause_gaps=pause_gaps
        )
        if local_active:
            dynamic_slot_times = slot_times
            grid_mode = "phrase_local_dp"

        # If timing jitter is still high (> 26ms, e.g. human rubato/hesitations or multi-tempo takes)
        # and librosa's beat tracker matches the tempo pulse, evaluate beat-tracked elastic grid.
        if (not local_active or local_std_ms > 26.0) and len(beat_times) >= 6:
            slots_per_beat = beat_group_slots(meter_num, meter_den, subdivision)
            med_beat_ioi = float(np.median(np.diff(beat_times)))
            expected_beat_ioi = slot_sec * slots_per_beat
            if 0.78 * expected_beat_ioi <= med_beat_ioi <= 1.25 * expected_beat_ioi:
                dyn: list[float] = []
                ext_beats = list(beat_times)
                # Only prepend beats before beat_times[0] if there are actual strong onsets there
                # (avoid inserting a phantom beat for trailing silence or a lone hand-settle artifact).
                earliest_strong = min(clustered) if clustered else ext_beats[0]
                while (ext_beats[0] - med_beat_ioi) >= max(0.0, earliest_strong - 0.35 * med_beat_ioi):
                    ext_beats.insert(0, ext_beats[0] - med_beat_ioi)
                while ext_beats[-1] < duration_sec + med_beat_ioi:
                    ext_beats.append(ext_beats[-1] + med_beat_ioi)
                for b0, b1 in zip(ext_beats[:-1], ext_beats[1:]):
                    for sub_i in range(slots_per_beat):
                        dyn.append(b0 + (b1 - b0) * (sub_i / slots_per_beat))
                dyn_arr_bt = np.array(dyn, dtype=float)
                arr_c2 = np.array(clustered, dtype=float)
                bt_idx = np.argmin(np.abs(dyn_arr_bt[:, None] - arr_c2[None, :]), axis=0)
                bt_std_ms = round(float(np.std(arr_c2 - dyn_arr_bt[bt_idx]) * 1000.0), 1)
                best_prev_std = local_std_ms if local_active else global_std_ms
                if bt_std_ms < best_prev_std - 2.5:
                    dynamic_slot_times = dyn
                    local_std_ms = bt_std_ms
                    grid_mode = "beat_track_elastic"

    # Neural beat + downbeat grid (beat_this): follows rubato / tempo changes between sections and
    # aligns bar lines to harmonic roots. Preferred whenever its onset fit is not clearly worse.
    neural_info: dict[str, Any] | None = None
    if neural_beats and feel in ("steady", "rubato") and clustered:
        ng = build_neural_beat_grid(neural_beats, notes, meter_num, meter_den, subdivision, duration_sec)
        compound_m = meter_den == 8 and meter_num % 3 == 0
        if ng is not None:
            # Reject metrical-level mismatches (e.g. dotted-half beats in fast 3/4) vs the onset-fitted pulse.
            pulse_ratio = ng["beat_sec"] / (best_step * (3.0 if compound_m else 2.0))
            if not 0.7 <= pulse_ratio <= 1.43:
                ng = None
        if ng is not None:
            nb_arr = np.array(ng["slot_times"], dtype=float)
            arr_c3 = np.array(clustered, dtype=float)
            nb_idx = np.argmin(np.abs(nb_arr[:, None] - arr_c3[None, :]), axis=0)
            nb_std_ms = round(float(np.std(arr_c3 - nb_arr[nb_idx]) * 1000.0), 1)
            prev_std = local_std_ms if dynamic_slot_times is not None else global_std_ms
            neural_info = {
                "beat_bpm": round(60.0 / ng["beat_sec"], 2),
                "timing_residual_std_ms": nb_std_ms,
                "previous_grid_std_ms": prev_std,
                "irregular_bars": ng["irregular_bars"],
                "accepted": bool(nb_std_ms <= prev_std + 6.0),
            }
            if neural_info["accepted"]:
                dynamic_slot_times = ng["slot_times"]
                anchor_t = ng["anchor_t"]
                compound = meter_den == 8 and meter_num % 3 == 0
                best_step = ng["beat_sec"] / (3.0 if compound else 2.0)
                slot_sec = best_step / (subdivision / 8.0)
                local_std_ms = nb_std_ms
                grid_mode = "neural_beat_downbeat"

    dotted_q_bpm = 60.0 / (best_step * 3.0) if meter_den == 8 else 60.0 / (best_step * 2.0)
    quarter_bpm = 60.0 / (best_step * 2.0)

    return {
        "librosa_raw_bpm": round(raw_bpm, 2),
        "harmonic_cycle": harmonic_cycle,
        "cycle_tempo_correction": cycle_correction,
        "neural_beats": neural_info,
        "eighth_sec": round(best_step, 5),
        "slot_sec": round(slot_sec, 5),
        "subdivision": subdivision,
        "feel": feel,
        "grid_mode": grid_mode,
        "dotted_quarter_bpm": round(dotted_q_bpm, 2),
        "quarter_bpm": round(quarter_bpm, 2),
        "grid_anchor_sec": round(anchor_t, 5),
        "global_timing_residual_std_ms": global_std_ms,
        "timing_residual_std_ms": local_std_ms,
        "clustered_onsets_count": len(clustered),
        "dynamic_grid_active": dynamic_slot_times is not None,
        "dynamic_slot_times": dynamic_slot_times,
        "bar_offsets_sec": bar_offsets_sec[:32],
        "librosa_beat_times_sample": [round(t, 3) for t in beat_times[:16]],
    }


def detect_pickup_suggestion(
    slots: dict[int, list[dict[str, Any]]],
    bar_slots: int,
    open_strings: list[int],
) -> dict[str, Any]:
    """Evaluate all phase rotations (0..bar_slots-1) for downbeat bass/amplitude strength."""
    if not slots or bar_slots <= 1:
        return {"suggested_pickup_slots": 0, "confidence": 0.0}

    bass_ceiling = min(open_strings) + 12
    scores = [0.0] * bar_slots
    for g_idx, evs in slots.items():
        phase = g_idx % bar_slots
        amp_sum = sum(float(e["amplitude"]) for e in evs)
        bass_bonus = sum(0.8 for e in evs if e["written_midi"] <= bass_ceiling)
        scores[phase] += amp_sum + bass_bonus

    best_phase = int(np.argmax(scores))
    total = sum(scores) + 1e-8
    zero_score = scores[0]
    best_score = scores[best_phase]
    ratio = (best_score - zero_score) / (best_score + 1e-8)

    suggested = best_phase if (best_phase != 0 and ratio > 0.22) else 0
    return {
        "suggested_pickup_slots": int(suggested),
        "phase_zero_share": round(zero_score / total, 3),
        "best_phase": int(best_phase),
        "best_phase_share": round(best_score / total, 3),
    }


def suggest_sections(measures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Suggest section boundaries using bar-level pitch-class vector novelty and repetition."""
    if len(measures) < 8:
        return [{"measure": 1, "label": "A", "reason": "start"}]

    mat = np.zeros((len(measures), 12), dtype=float)
    for i, m in enumerate(measures):
        for sl in m["slots"]:
            for n in sl["notes"]:
                mat[i, n["written_midi"] % 12] += float(n.get("amplitude", 0.5))
        norm = np.linalg.norm(mat[i])
        if norm > 1e-8:
            mat[i] /= norm

    suggestions: list[dict[str, Any]] = [{"measure": 1, "label": "A", "reason": "start"}]
    phrase_len = 8 if len(measures) >= 16 else 4
    first_phrase = mat[:phrase_len].flatten()

    label_idx = 1
    labels = ["A", "B", "C", "D"]
    for start_bar in range(phrase_len, len(measures) - 1, phrase_len):
        end_bar = min(start_bar + phrase_len, len(measures))
        if end_bar - start_bar < max(3, phrase_len // 2):
            continue
        cur = mat[start_bar : start_bar + min(phrase_len, end_bar - start_bar)].flatten()
        ref = first_phrase[: cur.size]
        sim_to_a = float(np.dot(cur, ref) / ((np.linalg.norm(cur) + 1e-8) * (np.linalg.norm(ref) + 1e-8)))
        if sim_to_a >= 0.72:
            suggestions.append({"measure": start_bar + 1, "label": "A'", "similarity_to_A": round(sim_to_a, 3)})
        else:
            lbl = labels[min(label_idx, len(labels) - 1)]
            label_idx += 1
            suggestions.append({"measure": start_bar + 1, "label": lbl, "similarity_to_A": round(sim_to_a, 3)})
    return suggestions


GUITAR_TUNING_CANDIDATES = ("EADGBE", "DROP_D", "DADGAD", "DOUBLE_DROP_D", "OPEN_D", "OPEN_G", "OPEN_C", "CGDGAD")


def open_string_drone_presence(y: np.ndarray, sr: int, sounding_pitches: list[int]) -> list[float]:
    """Fraction of frames in which each pitch is prominent (>= 20% of the frame's peak CQT bin).

    Unfretted open strings ring sympathetically through a whole performance, so a tuning's true open-string
    pitches show up as persistent "drones" in the spectrum.
    """
    lo = 36
    cqt = np.abs(librosa.cqt(y, sr=sr, fmin=librosa.midi_to_hz(lo), n_bins=60, bins_per_octave=12))
    cqt = cqt / (cqt.max(axis=0, keepdims=True) + 1e-9)
    pres = (cqt > 0.2).mean(axis=1)
    return [float(pres[p - lo]) if 0 <= p - lo < pres.size else 0.0 for p in sounding_pitches]


def rank_tunings(
    slot_lists: list[list[dict[str, Any]]],
    max_fret: int = 12,
    candidates: tuple[str, ...] = GUITAR_TUNING_CANDIDATES,
    y: np.ndarray | None = None,
    sr: int = 22050,
    capo: int = 0,
    drone_weight: float = 4.0,
) -> list[dict[str, Any]]:
    """Rank candidate 6-string tunings by how naturally they let these exact (written) notes be played.

    Players pick a tuning because it makes the piece easy: few unplayable notes, small hand shifts, low
    frets and plenty of ringing open strings (drones). Each candidate is fretted with the same Viterbi
    optimiser and scored per note (lower = more natural).
    """
    import copy

    n_notes = sum(len(sl) for sl in slot_lists)
    if n_notes < 16:
        return []
    out: list[dict[str, Any]] = []
    for name in candidates:
        if name not in TUNINGS:
            continue
        open_strings = list(TUNINGS[name])
        trial, _ = assign_guitar_frets_viterbi(copy.deepcopy(slot_lists), open_strings, max_fret=max_fret, max_span=5)
        assigned = [n for sl in trial for n in sl if n.get("fret") is not None]
        dropped = n_notes - len(assigned)
        frets = [int(n["fret"]) for n in assigned]
        open_count = sum(1 for f in frets if f == 0)
        shift = 0.0
        prev = None
        for sl in trial:
            fretted = [int(n["fret"]) for n in sl if n.get("fret") not in (None, 0)]
            if not fretted:
                continue
            pos = float(np.mean(fretted))
            if prev is not None:
                shift += abs(pos - prev)
            prev = pos
        score = (10.0 * dropped + shift + 0.2 * sum(frets) - 0.6 * open_count) / n_notes
        drone = None
        if y is not None:
            # top three strings: low strings are rarely audible as sympathetic drones
            drone = float(np.mean(open_string_drone_presence(y, sr, [p + capo for p in sorted(open_strings)[-3:]])))
        out.append(
            {
                "tuning": name,
                "playability_score": round(score, 3),
                "drone_presence": None if drone is None else round(drone, 3),
                "score": round(score, 3),
                "dropped_notes": dropped,
                "open_string_ratio": round(open_count / max(1, len(frets)), 3),
                "mean_fret": round(float(np.mean(frets)) if frets else 0.0, 2),
                "shift_per_note": round(shift / n_notes, 3),
            }
        )
    if y is not None and out:
        best_drone = max(d["drone_presence"] for d in out)
        for d in out:
            d["score"] = round(d["playability_score"] + drone_weight * (best_drone - d["drone_presence"]), 3)
        top = sorted(out, key=lambda d: d["score"])
        if len(top) >= 2 and top[1]["score"] - top[0]["score"] < 0.15:
            for d in out:
                d["ambiguous_with_best"] = d["score"] - top[0]["score"] < 0.15
    out.sort(key=lambda d: d["score"])
    return out


def suggest_meter_from_pulse(
    neural: dict[str, list[float]] | None,
    notes: list[dict[str, Any]],
    harmonic_cycle: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """Propose a meter (incl. compound 6/8, 9/8, 12/8) from the beat pulse itself.

    * Subdivision: onset phases inside each beat cluster near 1/3 + 2/3 (ternary -> /8 compound) or
      near 1/2 (+1/4, 3/4) (binary -> /4 simple).
    * Beats per bar: the most common spacing between neural downbeats, cross-checked against the
      harmonic cycle (a cycle should span a power-of-two number of bars).
    """
    if not neural or len(neural.get("beats", [])) < 12:
        return None
    beats = np.array(clean_beat_sequence(neural["beats"]), dtype=float)
    starts = sorted(float(n["start"]) for n in notes if float(n.get("amplitude", 0.5)) >= 0.3)
    clustered: list[float] = []
    for t in starts:
        if not clustered or t - clustered[-1] > 0.045:
            clustered.append(t)
    phases = []
    for t in clustered:
        i = int(np.searchsorted(beats, t)) - 1
        if 0 <= i < len(beats) - 1:
            phases.append((t - beats[i]) / (beats[i + 1] - beats[i]))
    ph = np.array(phases)
    if ph.size < 16:
        return None

    def mass(centers: list[float], width: float = 0.07) -> float:
        return float(np.mean([np.any([abs(p - c) <= width for c in centers]) for p in ph]))

    ternary = mass([1 / 3, 2 / 3])
    binary = mass([0.5, 0.25, 0.75])
    subdivision = "ternary" if ternary > binary * 1.25 else ("binary" if binary > ternary * 1.25 else "ambiguous")

    spacing: list[int] = []
    for d0, d1 in zip(neural.get("downbeats", [])[:-1], neural.get("downbeats", [])[1:]):
        k = int(round((d1 - d0) / float(np.median(np.diff(beats)))))
        if 2 <= k <= 4:
            spacing.append(k)
    bpb_votes = Counter(spacing)
    beat_sec = float(np.median(np.diff(beats)))
    if harmonic_cycle and float(harmonic_cycle.get("strength_z", 0)) >= 3.5:
        beats_per_cycle = float(harmonic_cycle["cycle_sec"]) / beat_sec
        for bpb in (2, 3, 4):
            bars = beats_per_cycle / bpb
            if min(abs(bars - c) / c for c in (1, 2, 4, 8)) <= 0.06:
                bpb_votes[bpb] += max(2, len(spacing) // 3)
    if not bpb_votes:
        return None
    bpb = bpb_votes.most_common(1)[0][0]
    if subdivision == "ternary":
        meter = f"{bpb * 3}/8"
    elif subdivision == "binary":
        meter = f"{bpb}/4"
    else:
        meter = None
    return {
        "meter": meter,
        "subdivision": subdivision,
        "ternary_mass": round(ternary, 3),
        "binary_mass": round(binary, 3),
        "beats_per_bar_votes": dict(bpb_votes),
        "beat_bpm": round(60.0 / beat_sec, 2),
    }


# Beat-division evidence (simple /4 vs compound /8), independent of the beat tracker's metrical level.
BEAT_DIVISION_TERNARY_MIN = 0.15   # ACF(3,6 tatums) - ACF(2,4 tatums) at or above: groups of three
BEAT_DIVISION_BINARY_MAX = -0.15   # at or below: groups of two
COMPOUND_BAR_MARGIN = 0.05         # 9/8 or 12/8 must beat 6/8's bar periodicity by this much


def ioi_tatum(starts: list[float], lo: float = 0.07, hi: float = 0.6) -> float | None:
    """Most common inter-onset interval (log-density mode): the running-note value of a melody."""
    s = np.sort(np.asarray(starts, dtype=float))
    if s.size < 21:
        return None
    ioi = np.diff(s)
    ioi = ioi[(ioi > lo) & (ioi < hi)]
    if ioi.size < 20:
        return None
    grid = np.arange(lo, hi, 0.002)
    lg = np.log(ioi)
    dens = np.exp(-0.5 * ((lg[None, :] - np.log(grid)[:, None]) / 0.06) ** 2).sum(axis=1)
    return float(grid[int(np.argmax(dens))])


def classify_beat_division(ac: np.ndarray, frame_sec: float, tatum_sec: float) -> dict[str, Any] | None:
    """Groups of two or three tatums, from onset-envelope autocorrelation at tatum multiples.

    Jigs and slip jigs (and any 6/8, 9/8, 12/8) recur every 3 and 6 running notes; reels, hornpipes and
    simple-meter music every 2 and 4. Unlike the beat-tracker pulse this doesn't depend on which metrical
    level the tracker locked onto (one beat per bar in fast jigs, the eighth in slip jigs).
    """
    def at(k: float) -> float | None:
        i = int(round(k * tatum_sec / frame_sec))
        return float(ac[max(0, i - 2): i + 3].max()) if 0 < i and i + 3 < len(ac) else None

    vals = {k: at(k) for k in (2, 3, 4, 6, 9, 12)}
    if any(vals[k] is None for k in (2, 3, 4, 6)):
        return None
    score = (vals[3] + vals[6]) / 2.0 - (vals[2] + vals[4]) / 2.0
    division = "ternary" if score >= BEAT_DIVISION_TERNARY_MIN else ("binary" if score <= BEAT_DIVISION_BINARY_MAX else "ambiguous")
    meter = None
    if division == "ternary":
        bars = {6: vals[6], 9: vals[9], 12: vals[12]}
        meter = "6/8"
        for k in (9, 12):
            if bars[k] is not None and bars[k] - max(v for kk, v in bars.items() if kk != k and v is not None) >= COMPOUND_BAR_MARGIN:
                meter = f"{k}/8"
    return {
        "tatum_sec": round(tatum_sec, 4),
        "ternary_score": round(score, 3),
        "division": division,
        "meter": meter,
        "acf": {str(k): (round(v, 3) if v is not None else None) for k, v in vals.items()},
    }


def estimate_beat_division(notes: list[dict[str, Any]], audio_path: Path) -> dict[str, Any] | None:
    """Beat division from the melody's running-note tatum and the onset envelope of `audio_path` (the full mix
    when there is one: an accompaniment marks the beat groups more clearly than an isolated melody)."""
    starts = sorted(float(n["start"]) for n in notes if float(n.get("amplitude", 0.5)) >= 0.3)
    clustered: list[float] = []
    for t in starts:
        if not clustered or t - clustered[-1] > 0.045:
            clustered.append(t)
    tatum = ioi_tatum(clustered)
    if tatum is None or not audio_path.is_file():
        return None
    sr, hop = 22050, 220
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, duration=120.0)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    env = env - env.mean()
    if env.size < 200 or float(np.dot(env, env)) <= 0:
        return None
    ac = np.correlate(env, env, "full")[env.size - 1:]
    ac = ac / ac[0]
    out = classify_beat_division(ac, hop / sr, tatum)
    if out is not None:
        out["audio"] = audio_path.name
    return out


def grid_onset_collisions(notes: list[dict[str, Any]], slot_times: list[float]) -> dict[str, Any] | None:
    """How many distinct melody onsets share a grid slot with an earlier one (and so get merged or dropped).

    A grid one metrical level too slow (88 BPM eighths for a 174 BPM hornpipe) keeps every bar line right
    but silently halves a running melody; slot dominance then keeps one note per slot.
    """
    if len(slot_times) < 8:
        return None
    starts = sorted(float(n["start"]) for n in notes if float(n.get("amplitude", 0.5)) >= 0.35)
    clustered: list[float] = []
    for t in starts:
        if not clustered or t - clustered[-1] > 0.045:
            clustered.append(t)
    if len(clustered) < 20:
        return None
    grid = np.asarray(slot_times, dtype=float)
    idx = np.abs(grid[:, None] - np.asarray(clustered)[None, :]).argmin(axis=0)
    collided = int(len(idx) - len(set(idx.tolist())))
    return {"onsets": len(clustered), "collided": collided, "fraction": round(collided / len(clustered), 3)}


def estimate_meter_candidates(
    notes: list[dict[str, Any]],
    anchor_sec: float,
    quarter_sec: float,
) -> list[dict[str, Any]]:
    """Score 3/4 vs 4/4 bar periodicity from beat-level harmonic changes and bass accents."""
    if not notes or quarter_sec <= 0.15:
        return []

    max_t = max(float(n["start"]) for n in notes)
    n_beats = int(np.floor((max_t - anchor_sec) / quarter_sec)) + 1
    if n_beats < 12:
        return []

    # Build beat-level chroma vectors (12-dim) and bass accent energy
    beat_chroma = np.zeros((n_beats, 12), dtype=float)
    beat_bass = np.zeros(n_beats, dtype=float)
    low_thresh = float(np.percentile([int(n["written_midi"]) for n in notes], 35))
    for n in notes:
        b = int(round((float(n["start"]) - anchor_sec) / quarter_sec))
        if 0 <= b < n_beats:
            amp = float(n.get("amplitude", 0.5))
            beat_chroma[b, int(n["written_midi"]) % 12] += amp
            if int(n["written_midi"]) <= low_thresh:
                beat_bass[b] += amp

    # Harmonic change novelty at each beat transition b (1 - cosine(beat[b], beat[b-1]))
    novelty = np.zeros(n_beats, dtype=float)
    for b in range(1, n_beats):
        v0, v1 = beat_chroma[b - 1], beat_chroma[b]
        n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
        if n0 > 1e-6 and n1 > 1e-6:
            novelty[b] = 1.0 - float(np.dot(v0, v1) / (n0 * n1))
        elif n1 > 1e-6:
            novelty[b] = 0.6

    results: list[dict[str, Any]] = []
    for beats_per_bar, label in ((3, "3/4"), (4, "4/4")):
        # Find best phase alignment (0..beats_per_bar-1) where harmonic changes + bass accents concentrate on beat 1
        phase_nov = np.array([float(np.mean(novelty[p::beats_per_bar])) for p in range(beats_per_bar)])
        phase_bass = np.array([float(np.mean(beat_bass[p::beats_per_bar])) for p in range(beats_per_bar)])
        nov_sum = float(np.sum(phase_nov)) + 1e-8
        bass_sum = float(np.sum(phase_bass)) + 1e-8
        # Peak-to-uniform concentration ratio: >1.0 means beat-1 changes concentrate strongly at this meter
        nov_conc = float(np.max(phase_nov) / (nov_sum / beats_per_bar))
        bass_conc = float(np.max(phase_bass) / (bass_sum / beats_per_bar))
        # Also reward bar-to-bar chroma self-similarity at lag = beats_per_bar and 2*beats_per_bar
        lag_sims = []
        for lag in (beats_per_bar, 2 * beats_per_bar):
            if lag < n_beats:
                dots = np.sum(beat_chroma[:-lag] * beat_chroma[lag:], axis=1)
                norms = np.linalg.norm(beat_chroma[:-lag], axis=1) * np.linalg.norm(beat_chroma[lag:], axis=1)
                valid = norms > 1e-6
                if np.any(valid):
                    lag_sims.append(float(np.mean(dots[valid] / norms[valid])))
        sim_score = float(np.mean(lag_sims)) if lag_sims else 0.0
        combined = round(0.45 * (nov_conc - 1.0) + 0.25 * (bass_conc - 1.0) + 0.60 * sim_score, 4)
        results.append(
            {
                "meter": label,
                "score": combined,
                "harmonic_change_concentration": round(nov_conc, 3),
                "bass_accent_concentration": round(bass_conc, 3),
                "bar_chroma_autocorr": round(sim_score, 3),
            }
        )

    results.sort(key=lambda r: float(r["score"]), reverse=True)
    return results


def resolve_audio_input(
    bundle: Path,
    manifest: dict[str, Any],
    audio_arg: str | None,
    stem_arg: str | None,
    instrument: str | None = None,
) -> Path:
    if audio_arg:
        return Path(audio_arg).resolve()
    stem_name = stem_arg or manifest["musical"].get("stem")
    stems_map = manifest.get("artifacts", {}).get("stems") or {}
    if stem_name == "mix":
        return bundle / "audio" / "full_44k_mono.wav"
    if not stem_name and manifest.get("musical", {}).get("mix_type") == "mix" and stems_map:
        inst = (instrument or manifest.get("musical", {}).get("instrument") or "").lower()
        preferred = {
            "voice": ("vocals",),
            "drum-kit": ("drums",),
            "percussion": ("drums",),
            "bass-guitar": ("bass",),
            "acoustic-guitar": ("guitar", "other"),
            "electric-guitar": ("guitar", "other"),
            "piano": ("piano", "other"),
        }.get(inst, ("other",))
        stem_name = next((name for name in preferred if name in stems_map), None)
    if stem_name:
        if stem_name not in stems_map or not (bundle / stems_map[stem_name]).is_file():
            raise FileNotFoundError(f"Stem {stem_name!r} is unavailable in the current audio extraction.")
        return bundle / stems_map[stem_name]
    return bundle / "audio" / "full_44k_mono.wav"


def _record_fact_provenance(
    manifest: dict[str, Any],
    args: argparse.Namespace,
    meter_str: str,
    tuning_label: str,
    key_cands_written: list[dict[str, Any]],
    key_cands_sounding: list[dict[str, Any]],
    is_percussion: bool,
) -> None:
    """Keep manifest provenance honest after extraction.

    - An explicit --meter/--tuning that is not simply a re-statement of a user-confirmed fact is an
      `agent_override` (the agent weighed the evidence); preflight then warns instead of blocking.
    - An unconfirmed (empty/default/unknown) written key is replaced by the audio estimate.
    """
    mus = manifest.setdefault("musical", {})
    prov = manifest.setdefault("provenance", {})
    if args.meter and not (prov.get("meter") in policy.CONFIRMED_PROVENANCE and args.meter == mus.get("meter")):
        prov["meter"] = policy.AGENT_OVERRIDE
    if args.tuning and not (prov.get("tuning") in policy.CONFIRMED_PROVENANCE and tuning_label == mus.get("tuning")):
        prov["tuning"] = policy.AGENT_OVERRIDE
    key_prov = prov.get("key_written")
    if not is_percussion and key_cands_written and (
        not mus.get("key_written") or key_prov in policy.UNCONFIRMED_PROVENANCE
    ):
        mus["key_written"] = str(key_cands_written[0]["key"])
        if key_cands_sounding:
            mus["key_sounding"] = str(key_cands_sounding[0]["key"])
        prov["key_written"] = policy.AUDIO_ESTIMATED


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract notes/hits via pluggable backends (polyphonic, monophonic, percussion)")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--audio", help="Specific WAV path (overrides --stem and default mono WAV)")
    parser.add_argument("--stem", help="Demucs stem name to transcribe (e.g. other, vocals, bass, drums)")
    parser.add_argument("--instrument", help="Instrument name (e.g. acoustic-guitar, tin-whistle, piano, drum-kit, fiddle, voice)")
    parser.add_argument("--backend", choices=sorted(VALID_BACKENDS | set(BACKENDS.keys())), help="Extraction backend: auto, polyphonic, monophonic, percussion, or registered custom backend")
    parser.add_argument("--meter", help="Meter as NUM/DEN (default: from manifest.json or 4/4)")
    parser.add_argument("--tuning", help=f"String tuning name ({', '.join(sorted(TUNINGS))}) or pitches 'D2,A2,...'")
    parser.add_argument("--capo", type=int, help="Capo fret (default: from manifest.json or 0)")
    parser.add_argument("--max-fret", type=int, help="Maximum playable fret above capo (default: from manifest.json or 12)")
    parser.add_argument("--subdivision", type=int, choices=[8, 12, 16, 24], help="Grid subdivisions per whole note")
    parser.add_argument("--feel", choices=["steady", "rubato"], help="Timing grid mode: steady or rubato")
    parser.add_argument("--pickup-slots", type=int, help="Shift anchor by N leading pickup slots (default: 0)")
    parser.add_argument("--onset-threshold", type=float, default=0.5, help="Polyphonic onset threshold")
    parser.add_argument("--frame-threshold", type=float, default=0.35, help="Polyphonic frame threshold")
    parser.add_argument("--min-note-ms", type=float, default=65.0, help="Minimum note duration in ms")
    parser.add_argument("--override-eighth-sec", type=float, default=0.0, help="Manual eighth-note duration in seconds")
    parser.add_argument("--no-tune-cal", action="store_true", help="Disable automatic A4=440Hz tuning calibration")
    parser.add_argument("--no-dual-band", action="store_true", help="Disable low-pass bass recovery pass")
    parser.add_argument(
        "--sixteenth-snap-tol",
        type=float,
        default=0.30,
        help="On 1/16 grids keep an off-8th slot only if the onset is within this fraction of a slot of it (0 = plain nearest-slot)",
    )
    parser.add_argument(
        "--fingering-model",
        choices=["auto", "on", "off"],
        default="auto",
        help=(
            "Neural fingering prior (open-fret-tab T5) for fretted layouts. 'auto' = standard / half- or whole-step-down "
            "/ drop-D 6-string tunings when transformers is installed; 'on' = any tuning in its vocabulary"
        ),
    )
    parser.add_argument("--fingering-weight", type=float, default=0.6, help="Cost weight of the neural fingering prior")
    parser.add_argument("--no-tuning-rank", action="store_true", help="Skip ranking alternative guitar tunings")
    parser.add_argument("--no-neural-beats", action="store_true", help="Disable the optional beat_this neural beat/downbeat grid")
    parser.add_argument("--no-local-grid", action="store_true", help="Disable phrase-local DP tempo drift tracking")
    parser.add_argument("--notes-midi", help="Candidate timestamped MIDI file for --backend midi")
    parser.add_argument("--midi-track", type=int, default=None, help="0-based MIDI track index for multi-track specialist/MIDI input")
    parser.add_argument("--model-executable", help="Custom executable path for external specialist backends (transkun, adtof, muscriptor, rmvpe)")
    parser.add_argument("--model-revision", help="Installed package/checkpoint revision identifier (required for external specialist backends)")
    parser.add_argument(
        "--refret-only",
        action="store_true",
        help="Re-run only Viterbi fretting (using updated video position observations / fingering prior) on existing quantized_measures.json without re-extracting audio",
    )
    parser.add_argument(
        "--grid-from",
        default=None,
        help="Lock bar/slot timing onto a shared master quantized_measures.json (or bundle dir) for synchronized multi-part ensemble transcription",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    mus = manifest["musical"]

    instrument_raw = args.instrument or mus.get("instrument") or "acoustic-guitar"
    canon_inst, inst_profile = resolve_instrument_profile(instrument_raw)
    layout = mus.get("layout") or str(inst_profile.get("default_layout", "lead-sheet"))
    backend_req = args.backend or mus.get("backend") or "auto"
    backend = str(inst_profile.get("default_backend", "polyphonic")) if backend_req == "auto" else backend_req
    if backend_req == "auto":
        import shutil as _shutil

        if layout == "drum-kit":
            has_adtof = bool(_shutil.which("adtof-transcribe") or (Path(sys.executable).parent / "adtof-transcribe").exists())
            backend = "adtof" if has_adtof else "percussion"
        elif canon_inst == "piano":
            has_transkun = bool(_shutil.which("transkun") or (Path(sys.executable).parent / "transkun").exists())
            if has_transkun:
                backend = "transkun"
    is_percussion = (layout == "drum-kit") or (backend in ("percussion", "adtof"))

    meter_str = args.meter or mus.get("meter") or "4/4"
    tuning_str = args.tuning or mus.get("tuning") or str(inst_profile.get("tuning", "EADGBE"))
    is_fretted_layout = layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab")
    capo = (args.capo if args.capo is not None else int(mus.get("capo", 0))) if is_fretted_layout else 0
    max_fret = args.max_fret if args.max_fret is not None else int(mus.get("max_fret", 12))
    subdivision = args.subdivision if args.subdivision is not None else int(mus.get("subdivision", 8))
    feel = args.feel or mus.get("feel") or "steady"
    pickup_slots = args.pickup_slots if args.pickup_slots is not None else int(mus.get("pickup_slots", 0))
    override_eighth_sec = args.override_eighth_sec if args.override_eighth_sec > 0 else float(mus.get("override_eighth_sec", 0.0))

    try:
        audio_path = resolve_audio_input(bundle, manifest, args.audio, args.stem, instrument=canon_inst)
    except FileNotFoundError as exc:
        emit_error(str(exc), hint="Extract the requested stem or pass --stem mix.", as_json=args.json)
        return 1
    if not audio_path.exists():
        emit_error(
            f"Audio file not found: {audio_path}",
            hint="Run tools/extract_audio.py first (with --stems if using --stem).",
            as_json=args.json,
        )
        return 1

    try:
        meter_num, meter_den = parse_meter(meter_str)
        tuning_label, _tuning_spec, open_strings = resolve_tuning(tuning_str)
        bar_slots = slots_per_measure(meter_num, meter_den, subdivision)
    except ValueError as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    extracted_dir = bundle / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    if args.refret_only:
        if not is_fretted_layout:
            emit_error(
                f"--refret-only is only valid for fretted layouts (current layout: {layout}).",
                as_json=args.json,
            )
            return 1
        quant_path = extracted_dir / "quantized_measures.json"
        if not quant_path.exists():
            emit_error(
                f"Missing {quant_path}",
                hint="Run tools/extract_notes.py without --refret-only first.",
                as_json=args.json,
            )
            return 1
        existing_quant = json.loads(quant_path.read_text(encoding="utf-8"))
        updated_quant, fm_used = refret_quantized_measures(
            existing_quant,
            manifest,
            open_strings=open_strings,
            max_fret=max_fret,
            capo=capo,
            meter_num=meter_num,
            meter_den=meter_den,
            subdivision=subdivision,
            fingering_model=args.fingering_model,
            fingering_weight=float(args.fingering_weight),
        )
        quant_path.write_text(json.dumps(updated_quant, indent=2) + "\n", encoding="utf-8")
        (extracted_dir / "analysis.json").write_text(
            json.dumps(updated_quant["analysis"], indent=2) + "\n", encoding="utf-8"
        )
        sec_map = {int(k): v for k, v in (mus.get("sections") or {}).items()}
        sec_sugg = updated_quant["analysis"].get("section_suggestions") or []
        compact_text = render_compact_view(
            updated_quant,
            sections=sec_map or {s["measure"]: s["label"] for s in sec_sugg},
        )
        score_view_path = extracted_dir / "score_view.txt"
        score_view_path.write_text(compact_text, encoding="utf-8")
        if args.json:
            emit_json(
                {
                    "status": "ok",
                    "refret_only": True,
                    "fingering_model": updated_quant["analysis"].get("fingering_model"),
                    "video_observations": len((manifest.get("video_positions") or {}).get("observations", [])),
                    "score_view_path": str(score_view_path),
                }
            )
        else:
            obs_n = len((manifest.get("video_positions") or {}).get("observations", []))
            print(
                f"Re-fretted {len(updated_quant['measures'])} measures in place "
                f"(video observations={obs_n}, fingering_model={'on' if fm_used else 'off'})."
            )
            print(f"Updated compact score view: {score_view_path}")
        return 0

    # Load audio & check A4=440Hz tuning offset (skip for unpitched percussion)
    y_orig, sr = librosa.load(str(audio_path), sr=44100, mono=True)
    duration_sec = float(len(y_orig) / sr)
    if args.no_tune_cal or is_percussion:
        y_analysis, tuning_cents, tuning_calibrated = y_orig, 0.0, False
    else:
        y_analysis, tuning_cents, tuning_calibrated = calibrate_audio_tuning(y_orig, sr, threshold_cents=15.0)

    analysis_wav = audio_path
    if tuning_calibrated:
        analysis_wav = extracted_dir / "calibrated_44k_mono.wav"
        sf.write(str(analysis_wav), y_analysis, sr)

    if is_fretted_layout:
        min_sounding_midi = min(open_strings) + capo
        max_sounding_midi = max(open_strings) + capo + max(max_fret + 5, 17)
    else:
        lo_m, hi_m = inst_profile.get("midi_range", (21, 108))
        min_sounding_midi, max_sounding_midi = int(lo_m), int(hi_m)

    if not args.json:
        cal_msg = f" [calibrated {tuning_cents:+.1f}c -> 440Hz]" if tuning_calibrated else (f" [tuning {tuning_cents:+.1f}c]" if not is_percussion else "")
        print(f"Running '{backend}' extraction ({canon_inst}) on {analysis_wav.name}{cal_msg} ...")
        if not is_percussion:
            print(
                f"  Range: sounding MIDI [{min_sounding_midi}..{max_sounding_midi}] "
                f"({midi_to_name(min_sounding_midi)}..{midi_to_name(max_sounding_midi)}), grid=1/{subdivision}"
            )

    notes_midi_path = Path(args.notes_midi).resolve() if args.notes_midi else None
    source_is_mix = str(mus.get("mix_type") or "solo") == "mix" and audio_path.name == "full_44k_mono.wav"
    try:
        raw_notes, midi_data, b_stats = run_backend(
            backend,
            analysis_wav=analysis_wav,
            y_analysis=y_analysis,
            sr=sr,
            min_sounding_midi=min_sounding_midi,
            max_sounding_midi=max_sounding_midi,
            capo=capo,
            is_guitar_layout=is_fretted_layout,
            is_percussion=is_percussion,
            open_strings=open_strings,
            max_fret=max_fret,
            onset_threshold=args.onset_threshold,
            frame_threshold=args.frame_threshold,
            min_note_ms=min(args.min_note_ms, 45.0) if backend in ("monophonic", "monophonic_ensemble", "swiftf0", "pyin", "rmvpe") else args.min_note_ms,
            midi_program=int(inst_profile.get("midi_program", 79)),
            dual_band=not args.no_dual_band,
            compute_cqt_fn=compute_cqt_confidences,
            dual_band_fn=run_dual_band_bass_pass,
            notes_midi=notes_midi_path,
            midi_track=args.midi_track,
            model_executable=args.model_executable,
            model_revision=args.model_revision,
            source_is_mix=source_is_mix,
        )
    except (ValueError, FileNotFoundError) as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    overtones_dropped = int(b_stats.get("overtones_suppressed", 0))
    bass_added = int(b_stats.get("bass_pass_added", 0))
    retriggers_merged = 0
    slide_tails_pruned = 0
    semitone_bleed_pruned = 0

    midi_path = extracted_dir / "basic_pitch.mid"
    midi_data.write(str(midi_path))

    # Polyphonic signal cleanup: CQT-attack-gated sustain stutter merger & slide-tail glitch pruning
    key_mismatch_info: dict[str, Any] | None = None
    cleanup_diatonic_pcs: set[int] | None = None
    if backend in ("polyphonic", "polyphonic_ensemble") and raw_notes:
        cqt_clean, ft_clean = compute_cqt_confidences(raw_notes, y_analysis, sr)
        raw_notes, retriggers_merged = merge_sustain_retriggers(raw_notes, cqt_clean, ft_clean)

        tmp_pc = Counter(NOTE_NAMES_SHARP[n["written_midi"] % 12] for n in raw_notes)
        cfg_k = str(mus.get("key_written") or "").strip()
        key_mismatch_info = detect_key_mismatch(tmp_pc, cfg_k) if cfg_k else None
        # Use best-fitting diatonic scale for glitch cleanup so genuine modal tones (e.g. #4 in Lydian) are preserved
        eff_key = (
            str(key_mismatch_info["suggested_key"])
            if key_mismatch_info
            else (cfg_k or (str(estimate_key_candidates(tmp_pc, top_k=1)[0]["key"]) if tmp_pc else "C"))
        )
        try:
            cleanup_diatonic_pcs = diatonic_pitch_classes(eff_key)
        except ValueError:
            cleanup_diatonic_pcs = None
        if is_fretted_layout and cleanup_diatonic_pcs:
            raw_notes, slide_tails_pruned = prune_slide_tail_glitches(
                raw_notes, y_analysis, sr, diatonic_pcs=cleanup_diatonic_pcs
            )

    # Pitch-class histograms & key candidates (skip for unpitched percussion)
    if is_percussion:
        sounding_pc = Counter(str(n.get("drum_part", "hit")) for n in raw_notes)
        written_pc = sounding_pc
        key_cands_written: list[dict[str, object]] = []
        key_cands_sounding: list[dict[str, object]] = []
        out_of_key_weak = 0
        for n in raw_notes:
            n["out_of_key"] = False
    else:
        sounding_pc = Counter(NOTE_NAMES_SHARP[n["sounding_midi"] % 12] for n in raw_notes)
        written_pc = Counter(NOTE_NAMES_SHARP[n["written_midi"] % 12] for n in raw_notes)
        key_cands_written = estimate_key_candidates(written_pc, top_k=4)
        key_cands_sounding = estimate_key_candidates(sounding_pc, top_k=4)
        if key_mismatch_info is None and mus.get("key_written"):
            key_mismatch_info = detect_key_mismatch(written_pc, str(mus.get("key_written")))

        ref_key = mus.get("key_written") or (str(key_cands_written[0]["key"]) if key_cands_written else "C")
        try:
            diatonic_pcs = diatonic_pitch_classes(ref_key)
        except ValueError:
            diatonic_pcs = set(range(12))
        out_of_key_weak = 0
        for n in raw_notes:
            is_ook = (n["written_midi"] % 12) not in diatonic_pcs
            n["out_of_key"] = bool(is_ook and float(n.get("cqt_confidence", 1.0)) < 0.48)
            if n["out_of_key"]:
                out_of_key_weak += 1

    raw_json_path = extracted_dir / "raw_notes.json"
    raw_json_path.write_text(json.dumps(raw_notes, indent=2) + "\n", encoding="utf-8")

    neural_beats = None if args.no_neural_beats else track_beats_neural(y_analysis, sr)
    pause_gaps = detect_pause_gaps(raw_notes, min_gap_sec=0.70)
    take_analysis = recommend_best_take(
        raw_notes, pause_gaps, duration_sec, beat_times=neural_beats["beats"] if neural_beats else None
    )

    # Rhythm grid: either lock onto a shared master grid (--grid-from) for synchronized
    # multi-part band transcription, or estimate independently from audio.
    shared_master_measures: int | None = None
    if args.grid_from:
        gf_path = Path(args.grid_from).resolve()
        if gf_path.is_dir():
            gf_path = gf_path / "extracted" / "quantized_measures.json"
        if not gf_path.is_file():
            emit_error(f"--grid-from file not found: {gf_path}", as_json=args.json)
            return 1
        master_q = json.loads(gf_path.read_text(encoding="utf-8"))
        m_measures = master_q.get("measures") or []
        m_grid = dict((master_q.get("analysis") or {}).get("grid") or {})
        m_sub = int((master_q.get("analysis") or {}).get("subdivision") or subdivision)
        if not m_measures:
            emit_error(f"--grid-from has no measures: {gf_path}", as_json=args.json)
            return 1
        shared_master_measures = len(m_measures)
        # Build exact per-slot timestamps matching this part's bar_slots on every master measure
        m_slot_times: list[float] = []
        base_slot_sec = float(m_grid.get("slot_sec", m_grid.get("eighth_sec", 0.25))) * (m_sub / float(subdivision))
        for m_idx, mm in enumerate(m_measures):
            ms = mm.get("slots") or []
            t0 = float(mm.get("start_sec", ms[0]["time_sec"] if ms else 0.0))
            if m_idx + 1 < len(m_measures):
                t1 = float(m_measures[m_idx + 1].get("start_sec", t0 + bar_slots * base_slot_sec))
            else:
                t1 = t0 + bar_slots * base_slot_sec
            if t1 <= t0 + 0.05:
                t1 = t0 + bar_slots * base_slot_sec
            for s_i in range(bar_slots):
                m_slot_times.append(t0 + (t1 - t0) * (s_i / float(bar_slots)))
        grid_info = {
            **m_grid,
            "slot_sec": round(base_slot_sec, 5),
            "subdivision": subdivision,
            "grid_mode": "shared_master_grid",
            "shared_grid_from": str(gf_path),
            "dynamic_grid_active": True,
        }
        dynamic_times = m_slot_times
        slot_sec = float(grid_info["slot_sec"])
        anchor = float(grid_info.get("grid_anchor_sec", m_slot_times[0] if m_slot_times else 0.0))
    else:
        grid_info = estimate_rhythm_grid(
            raw_notes,
            y_analysis,
            sr,
            meter_num,
            meter_den,
            subdivision=subdivision,
            feel=feel,
            override_eighth_sec=override_eighth_sec,
            enable_local_tracking=not args.no_local_grid,
            pause_gaps=pause_gaps,
            harmonic_cycle=None if is_percussion else estimate_harmonic_cycle(y_analysis, sr),
            neural_beats=neural_beats,
        )
        dynamic_times = grid_info.pop("dynamic_slot_times", None)
        slot_sec = grid_info["slot_sec"]
        anchor = grid_info["grid_anchor_sec"]

    slots: dict[int, list[dict[str, Any]]] = {}
    dyn_arr = np.array(dynamic_times, dtype=float) if dynamic_times else None
    sixteenth_demoted = 0
    sixteenth_snap_tol = float(args.sixteenth_snap_tol)
    nearest_idx: list[int] = []
    for n in raw_notes:
        if dyn_arr is not None and dyn_arr.size > 0:
            nearest_idx.append(int(np.argmin(np.abs(dyn_arr - n["start"]))))
        else:
            nearest_idx.append(int(round((n["start"] - anchor) / slot_sec)))
    # Onset times already claiming each slot (so demotion never merges two distinct attacks).
    # A strum's spread may merge, but a melodic step (<= 2 semitones) must not collapse into a cluster.
    slot_onsets: dict[int, list[tuple[float, int]]] = {}
    for k, n in zip(nearest_idx, raw_notes):
        slot_onsets.setdefault(k, []).append((float(n["start"]), int(n["written_midi"])))
    for n, near in zip(raw_notes, nearest_idx):
        raw_idx = snap_prefer_eighth(near, float(n["start"]), dyn_arr, anchor, slot_sec, subdivision, sixteenth_snap_tol)
        if raw_idx[1] and any(
            abs(t - float(n["start"])) > 0.045 and abs(m - int(n["written_midi"])) <= 2
            for t, m in slot_onsets.get(raw_idx[0], [])
        ):
            raw_idx = (near, False)
        if raw_idx[1]:
            sixteenth_demoted += 1
        idx = raw_idx[0] + pickup_slots
        if idx < 0:
            idx = 0
        end_sec = min(float(n["end"]), duration_sec)
        if dyn_arr is not None and dyn_arr.size and end_sec <= dyn_arr[-1]:
            end_idx = int(np.argmin(np.abs(dyn_arr - end_sec)))
        elif dyn_arr is not None and dyn_arr.size:
            end_idx = len(dyn_arr) - 1 + round((end_sec - dyn_arr[-1]) / slot_sec)
        else:
            end_idx = round((end_sec - anchor) / slot_sec)
        dur_slots = max(1, end_idx + pickup_slots - idx)
        dur_eighths = max(1, int(round(dur_slots / (subdivision / 8.0))))
        slots.setdefault(idx, []).append({**n, "slot": idx, "dur_slots": dur_slots, "dur_eighths": dur_eighths})

    pickup_info = detect_pickup_suggestion(slots, bar_slots, open_strings)

    max_slot = max(slots.keys()) if slots else 0
    if layout in ("piano-grand-staff", "lead-sheet", "bass-staff") and slots:
        max_slot = max(start + note["dur_slots"] - 1 for start, notes in slots.items() for note in notes)
    num_measures = shared_master_measures if shared_master_measures is not None else ((max_slot // bar_slots) + 1)
    total_slots = num_measures * bar_slots

    is_monophonic_backend = backend in ("monophonic", "monophonic_ensemble", "swiftf0", "pyin", "rmvpe")
    dedup_slot_lists: list[list[dict[str, Any]]] = []
    for g_idx in range(total_slots):
        events = slots.get(g_idx, [])
        slot_list, n_pruned = deduplicate_slot_notes(
            events,
            is_monophonic=is_monophonic_backend,
            is_fretted_layout=is_fretted_layout,
            diatonic_pcs=cleanup_diatonic_pcs,
        )
        semitone_bleed_pruned += n_pruned
        dedup_slot_lists.append(slot_list)

    fingering_model_used = False
    tuning_candidates: list[dict[str, Any]] = []
    if is_fretted_layout:
        priors = video_position_priors(
            (manifest.get("video_positions") or {}).get("observations", []),
            len(dedup_slot_lists),
            lambda g: (
                float(dyn_arr[min(max(g - pickup_slots, 0), dyn_arr.size - 1)])
                if dyn_arr is not None and dyn_arr.size > 0
                else anchor + (g - pickup_slots) * slot_sec
            ),
        )
        tuning_candidates = (
            rank_tunings(dedup_slot_lists, max_fret=max_fret, y=y_analysis, sr=sr, capo=capo)
            if len(open_strings) == 6 and not args.no_tuning_rank
            else []
        )
        fingering_dists = None
        if args.fingering_model == "on" or (args.fingering_model == "auto" and tuning_is_trusted(list(open_strings))):
            fingering_dists = fingering_logprobs(
                dedup_slot_lists, list(open_strings), capo, beat_group_slots(meter_num, meter_den, subdivision)
            )
        fingering_model_used = fingering_dists is not None
        optimized_slots, _ = assign_guitar_frets_viterbi(
            dedup_slot_lists,
            open_strings,
            max_fret=max_fret,
            max_span=5,
            position_priors=priors,
            fingering_dists=fingering_dists,
            fingering_weight=float(args.fingering_weight),
        )
        detect_legato_articulations(optimized_slots)
        detect_parallel_slides(optimized_slots)
    else:
        optimized_slots = dedup_slot_lists

    measures: list[dict[str, Any]] = []
    for m in range(num_measures):
        m_slots = []
        bar_start_idx = m * bar_slots
        bar_start_sec = (
            dynamic_times[bar_start_idx]
            if (dynamic_times and bar_start_idx < len(dynamic_times))
            else (anchor + (bar_start_idx - pickup_slots) * slot_sec)
        )
        for s in range(bar_slots):
            g_idx = bar_start_idx + s
            t_sec = (
                dynamic_times[g_idx]
                if (dynamic_times and g_idx < len(dynamic_times))
                else (anchor + (g_idx - pickup_slots) * slot_sec)
            )
            slot_notes = []
            for e in optimized_slots[g_idx]:
                slot_notes.append(
                    {
                        "written_midi": e["written_midi"],
                        "written_name": e["written_name"],
                        "sounding_name": e["sounding_name"],
                        "drum_part": e.get("drum_part"),
                        "dur_eighths": e["dur_eighths"],
                        "dur_slots": e["dur_slots"],
                        "amplitude": e["amplitude"],
                        "cqt_confidence": e.get("cqt_confidence", e["amplitude"]),
                        "low_confidence": bool(e.get("low_confidence", False)),
                        "out_of_key": bool(e.get("out_of_key", False)),
                        "articulation": e.get("articulation"),
                        "slide_approach": bool(e.get("slide_approach", False)),
                        "source_pass": e.get("source_pass", backend),
                        "start_sec": e["start"],
                        "string": e.get("string"),
                        "fret": e.get("fret"),
                    }
                )
            m_slots.append(
                {
                    "beat_eighth": s + 1,
                    "slot_index": s + 1,
                    "time_sec": round(max(0.0, float(t_sec)), 3),
                    "notes": slot_notes,
                }
            )
        measure = {"measure": m + 1, "start_sec": round(max(0.0, float(bar_start_sec)), 3), "slots": m_slots}
        next_bar_idx = bar_start_idx + bar_slots
        if feel == "rubato" and dynamic_times and next_bar_idx < len(dynamic_times):
            elapsed = float(dynamic_times[next_bar_idx]) - float(bar_start_sec)
            if elapsed > 0:
                measure["quarter_bpm"] = round(60.0 * bar_slots / (subdivision / 4) / elapsed, 2)
        measures.append(measure)

    section_suggestions = suggest_sections(measures)
    onset_collisions = grid_onset_collisions(raw_notes, [float(sl["time_sec"]) for mm in measures for sl in mm["slots"]])
    # Beat-level rhythm grammar (swing ratio + triplet beats)
    group_sz = beat_group_slots(meter_num, meter_den, subdivision)
    beat_times_for_grammar = [
        float(m["slots"][s]["time_sec"])
        for m in measures
        for s in range(0, len(m["slots"]), max(1, group_sz))
    ]
    if measures:
        last_slots = measures[-1]["slots"]
        if last_slots:
            beat_times_for_grammar.append(float(last_slots[-1]["time_sec"]) + slot_sec)
    rhythm_grammar = analyze_rhythm_grammar(
        [float(n["start"]) for n in raw_notes],
        beat_times_for_grammar,
        beats_per_bar=max(1, bar_slots // max(1, group_sz)),
    )
    meter_candidates = (
        estimate_meter_candidates(raw_notes, anchor_sec=anchor, quarter_sec=grid_info["eighth_sec"] * 2.0)
        if not is_percussion and meter_den == 4
        else []
    )

    warnings: list[str] = []
    if tuning_calibrated:
        warnings.append(
            f"Source audio tuning offset {tuning_cents:+.1f} cents from A4=440Hz; pitch-calibrated for analysis."
        )
    pulse_meter = (
        suggest_meter_from_pulse(neural_beats, raw_notes, grid_info.get("harmonic_cycle"))
        if not is_percussion
        else None
    )
    mix_wav = bundle / "audio" / "full_44k_mono.wav"
    beat_division = (
        estimate_beat_division(raw_notes, mix_wav if mix_wav.is_file() else audio_path)
        if not is_percussion
        else None
    )
    if len(tuning_candidates) >= 2:
        best_t = tuning_candidates[0]
        cur = next((t for t in tuning_candidates if list(TUNINGS[t["tuning"]]) == list(open_strings)), None)
        if cur is not None and best_t["tuning"] != cur["tuning"] and cur["score"] - best_t["score"] >= 0.25:
            ambiguous = [t["tuning"] for t in tuning_candidates if t.get("ambiguous_with_best")]
            if len(ambiguous) >= 2:
                warnings.append(
                    f"Tuning evidence (playability + open-string drones) is ambiguous between {ambiguous}; "
                    "ask the player or check the video before choosing."
                )
            warnings.append(
                f"Tuning {best_t['tuning']} plays these notes more naturally (score {best_t['score']} vs "
                f"{cur['score']} for configured {cur['tuning']}; open strings {best_t['open_string_ratio']:.0%}, "
                f"dropped {best_t['dropped_notes']}). Verify on video/with the player, then re-run with --tuning {best_t['tuning']}."
            )
    if pulse_meter and pulse_meter.get("meter") and pulse_meter["meter"] != meter_str:
        warnings.append(
            f"Beat pulse suggests {pulse_meter['meter']} ({pulse_meter['subdivision']} subdivision: "
            f"ternary {pulse_meter['ternary_mass']} vs binary {pulse_meter['binary_mass']}; beats/bar votes "
            f"{pulse_meter['beats_per_bar_votes']}) instead of configured {meter_str}. Re-run with --meter {pulse_meter['meter']}."
        )
    if beat_division and beat_division["division"] != "ambiguous":
        compound_cfg = meter_den == 8 and meter_num % 3 == 0
        if beat_division["division"] == "ternary" and not compound_cfg:
            warnings.append(
                f"Running notes group in threes (tatum {beat_division['tatum_sec']}s, ternary score "
                f"{beat_division['ternary_score']}): this looks like {beat_division['meter']}, not {meter_str}. "
                f"Re-run with --meter {beat_division['meter']}."
            )
        elif beat_division["division"] == "binary" and compound_cfg:
            warnings.append(
                f"Running notes group in twos (ternary score {beat_division['ternary_score']}), which contradicts "
                f"compound {meter_str}. Check the meter (--meter 4/4 or 2/4)."
            )
    if len(meter_candidates) >= 2:
        top_m, second_m = meter_candidates[0], meter_candidates[1]
        if top_m["meter"] != meter_str and (float(top_m["score"]) - float(second_m["score"])) >= 0.08:
            warnings.append(
                f"Harmonic/accent periodicity favors {top_m['meter']} (score {top_m['score']}) over configured "
                f"{meter_str} (score {second_m['score']}). Check if this is a {top_m['meter']} groove (--meter {top_m['meter']})."
            )
    if grid_info["timing_residual_std_ms"] > 38.0 and feel == "steady":
        warnings.append(
            f"High timing drift even after local tracking (std={grid_info['timing_residual_std_ms']}ms). "
            "Performance may be rubato or have 16th-note subdivisions; consider --feel rubato or --subdivision 16."
        )
    if pickup_slots == 0 and pickup_info["suggested_pickup_slots"] > 0:
        warnings.append(
            f"Downbeat energy peaks at slot +{pickup_info['suggested_pickup_slots']} "
            f"(share {pickup_info['best_phase_share']} vs {pickup_info['phase_zero_share']}). "
            f"Check Bar 1 for a pickup/anacrusis (--pickup-slots {pickup_info['suggested_pickup_slots']})."
        )
    low_conf_count = sum(1 for n in raw_notes if n.get("low_confidence"))
    if raw_notes and (low_conf_count / len(raw_notes)) > 0.25:
        warnings.append(
            f"{low_conf_count}/{len(raw_notes)} notes have low confidence; consider inspecting audio or trying a specialized backend."
        )
    if pause_gaps:
        gap_str = ", ".join(f"{g['start_sec']:.1f}s..{g['end_sec']:.1f}s ({g['duration_sec']:.2f}s)" for g in pause_gaps[:3])
        if take_analysis and take_analysis.get("best_take"):
            bt = take_analysis["best_take"]
            warnings.append(
                f"Detected {len(pause_gaps)} interior pause/silence gap(s): [{gap_str}] splitting {len(take_analysis['takes'])} takes. "
                f"Cleanest take is Take {bt['take_index']} [{bt['start_sec']:.2f}s..{bt['end_sec']:.2f}s] "
                f"(std={bt['timing_std_ms']}ms, hesitations={bt['micro_hesitations']}). "
                f"Trim with: tools/extract_audio.py <bundle> --start {bt['start_sec']:.2f} --end {bt['end_sec']:.2f}"
            )
        else:
            warnings.append(
                f"Detected {len(pause_gaps)} interior pause/silence gap(s): [{gap_str}]. "
                "If the recording contains multiple takes or a restart, trim to one clean take with `tools/extract_audio.py <bundle> --start S --end E`."
            )
    if key_mismatch_info:
        warnings.append(
            f"Pitch classes fit {key_mismatch_info['suggested_key']} / {key_mismatch_info['suggested_relative_minor']} "
            f"({key_mismatch_info['suggested_coverage']:.0%} diatonic) better than configured {key_mismatch_info['configured_key']} "
            f"({key_mismatch_info['configured_coverage']:.0%}): {key_mismatch_info['gained_pitch_classes']} vs {key_mismatch_info['lost_pitch_classes']}."
        )

    analysis = {
        "audio_source": str(audio_path.relative_to(bundle)) if audio_path.is_relative_to(bundle) else str(audio_path),
        "audio_sha256": fingerprint(audio_path),
        "audio_duration_sec": round(duration_sec, 3),
        "instrument": canon_inst,
        "backend": backend,
        "model_revision": b_stats.get("model_revision"),
        "layout": layout,
        "midi_range_used": [min_sounding_midi, max_sounding_midi],
        "tuning_offset_cents": tuning_cents,
        "tuning_calibrated": tuning_calibrated,
        "meter": meter_str,
        "subdivision": subdivision,
        "feel": feel,
        "pickup_slots": pickup_slots,
        "tuning": tuning_label if is_fretted_layout else None,
        "capo": capo,
        "max_fret": max_fret if is_fretted_layout else None,
        "open_strings_written": [midi_to_name(m) for m in open_strings] if is_fretted_layout else [],
        "open_strings_sounding": [midi_to_name(m + capo) for m in open_strings] if is_fretted_layout else [],
        "total_detected_notes": len(raw_notes),
        "bass_pass_added": bass_added,
        "overtones_suppressed": overtones_dropped,
        "retriggers_merged": retriggers_merged,
        "slide_tails_pruned": slide_tails_pruned,
        "sixteenth_onsets_demoted_to_eighth": sixteenth_demoted,
        "fingering_model": FINGERING_MODEL_ID if fingering_model_used else None,
        "semitone_bleed_pruned": semitone_bleed_pruned,
        "low_confidence_notes": low_conf_count,
        "out_of_key_weak_notes": out_of_key_weak,
        "estimated_measures": num_measures,
        "grid": grid_info,
        "sounding_pitch_classes": sounding_pc.most_common(),
        "written_pitch_classes": written_pc.most_common(),
        "key_candidates_written": key_cands_written,
        "key_candidates_sounding": key_cands_sounding,
        "section_suggestions": section_suggestions,
        "meter_candidates": meter_candidates,
        "pulse_meter_suggestion": pulse_meter,
        "beat_division": beat_division,
        "grid_onset_collisions": onset_collisions,
        "rhythm_grammar": rhythm_grammar,
        "tuning_candidates": tuning_candidates,
        "diagnostics": {
            "global_timing_residual_std_ms": grid_info["global_timing_residual_std_ms"],
            "timing_residual_std_ms": grid_info["timing_residual_std_ms"],
            "pickup_analysis": pickup_info,
            "pause_gaps": pause_gaps,
            "take_analysis": take_analysis,
            "key_mismatch": key_mismatch_info,
            "warnings": warnings,
        },
    }

    quant_payload = {"analysis": analysis, "measures": measures}
    (extracted_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    (extracted_dir / "quantized_measures.json").write_text(json.dumps(quant_payload, indent=2) + "\n", encoding="utf-8")

    sec_map = {int(k): v for k, v in (mus.get("sections") or {}).items()}
    compact_text = render_compact_view(quant_payload, sections=sec_map or {s["measure"]: s["label"] for s in section_suggestions})
    score_view_path = extracted_dir / "score_view.txt"
    score_view_path.write_text(compact_text, encoding="utf-8")

    mus["instrument"] = canon_inst
    mus["backend"] = backend
    mus["meter"] = meter_str
    _record_fact_provenance(manifest, args, meter_str, tuning_label, key_cands_written, key_cands_sounding, is_percussion)
    mus["tuning"] = tuning_label
    mus["capo"] = capo
    mus["max_fret"] = max_fret
    mus["subdivision"] = subdivision
    mus["feel"] = feel
    mus["pickup_slots"] = pickup_slots
    if args.stem:
        mus["stem"] = args.stem
    if override_eighth_sec > 0:
        mus["override_eighth_sec"] = override_eighth_sec
    manifest["artifacts"]["basic_pitch_mid"] = str(midi_path.relative_to(bundle))
    manifest["artifacts"]["raw_notes"] = str(raw_json_path.relative_to(bundle))
    manifest["artifacts"]["quantized_measures"] = "extracted/quantized_measures.json"
    manifest["artifacts"]["score_view"] = "extracted/score_view.txt"
    stage_params = {
        "instrument": canon_inst,
        "backend": backend,
        "model_revision": b_stats.get("model_revision"),
        "meter": meter_str,
        "tuning": tuning_label,
        "capo": capo,
        "max_fret": max_fret,
        "subdivision": subdivision,
        "feel": feel,
        "pickup_slots": pickup_slots,
        "override_eighth_sec": override_eighth_sec,
        "tune_cal": not args.no_tune_cal,
        "dual_band": not args.no_dual_band,
        "local_grid": not args.no_local_grid,
        "midi_track": args.midi_track,
    }
    hash_inputs = [audio_path] + ([notes_midi_path] if notes_midi_path is not None else [])
    record_stage(manifest, "extract_notes", compute_stage_hash(hash_inputs, stage_params), stage_params)
    save_manifest(bundle, manifest)

    if args.json:
        emit_json({"status": "ok", "analysis": analysis, "score_view_path": str(score_view_path)})
    else:
        print(json.dumps(analysis, indent=2))
        print(f"\nSaved compact score view: {score_view_path}")
        if warnings:
            print("\nDiagnostics / Warnings:")
            for w in warnings:
                print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
