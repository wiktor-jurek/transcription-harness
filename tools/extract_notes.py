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

from backends import extract_monophonic, extract_percussion, extract_polyphonic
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
) -> tuple[list[float], list[float], float, float, bool]:
    """Track smooth per-bar human tempo drift via DP phase-locking.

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

    # Candidate per-bar timing drift offsets in seconds (allow up to +/- 1.5 slots drift over a song)
    max_drift = min(0.45, 1.5 * slot_sec)
    offsets = np.linspace(-max_drift, max_drift, 41)
    n_states = len(offsets)
    max_bar_step = min(0.08, 0.35 * slot_sec)  # Max change from bar m-1 to bar m

    # Precompute emission score for each bar m and offset state j
    emit = np.zeros((num_bars, n_states), dtype=float)
    sigma = 0.18 * slot_sec
    for m in range(num_bars):
        b0 = anchor_t + m * bar_dur - 0.5 * slot_sec
        b1 = anchor_t + (m + 1) * bar_dur + 0.5 * slot_sec
        bar_onsets = arr[(arr >= b0) & (arr <= b1)]
        if bar_onsets.size == 0:
            # Tiny preference for 0 drift in silent bars
            emit[m] = -0.05 * (offsets / max(slot_sec, 1e-3)) ** 2
            continue
        for j, d in enumerate(offsets):
            res = ((bar_onsets - (anchor_t + d) + 0.5 * slot_sec) % slot_sec) - 0.5 * slot_sec
            emit[m, j] = float(np.sum(np.exp(-0.5 * (res / sigma) ** 2))) - 0.03 * (d / slot_sec) ** 2

    # DP forward pass maximizing alignment score minus smooth transition cost
    dp = np.full((num_bars, n_states), -1e9, dtype=float)
    back = np.zeros((num_bars, n_states), dtype=int)
    # Anchor bar 0 gently near 0 offset
    dp[0] = emit[0] - 0.8 * (offsets / slot_sec) ** 2

    diff_mat = np.abs(offsets[:, None] - offsets[None, :])  # [cur, prev]
    step_allowed = diff_mat <= max_bar_step + 1e-9
    trans_pen = 3.2 * (diff_mat / slot_sec) ** 2

    for m in range(1, num_bars):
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
        for s in range(bar_slots):
            slot_times.append(t_start + (t_end - t_start) * (s / bar_slots))

    st_arr = np.array(slot_times, dtype=float)
    nearest_idx = np.argmin(np.abs(st_arr[:, None] - arr[None, :]), axis=0)
    local_res = arr - st_arr[nearest_idx]
    local_std_ms = round(float(np.std(local_res) * 1000.0), 1)

    # Activate local elastic grid only when it meaningfully improves onset alignment
    active = local_std_ms < global_std_ms * 0.92 and (global_std_ms - local_std_ms) >= 3.0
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
            step_cost = 0.0 if fret == 0 else (1.4 + 0.32 * fret)
            used_strings.add(string_num)
            chosen.append((pitches[i], string_num, fret))
            search(i + 1, used_strings, chosen, cost + step_cost)
            chosen.pop()
            used_strings.remove(string_num)

    search(0, set(), [], 0.0)
    results.sort(key=lambda item: item[1])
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


def assign_guitar_frets_viterbi(
    slot_event_lists: list[list[dict[str, Any]]],
    open_strings: list[int],
    max_fret: int = 12,
    max_span: int = 5,
    initial_pos: float = 2.0,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, int]]]:
    """Global Viterbi / Dynamic Programming guitar fret optimizer across all slots."""
    pruned_slots: list[list[dict[str, Any]]] = []
    voicing_lattice: list[list[tuple[list[tuple[int, int, int]], float, float]]] = []

    for events in slot_event_lists:
        dedup = list(events)
        voicings = enumerate_chord_voicings([e["written_midi"] for e in dedup], open_strings, max_fret=max_fret, max_span=max_span)
        while len(dedup) > 1 and not voicings:
            if len(dedup) > 2:
                drop_cand = min(dedup[1:-1], key=lambda x: x["amplitude"])
            else:
                drop_cand = min(dedup, key=lambda x: x["amplitude"])
            dedup = [e for e in dedup if e is not drop_cand]
            voicings = enumerate_chord_voicings([e["written_midi"] for e in dedup], open_strings, max_fret=max_fret, max_span=max_span)

        if not voicings:
            voicings = [([], 50.0, initial_pos)]

        pruned_slots.append(dedup)
        voicing_lattice.append(voicings)

    n = len(voicing_lattice)
    if n == 0:
        return [], []

    dp_cost: list[list[float]] = []
    dp_back: list[list[int]] = []
    dp_hand: list[list[float]] = []

    c0: list[float] = []
    h0: list[float] = []
    for _asgn, static_cost, hpos in voicing_lattice[0]:
        eff_pos = hpos if hpos > 0 else initial_pos
        shift_pen = 0.45 * abs(hpos - initial_pos) if hpos > 0 else 0.0
        c0.append(static_cost + shift_pen)
        h0.append(eff_pos)
    dp_cost.append(c0)
    dp_back.append([-1] * len(c0))
    dp_hand.append(h0)

    for t in range(1, n):
        prev_voicings = voicing_lattice[t - 1]
        prev_events = pruned_slots[t - 1]
        ringing_pitches = {
            e["written_midi"] for e in prev_events if int(e.get("dur_slots", e.get("dur_eighths", 1))) > 1
        }
        cur_voicings = voicing_lattice[t]
        cur_costs: list[float] = []
        cur_back: list[int] = []
        cur_hand: list[float] = []

        for asgn, static_cost, hpos in cur_voicings:
            cur_strings = {s for (_, s, _) in asgn}
            best_total = float("inf")
            best_prev = 0
            best_pos = initial_pos

            for pi, (p_asgn, _, _) in enumerate(prev_voicings):
                prev_pos = dp_hand[t - 1][pi]
                shift = 0.5 * abs(hpos - prev_pos) if hpos > 0 else 0.0

                sustain_pen = 0.0
                if ringing_pitches and cur_strings:
                    cur_by_str = {s: p for (p, s, _) in asgn}
                    for (pp, ps, _) in p_asgn:
                        if pp in ringing_pitches and ps in cur_by_str and cur_by_str[ps] != pp:
                            sustain_pen += 2.0

                cand_total = dp_cost[t - 1][pi] + static_cost + shift + sustain_pen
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

    chosen_indices = [0] * n
    chosen_indices[-1] = int(np.argmin(dp_cost[-1]))
    for t in range(n - 2, -1, -1):
        chosen_indices[t] = dp_back[t + 1][chosen_indices[t + 1]]

    final_frets: list[dict[str, int]] = []
    for t in range(n):
        asgn, _, _ = voicing_lattice[t][chosen_indices[t]]
        lookup = {p: (s, f) for (p, s, f) in asgn}
        for e in pruned_slots[t]:
            sf = lookup.get(e["written_midi"])
            e["string"] = sf[0] if sf else None
            e["fret"] = sf[1] if sf else None
            if sf:
                final_frets.append({"written_midi": e["written_midi"], "string": sf[0], "fret": sf[1]})

    return pruned_slots, final_frets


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
            clustered, anchor_t, slot_sec, bar_slots, duration_sec
        )
        if local_active:
            dynamic_slot_times = slot_times
            grid_mode = "phrase_local_dp"

    dotted_q_bpm = 60.0 / (best_step * 3.0) if meter_den == 8 else 60.0 / (best_step * 2.0)
    quarter_bpm = 60.0 / (best_step * 2.0)

    return {
        "librosa_raw_bpm": round(raw_bpm, 2),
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


def resolve_audio_input(bundle: Path, manifest: dict[str, Any], audio_arg: str | None, stem_arg: str | None) -> Path:
    if audio_arg:
        return Path(audio_arg).resolve()
    stem_name = stem_arg or manifest["musical"].get("stem")
    stems_map = manifest.get("artifacts", {}).get("stems") or {}
    if stem_name and stem_name in stems_map:
        cand = bundle / stems_map[stem_name]
        if cand.exists():
            return cand
    if stem_name and (bundle / "audio" / "stems").exists():
        matches = list((bundle / "audio" / "stems").rglob(f"{stem_name}.wav"))
        if matches:
            return matches[0]
    return bundle / "audio" / "full_44k_mono.wav"


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract notes/hits via pluggable backends (polyphonic, monophonic, percussion)")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--audio", help="Specific WAV path (overrides --stem and default mono WAV)")
    parser.add_argument("--stem", help="Demucs stem name to transcribe (e.g. other, vocals, bass, drums)")
    parser.add_argument("--instrument", help="Instrument name (e.g. acoustic-guitar, tin-whistle, piano, drum-kit, fiddle, voice)")
    parser.add_argument("--backend", choices=sorted(VALID_BACKENDS), help="Extraction backend: auto, polyphonic, monophonic, percussion")
    parser.add_argument("--meter", help="Meter as NUM/DEN (default: from manifest.json or 4/4)")
    parser.add_argument("--tuning", help=f"String tuning name ({', '.join(sorted(TUNINGS))}) or pitches 'D2,A2,...'")
    parser.add_argument("--capo", type=int, help="Capo fret (default: from manifest.json or 0)")
    parser.add_argument("--max-fret", type=int, help="Maximum playable fret above capo (default: from manifest.json or 12)")
    parser.add_argument("--subdivision", type=int, choices=[8, 16], help="Quantization grid: 8 (eighths) or 16 (sixteenths)")
    parser.add_argument("--feel", choices=["steady", "rubato"], help="Timing grid mode: steady or rubato")
    parser.add_argument("--pickup-slots", type=int, help="Shift anchor by N leading pickup slots (default: 0)")
    parser.add_argument("--onset-threshold", type=float, default=0.5, help="Polyphonic onset threshold")
    parser.add_argument("--frame-threshold", type=float, default=0.35, help="Polyphonic frame threshold")
    parser.add_argument("--min-note-ms", type=float, default=65.0, help="Minimum note duration in ms")
    parser.add_argument("--override-eighth-sec", type=float, default=0.0, help="Manual eighth-note duration in seconds")
    parser.add_argument("--no-tune-cal", action="store_true", help="Disable automatic A4=440Hz tuning calibration")
    parser.add_argument("--no-dual-band", action="store_true", help="Disable low-pass bass recovery pass")
    parser.add_argument("--no-local-grid", action="store_true", help="Disable phrase-local DP tempo drift tracking")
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
    if layout == "drum-kit":
        backend = "percussion"

    meter_str = args.meter or mus.get("meter") or "4/4"
    tuning_str = args.tuning or mus.get("tuning") or str(inst_profile.get("tuning", "EADGBE"))
    is_fretted_layout = layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab")
    capo = (args.capo if args.capo is not None else int(mus.get("capo", 0))) if is_fretted_layout else 0
    max_fret = args.max_fret if args.max_fret is not None else int(mus.get("max_fret", 12))
    subdivision = args.subdivision if args.subdivision is not None else int(mus.get("subdivision", 8))
    feel = args.feel or mus.get("feel") or "steady"
    pickup_slots = args.pickup_slots if args.pickup_slots is not None else int(mus.get("pickup_slots", 0))
    override_eighth_sec = args.override_eighth_sec if args.override_eighth_sec > 0 else float(mus.get("override_eighth_sec", 0.0))

    audio_path = resolve_audio_input(bundle, manifest, args.audio, args.stem)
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

    # Load audio & check A4=440Hz tuning offset (skip for unpitched percussion)
    y_orig, sr = librosa.load(str(audio_path), sr=44100, mono=True)
    duration_sec = float(len(y_orig) / sr)
    if args.no_tune_cal or backend == "percussion":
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
        cal_msg = f" [calibrated {tuning_cents:+.1f}c -> 440Hz]" if tuning_calibrated else (f" [tuning {tuning_cents:+.1f}c]" if backend != "percussion" else "")
        print(f"Running '{backend}' extraction ({canon_inst}) on {analysis_wav.name}{cal_msg} ...")
        if backend != "percussion":
            print(
                f"  Range: sounding MIDI [{min_sounding_midi}..{max_sounding_midi}] "
                f"({midi_to_name(min_sounding_midi)}..{midi_to_name(max_sounding_midi)}), grid=1/{subdivision}"
            )

    if backend == "percussion":
        raw_notes, midi_data, b_stats = extract_percussion(y_analysis, sr)
    elif backend == "monophonic":
        raw_notes, midi_data, b_stats = extract_monophonic(
            y_analysis,
            sr,
            min_sounding_midi=min_sounding_midi,
            max_sounding_midi=max_sounding_midi,
            capo=capo,
            min_note_ms=min(args.min_note_ms, 45.0),
            midi_program=int(inst_profile.get("midi_program", 79)),
            compute_cqt_fn=compute_cqt_confidences,
        )
    else:
        raw_notes, midi_data, b_stats = extract_polyphonic(
            analysis_wav,
            y_analysis,
            sr,
            min_sounding_midi=min_sounding_midi,
            max_sounding_midi=max_sounding_midi,
            capo=capo,
            is_guitar_layout=is_fretted_layout,
            open_strings=open_strings,
            max_fret=max_fret,
            onset_threshold=args.onset_threshold,
            frame_threshold=args.frame_threshold,
            min_note_ms=args.min_note_ms,
            dual_band=not args.no_dual_band,
            compute_cqt_fn=compute_cqt_confidences,
            dual_band_fn=run_dual_band_bass_pass,
        )

    overtones_dropped = int(b_stats.get("overtones_suppressed", 0))
    bass_added = int(b_stats.get("bass_pass_added", 0))

    midi_path = extracted_dir / "basic_pitch.mid"
    midi_data.write(str(midi_path))

    # Pitch-class histograms & key candidates (skip for unpitched percussion)
    if backend == "percussion":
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

    # Rhythm grid (steady + phrase-local DP drift tracking, or rubato beat track)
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
    )
    dynamic_times: list[float] | None = grid_info.pop("dynamic_slot_times", None)
    slot_sec = grid_info["slot_sec"]
    anchor = grid_info["grid_anchor_sec"]

    slots: dict[int, list[dict[str, Any]]] = {}
    dyn_arr = np.array(dynamic_times, dtype=float) if dynamic_times else None
    for n in raw_notes:
        if dyn_arr is not None and dyn_arr.size > 0:
            idx = int(np.argmin(np.abs(dyn_arr - n["start"]))) + pickup_slots
        else:
            idx = int(round((n["start"] - anchor) / slot_sec)) + pickup_slots
        if idx < 0:
            idx = 0
        dur_slots = max(1, int(round(n["duration"] / slot_sec)))
        dur_slots = min(dur_slots, bar_slots)
        dur_eighths = max(1, int(round(dur_slots / (subdivision / 8.0))))
        slots.setdefault(idx, []).append({**n, "slot": idx, "dur_slots": dur_slots, "dur_eighths": dur_eighths})

    pickup_info = detect_pickup_suggestion(slots, bar_slots, open_strings)

    max_slot = max(slots.keys()) if slots else 0
    num_measures = (max_slot // bar_slots) + 1
    total_slots = num_measures * bar_slots

    dedup_slot_lists: list[list[dict[str, Any]]] = []
    for g_idx in range(total_slots):
        events = slots.get(g_idx, [])
        by_pitch: dict[int, dict[str, Any]] = {}
        for ev in events:
            wp = ev["written_midi"]
            if wp not in by_pitch or ev["amplitude"] > by_pitch[wp]["amplitude"]:
                by_pitch[wp] = ev
        dedup_slot_lists.append(sorted(by_pitch.values(), key=lambda x: x["written_midi"]))

    if is_fretted_layout:
        optimized_slots, _ = assign_guitar_frets_viterbi(dedup_slot_lists, open_strings, max_fret=max_fret, max_span=5)
        detect_legato_articulations(optimized_slots)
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
        measures.append(
            {"measure": m + 1, "start_sec": round(max(0.0, float(bar_start_sec)), 3), "slots": m_slots}
        )

    section_suggestions = suggest_sections(measures)

    warnings: list[str] = []
    if tuning_calibrated:
        warnings.append(
            f"Source audio tuning offset {tuning_cents:+.1f} cents from A4=440Hz; pitch-calibrated for analysis."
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

    analysis = {
        "audio_source": str(audio_path.relative_to(bundle)) if audio_path.is_relative_to(bundle) else str(audio_path),
        "audio_duration_sec": round(duration_sec, 3),
        "instrument": canon_inst,
        "backend": backend,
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
        "low_confidence_notes": low_conf_count,
        "out_of_key_weak_notes": out_of_key_weak,
        "estimated_measures": num_measures,
        "grid": grid_info,
        "sounding_pitch_classes": sounding_pc.most_common(),
        "written_pitch_classes": written_pc.most_common(),
        "key_candidates_written": key_cands_written,
        "key_candidates_sounding": key_cands_sounding,
        "section_suggestions": section_suggestions,
        "diagnostics": {
            "global_timing_residual_std_ms": grid_info["global_timing_residual_std_ms"],
            "timing_residual_std_ms": grid_info["timing_residual_std_ms"],
            "pickup_analysis": pickup_info,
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
    }
    record_stage(manifest, "extract_notes", compute_stage_hash([audio_path], stage_params), stage_params)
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
