"""Regression tests for the rubato-aware grid (harmonic-cycle tempo guard, neural beat + downbeat DP),
beat-continuous take detection, readability-first 16th snapping, chord-shape slide tagging, and the
critic's coverage / fussy-rhythm / grid-mapped verification checks."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from extract_notes import (
    align_downbeats_dp,
    build_neural_beat_grid,
    clean_beat_sequence,
    detect_parallel_slides,
    recommend_best_take,
    reconcile_step_with_cycle,
    regularize_bar_beats,
    snap_prefer_eighth,
)
from review_score import _count_awkward_rhythms, _upstream_blockers, evaluate_stop_gate
from score_ir import diff_sections
from verify_score import _grid_beat_bounds


def _note(start: float, midi: int, amp: float = 0.7, dur: float = 0.3) -> dict:
    return {"start": start, "end": start + dur, "duration": dur, "written_midi": midi, "sounding_midi": midi, "amplitude": amp}


# --- tempo / grid -----------------------------------------------------------------------------------


def test_cycle_guard_snaps_swing_artifact_tempo_to_power_of_two_bars() -> None:
    # 4-bar chord cycle of 8.6s in 4/4 => 111.6 BPM; onset fit locked at 123 BPM (eighth=0.2439s) => 4.4 bars.
    fixed = reconcile_step_with_cycle(eighth_sec=60.0 / 123.0 / 2.0, cycle_sec=8.6, bar_eighths=8.0)
    assert fixed is not None
    assert abs(60.0 / (fixed * 2.0) - 111.6) < 0.5


def test_cycle_guard_leaves_consistent_tempo_alone() -> None:
    # 120 BPM, 4 bars of 4/4 = 8.0s cycle: already a power-of-two bar count.
    assert reconcile_step_with_cycle(eighth_sec=0.25, cycle_sec=8.0, bar_eighths=8.0) is None
    # 9/8 at a 2-bar cycle: 2 * 9 eighths * 0.18s = 3.24s.
    assert reconcile_step_with_cycle(eighth_sec=0.18, cycle_sec=3.24, bar_eighths=9.0) is None


def test_clean_beat_sequence_drops_duplicates_and_fills_gaps() -> None:
    beats = [0.0, 0.5, 1.0, 1.08, 1.5, 2.0, 3.0, 3.5, 4.0]
    out = clean_beat_sequence(beats)
    assert 1.08 not in out
    assert any(abs(b - 2.5) < 1e-6 for b in out)
    assert np.allclose(np.diff(out), 0.5)


def test_downbeat_dp_absorbs_an_extra_performed_beat() -> None:
    # 4/4 with one 5-beat bar: roots on beats 0, 4, 9, 13 (bar 2 was stretched by a beat).
    beats = [i * 0.5 for i in range(18)]
    evidence = [0.0] * 18
    for i in (0, 4, 9, 13):
        evidence[i] = 1.0
    downbeats, lengths = align_downbeats_dp(beats, evidence, beats_per_bar=4)
    assert downbeats[:4] == [0, 4, 9, 13]
    assert lengths[:3] == [4, 5, 4]
    onsets = [b for i, b in enumerate(beats) if i != 7]  # beat 7 (inside the long bar) has no attack
    reg = regularize_bar_beats(beats, downbeats, 4, onsets)
    # every bar between chosen downbeats now has exactly 4 beats and the silent beat was dropped
    assert 3.5 not in reg
    assert reg.index(beats[9]) == 8 and reg.index(beats[13]) == 12


def test_neural_beat_grid_puts_bar_lines_on_bass_roots_with_pickup() -> None:
    beat = 0.5
    beats = [0.3 + i * beat for i in range(24)]
    notes = [_note(0.05, 62)]  # pickup melody note before the first beat
    # bass roots on beats 2, 6, 10, ... (phase 2)
    for i in range(2, 24, 4):
        notes.append(_note(beats[i], 43, amp=0.9, dur=0.45))
        notes.append(_note(beats[i] + 0.25, 67, amp=0.5))
    grid = build_neural_beat_grid({"beats": beats, "downbeats": []}, notes, 4, 4, 16, duration_sec=13.0)
    assert grid is not None
    slot_times = np.array(grid["slot_times"])
    for root_t in (beats[2], beats[6], beats[10]):
        k = int(np.argmin(np.abs(slot_times - root_t)))
        assert k % 16 == 0, f"root at {root_t:.2f}s landed on slot {k % 16} of its bar"
    assert grid["anchor_t"] <= 0.05


# --- take detection --------------------------------------------------------------------------------


def test_beat_continuous_quiet_gap_is_not_a_take_break() -> None:
    notes = [_note(0.2 + 0.25 * i, 60 + (i % 5)) for i in range(70)]  # 0.2 .. 17.45s
    notes += [_note(19.2 + 0.25 * i, 60 + (i % 5)) for i in range(40)]  # resumes after ~1.5s quiet
    gaps = [{"start_sec": 17.75, "end_sec": 19.2, "duration_sec": 1.45}]
    steady_beats = [i * 0.5 for i in range(60)]
    assert recommend_best_take(notes, gaps, 30.0, beat_times=steady_beats) is None
    # Without beat evidence the old behaviour (split into takes) still applies.
    assert recommend_best_take(notes, gaps, 30.0) is not None


# --- quantization readability ----------------------------------------------------------------------


def test_snap_prefer_eighth_demotes_ambiguous_offbeats_only() -> None:
    slot = 0.125
    times = np.arange(64) * slot
    # onset 0.18s: nearest slot 1 (0.125) but 0.055s away (> 0.3 * slot) -> moves to slot 2 (8th)
    assert snap_prefer_eighth(1, 0.18, times, 0.0, slot, 16, 0.30) == (2, True)
    # onset 0.13s sits right on slot 1 -> stays a genuine 16th
    assert snap_prefer_eighth(1, 0.13, times, 0.0, slot, 16, 0.30) == (1, False)
    # even slots and 1/8 grids are untouched
    assert snap_prefer_eighth(2, 0.27, times, 0.0, slot, 16, 0.30) == (2, False)
    assert snap_prefer_eighth(1, 0.18, times, 0.0, slot, 8, 0.30) == (1, False)


def test_parallel_chord_slide_is_tagged_not_left_as_out_of_key_chord() -> None:
    def n(midi: int, string: int, fret: int) -> dict:
        return {"written_midi": midi, "string": string, "fret": fret, "amplitude": 0.7}

    approach = [n(51, 4, 1), n(58, 3, 3), n(61, 2, 2), n(66, 1, 2)]  # D#m7 shape
    target = [n(52, 4, 2), n(59, 3, 4), n(62, 2, 3), n(67, 1, 3)]  # same shape one fret up (Em7)
    slots = [approach, [], [], [], target, [], []]
    assert detect_parallel_slides(slots) == 1
    assert all(x.get("slide_approach") for x in approach)
    assert all(y.get("articulation") == "slide" for y in target)


# --- critic ----------------------------------------------------------------------------------------


def test_partial_source_coverage_is_an_upstream_blocker() -> None:
    findings = [{"code": "partial_source_coverage", "severity": "high"}, {"code": "string_hop", "severity": "medium"}]
    blockers = _upstream_blockers(findings)
    assert blockers == ["partial_source_coverage"]
    gate = evaluate_stop_gate(
        total_score=95.0,
        high_count=1,
        medium_count=0,
        has_hard_failure=False,
        refinement_passes_used=0,
        max_passes=2,
        delta_from_previous=None,
        ship_threshold=85.0,
        min_gain=3.0,
        upstream_blockers=blockers,
    )
    assert gate["verdict"] == "block_reextract"


def test_awkward_rhythm_counter_flags_sixteenth_rests_and_hidden_syncopation() -> None:
    xml = """<measure number="1">
      <note><rest/><duration>3</duration><voice>1</voice><type>eighth</type><dot/><staff>1</staff></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <note><rest/><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>7</duration><voice>1</voice><type>quarter</type><dot/><dot/><staff>1</staff></note>
    </measure>"""
    m_el = ET.fromstring(xml)
    # dotted-8th rest (1) + 16th rest (1) + long note starting on an off-8th 16th (1) = 3
    assert _count_awkward_rhythms(m_el, divisions=4, compound_meter=False) == 3
    # compound meter: dotted 8th rests are idiomatic, so only the other two count
    assert _count_awkward_rhythms(m_el, divisions=4, compound_meter=True) == 2


def test_section_fallback_skips_a_rest_padded_pickup_bar() -> None:
    def bar(num: int, pitches: list[str], lead_rest: bool = False) -> dict:
        slots = [{"notes": []} for _ in range(16)]
        start = 12 if lead_rest else 0
        for i, p in enumerate(pitches):
            slots[start + i]["notes"] = [{"written_name": p}]
        return {"measure": num, "slots": slots}

    phrase = [["G2", "B3"], ["F#2", "A3"], ["E3", "G4"], ["B2", "A2"]]
    measures = [bar(1, ["D3", "C#4"], lead_rest=True)]
    for k in range(2):
        for i, ps in enumerate(phrase):
            measures.append(bar(2 + 4 * k + i, ps))
    diffs = diff_sections({"measures": measures, "analysis": {}})
    assert diffs and diffs[0]["section_a"].startswith("M2-5")


def test_grid_beat_bounds_follow_elastic_slot_times() -> None:
    def m(times: list[float]) -> dict:
        return {"slots": [{"time_sec": t} for t in times]}

    bar1 = m([1.0 + 0.15 * i for i in range(16)])  # 0.6s beats
    bar2 = m([3.4 + 0.12 * i for i in range(16)])
    bounds = _grid_beat_bounds([bar1, bar2], 0, beats_per_bar=4, group_sz=4, bar_dur=2.0)
    assert bounds is not None
    assert np.allclose([b[0] for b in bounds], [1.0, 1.6, 2.2, 2.8])
    assert abs(bounds[-1][1] - 3.4) < 1e-9


# --- video position check ---------------------------------------------------------------------------


def _pq(slots_by_bar: list[list[tuple[float, list[tuple[int, int, int]]]]]) -> dict:
    """Quantized data from [(time_sec, [(midi, string, fret), ...]), ...] per bar."""
    measures = []
    for b, evs in enumerate(slots_by_bar, start=1):
        slots = [{"time_sec": t, "notes": [{"written_midi": m, "string": s, "fret": f, "duration": 0.3} for m, s, f in ns]} for t, ns in evs]
        measures.append({"measure": b, "start_sec": evs[0][0], "slots": slots})
    return {"measures": measures, "analysis": {}}


def test_position_plan_flags_shifts_and_compare_detects_mismatch() -> None:
    from position_check import compare_observations, plan_checkpoints

    open_strings = [40, 45, 50, 55, 59, 64]
    data = _pq(
        [
            [(0.0, [(57, 4, 7)]), (0.5, [(59, 4, 9)])],  # hand at 7th position
            [(2.0, [(55, 6, 15)]), (2.5, [(57, 5, 12)])],  # jumps up the neck
        ]
    )
    cps = plan_checkpoints(data, open_strings, max_fret=15)
    reasons = [c["reasons"][0] for c in cps]
    assert reasons[0] == "first_position" and reasons[1].startswith("shift_7->1")
    obs = [{"id": "CP01", "time_sec": 0.1, "window_sec": [0.0, 0.6], "index_fret": 2, "confidence": "high"}]
    res = compare_observations(data, obs)
    assert res[0]["status"] == "major_mismatch" and res[0]["tab_index_fret"] == 7


def test_video_position_prior_moves_fingering_without_changing_pitch() -> None:
    from extract_notes import assign_guitar_frets_viterbi, video_position_priors

    open_strings = [40, 45, 50, 55, 59, 64]
    # G4 then B4: cheapest is open-ish (1:3, 1:7) / (2:8...) — video says the hand is at fret 7.
    slots = [[{"written_midi": 67, "amplitude": 0.8, "dur_slots": 2}], [], [{"written_midi": 71, "amplitude": 0.8, "dur_slots": 2}]]
    base, _ = assign_guitar_frets_viterbi([list(s) for s in slots], open_strings)
    assert base[0][0]["fret"] == 3
    priors = video_position_priors(
        [{"time_sec": 0.1, "index_fret": 7, "confidence": "high"}], len(slots), lambda g: 0.125 * g
    )
    moved, _ = assign_guitar_frets_viterbi([list(s) for s in slots], open_strings, position_priors=priors)
    assert moved[0][0]["written_midi"] == 67 and 6 <= moved[0][0]["fret"] <= 11


# --- neural fingering prior ------------------------------------------------------------------------


def test_fingering_source_tokens_follow_open_fret_format() -> None:
    from fingering_model import build_source_tokens, fingering_regret, tuning_is_trusted

    toks, order = build_source_tokens(
        [(0, [(43, 480), (59, 480)]), (240, [(62, 240)])], [40, 45, 50, 55, 59, 64], 0, [120, 240, 480]
    )
    assert toks[:2] == ["CAPO_0", "TUNING_64_59_55_50_45_40"]
    # chord notes high -> low, then a time shift to the next onset
    assert toks[2:5] == ["NO_59", "NO_43", "TS_240"]
    assert order[:2] == [(0, 1), (0, 0)]
    assert fingering_regret({(1, 3): -0.1, (2, 8): -2.6}, 2, 8) == 2.5
    assert fingering_regret({}, 1, 0) == 0.0
    assert tuning_is_trusted([40, 45, 50, 55, 59, 64]) and not tuning_is_trusted([38, 45, 50, 55, 57, 62])


def test_fingering_model_open_g_chord_when_available() -> None:
    import pytest

    from fingering_model import fingering_logprobs, load_fingering_model

    if load_fingering_model() is None:
        pytest.skip("transformers / open-fret-tab checkpoint not available")
    slots = [[{"written_midi": p, "dur_slots": 4} for p in (43, 47, 50, 55, 59, 67)]]
    dists = fingering_logprobs(slots, [40, 45, 50, 55, 59, 64], 0, 2)
    assert dists is not None
    best = {p: max(d, key=d.get) for p, d in dists[0].items()}
    assert len({s for s, _ in best.values()}) == 6  # every note on its own string
    assert all(s_open + f == p for p, (s, f) in best.items() for s_open in [[64, 59, 55, 50, 45, 40][s - 1]])


def test_neural_grid_adds_no_empty_pickup_bar_when_music_starts_on_the_downbeat() -> None:
    beats = [0.64 + i * 0.56 for i in range(30)]
    notes = []
    for i in range(0, 30, 3):
        notes.append(_note(beats[i], 42, amp=0.9, dur=0.5))  # bass roots on every 3rd beat (9/8)
        notes.append(_note(beats[i] + 0.19, 61, amp=0.5))
    grid = build_neural_beat_grid({"beats": beats, "downbeats": beats[::3]}, notes, 9, 8, 8, duration_sec=18.0)
    assert grid is not None
    assert abs(grid["anchor_t"] - 0.64) < 1e-6
