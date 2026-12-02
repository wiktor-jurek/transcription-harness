from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from extract_notes import (
    assign_guitar_frets,
    assign_guitar_frets_viterbi,
    detect_pickup_suggestion,
    estimate_rhythm_grid,
)
from music_theory import TUNINGS


def test_dadgad_open_strings_assigned_fret_zero() -> None:
    dadgad = TUNINGS["DADGAD"]  # [38, 45, 50, 55, 57, 62]
    res = assign_guitar_frets([38, 50, 62], dadgad, max_fret=12)
    by_midi = {r["written_midi"]: (r["string"], r["fret"]) for r in res}
    assert by_midi[38] == (6, 0)
    assert by_midi[50] == (4, 0)
    assert by_midi[62] == (1, 0)


def test_viterbi_avoids_cutting_off_ringing_string_and_supports_fret_12() -> None:
    dadgad = TUNINGS["DADGAD"]
    # Slot 0: open A2 (string 5, fret 0) sustaining 3 slots
    # Slot 1: D3 (string 4 open=0 vs string 5 fret=5) -> must stay on string 4 open, not cut off string 5!
    # Slot 2: D5 (MIDI 74 -> string 1 fret 12) -> playable when max_fret=12!
    slot_events = [
        [{"written_midi": 45, "amplitude": 0.8, "dur_slots": 3}],
        [{"written_midi": 50, "amplitude": 0.8, "dur_slots": 1}],
        [{"written_midi": 74, "amplitude": 0.9, "dur_slots": 1}],
    ]
    pruned, _ = assign_guitar_frets_viterbi(slot_events, dadgad, max_fret=12)
    assert (pruned[0][0]["string"], pruned[0][0]["fret"]) == (5, 0)
    assert (pruned[1][0]["string"], pruned[1][0]["fret"]) == (4, 0)
    assert (pruned[2][0]["string"], pruned[2][0]["fret"]) == (1, 12)


def test_viterbi_prunes_weak_inner_ghost_note_on_impossible_stretch() -> None:
    dadgad = TUNINGS["DADGAD"]
    # Impossible simultaneous chord: low Eb2 (fret 1 on string 6), weak inner B3 (fret 9 on string 4 or fret 2 on string 2),
    # and high C5 (fret 10 on string 1) + weak G#4 (fret 6 on string 1 — collides on string 1!)
    slot_events = [
        [
            {"written_midi": 39, "amplitude": 0.9, "dur_slots": 1},  # Eb2 (6:1)
            {"written_midi": 68, "amplitude": 0.2, "dur_slots": 1},  # G#4 weak inner ghost (1:6)
            {"written_midi": 72, "amplitude": 0.95, "dur_slots": 1},  # C5 high melody (1:10)
        ]
    ]
    pruned, _ = assign_guitar_frets_viterbi(slot_events, dadgad, max_fret=12, max_span=5)
    # Weak ghost must be dropped and remaining notes must be playable within span <= 5
    fretted = [e["fret"] for e in pruned[0] if e["fret"] and e["fret"] > 0]
    assert len(fretted) <= 1 or (max(fretted) - min(fretted)) <= 5


def test_override_eighth_sec_recomputes_bpm() -> None:
    sr = 22050
    y = np.zeros(sr * 3, dtype=np.float32)
    notes = [{"start": 0.5 + i * 0.2, "amplitude": 0.8} for i in range(12)]
    grid = estimate_rhythm_grid(notes, y, sr, meter_num=9, meter_den=8, subdivision=8, override_eighth_sec=0.25)
    assert abs(grid["eighth_sec"] - 0.25) < 1e-4
    # In 9/8, dotted quarter = 3 * 0.25 = 0.75s -> 80.0 BPM; quarter = 2 * 0.25 = 0.50s -> 120.0 BPM
    assert abs(grid["dotted_quarter_bpm"] - 80.0) < 0.1
    assert abs(grid["quarter_bpm"] - 120.0) < 0.1


def test_pickup_suggestion_detects_shifted_downbeats() -> None:
    dadgad = TUNINGS["DADGAD"]
    # Simulate 6 bars of 9/8 where strong bass notes land on phase 2 (2-eighth pickup)
    slots = {}
    for bar in range(6):
        downbeat = bar * 9 + 2
        slots[downbeat] = [{"written_midi": 38, "amplitude": 0.95}]
        slots[downbeat + 3] = [{"written_midi": 57, "amplitude": 0.4}]
        slots[downbeat + 6] = [{"written_midi": 62, "amplitude": 0.4}]
    info = detect_pickup_suggestion(slots, bar_slots=9, open_strings=dadgad)
    assert info["suggested_pickup_slots"] == 2


def test_repeated_b_does_not_pull_phrase_away_from_confirmed_position():
    # A single video observation establishes the hand at fret 4. In DADGAD
    # repeated B3s can stay there or move to the second string at fret 2.
    slots = [[{"written_midi": 59, "amplitude": 0.8}] for _ in range(12)]
    priors = [None] * len(slots)
    priors[5] = (5, 6.0)
    _, frets = assign_guitar_frets_viterbi(slots, TUNINGS["DADGAD"], position_priors=priors)
    assert [(n["string"], n["fret"]) for n in frets] == [(3, 4)] * len(slots)
