"""Regression tests for general polyphonic guitar, elastic grid, take detection,
single-voice TAB cleanup, and DTW/onset/block-gate verification upgrades."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_score import build_musicxml
from extract_notes import (
    assign_guitar_frets_viterbi,
    detect_key_mismatch,
    detect_pause_gaps,
    merge_sustain_retriggers,
    prune_slot_semitone_bleed,
    recommend_best_take,
)
from manifest import default_manifest
from music_theory import TUNINGS, midi_to_name
from review_score import evaluate_stop_gate, review_score_data


def test_merge_sustain_retriggers_merges_decay_stutters_but_keeps_real_attacks() -> None:
    # Build synthetic CQT (84 bins x 200 frames, 10ms/frame = 2.0s)
    cqt = np.full((84, 200), 0.1, dtype=float)
    frame_times = np.arange(200) * 0.01
    midi_g3 = 55
    b = midi_g3 - 24
    # Decay sustain from 0.10s..0.40s: steady/decaying CQT -> second segment at 0.25s should merge!
    cqt[b, 10:42] = np.linspace(5.0, 2.5, 32)
    # Real re-attack at 0.50s: pre-onset is low (~1.0), post-onset jumps to 5.5 -> must NOT merge!
    cqt[b, 42:50] = 1.0
    cqt[b, 50:70] = 5.5

    notes = [
        {"start": 0.10, "end": 0.24, "duration": 0.14, "sounding_midi": midi_g3, "written_midi": midi_g3, "amplitude": 0.72, "cqt_confidence": 0.85},
        {"start": 0.25, "end": 0.40, "duration": 0.15, "sounding_midi": midi_g3, "written_midi": midi_g3, "amplitude": 0.65, "cqt_confidence": 0.80},
        {"start": 0.48, "end": 0.70, "duration": 0.22, "sounding_midi": midi_g3, "written_midi": midi_g3, "amplitude": 0.78, "cqt_confidence": 0.90},
    ]
    merged, n_merged = merge_sustain_retriggers(notes, cqt, frame_times)
    assert n_merged == 1
    assert len(merged) == 2
    assert abs(merged[0]["end"] - 0.40) < 1e-4
    assert abs(merged[1]["start"] - 0.48) < 1e-4


def test_prune_slot_semitone_bleed_drops_weak_non_diatonic_artifact() -> None:
    diatonic_d = {2, 4, 6, 7, 9, 11, 1}  # D major
    # E4 (64, strong diatonic) + F4 (65, weak out-of-key bleed) -> F4 pruned
    slot_bleed = [
        {"written_midi": 64, "amplitude": 0.78, "cqt_confidence": 0.90},
        {"written_midi": 65, "amplitude": 0.45, "cqt_confidence": 0.60},
    ]
    kept, n_drop = prune_slot_semitone_bleed(slot_bleed, diatonic_pcs=diatonic_d)
    assert n_drop == 1
    assert [n["written_midi"] for n in kept] == [64]

    # Equal-strength intentional diatonic semitone (F#4 + G4) -> both kept
    slot_real = [
        {"written_midi": 66, "amplitude": 0.80, "cqt_confidence": 0.90},
        {"written_midi": 67, "amplitude": 0.78, "cqt_confidence": 0.88},
    ]
    kept2, n_drop2 = prune_slot_semitone_bleed(slot_real, diatonic_pcs=diatonic_d)
    assert n_drop2 == 0
    assert len(kept2) == 2


def test_detect_pause_gaps_and_recommend_best_take_trims_leading_artifact() -> None:
    # Take 1 (0..10s) has micro-hesitations; pause gap 10.2..11.8s (1.6s); Take 2 (12..20s) is steady,
    # preceded by a lone hand-settle note at 11.85s (0.35s before the groove starts at 12.20s).
    t1_starts = [0.2, 0.45, 0.70, 1.35, 1.60, 1.85, 2.50, 2.75, 3.00, 3.65, 3.90, 4.15, 4.80, 5.05, 5.30, 5.95, 6.20, 6.80, 7.10, 7.75, 8.05, 8.65, 9.00, 9.60, 10.00]
    t2_starts = [11.85] + [12.20 + i * 0.25 for i in range(30)]
    notes = [
        {"start": t, "end": t + 0.18, "amplitude": 0.75}
        for t in (*t1_starts, *t2_starts)
    ]
    gaps = detect_pause_gaps(notes, min_gap_sec=0.70)
    assert len(gaps) == 1
    assert gaps[0]["duration_sec"] >= 1.5

    take_info = recommend_best_take(notes, gaps, duration_sec=20.0)
    assert take_info is not None
    assert take_info["best_take"]["take_index"] == 2
    assert take_info["best_take"]["micro_hesitations"] == 0
    # Must trim the lone 11.85s artifact and start cleanly near 12.12s (12.20 - 0.08)
    assert take_info["best_take"]["start_sec"] >= 12.05


def test_detect_key_mismatch_identifies_d_major_over_g_major() -> None:
    # G Lydian / D major distribution: C# occurs 13x vs C 2x
    pc = Counter({"E": 37, "B": 33, "G": 32, "F#": 22, "D": 19, "A": 16, "C#": 13, "C": 2, "F": 5})
    mm = detect_key_mismatch(pc, "G")
    assert mm is not None
    assert mm["suggested_key"] == "D"
    assert mm["suggested_coverage"] > mm["configured_coverage"]


def test_viterbi_avoids_5_fret_stretch_via_weak_octave_drop_and_prevents_string_hop() -> None:
    eadgbe = TUNINGS["EADGBE"]
    # Chord F#2(42) + E3(52) + weak octave overtone F#3(54) + A3(57):
    # Keeping F#3 forces E3 onto 5:7 (5-fret stretch 2..7), whereas dropping weak F#3 gives clean 2-x-2-2 (span 0!)
    slot_events = [
        [
            {"written_midi": 42, "amplitude": 0.70, "dur_slots": 2},
            {"written_midi": 52, "amplitude": 0.65, "dur_slots": 2},
            {"written_midi": 54, "amplitude": 0.42, "dur_slots": 2},  # weak inner octave of F#2
            {"written_midi": 57, "amplitude": 0.72, "dur_slots": 2},
        ],
        [],
        [{"written_midi": 59, "amplitude": 0.75, "dur_slots": 1}],  # B3
        [],
        [{"written_midi": 59, "amplitude": 0.75, "dur_slots": 1}],  # B3 again across a rest -> same string!
    ]
    pruned, _ = assign_guitar_frets_viterbi(slot_events, eadgbe, max_fret=12, max_span=5)
    fretted_0 = [n["fret"] for n in pruned[0] if n["fret"] and n["fret"] > 0]
    assert max(fretted_0) - min(fretted_0) <= 4
    assert (pruned[2][0]["string"], pruned[2][0]["fret"]) == (pruned[4][0]["string"], pruned[4][0]["fret"])


def test_build_musicxml_collapses_unnecessary_v2_rests_for_block_chords(tmp_path: Path) -> None:
    # A 16th-grid guitar bar with a short 2-slot bass+upper chord (does NOT sustain under moving melody)
    # should engrave in a clean single voice without floating Voice-2 rests!
    slots = [{"slot": s + 1, "time_sec": s * 0.125, "notes": []} for s in range(16)]
    slots[0]["notes"] = [
        {"written_midi": 43, "written_name": "G2", "dur_slots": 2, "amplitude": 0.8, "string": 6, "fret": 3},
        {"written_midi": 55, "written_name": "G3", "dur_slots": 2, "amplitude": 0.8, "string": 3, "fret": 0},
    ]
    slots[4]["notes"] = [
        {"written_midi": 57, "written_name": "A3", "dur_slots": 2, "amplitude": 0.8, "string": 3, "fret": 2},
    ]
    quant = {
        "analysis": {
            "meter": "4/4",
            "subdivision": 16,
            "tuning": "EADGBE",
            "capo": 0,
            "instrument": "acoustic-guitar",
            "grid": {"quarter_bpm": 120},
        },
        "measures": [{"measure": 1, "start_sec": 0.0, "slots": slots}],
    }
    xml_path = tmp_path / "single_voice.musicxml"
    build_musicxml(quant, title="Clean", composer="", key_name="D", layout="guitar-linked-tab").write(
        xml_path, encoding="utf-8", xml_declaration=True
    )
    root = ET.parse(xml_path).getroot()
    v2_notes = [n for n in root.findall(".//note") if n.findtext("staff") == "1" and n.findtext("voice") == "2"]
    assert v2_notes == []


def test_review_score_blocks_low_quality_budget_and_penalizes_onset_and_dtw_warp() -> None:
    # 1. Budget exhaustion at 64.4/100 must BLOCK (block_reextract), NOT tell the agent to deliver!
    g_bad = evaluate_stop_gate(64.4, 0, 26, False, 2, 2, 5.0, 85.0, 3.0)
    assert g_bad["should_stop"] is True
    assert g_bad["verdict"] == "block_reextract"
    assert "BLOCK" in g_bad["message"]

    # Budget exhaustion at 78.0/100 with 0 high remains acceptable stop_budget
    g_ok = evaluate_stop_gate(78.0, 0, 4, False, 2, 2, 4.0, 85.0, 3.0)
    assert g_ok["should_stop"] is True
    assert g_ok["verdict"] == "stop_budget"

    # 2. Low onset_similarity + large dtw_vs_linear_gap + warped bars must penalize audio_fidelity!
    bar = [
        [{"written_midi": 55, "written_name": "G3", "dur_slots": 2, "amplitude": 0.8, "cqt_confidence": 0.9, "string": 3, "fret": 0}],
        [], [], [], [], [], [], [],
    ]
    quant = {
        "analysis": {"meter": "4/4", "subdivision": 8, "tuning": "EADGBE", "capo": 0, "layout": "guitar-linked-tab", "instrument": "acoustic-guitar", "backend": "polyphonic", "key_written": "G"},
        "measures": [{"measure": i, "start_sec": (i - 1) * 2.0, "slots": [{"slot": s + 1, "notes": bar[s]} for s in range(8)]} for i in range(1, 5)],
    }
    manifest = default_manifest("warp-test", title="Warp Test")
    manifest["musical"].update({"key_written": "G", "layout": "guitar-linked-tab"})
    ver = {
        "status": "warn",
        "musicxml": {"status": "pass", "errors": [], "warnings": []},
        "midi_alignment": {"status": "pass", "errors": [], "warnings": []},
        "audio_roundtrip": {
            "status": "warn",
            "summary": {
                "mean_pitch_exact_similarity": 0.80,
                "mean_linear_pitch_exact_similarity": 0.58,
                "dtw_vs_linear_gap": 0.22,
                "mean_chroma_similarity": 0.94,
                "mean_onset_similarity": 0.44,
                "warped_measures": [2, 3],
                "flagged_measures": [],
                "top_residual_hypotheses": [],
            },
            "measures": [
                {"measure": i, "pitch_exact_similarity": 0.80, "chroma_similarity": 0.94, "onset_similarity": 0.44, "dtw_warp_ratio": 0.75 if i in (2, 3) else 1.0, "flagged": False, "residual_hypotheses": []}
                for i in range(1, 5)
            ],
        },
    }
    rep = review_score_data(quant, manifest, verification_report=ver)
    codes = {f["code"] for f in rep["findings"]}
    assert "low_onset_alignment" in codes
    assert "tempo_drift_masked_by_dtw" in codes
    assert "dtw_bar_warp" in codes
    assert rep["dimensions"]["audio_fidelity"]["score"] <= 10.0
