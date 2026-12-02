"""Tests for SOTA harness upgrades: ensemble fusion, rhythm grammar, piano hand-splitting, auto-refine, and benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from auto_refine import propose_candidate_patches
from backends import fuse_note_ensembles
from benchmark import compute_deltas, summarize_metrics
from build_ensemble import merge_musicxml_parts
from piano_hands import split_piano_hands_viterbi
from rhythm_grammar import analyze_rhythm_grammar, classify_beat_subdivision, detect_swing_feel
from verify_score import compute_f0_contour_similarity
from video_tracker import (
    classify_picking_style,
    extract_segment_observations,
    fret_position_ratio,
    fret_to_neck_u,
    neck_u_to_fret,
    project_point_onto_neck,
    smooth_fret_trajectory,
)


def _note(start: float, end: float, midi: int, amp: float = 0.7, conf: float | None = None, name: str = "C4") -> dict:
    return {
        "start": start,
        "end": end,
        "duration": round(end - start, 4),
        "sounding_midi": midi,
        "written_midi": midi,
        "sounding_name": name,
        "written_name": name,
        "amplitude": amp,
        "cqt_confidence": amp if conf is None else conf,
    }


def test_ensemble_fusion_agrees_prunes_weak_solo_and_resolves_octave_blip():
    m1 = [
        _note(0.50, 0.90, 55, amp=0.70, name="G3"),
        _note(1.00, 1.05, 61, amp=0.30, name="C#4"),  # weak short solo -> dropped
        _note(1.50, 1.90, 60, amp=0.75, name="C4"),
    ]
    m2 = [
        _note(0.52, 0.92, 55, amp=0.72, name="G3"),  # agrees with m1
        _note(0.51, 0.70, 67, amp=0.55, name="G4"),  # solo +12st octave blip on agreed G3 -> dropped
        _note(2.00, 2.30, 64, amp=0.80, name="E4"),  # strong solo -> kept
    ]
    fused, stats = fuse_note_ensembles([("model_a", m1), ("model_b", m2)])
    pitches = [n["sounding_midi"] for n in fused]
    assert 55 in pitches
    assert 60 in pitches
    assert 64 in pitches
    assert 61 not in pitches
    assert 67 not in pitches
    assert stats["agreed"] == 1
    assert stats["solo_dropped"] == 1
    assert stats["octave_resolved"] == 1
    g3 = next(n for n in fused if n["sounding_midi"] == 55)
    assert g3["consensus_count"] == 2
    assert g3["amplitude"] > 0.72


def test_rhythm_grammar_classifies_triplets_and_swing():
    # Triplet beat
    trip = classify_beat_subdivision([0.01, 0.34, 0.67])
    assert trip["grid"] == "triplet_8"
    assert trip["triplet_slots"] == [0, 1, 2]

    # Straight 8th beat
    straight = classify_beat_subdivision([0.0, 0.51])
    assert straight["grid"] == "straight_8"

    # Swing feel detection (2:1 swing ratio -> off-beats at 0.667 of each 0.5s beat)
    beats = [i * 0.5 for i in range(13)]
    onsets = []
    for b in beats[:-1]:
        onsets.append(b)
        onsets.append(b + 0.5 * 0.66)
    sw = detect_swing_feel(onsets, beats)
    assert sw["is_swing"] is True
    assert 1.7 <= sw["swing_ratio"] <= 2.2

    gram = analyze_rhythm_grammar(onsets, beats, beats_per_bar=4)
    assert gram["swing"]["is_swing"] is True
    assert gram["grid_counts"].get("swing_8", 0) >= 8


def test_piano_viterbi_hand_split_keeps_crossing_arpeggio_in_lh():
    # Classic C-major LH arpeggio C3 -> G3 -> C4 -> E4 while RH holds G4..C5
    slots = [
        {"notes": [{"written_midi": 48}, {"written_midi": 72}]},
        {"notes": [{"written_midi": 55}, {"written_midi": 72}]},
        {"notes": [{"written_midi": 60}, {"written_midi": 72}]},  # C4 + C5: C4 should stay LH!
        {"notes": [{"written_midi": 64}, {"written_midi": 72}]},  # E4 + C5: span 8st, but LH continuity vs RH
    ]
    rh, lh = split_piano_hands_viterbi(slots)
    # Slot 2 (C4 + C5): naive Middle-C puts both in RH; Viterbi keeps C4 in LH and C5 in RH
    assert [n["written_midi"] for n in lh[2]] == [60]
    assert [n["written_midi"] for n in rh[2]] == [72]
    # Wide chord (C2 + G2 + E4 + C5) splits cleanly across LH and RH
    rh2, lh2 = split_piano_hands_viterbi([{"notes": [{"written_midi": p} for p in (36, 43, 64, 72)]}])
    assert [n["written_midi"] for n in lh2[0]] == [36, 43]
    assert [n["written_midi"] for n in rh2[0]] == [64, 72]


def test_auto_refine_proposes_surgical_patches():
    quant = {
        "analysis": {"meter": "4/4", "subdivision": 8},
        "measures": [
            {
                "measure": 1,
                "slots": [
                    {"notes": [_note(0.0, 0.25, 60, amp=0.8, name="C4"), _note(0.0, 0.25, 61, amp=0.3, name="C#4")]},
                    *[{"notes": []} for _ in range(7)],
                ],
            },
            {
                "measure": 2,
                "slots": [
                    {"notes": [_note(2.0, 2.25, 64, amp=0.7, name="E4")]},
                    *[{"notes": []} for _ in range(7)],
                ],
            },
        ],
    }
    ver = {
        "audio_roundtrip": {
            "measures": [
                {
                    "measure": 2,
                    "residual_hypotheses": [
                        {"measure": 2, "beat": 2, "kind": "missing_pitch", "written_name": "G4", "residual": 0.45}
                    ],
                }
            ]
        }
    }
    rev = {
        "findings": [
            {"code": "semitone_crunch", "severity": "high", "measure": 1, "slot": 1},
        ]
    }
    cands = propose_candidate_patches(quant, ver, rev)
    assert len(cands) == 2
    assert cands[0]["op"] == "delete_note" and cands[0]["pitch"] == "C#4" and cands[0]["measure"] == 1
    assert cands[1]["op"] == "add_note" and cands[1]["pitch"] == "G4" and cands[1]["measure"] == 2 and cands[1]["slot"] == 3


def test_benchmark_summary_and_deltas():
    base_rows = [
        {"slug": "a", "review_score": 70.0, "verdict": "improve", "pitch_exact": 0.80, "onset_sim": 0.45, "high_findings": 2, "flagged_count": 1},
        {"slug": "b", "review_score": 90.0, "verdict": "ship", "pitch_exact": 0.90, "onset_sim": 0.60, "high_findings": 0, "flagged_count": 0},
    ]
    cur_rows = [
        {"slug": "a", "review_score": 86.0, "verdict": "ship", "pitch_exact": 0.85, "onset_sim": 0.62, "high_findings": 0, "flagged_count": 0},
        {"slug": "b", "review_score": 92.0, "verdict": "ship", "pitch_exact": 0.91, "onset_sim": 0.65, "high_findings": 0, "flagged_count": 0},
    ]
    base = {"summary": summarize_metrics(base_rows), "bundles": base_rows}
    cur = {"summary": summarize_metrics(cur_rows), "bundles": cur_rows}
    deltas = compute_deltas(cur, base)
    assert deltas["summary"]["ship_count"] == 1.0
    assert deltas["summary"]["mean_review_score"] == 9.0
    assert deltas["bundles"]["a"]["high_findings"] == -2.0


def test_video_tracker_fretboard_geometry_and_picking_style():
    # Equal-temperament scale: fret 12 is exactly halfway (0.5)
    assert abs(fret_position_ratio(12) - 0.5) < 1e-6
    assert abs(neck_u_to_fret(1.0, ref_fret=12.0, capo=0) - 12.0) < 1e-3
    assert abs(neck_u_to_fret(0.0, ref_fret=12.0, capo=0) - 0.0) < 1e-3
    # Capo 2 shifts fret 7 absolute -> fret 5 relative
    u7 = fret_position_ratio(7) / fret_position_ratio(12)
    assert abs(neck_u_to_fret(u7, ref_fret=12.0, capo=2) - 5.0) < 0.05

    # 1D projective perspective correction: wide-angle lens places capo 2 at u=0.36 instead of 0.218;
    # the projective map must invert u=0.36 back to fret 0 (relative to capo 2) and u=1.0 to fret 10.
    assert abs(neck_u_to_fret(0.36, ref_fret=12.0, capo=2, anchor_u=0.36, anchor_fret=2.0) - 0.0) < 0.05
    assert abs(neck_u_to_fret(1.0, ref_fret=12.0, capo=2, anchor_u=0.36, anchor_fret=2.0) - 10.0) < 0.05
    # Exact inverse fret_to_neck_u roundtrip under projective homography
    for abs_f in (0, 2, 5, 7, 9, 12):
        u_inv = fret_to_neck_u(abs_f, ref_fret=12.0, anchor_u=0.36, anchor_fret=2.0)
        f_back = neck_u_to_fret(u_inv, ref_fret=12.0, capo=0, anchor_u=0.36, anchor_fret=2.0)
        assert abs(f_back - abs_f) < 0.02

    # Projection onto horizontal neck (100, 200) -> (500, 200)
    u, v = project_point_onto_neck(300.0, 240.0, (100.0, 200.0), (500.0, 200.0))
    assert abs(u - 0.5) < 1e-6
    assert abs(v - 0.1) < 1e-6

    # Median smoothing rejects 1-frame outlier
    frames = [
        {"time_sec": 0.0, "index_fret_raw": 5.0},
        {"time_sec": 0.1, "index_fret_raw": 5.1},
        {"time_sec": 0.2, "index_fret_raw": 14.0},  # 1-frame glitch
        {"time_sec": 0.3, "index_fret_raw": 4.9},
        {"time_sec": 0.4, "index_fret_raw": 5.0},
    ]
    sm = smooth_fret_trajectory(frames, window=3)
    assert abs(sm[2]["index_fret"] - 5.1) < 0.2
    obs = extract_segment_observations(sm)
    assert len(obs) == 1
    assert obs[0]["index_fret"] == 5

    # Picking style: wide rhythmic oscillation -> strum; tight motion -> fingerstyle
    strum_series = [(i * 0.08, 0.15 * ((-1) ** i)) for i in range(40)]
    pick_series = [(i * 0.08, 0.02 * ((-1) ** i)) for i in range(40)]
    assert classify_picking_style(strum_series, neck_length_px=400.0)["style_suggestion"] == "strum"
    assert classify_picking_style(pick_series, neck_length_px=400.0)["style_suggestion"] == "fingerstyle"


def test_f0_contour_similarity_timbre_invariant():
    import numpy as np

    # Identical 440Hz A4 contour -> 1.0
    f0_a = np.full(20, 440.0)
    voiced = np.ones(20, dtype=bool)
    sim_same, n_same = compute_f0_contour_similarity(f0_a, voiced, f0_a * 1.01, voiced)
    assert n_same == 20
    assert sim_same is not None and sim_same > 0.99

    # Off by 4 semitones -> low similarity
    sim_off, _ = compute_f0_contour_similarity(f0_a, voiced, f0_a * (2.0 ** (4.0 / 12.0)), voiced)
    assert sim_off is not None and sim_off < 0.05


def test_build_ensemble_merges_parts_and_pads_measures(tmp_path: Path):
    xml1 = tmp_path / "voice.musicxml"
    xml2 = tmp_path / "drums.musicxml"
    xml1.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="4.0">
  <work><work-title>Voice</work-title></work>
  <part-list>
    <score-part id="P1">
      <part-name>Voice</part-name>
      <score-instrument id="P1-I1"><instrument-name>Voice</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>53</midi-program></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )
    xml2.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="4.0">
  <work><work-title>Drums</work-title></work>
  <part-list>
    <score-part id="P1">
      <part-name>Drum Kit</part-name>
      <score-instrument id="P1-I36"><instrument-name>Kick</instrument-name></score-instrument>
      <midi-instrument id="P1-I36"><midi-channel>10</midi-channel><midi-unpitched>36</midi-unpitched></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>8</duration><instrument id="P1-I36"/><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>8</duration><instrument id="P1-I36"/><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>""",
        encoding="utf-8",
    )
    tree, stats = merge_musicxml_parts([xml1, xml2], title="Full Band")
    root = tree.getroot()
    assert stats["parts_count"] == 2
    assert stats["measures"] == 2
    assert stats["parts"][0]["padded_measures"] == 1
    assert root.findtext("work/work-title") == "Full Band"
    # Verify ID rewriting & channel 10 preservation
    parts = root.findall("part")
    assert [p.get("id") for p in parts] == ["P1", "P2"]
    assert len(parts[0].findall("measure")) == 2
    assert parts[1].find(".//instrument").get("id") == "P2-I36"
    assert root.find("part-list/score-part[@id='P2']/midi-instrument/midi-channel").text == "10"


