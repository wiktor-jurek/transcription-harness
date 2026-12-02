"""Tests for strummy rhythm-guitar arrangement mode (`--style strum`), chord symbol inference,
and sight-reading / strum-shatter blocking in `review_score.py`."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from build_score import build_musicxml
from manifest import default_manifest
from music_theory import detect_chord_symbol, infer_measure_chords, midi_to_name
from review_score import review_score_data
from score_ir import simplify_strum_measures
from verify_score import audit_musicxml


def _note(midi: int, string: int, fret: int, dur: int = 2, amp: float = 0.7) -> dict:
    return {
        "written_midi": midi,
        "written_name": midi_to_name(midi),
        "sounding_midi": midi,
        "sounding_name": midi_to_name(midi),
        "amplitude": amp,
        "dur_slots": dur,
        "dur_eighths": dur,
        "string": string,
        "fret": fret,
    }


def _build_shattered_strum_score(n_bars: int = 8) -> dict:
    """Synthetic 16th-note strum-shattered acoustic guitar score (mimics pick-sweep smear on G -> C -> D -> G)."""
    # G major (G2=43, B2=47, D3=50, G3=55, B3=59), C major (C3=48, E3=52, G3=55, C4=60), D major (D3=50, A3=57, D4=62, F#4=66)
    prog = [
        # (bass_note, mid_notes, top_notes)
        (_note(43, 6, 3, 4), [_note(47, 5, 2, 3), _note(50, 4, 0, 3)], [_note(55, 3, 0, 2), _note(59, 2, 0, 2)]),
        (_note(48, 5, 3, 4), [_note(52, 4, 2, 3), _note(55, 3, 0, 3)], [_note(60, 2, 1, 2)]),
        (_note(50, 4, 0, 4), [_note(57, 3, 2, 3), _note(62, 2, 3, 3)], [_note(66, 1, 2, 2)]),
        (_note(43, 6, 3, 4), [_note(47, 5, 2, 3), _note(50, 4, 0, 3)], [_note(55, 3, 0, 2), _note(59, 2, 0, 2)]),
    ]
    measures = []
    for m_idx in range(n_bars):
        bass, mid, top = prog[m_idx % len(prog)]
        slots = [{"slot": s + 1, "time_sec": m_idx * 2.0 + s * 0.125, "notes": []} for s in range(16)]
        # Shatter each strum across adjacent 16th slots + start with a 16th rest (classic unplayable smear!)
        slots[1]["notes"] = [dict(bass)]
        slots[2]["notes"] = [dict(n) for n in mid]
        slots[3]["notes"] = [dict(n) for n in top]
        slots[5]["notes"] = [dict(bass), dict(mid[0])]
        slots[6]["notes"] = [dict(n) for n in top]
        slots[9]["notes"] = [dict(bass)]
        slots[10]["notes"] = [dict(n) for n in [*mid, *top]]
        slots[13]["notes"] = [dict(mid[0])]
        slots[14]["notes"] = [dict(bass), dict(top[0])]
        measures.append({"measure": m_idx + 1, "start_sec": m_idx * 2.0, "slots": slots})

    return {
        "analysis": {
            "meter": "4/4",
            "subdivision": 16,
            "tuning": "EADGBE",
            "capo": 0,
            "max_fret": 12,
            "instrument": "acoustic-guitar",
            "backend": "polyphonic",
            "layout": "guitar-linked-tab",
            "grid": {"eighth_sec": 0.25, "slot_sec": 0.125, "quarter_bpm": 120.0},
        },
        "measures": measures,
    }


def test_chord_symbol_detection_and_measure_inference():
    # G major triad (G=7, B=11, D=2) with G bass
    g = detect_chord_symbol({7: 3.0, 11: 2.0, 2: 2.5}, bass_pc=7, key_name="G")
    assert g is not None and g["text"] == "G" and g["kind"] == "major"

    # Am triad (A=9, C=0, E=4) with A bass
    am = detect_chord_symbol({9: 3.0, 0: 2.0, 4: 2.2}, bass_pc=9, key_name="G")
    assert am is not None and am["text"] == "Am" and am["kind"] == "minor"

    # G/B first-inversion slash chord
    gb = detect_chord_symbol({7: 2.2, 11: 3.0, 2: 2.0}, bass_pc=11, key_name="G")
    assert gb is not None and gb["text"] == "G/B" and gb["bass_step"] == "B"

    # Measure-level progression G -> C -> D -> G
    shattered = _build_shattered_strum_score(n_bars=4)
    simp = simplify_strum_measures(shattered, key_name="G")
    chords = infer_measure_chords(simp["measures"], key_name="G")
    labels = [chords[(m, 0)]["text"] for m in (1, 2, 3, 4)]
    assert labels == ["G", "C", "D", "G"]


def test_simplify_strum_coalesces_16ths_resolves_clashes_and_emits_harmony_xml(tmp_path: Path):
    shattered = _build_shattered_strum_score(n_bars=4)
    # Inject a same-string D3+E3 hammer-on collision in bar 1 slots 0 & 1 to verify no fret-7 pushout
    shattered["measures"][0]["slots"][0]["notes"] = [_note(50, 4, 0, 2, amp=0.8)]
    shattered["measures"][0]["slots"][1]["notes"].append(_note(52, 4, 2, 2, amp=0.5))

    simplified = simplify_strum_measures(shattered, key_name="G")
    assert simplified["analysis"]["subdivision"] == 8
    assert simplified["analysis"]["style"] == "strum"
    assert len(simplified["measures"][0]["slots"]) == 8
    assert simplified["chords"]  # chord symbols inferred

    # Every assigned note must stay in playable open-guitar range (frets 0..5) with no duplicate strings
    for m in simplified["measures"]:
        for sl in m["slots"]:
            strings = [n["string"] for n in sl["notes"]]
            assert len(strings) == len(set(strings))
            assert all(0 <= int(n["fret"]) <= 5 for n in sl["notes"])

    # Build MusicXML in strum mode: single voice (no Voice 2 rest soup!), <harmony> emitted, TAB beamed
    tree = build_musicxml(
        simplified,
        title="Strum Test",
        composer="Test",
        key_name="G",
        layout="guitar-linked-tab",
        style="strum",
    )
    xml_path = tmp_path / "strum_test.musicxml"
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)

    audit = audit_musicxml(xml_path, max_fret=12, expected_capo=0)
    assert audit["status"] == "pass", audit
    assert audit["stats"]["divisions"] == 2
    assert audit["stats"]["fret_max"] <= 5

    root = ET.parse(xml_path).getroot()
    chord_words = [
        w.text
        for w in root.findall(".//direction/direction-type/words")
        if w.attrib.get("font-weight") == "bold" and w.text in ("G", "C", "D")
    ]
    assert len(chord_words) >= 4
    # Single-voice strummed layout should have zero Voice 2 notes/rests on Staff 1
    v2_staff1 = [n for n in root.findall(".//note") if n.findtext("staff") == "1" and n.findtext("voice") == "2"]
    assert v2_staff1 == []
    # TAB staff should include <beam> tags so 8th notes beam cleanly instead of floating flags
    tab_beams = [
        n.find("beam")
        for n in root.findall(".//note")
        if n.findtext("staff") == "2" and n.find("beam") is not None
    ]
    assert len(tab_beams) > 0


def test_review_score_blocks_unplayable_strum_shatter_and_passes_after_strum_mode(tmp_path: Path):
    shattered = _build_shattered_strum_score(n_bars=8)
    manifest = default_manifest(slug="strum-mess", title="Strum Mess")
    manifest["musical"].update({"key_written": "G", "layout": "guitar-linked-tab", "subdivision": 16})
    clean_ver = {
        "status": "pass",
        "musicxml": {"status": "pass", "errors": [], "warnings": []},
        "midi_alignment": {"status": "pass", "errors": [], "warnings": []},
        "audio_roundtrip": {
            "status": "pass",
            "mode": "pitched_cqt",
            "summary": {
                "mean_pitch_exact_similarity": 0.85,
                "mean_onset_similarity": 0.78,
                "dtw_vs_linear_gap": 0.04,
                "flagged_measures": [],
            },
            "measures": [{"measure": i + 1, "pitch_exact_similarity": 0.85, "flagged": False} for i in range(8)],
        },
    }

    # 1. Build the messy 16th-note default version and verify review_score BLOCKS it as unplayable
    messy_xml = tmp_path / "messy.musicxml"
    build_musicxml(shattered, title="Messy", composer="", key_name="G", layout="guitar-linked-tab", style="auto").write(
        messy_xml, encoding="utf-8", xml_declaration=True
    )
    messy_review = review_score_data(shattered, manifest, xml_path=messy_xml, verification_report=clean_ver)
    codes = {f["code"] for f in messy_review["findings"]}
    assert "strum_shatter" in codes
    assert "sight_reading_unplayable" in codes
    assert messy_review["stop_gate"]["verdict"] == "rearrange"
    assert messy_review["stop_gate"]["stop_reason"] == "unplayable_rearrange_required"
    assert messy_review["dimensions"]["playability_idiom"]["score"] <= 10.5

    # 2. Rebuild with --style strum and verify all unplayable blockers vanish and rubric rockets up!
    clean_data = simplify_strum_measures(shattered, key_name="G")
    manifest_strum = default_manifest(slug="strum-clean", title="Strum Clean")
    manifest_strum["musical"].update({"key_written": "G", "layout": "guitar-linked-tab", "style": "strum", "subdivision": 8})
    clean_xml = tmp_path / "clean.musicxml"
    build_musicxml(clean_data, title="Clean", composer="", key_name="G", layout="guitar-linked-tab", style="strum").write(
        clean_xml, encoding="utf-8", xml_declaration=True
    )
    clean_review = review_score_data(clean_data, manifest_strum, xml_path=clean_xml, verification_report=clean_ver)
    clean_codes = {f["code"] for f in clean_review["findings"]}
    assert "strum_shatter" not in clean_codes
    assert "unreadable_rhythm_clutter" not in clean_codes
    assert "sight_reading_unplayable" not in clean_codes
    assert clean_review["stop_gate"]["verdict"] == "ship"
    assert clean_review["dimensions"]["playability_idiom"]["score"] == 20.0
    assert clean_review["total_score"] >= 85.0
