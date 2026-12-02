"""Regression tests for ADR-013 harness upgrades:
1. Meter periodicity estimation (3/4 waltz vs 4/4) & double-time tempo guard
2. Automatic Demucs `no_vocals` / `vocals` stem routing
3. Tenor vocal auto-clef (`treble-8vb`) and monophonic pre-scoop merging
4. Smarter `diff_sections` fallback to `section_suggestions`
5. Guitar harmonic (`diamond` + `<harmonic/>`) and dead-note (`x`) MusicXML idioms
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from build_score import build_musicxml
from extract_notes import estimate_meter_candidates, resolve_audio_input
from manifest import default_manifest
from music_theory import midi_to_name
from score_ir import diff_sections
from verify_score import audit_musicxml


def _synth_bar_notes(chords: list[list[int]], beats_per_bar: int, q_sec: float = 0.5) -> list[dict]:
    notes = []
    for bar_i, pcs in enumerate(chords):
        for b in range(beats_per_bar):
            t = (bar_i * beats_per_bar + b) * q_sec
            # Beat 1 has strong bass root + chord; beats 2..N have upper chord strums
            if b == 0:
                notes.append({"start": t, "written_midi": 40 + pcs[0], "amplitude": 0.9})
            for p in pcs:
                notes.append({"start": t, "written_midi": 52 + p, "amplitude": 0.65 if b > 0 else 0.8})
    return notes


def test_meter_candidates_distinguish_34_waltz_from_44():
    # 8 bars of 3/4 waltz: Am | Am | C | C | G | G | D | D
    chords_34 = [[9, 0, 4], [9, 0, 4], [0, 4, 7], [0, 4, 7], [7, 11, 2], [7, 11, 2], [2, 6, 9], [2, 6, 9]]
    notes_34 = _synth_bar_notes(chords_34, beats_per_bar=3, q_sec=0.5)
    cands_34 = estimate_meter_candidates(notes_34, anchor_sec=0.0, quarter_sec=0.5)
    assert len(cands_34) == 2
    assert cands_34[0]["meter"] == "3/4"
    assert cands_34[0]["score"] > cands_34[1]["score"]

    # 8 bars of 4/4: G | D | Em | C | G | D | Em | C
    chords_44 = [[7, 11, 2], [2, 6, 9], [4, 7, 11], [0, 4, 7]] * 2
    notes_44 = _synth_bar_notes(chords_44, beats_per_bar=4, q_sec=0.5)
    cands_44 = estimate_meter_candidates(notes_44, anchor_sec=0.0, quarter_sec=0.5)
    assert cands_44[0]["meter"] == "4/4"
    assert cands_44[0]["score"] > cands_44[1]["score"]


def test_resolve_audio_input_auto_routes_mix_stems(tmp_path: Path):
    stems_dir = tmp_path / "audio" / "stems" / "htdemucs" / "full"
    stems_dir.mkdir(parents=True)
    for name in ("vocals.wav", "no_vocals.wav", "other.wav", "drums.wav", "bass.wav"):
        (stems_dir / name).write_bytes(b"RIFF")

    manifest = default_manifest(slug="mix-test", title="Mix Test")
    manifest["musical"]["mix_type"] = "mix"
    manifest["artifacts"]["stems"] = {
        k: f"audio/stems/htdemucs/full/{k}.wav" for k in ("vocals", "no_vocals", "other", "drums", "bass")
    }

    assert resolve_audio_input(tmp_path, manifest, None, None, instrument="acoustic-guitar").name == "other.wav"
    assert resolve_audio_input(tmp_path, manifest, None, None, instrument="voice").name == "vocals.wav"
    assert resolve_audio_input(tmp_path, manifest, None, None, instrument="drum-kit").name == "drums.wav"
    assert resolve_audio_input(tmp_path, manifest, None, None, instrument="bass-guitar").name == "bass.wav"
    # Explicit --stem always wins
    assert resolve_audio_input(tmp_path, manifest, None, "no_vocals", instrument="acoustic-guitar").name == "no_vocals.wav"


def test_tenor_voice_auto_selects_treble_8vb_clef(tmp_path: Path):
    def _vnote(m: int) -> dict:
        return {"written_midi": m, "written_name": midi_to_name(m), "amplitude": 0.75, "dur_slots": 2, "dur_eighths": 2}

    # Male tenor range (A2..C4, median ~G3=55 < C4=60)
    quant_male = {
        "analysis": {"meter": "4/4", "subdivision": 8, "instrument": "voice", "grid": {"quarter_bpm": 100}},
        "measures": [
            {
                "measure": 1,
                "start_sec": 0.0,
                "slots": [{"slot": i + 1, "notes": [_vnote(55)] if i % 2 == 0 else []} for i in range(8)],
            }
        ],
    }
    xml_male = tmp_path / "male.musicxml"
    build_musicxml(quant_male, title="Tenor", composer="", key_name="Ab", layout="lead-sheet", instrument="voice").write(
        xml_male, encoding="utf-8", xml_declaration=True
    )
    root_m = ET.parse(xml_male).getroot()
    assert root_m.findtext(".//clef/clef-octave-change") == "-1"

    # Soprano range (E4..C5, median ~G4=67 >= C4=60) stays standard treble
    quant_sop = {
        "analysis": {"meter": "4/4", "subdivision": 8, "instrument": "voice", "grid": {"quarter_bpm": 100}},
        "measures": [
            {
                "measure": 1,
                "start_sec": 0.0,
                "slots": [{"slot": i + 1, "notes": [_vnote(67)] if i % 2 == 0 else []} for i in range(8)],
            }
        ],
    }
    xml_sop = tmp_path / "sop.musicxml"
    build_musicxml(quant_sop, title="Soprano", composer="", key_name="G", layout="lead-sheet", instrument="voice").write(
        xml_sop, encoding="utf-8", xml_declaration=True
    )
    root_s = ET.parse(xml_sop).getroot()
    assert root_s.find(".//clef/clef-octave-change") is None


def test_diff_sections_prefers_repeated_suggestions_over_blind_4bar_split():
    # 16 bars where M1-8 == M9-16 (A and A'), while M1-4 != M5-8 (Intro has 2 halves: Am-C then G-G)
    measures = []
    for m in range(1, 17):
        in_first_half = ((m - 1) % 8) < 4
        pitch = 57 if in_first_half else 55
        measures.append(
            {
                "measure": m,
                "start_sec": (m - 1) * 1.5,
                "slots": [
                    {"slot": 1, "notes": [{"written_midi": pitch, "written_name": midi_to_name(pitch)}]},
                    *[{"slot": s, "notes": []} for s in range(2, 7)],
                ],
            }
        )
    quant = {
        "analysis": {
            "section_suggestions": [
                {"measure": 1, "label": "A"},
                {"measure": 9, "label": "A'", "similarity_to_A": 1.0},
            ]
        },
        "measures": measures,
    }
    # User gave non-repeating labels (Intro / Verse); diff_sections should compare A@M1 vs A'@M9 (0 diffs!),
    # NOT blindly compare M1-4 vs M5-8!
    diffs = diff_sections(quant, sections={1: "Intro", 9: "Verse"})
    assert len(diffs) == 1
    assert diffs[0]["section_a"] == "A@M1" and diffs[0]["section_b"] == "A'@M9"
    assert diffs[0]["bar_diffs"] == []


def test_guitar_harmonic_and_dead_note_idioms_emit_valid_musicxml(tmp_path: Path):
    quant = {
        "analysis": {
            "meter": "4/4",
            "subdivision": 8,
            "tuning": "EADGBE",
            "capo": 0,
            "instrument": "acoustic-guitar",
            "grid": {"quarter_bpm": 120},
        },
        "measures": [
            {
                "measure": 1,
                "start_sec": 0.0,
                "slots": [
                    {
                        "slot": 1,
                        "notes": [
                            {
                                "written_midi": 76,
                                "written_name": "E5",
                                "amplitude": 0.8,
                                "dur_slots": 2,
                                "string": 1,
                                "fret": 12,
                                "articulation": "harmonic",
                            }
                        ],
                    },
                    {"slot": 2, "notes": []},
                    {
                        "slot": 3,
                        "notes": [
                            {
                                "written_midi": 52,
                                "written_name": "E3",
                                "amplitude": 0.7,
                                "dur_slots": 1,
                                "string": 4,
                                "fret": 2,
                                "articulation": "dead",
                            }
                        ],
                    },
                    *[{"slot": s, "notes": []} for s in range(4, 9)],
                ],
            }
        ],
    }
    xml_path = tmp_path / "idioms.musicxml"
    build_musicxml(quant, title="Idioms", composer="", key_name="Em", layout="guitar-linked-tab").write(
        xml_path, encoding="utf-8", xml_declaration=True
    )
    audit = audit_musicxml(xml_path, max_fret=19, expected_capo=0)
    assert audit["status"] == "pass", audit

    root = ET.parse(xml_path).getroot()
    noteheads = [nh.text for nh in root.findall(".//note/notehead")]
    assert "diamond" in noteheads
    assert "x" in noteheads
    assert root.find(".//notations/technical/harmonic/natural") is not None
