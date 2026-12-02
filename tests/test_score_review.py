from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import default_manifest, load_manifest, save_manifest
from music_theory import midi_to_name
from review_score import evaluate_stop_gate, review_score_data
from score_ir import apply_patches, load_patches

GOLDEN_BUNDLE = ROOT / "transcriptions" / "farewell-to-whalley-range"


def _note(
    midi: int,
    dur_slots: int = 1,
    string: int | None = None,
    fret: int | None = None,
    low_confidence: bool = False,
    out_of_key: bool = False,
    drum_part: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "written_midi": midi,
        "written_name": midi_to_name(midi),
        "sounding_name": midi_to_name(midi),
        "dur_slots": dur_slots,
        "dur_eighths": dur_slots,
        "amplitude": 0.8,
        "cqt_confidence": 0.3 if low_confidence else 0.9,
        "low_confidence": low_confidence,
        "out_of_key": out_of_key,
    }
    if string is not None:
        out["string"] = string
    if fret is not None:
        out["fret"] = fret
    if drum_part is not None:
        out["drum_part"] = drum_part
    return out


def _make_score(
    bars: list[list[list[dict[str, Any]]]],
    meter: str = "4/4",
    layout: str = "guitar-linked-tab",
    instrument: str = "acoustic-guitar",
    tuning: str | None = "EADGBE",
    key_written: str = "C",
    backend: str = "polyphonic",
) -> tuple[dict[str, Any], dict[str, Any]]:
    measures = []
    for m_idx, bar_slots in enumerate(bars, start=1):
        measures.append(
            {
                "measure": m_idx,
                "start_sec": round((m_idx - 1) * 2.0, 3),
                "slots": [{"slot": s_i + 1, "time_sec": round((m_idx - 1) * 2.0 + s_i * 0.25, 3), "notes": notes} for s_i, notes in enumerate(bar_slots)],
            }
        )
    quant = {
        "analysis": {
            "meter": meter,
            "subdivision": 8,
            "tuning": tuning,
            "capo": 0,
            "max_fret": 12,
            "layout": layout,
            "instrument": instrument,
            "backend": backend,
            "key_written": key_written,
            "grid": {"slot_sec": 0.25, "eighth_sec": 0.25, "quarter_bpm": 120.0},
        },
        "measures": measures,
    }
    manifest = default_manifest("test-song", title="Test Song")
    manifest["musical"].update(
        {
            "meter": meter,
            "layout": layout,
            "instrument": instrument,
            "tuning": tuning or "",
            "key_written": key_written,
            "key_sounding": key_written,
            "backend": backend,
            "capo": 0,
            "max_fret": 12,
        }
    )
    return quant, manifest


def _clean_verification_report(n_bars: int = 4, mean_pe: float = 0.86) -> dict[str, Any]:
    return {
        "status": "pass",
        "musicxml": {"status": "pass", "errors": [], "warnings": []},
        "midi_alignment": {"status": "pass", "errors": [], "warnings": []},
        "audio_roundtrip": {
            "status": "pass",
            "summary": {
                "mean_pitch_exact_similarity": mean_pe,
                "mean_chroma_similarity": 0.94,
                "flagged_measures": [],
                "top_residual_hypotheses": [],
            },
            "measures": [
                {"measure": i, "pitch_exact_similarity": mean_pe, "chroma_similarity": 0.94, "flagged": False, "residual_hypotheses": []}
                for i in range(1, n_bars + 1)
            ],
        },
    }


def test_clean_score_ships_immediately() -> None:
    # 4 clean diatonic bars in C major on EADGBE guitar (with thumb bass alternating cleanly)
    bar = [
        [_note(48, dur_slots=2, string=5, fret=3), _note(64, dur_slots=2, string=1, fret=0)],
        [],
        [_note(52, dur_slots=2, string=4, fret=2)],  # solo bass thumb note -> must NOT trigger octave_blip
        [],
        [_note(67, dur_slots=2, string=1, fret=3)],
        [],
        [_note(64, dur_slots=2, string=1, fret=0)],
        [],
    ]
    quant, manifest = _make_score([bar, bar, bar, bar])
    rep = review_score_data(quant, manifest, verification_report=_clean_verification_report(4))

    assert rep["total_score"] >= 95.0
    assert rep["counts"]["high"] == 0
    assert rep["stop_gate"]["verdict"] == "ship"
    assert rep["stop_gate"]["should_stop"] is True
    assert rep["stop_gate"]["stop_reason"] == "threshold_met"
    codes = {f["code"] for f in rep["findings"]}
    assert "octave_blip" not in codes


def test_guitar_weirdness_detectors() -> None:
    # Bar 1: semitone crunch (E4 + F4), retrigger stutter (C3/2 -> C3), unforced string hop (B3 (2:0) -> (3:4)),
    #        crowded 5-note chord, and audio-backed out-of-key extra_pitch (F#4)
    bar1 = [
        [_note(48, dur_slots=3, string=5, fret=3), _note(64, string=1, fret=0), _note(65, string=1, fret=1)],  # semitone crunch + dup string!
        [_note(48, dur_slots=1, string=5, fret=3)],  # retrigger stutter of C3!
        [_note(59, string=2, fret=0)],  # B3 on (2:0)
        [_note(59, string=3, fret=4)],  # unforced string hop to (3:4)
        [_note(52, string=4, fret=2), _note(55, string=3, fret=0), _note(59, string=2, fret=0), _note(64, string=1, fret=0), _note(66, string=1, fret=2)],  # 5 notes + F#4 out-of-key
        [_note(67, string=1, fret=10)],  # fret whiplash from ~2 -> 10
        [],
        [],
    ]
    # Bar 2: empty interior bar
    bar2 = [[] for _ in range(8)]
    # Bar 3: normal bar
    bar3 = [[_note(60, string=2, fret=1)], [], [_note(64, string=1, fret=0)], [], [_note(67, string=1, fret=3)], [], [_note(64, string=1, fret=0)], []]
    # Bar 4: chopped ending stub (only 1-slot hit at beat 1)
    bar4 = [[_note(48, dur_slots=1, string=5, fret=3)], [], [], [], [], [], [], []]

    quant, manifest = _make_score([bar1, bar2, bar3, bar4])
    ver = _clean_verification_report(4)
    ver["audio_roundtrip"]["measures"][0]["residual_hypotheses"] = [
        {"kind": "extra_pitch", "beat": 3, "written_name": "F#4", "sounding_name": "F#4", "residual": -0.45}
    ]
    rep = review_score_data(quant, manifest, verification_report=ver)

    codes = {f["code"] for f in rep["findings"]}
    assert "semitone_crunch" in codes
    assert "duplicate_string_chord" in codes
    assert "retrigger_stutter" in codes
    assert "string_hop" in codes
    # 5 notes is a legal guitar chord (one per string); the impossible part of this fixture is the doubled
    # string 1, which duplicate_string_chord reports. crowded_chord is reserved for > 6 notes.
    assert "crowded_chord" not in codes
    assert "fret_whiplash" in codes
    assert "empty_interior_bar" in codes
    assert "ending_stub_bar" in codes
    assert "out_of_key_note" in codes
    # F#4 matched extra_pitch residual -> elevated to high severity
    ook = [f for f in rep["findings"] if f["code"] == "out_of_key_note"]
    assert any(f["severity"] == "high" for f in ook)
    assert rep["stop_gate"]["verdict"] == "improve"
    assert rep["stop_gate"]["should_stop"] is False
    assert len(rep["top_actions"]) <= 5


def test_forced_chord_string_hop_is_ignored() -> None:
    # Slot 1 has G3 on (3:0) + B3 on (2:0); slot 2 has G#3 on (3:1) + B3 on (2:0);
    # Wait: slot 1 has B3 on (2:0) while string 3 is occupied by G3(3:0).
    # Slot 3 moves B3 to (3:4) — fret_diff=4 (>3) flags, whereas DADGAD (2:2) -> (3:4) with fret_diff=2 and string 3 occupied is ignored!
    bar = [
        [_note(56, string=3, fret=1), _note(59, string=2, fret=2)],  # string 3 occupied by G#3 -> B3 forced to (2:2)
        [],
        [_note(59, string=3, fret=4)],  # B3 returns to (3:4), fret_diff=2 -> should NOT flag
        [],
        [_note(61, string=2, fret=4)],
        [],
        [],
        [],
    ]
    quant, manifest = _make_score([bar], tuning="DADGAD", key_written="F#m")
    rep = review_score_data(quant, manifest, verification_report=_clean_verification_report(1))
    codes = {f["code"] for f in rep["findings"]}
    assert "string_hop" not in codes


def test_piano_monophonic_and_percussion_rubrics() -> None:
    # Piano: RH spans 17 semitones (C4..F5)
    p_bar = [[_note(60), _note(77)], [], [], [], [], [], [], []]
    pq, pm = _make_score([p_bar], layout="piano-grand-staff", instrument="piano", tuning=None)
    p_rep = review_score_data(pq, pm, verification_report=_clean_verification_report(1))
    assert any(f["code"] == "wide_hand_span" and f["severity"] == "high" for f in p_rep["findings"])

    # Monophonic lead-sheet: simultaneous polyphony + isolated octave blip
    m_bar = [
        [_note(72)],
        [_note(91)],  # +19 st spike then snaps back to C5
        [_note(72)],
        [_note(74), _note(76)],  # accidental polyphony on monophonic staff
        [], [], [], [],
    ]
    mq, mm = _make_score([m_bar], layout="lead-sheet", instrument="tin-whistle", tuning=None, backend="monophonic")
    m_rep = review_score_data(mq, mm, verification_report=_clean_verification_report(1))
    m_codes = {f["code"] for f in m_rep["findings"]}
    assert "monophonic_polyphony" in m_codes
    assert "octave_blip" in m_codes

    # Percussion: >4 simultaneous limbs + unknown drum MIDI, while pitch_sanity stays 20/20
    d_bar = [
        [_note(36, drum_part="kick"), _note(38, drum_part="snare"), _note(42, drum_part="hihat_closed"), _note(49, drum_part="crash"), _note(99)],
        [], [], [], [], [], [], [],
    ]
    dq, dm = _make_score([d_bar], layout="drum-kit", instrument="drum-kit", tuning=None, backend="percussion")
    d_rep = review_score_data(dq, dm, verification_report=_clean_verification_report(1))
    d_codes = {f["code"] for f in d_rep["findings"]}
    assert d_rep["dimensions"]["pitch_sanity"]["score"] == 20.0
    assert "drum_limb_overflow" in d_codes
    assert "unknown_drum_midi" in d_codes


def test_anti_spiral_stop_gate_rules() -> None:
    # 1. Ship threshold met with 0 high issues
    g1 = evaluate_stop_gate(86.0, 0, 2, False, 0, 2, None, 85.0, 3.0)
    assert g1["should_stop"] is True and g1["stop_reason"] == "threshold_met"

    # 2. High issue blocks shipping even if score >= 85 (while passes remain)
    g2 = evaluate_stop_gate(88.0, 1, 0, False, 0, 2, None, 85.0, 3.0)
    assert g2["should_stop"] is False and g2["verdict"] == "improve"

    # 3. Budget exhausted stops even if score < 85
    g3 = evaluate_stop_gate(72.0, 2, 5, False, 2, 2, 5.0, 85.0, 3.0)
    assert g3["should_stop"] is True and g3["stop_reason"] == "max_passes_reached"

    # 4. Diminishing returns stops when gain < min_gain
    g4 = evaluate_stop_gate(78.0, 1, 3, False, 1, 2, 1.5, 85.0, 3.0)
    assert g4["should_stop"] is True and g4["stop_reason"] == "diminishing_returns"

    # 5. Hard verification failure overrides diminishing returns while passes remain
    g5 = evaluate_stop_gate(78.0, 1, 0, True, 1, 2, 0.0, 85.0, 3.0)
    assert g5["should_stop"] is False and g5["verdict"] == "improve"


def test_cli_idempotent_pass_tracking_and_budget_stop(tmp_path: Path) -> None:
    from verification_evidence import fingerprint, render_evidence

    bundle = tmp_path / "mini-bundle"
    (bundle / "audio").mkdir(parents=True)
    (bundle / "extracted").mkdir(parents=True)
    (bundle / "score").mkdir(parents=True)
    (bundle / "renders").mkdir(parents=True)

    bar = [
        [_note(48, dur_slots=3, string=5, fret=3), _note(64, string=1, fret=0), _note(65, string=1, fret=1)],
        [_note(48, dur_slots=1, string=5, fret=3)],
        [_note(59, string=2, fret=0)],
        [_note(59, string=3, fret=4)],
        [], [], [], [],
    ]
    quant, manifest = _make_score([bar, bar])
    (bundle / "audio" / "full_44k_mono.wav").write_bytes(b"RIFF-orig")
    (bundle / "score" / "mini-bundle.musicxml").write_text("<score-partwise/>", encoding="utf-8")
    (bundle / "score" / "mini-bundle.mscz").write_bytes(b"PK-mscz")
    (bundle / "renders" / "mini-bundle_rendered.mid").write_bytes(b"MThd")
    (bundle / "renders" / "mini-bundle_rendered.wav").write_bytes(b"RIFF-ren")
    save_manifest(bundle, manifest)
    (bundle / "extracted" / "quantized_measures.json").write_text(json.dumps(quant), encoding="utf-8")

    def refresh_verification() -> None:
        ver = _clean_verification_report(2)
        ver["evidence"] = {
            "source": "audio/full_44k_mono.wav",
            "source_sha256": fingerprint(bundle / "audio" / "full_44k_mono.wav"),
            "mix_sha256": fingerprint(bundle / "audio" / "full_44k_mono.wav"),
            "render": render_evidence(bundle),
            "render_current": True,
            "extraction_source_current": True,
        }
        (bundle / "renders" / "verification_report.json").write_text(json.dumps(ver), encoding="utf-8")

    refresh_verification()

    def run_review(*extra: str) -> dict[str, Any]:
        res = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "review_score.py"), str(bundle), "--json", "--full", *extra],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout)

    # Pass 0 (baseline)
    r0 = run_review()
    assert r0["stop_gate"]["passes_used"] == 0
    assert r0["stop_gate"]["should_stop"] is False

    # Re-running on unchanged bundle must be idempotent (still 0 passes used!)
    r0_again = run_review()
    assert r0_again["stop_gate"]["passes_used"] == 0
    assert len(r0_again["history"]) == 1

    # Apply a patch that fixes semitone crunch -> score improves cleanly -> Pass 1
    patches_1 = {
        "version": 1,
        "patches": [
            {"op": "delete_note", "measure": 1, "slot": 1, "pitch": "F4"},
            {"op": "delete_note", "measure": 2, "slot": 1, "pitch": "F4"},
        ],
    }
    (bundle / "score" / "patches.json").write_text(json.dumps(patches_1), encoding="utf-8")
    refresh_verification()
    r1 = run_review()
    assert r1["stop_gate"]["passes_used"] == 1
    assert r1["delta_from_previous"] > 0

    # Apply a no-op/tiny patch -> triggers diminishing returns or budget cap
    patches_2 = {
        "version": 1,
        "patches": [
            *patches_1["patches"],
            {"op": "set_fret", "measure": 1, "slot": 3, "pitch": "B3", "string": 2, "fret": 0},
        ],
    }
    (bundle / "score" / "patches.json").write_text(json.dumps(patches_2), encoding="utf-8")
    refresh_verification()
    r2 = run_review()
    assert r2["stop_gate"]["passes_used"] == 2
    assert r2["stop_gate"]["should_stop"] is True
    assert (bundle / "renders" / "score_review.json").exists()


@pytest.mark.skipif(not GOLDEN_BUNDLE.exists(), reason="Reference golden bundle not present")
def test_golden_bundle_review_smoke() -> None:
    manifest = load_manifest(GOLDEN_BUNDLE)
    quant = json.loads((GOLDEN_BUNDLE / "extracted" / "quantized_measures.json").read_text(encoding="utf-8"))
    patched, _ = apply_patches(quant, load_patches(GOLDEN_BUNDLE))
    ver_path = GOLDEN_BUNDLE / "renders" / "verification_report.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else None
    xml_path = GOLDEN_BUNDLE / "score" / "farewell-to-whalley-range.musicxml"

    rep = review_score_data(patched, manifest, xml_path=xml_path, verification_report=ver)
    assert 0.0 <= rep["total_score"] <= 100.0
    assert set(rep["dimensions"]) == {
        "pitch_sanity",
        "rhythm_cleanliness",
        "playability_idiom",
        "structural_consistency",
        "audio_fidelity",
    }
    # Fingerstyle bass thumb notes must not produce false-positive octave_blip findings
    assert not any(f["code"] == "octave_blip" for f in rep["findings"])
    assert len(rep["top_actions"]) <= 5
