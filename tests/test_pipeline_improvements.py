"""Tests for ADR-017 pipeline improvements:
- Monophonic single-note-per-slot dominance
- Fast --refret-only fretting pass with video position priors
- BS-RoFormer no_vocals + other stem registration
- Stage 2.5 pre-engrave preflight gate (review_score.py --pre-engrave)
- Source CQT + onset caching in verify_score.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import extract_audio
import extract_notes
import review_score
import verify_score
from music_theory import resolve_tuning


def test_monophonic_slot_dedup_prevents_semitone_crunch():
    events = [
        {"written_midi": 57, "dur_slots": 1, "duration": 0.06, "amplitude": 0.45, "cqt_confidence": 0.40},
        {"written_midi": 58, "dur_slots": 3, "duration": 0.35, "amplitude": 0.72, "cqt_confidence": 0.85},
    ]
    mono_kept, _ = extract_notes.deduplicate_slot_notes(events, is_monophonic=True)
    assert len(mono_kept) == 1
    assert mono_kept[0]["written_midi"] == 58

    # Polyphonic chord (major 3rd) stays intact when is_monophonic=False
    chord = [
        {"written_midi": 57, "dur_slots": 2, "duration": 0.30, "amplitude": 0.75},
        {"written_midi": 61, "dur_slots": 2, "duration": 0.30, "amplitude": 0.72},
    ]
    poly_kept, _ = extract_notes.deduplicate_slot_notes(chord, is_monophonic=False, is_fretted_layout=True)
    assert [n["written_midi"] for n in poly_kept] == [57, 61]


def test_refret_quantized_measures_applies_video_position_priors():
    _, _, open_strings = resolve_tuning("EADGBE")
    # C4 (60) and F4 (65) have no open strings: low position is fret 1/1, upper position is fret 5/6 or 10/10
    quant_payload = {
        "analysis": {
            "meter": "4/4",
            "subdivision": 8,
            "tuning": "EADGBE",
            "capo": 0,
            "max_fret": 12,
        },
        "measures": [
            {
                "measure": 1,
                "start_sec": 0.0,
                "slots": [
                    {
                        "beat_eighth": 1,
                        "slot_index": 1,
                        "time_sec": 0.0,
                        "notes": [
                            {
                                "written_midi": 60,
                                "written_name": "C4",
                                "sounding_name": "C4",
                                "dur_eighths": 2,
                                "dur_slots": 2,
                                "amplitude": 0.8,
                                "start_sec": 0.0,
                                "string": 2,
                                "fret": 1,
                            },
                            {
                                "written_midi": 65,
                                "written_name": "F4",
                                "sounding_name": "F4",
                                "dur_eighths": 2,
                                "dur_slots": 2,
                                "amplitude": 0.8,
                                "start_sec": 0.0,
                                "string": 1,
                                "fret": 1,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    manifest = {
        "video_positions": {
            "observations": [
                {"id": "CP01", "time_sec": 0.0, "index_fret": 7, "confidence": "high", "unclear": False}
            ]
        }
    }
    updated, _ = extract_notes.refret_quantized_measures(
        quant_payload,
        manifest,
        open_strings=open_strings,
        max_fret=12,
        capo=0,
        meter_num=4,
        meter_den=4,
        subdivision=8,
        fingering_model="off",
    )
    notes = updated["measures"][0]["slots"][0]["notes"]
    assert [n["written_midi"] for n in notes] == [60, 65]
    # Under a strong 7th-position video prior, both pitches move up the neck (frets >= 5)
    assert all(int(n["fret"]) >= 5 for n in notes)


def test_roformer_registers_no_vocals_and_other(tmp_path, monkeypatch):
    stereo = tmp_path / "full_44k_stereo.wav"
    stereo.write_bytes(b"fake")
    stems_dir = tmp_path / "stems"

    def fake_run(cmd, **kwargs):
        out_dir = Path(cmd[cmd.index("--output_dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "full_44k_stereo_(Vocals)_bs.wav").write_bytes(b"v")
        (out_dir / "full_44k_stereo_(Instrumental)_bs.wav").write_bytes(b"i")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/audio-separator" if name == "audio-separator" else None)
    monkeypatch.setattr(extract_audio.subprocess, "run", fake_run)

    found = extract_audio._run_roformer_stems(stereo, stems_dir, "bs-roformer", as_json=True)
    assert "vocals" in found
    assert "no_vocals" in found
    assert "other" in found
    assert found["no_vocals"] == found["other"]
    assert Path(found["no_vocals"]).name == "no_vocals.wav"


def test_pre_engrave_review_proceed_warn_and_block():
    base_manifest = {
        "musical": {
            "layout": "lead-sheet",
            "backend": "monophonic",
            "meter": "4/4",
            "key_written": "C",
            "subdivision": 8,
        },
        "source_meta": {"duration_sec": 4.0},
    }
    clean_measures = [
        {
            "measure": m,
            "start_sec": (m - 1) * 2.0,
            "slots": [
                {
                    "beat_eighth": s + 1,
                    "slot_index": s + 1,
                    "time_sec": (m - 1) * 2.0 + s * 0.25,
                    "notes": (
                        [
                            {
                                "written_midi": 60 + (s % 4),
                                "written_name": "C4",
                                "dur_slots": 2,
                                "dur_eighths": 2,
                                "amplitude": 0.8,
                                "cqt_confidence": 0.9,
                            }
                        ]
                        if s % 2 == 0
                        else []
                    ),
                }
                for s in range(8)
            ],
        }
        for m in (1, 2)
    ]

    clean_quant = {
        "analysis": {
            "layout": "lead-sheet",
            "backend": "monophonic",
            "meter": "4/4",
            "subdivision": 8,
            "audio_duration_sec": 4.0,
            "diagnostics": {"warnings": []},
        },
        "measures": clean_measures,
    }
    res_ok = review_score.pre_engrave_review(clean_quant, base_manifest)
    assert res_ok["verdict"] == "proceed"
    assert res_ok["should_block"] is False

    # Diagnostic warning only -> warn (does not hard-block)
    warn_quant = {
        **clean_quant,
        "analysis": {
            **clean_quant["analysis"],
            "diagnostics": {"warnings": ["Check meter 3/4 vs 4/4"]},
        },
    }
    res_warn = review_score.pre_engrave_review(warn_quant, base_manifest)
    assert res_warn["verdict"] == "warn"
    assert res_warn["should_block"] is False

    # Partial source coverage (< 50% of 30s source transcribed) -> block_reextract
    short_manifest = {
        **base_manifest,
        "media": {"duration_sec": 30.0},
        "stages": {"extract_audio": {"params": {"start": 0.0, "end": 10.0}}},
    }
    res_block = review_score.pre_engrave_review(clean_quant, short_manifest)
    assert res_block["verdict"] == "block_reextract"
    assert res_block["should_block"] is True
    assert "partial_source_coverage" in res_block["upstream_blockers"]


def test_verify_score_caches_source_cqt(tmp_path):
    audio_dir = tmp_path / "audio"
    extracted_dir = tmp_path / "extracted"
    renders_dir = tmp_path / "renders"
    audio_dir.mkdir()
    extracted_dir.mkdir()
    renders_dir.mkdir()

    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    wave = (0.4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    orig_wav = audio_dir / "full_44k_mono.wav"
    ren_wav = renders_dir / "demo_rendered.wav"
    sf.write(str(orig_wav), wave, sr)
    sf.write(str(ren_wav), wave, sr)

    quant_data = {
        "analysis": {
            "meter": "4/4",
            "subdivision": 8,
            "capo": 0,
            "layout": "lead-sheet",
            "backend": "monophonic",
            "midi_range_used": [48, 84],
            "grid": {"slot_sec": 0.25, "eighth_sec": 0.25},
        },
        "measures": [
            {
                "measure": 1,
                "start_sec": 0.0,
                "slots": [{"slot_index": i + 1, "time_sec": i * 0.25, "notes": []} for i in range(8)],
            }
        ],
    }

    cache_file = extracted_dir / "source_cqt_cache.npz"
    assert not cache_file.exists()

    rep1 = verify_score.audit_audio_roundtrip(orig_wav, ren_wav, quant_data)
    assert cache_file.is_file()
    rep2 = verify_score.audit_audio_roundtrip(orig_wav, ren_wav, quant_data)
    assert rep1["summary"]["mean_pitch_exact_similarity"] == rep2["summary"]["mean_pitch_exact_similarity"]
