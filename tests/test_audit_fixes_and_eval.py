"""Regression tests for audit findings + reproducible fresh-clone accuracy evaluation."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_score import build_musicxml
from manifest import default_manifest, save_manifest, source_time_offset
from music_theory import midi_to_name
from review_score import review_score_data
from verification_evidence import fingerprint, render_evidence, verification_is_current
from verify_score import audit_audio_roundtrip, audit_midi_alignment, audit_musicxml


def _synth_melody_wav(
    notes: list[tuple[int, float, float]],
    sr: int = 22050,
    total_sec: float | None = None,
) -> np.ndarray:
    """Synthesize a clean harmonic melody with crisp attacks for deterministic E2E evaluation."""
    dur = total_sec if total_sec is not None else (max(end for _, _, end in notes) + 0.3)
    y = np.zeros(int(round(dur * sr)), dtype=np.float32)
    for midi, t0, t1 in notes:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(len(y), int(round(t1 * sr)))
        n = i1 - i0
        if n <= 16:
            continue
        t = np.arange(n, dtype=np.float32) / sr
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        sig = (
            0.70 * np.sin(2.0 * np.pi * f0 * t)
            + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
        env = np.ones(n, dtype=np.float32)
        atk = min(int(0.012 * sr), n // 4)
        rel = min(int(0.025 * sr), n // 4)
        if atk > 0:
            env[:atk] = np.linspace(0.0, 1.0, atk, dtype=np.float32)
        if rel > 0:
            env[-rel:] = np.linspace(1.0, 0.0, rel, dtype=np.float32)
        y[i0:i1] += (0.65 * sig * env).astype(np.float32)
    peak = float(np.max(np.abs(y))) + 1e-8
    return (y / peak * 0.85).astype(np.float32)


def _simple_quant(measures_pitches: list[list[tuple[int, int, int]]], *, meter: str = "4/4", subdivision: int = 8) -> dict:
    """Build minimal quantized_measures dict from [(slot_idx, midi, dur_slots), ...] per bar."""
    bar_slots = subdivision if meter == "4/4" else int(round(subdivision * 3 / 4))
    measures = []
    for m_idx, items in enumerate(measures_pitches, start=1):
        slots: list[dict] = [{"slot": i + 1, "notes": []} for i in range(bar_slots)]
        for s_idx, midi, dur in items:
            slots[s_idx]["notes"].append(
                {
                    "written_midi": midi,
                    "sounding_midi": midi,
                    "written_name": midi_to_name(midi),
                    "sounding_name": midi_to_name(midi),
                    "amplitude": 0.8,
                    "dur_slots": dur,
                    "dur_eighths": dur,
                }
            )
        measures.append({"measure": m_idx, "start_sec": (m_idx - 1) * 2.0, "slots": slots})
    return {
        "analysis": {
            "instrument": "flute",
            "backend": "monophonic",
            "layout": "lead-sheet",
            "meter": meter,
            "subdivision": subdivision,
            "capo": 0,
            "grid": {"quarter_bpm": 120.0, "eighth_sec": 0.25, "anchor_sec": 0.0, "bar_dur_sec": 2.0},
        },
        "measures": measures,
    }


def _clean_ver(n_bars: int = 2, *, onset: float = 0.80, pitch_exact: float = 0.88) -> dict:
    return {
        "status": "pass",
        "musicxml": {"status": "pass", "errors": [], "warnings": []},
        "midi_alignment": {"status": "pass", "errors": [], "warnings": []},
        "audio_roundtrip": {
            "status": "pass",
            "mode": "pitched_cqt",
            "summary": {
                "mean_pitch_exact_similarity": pitch_exact,
                "mean_onset_similarity": onset,
                "dtw_vs_linear_gap": 0.03,
                "flagged_measures": [],
            },
            "measures": [{"measure": i + 1, "pitch_exact_similarity": pitch_exact, "flagged": False} for i in range(n_bars)],
        },
    }


# ---------------------------------------------------------------------------
# P0: Release gate cannot reward missing/stale evidence or low onset alignment
# ---------------------------------------------------------------------------


def test_release_gate_blocks_missing_audio_low_onset_and_stale_evidence(tmp_path: Path) -> None:
    quant = _simple_quant([[(0, 62, 2), (2, 64, 2), (4, 66, 2), (6, 67, 2)]] * 2)
    manifest = default_manifest(slug="gate-test", title="Gate Test")
    manifest["musical"].update({"instrument": "flute", "layout": "lead-sheet", "key_written": "D"})

    # 1. Clean evidence -> ship
    clean = review_score_data(quant, manifest, verification_report=_clean_ver(2, onset=0.80, pitch_exact=0.88))
    assert clean["stop_gate"]["verdict"] == "ship"

    # 2. Missing rendered WAV / audio_roundtrip -> MUST NOT raise score or ship
    no_wav_ver = _clean_ver(2)
    no_wav_ver["audio_roundtrip"] = {"status": "warn", "warnings": ["Missing rendered WAV"], "summary": {}}
    no_wav = review_score_data(quant, manifest, verification_report=no_wav_ver)
    assert no_wav["stop_gate"]["verdict"] == "block_reextract"
    assert no_wav["total_score"] < clean["total_score"]
    assert any(f["code"] == "audio_evidence_missing" for f in no_wav["findings"])

    # 3. Missing verification report -> MUST block and penalize audio_fidelity
    no_ver = review_score_data(quant, manifest, verification_report=None)
    assert no_ver["stop_gate"]["verdict"] == "block_reextract"
    assert no_ver["dimensions"]["audio_fidelity"]["score"] < 15.0

    # 4. Low onset similarity (< 0.50, e.g. 0.4734) -> MUST block
    low_onset = review_score_data(quant, manifest, verification_report=_clean_ver(2, onset=0.4734, pitch_exact=0.88))
    assert low_onset["stop_gate"]["verdict"] == "block_reextract"
    assert any(f["code"] == "low_onset_alignment" for f in low_onset["findings"])

    # 5. Stale verification report (patches changed after verify) -> verification_is_current returns False
    bundle = tmp_path / "stale-bundle"
    for d in ("audio", "extracted", "score", "renders"):
        (bundle / d).mkdir(parents=True)
    (bundle / "audio" / "full_44k_mono.wav").write_bytes(b"RIFF-orig")
    (bundle / "extracted" / "quantized_measures.json").write_text(json.dumps(quant), encoding="utf-8")
    (bundle / "score" / "stale-bundle.musicxml").write_text("<score-partwise/>", encoding="utf-8")
    (bundle / "score" / "stale-bundle.mscz").write_bytes(b"PK")
    (bundle / "renders" / "stale-bundle_rendered.mid").write_bytes(b"MThd")
    (bundle / "renders" / "stale-bundle_rendered.wav").write_bytes(b"RIFF-ren")
    report = {
        "evidence": {
            "source": "audio/full_44k_mono.wav",
            "source_sha256": fingerprint(bundle / "audio" / "full_44k_mono.wav"),
            "mix_sha256": fingerprint(bundle / "audio" / "full_44k_mono.wav"),
            "render": render_evidence(bundle),
        }
    }
    assert verification_is_current(bundle, report) is True
    (bundle / "score" / "patches.json").write_text('{"version": 1, "patches": []}', encoding="utf-8")
    assert verification_is_current(bundle, report) is False


# ---------------------------------------------------------------------------
# P0: Exact-pitch MIDI event verification catches reordered & octave errors
# ---------------------------------------------------------------------------


def test_midi_alignment_catches_reordered_pitches_octave_errors_and_offsets(tmp_path: Path) -> None:
    quant = _simple_quant([[(0, 60, 2), (2, 64, 2), (4, 67, 2), (6, 72, 2)]])
    xml_path = tmp_path / "score.musicxml"
    build_musicxml(quant, title="MIDI Test", composer="", key_name="C", layout="lead-sheet").write(
        xml_path, encoding="utf-8", xml_declaration=True
    )

    def write_midi(name: str, notes: list[tuple[int, float, float]]) -> Path:
        pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
        inst = pretty_midi.Instrument(program=73)
        for pitch, start, end in notes:
            inst.notes.append(pretty_midi.Note(velocity=90, pitch=pitch, start=start, end=end))
        pm.instruments.append(inst)
        path = tmp_path / name
        pm.write(str(path))
        return path

    dummy_ext = tmp_path / "unused.mid"
    # Exact match (at 120 BPM, 1 quarter = 0.5s)
    exact_mid = write_midi("exact.mid", [(60, 0.0, 0.5), (64, 0.5, 1.0), (67, 1.0, 1.5), (72, 1.5, 2.0)])
    res_ok = audit_midi_alignment(dummy_ext, exact_mid, expected_xml=xml_path)
    assert res_ok["status"] == "pass"
    assert res_ok["stats"]["matched_events"] == 4

    # Reordered pitches (E4 and C4 swapped) -> MUST FAIL
    reordered_mid = write_midi("reordered.mid", [(64, 0.0, 0.5), (60, 0.5, 1.0), (67, 1.0, 1.5), (72, 1.5, 2.0)])
    res_reord = audit_midi_alignment(dummy_ext, reordered_mid, expected_xml=xml_path)
    assert res_reord["status"] == "fail"
    assert res_reord["stats"]["missing_event_count"] == 2

    # Octave error (C5 -> C4) -> MUST FAIL
    octave_mid = write_midi("octave.mid", [(60, 0.0, 0.5), (64, 0.5, 1.0), (67, 1.0, 1.5), (60, 1.5, 2.0)])
    res_oct = audit_midi_alignment(dummy_ext, octave_mid, expected_xml=xml_path)
    assert res_oct["status"] == "fail"
    assert res_oct["stats"]["missing_event_count"] == 1

    # Shortened release -> offset mismatch warning
    short_mid = write_midi("short.mid", [(60, 0.0, 0.2), (64, 0.5, 1.0), (67, 1.0, 1.5), (72, 1.5, 2.0)])
    res_short = audit_midi_alignment(dummy_ext, short_mid, expected_xml=xml_path)
    assert res_short["status"] == "warn"
    assert res_short["stats"]["offset_mismatch_count"] == 1


# ---------------------------------------------------------------------------
# P1: Video trim offset + score representation (tuplets, cross-bar ties, multi-part)
# ---------------------------------------------------------------------------


def test_source_time_offset_reads_trim_start() -> None:
    manifest = default_manifest(slug="trim-test", title="Trim Test")
    assert source_time_offset(manifest) == 0.0
    manifest["stages"]["extract_audio"] = {"params": {"start": 14.25, "end": 42.0}}
    assert source_time_offset(manifest) == 14.25


def test_score_representation_tuplets_cross_bar_ties_and_multipart(tmp_path: Path) -> None:
    # Triplet grid (subdivision=12 -> 12 slots per 4/4 bar) + note crossing bar 1 -> bar 2 + 2nd part
    quant = _simple_quant(
        [
            [(0, 62, 1), (1, 64, 1), (2, 66, 1), (9, 69, 6)],  # triplet on beat 1 + 6-slot note crossing into bar 2
            [(3, 67, 9)],
        ],
        meter="4/4",
        subdivision=12,
    )
    quant["measures"][0]["quarter_bpm"] = 112.0
    quant["measures"][1]["quarter_bpm"] = 124.0
    quant["parts"] = [
        {
            "analysis": {
                "instrument": "bass-guitar",
                "layout": "bass-staff",
                "subdivision": 12,
                "capo": 0,
            },
            "measures": [
                {
                    "measure": 1,
                    "start_sec": 0.0,
                    "slots": [{"slot": 1, "notes": [{"written_midi": 38, "written_name": "D2", "dur_slots": 12}]}]
                    + [{"slot": i, "notes": []} for i in range(2, 13)],
                },
                {
                    "measure": 2,
                    "start_sec": 2.0,
                    "slots": [{"slot": 1, "notes": [{"written_midi": 43, "written_name": "G2", "dur_slots": 12}]}]
                    + [{"slot": i, "notes": []} for i in range(2, 13)],
                },
            ],
        }
    ]

    xml_path = tmp_path / "rich.musicxml"
    build_musicxml(quant, title="Rich", composer="", key_name="D", layout="lead-sheet").write(
        xml_path, encoding="utf-8", xml_declaration=True
    )
    audit = audit_musicxml(xml_path, subdivision=12)
    assert audit["status"] == "pass", f"Rich MusicXML audit failed: {audit}"

    root = ET.parse(xml_path).getroot()
    assert len(root.findall("part")) == 2
    assert root.find(".//time-modification") is not None
    ties = {t.get("type") for t in root.findall(".//part[@id='P1']//tie")}
    assert {"start", "stop"}.issubset(ties)


# ---------------------------------------------------------------------------
# Specialist external backends (midi, transkun, rmvpe, adtof)
# ---------------------------------------------------------------------------


def test_external_backends_midi_transkun_rmvpe_adtof(tmp_path: Path) -> None:
    bundle = tmp_path / "ext-bundle"
    (bundle / "audio").mkdir(parents=True)
    wav = bundle / "audio" / "full_44k_mono.wav"
    melody = [(62, 0.0, 0.5), (64, 0.5, 1.0), (66, 1.0, 1.5), (67, 1.5, 2.0)]
    sf.write(str(wav), _synth_melody_wav(melody, sr=22050, total_sec=2.5), 22050)

    manifest = default_manifest(slug="ext-bundle", title="Ext Bundle")
    manifest["musical"].update({"instrument": "piano", "layout": "piano-grand-staff", "meter": "4/4"})
    save_manifest(bundle, manifest)

    # 1. Multi-track MIDI candidate: ambiguous without --midi-track, succeeds with --midi-track 0
    cand_mid = tmp_path / "candidate.mid"
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for prog, notes in ((0, melody), (32, [(38, 0.0, 1.0), (43, 1.0, 2.0)])):
        inst = pretty_midi.Instrument(program=prog)
        for p, s, e in notes:
            inst.notes.append(pretty_midi.Note(velocity=90, pitch=p, start=s, end=e))
        pm.instruments.append(inst)
    pm.write(str(cand_mid))

    res_ambig = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "extract_notes.py"), str(bundle), "--backend", "midi", "--notes-midi", str(cand_mid), "--no-neural-beats", "--json"],
        capture_output=True, text=True,
    )
    assert res_ambig.returncode != 0

    res_midi = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "extract_notes.py"), str(bundle), "--backend", "midi", "--notes-midi", str(cand_mid), "--midi-track", "0", "--no-neural-beats", "--json"],
        capture_output=True, text=True, check=True,
    )
    out_midi = json.loads(res_midi.stdout)
    assert out_midi["analysis"]["backend"] == "midi"
    assert out_midi["analysis"]["total_detected_notes"] == 4

    # 2. Mock transkun executable: requires --model-revision, then succeeds and records revision
    mock_transkun = tmp_path / "mock_transkun.py"
    mock_transkun.write_text(
        f"#!{sys.executable}\n"
        "import shutil, sys\n"
        f"shutil.copy({str(cand_mid)!r}, sys.argv[2])\n",
        encoding="utf-8",
    )
    mock_transkun.chmod(mock_transkun.stat().st_mode | stat.S_IEXEC)

    res_no_rev = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "extract_notes.py"), str(bundle), "--backend", "transkun", "--model-executable", str(mock_transkun), "--midi-track", "0", "--no-neural-beats", "--json"],
        capture_output=True, text=True,
    )
    assert res_no_rev.returncode != 0

    res_tk = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "extract_notes.py"), str(bundle), "--backend", "transkun", "--model-executable", str(mock_transkun), "--model-revision", "transkun==2.0.0", "--midi-track", "0", "--no-neural-beats", "--json"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(res_tk.stdout)["analysis"]["model_revision"] == "transkun==2.0.0"

    # 3. Mock RMVPE executable writing CSV contour
    mock_rmvpe = tmp_path / "mock_rmvpe.py"
    mock_rmvpe.write_text(
        f"#!{sys.executable}\n"
        "import csv, sys\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "with open(out, 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['timestamp_s', 'f0_hz'])\n"
        "    for i in range(250):\n"
        "        t = i * 0.01\n"
        "        hz = 293.66 if t < 0.5 else (329.63 if t < 1.0 else (369.99 if t < 1.5 else (392.0 if t < 2.0 else 0.0)))\n"
        "        w.writerow([f'{t:.3f}', f'{hz:.2f}'])\n",
        encoding="utf-8",
    )
    mock_rmvpe.chmod(mock_rmvpe.stat().st_mode | stat.S_IEXEC)

    res_rmvpe = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "extract_notes.py"), str(bundle), "--instrument", "voice", "--backend", "rmvpe", "--model-executable", str(mock_rmvpe), "--model-revision", "rmvpe@test", "--no-neural-beats", "--json"],
        capture_output=True, text=True, check=True,
    )
    out_rmvpe = json.loads(res_rmvpe.stdout)
    assert out_rmvpe["analysis"]["backend"] == "rmvpe"
    assert out_rmvpe["analysis"]["total_detected_notes"] >= 4

    # 4. Mock ADTOF executable writing drum MIDI
    drum_mid = tmp_path / "drums.mid"
    dpm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    dinst = pretty_midi.Instrument(program=0, is_drum=True)
    for pitch, t0 in ((36, 0.0), (42, 0.25), (38, 0.5), (42, 0.75), (36, 1.0), (38, 1.5)):
        dinst.notes.append(pretty_midi.Note(velocity=100, pitch=pitch, start=t0, end=t0 + 0.08))
    dpm.instruments.append(dinst)
    dpm.write(str(drum_mid))

    mock_adtof = tmp_path / "mock_adtof.py"
    mock_adtof.write_text(
        f"#!{sys.executable}\n"
        "import shutil, sys\n"
        "out = sys.argv[sys.argv.index('--output_path') + 1]\n"
        f"shutil.copy({str(drum_mid)!r}, out)\n",
        encoding="utf-8",
    )
    mock_adtof.chmod(mock_adtof.stat().st_mode | stat.S_IEXEC)

    drum_bundle = tmp_path / "drum-bundle"
    (drum_bundle / "audio").mkdir(parents=True)
    sf.write(str(drum_bundle / "audio" / "full_44k_mono.wav"), np.zeros(22050 * 2, dtype=np.float32), 22050)
    dm = default_manifest(slug="drum-bundle", title="Drum Bundle")
    dm["musical"].update({"instrument": "drum-kit", "layout": "drum-kit", "meter": "4/4"})
    save_manifest(drum_bundle, dm)

    res_adtof = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "extract_notes.py"), str(drum_bundle), "--backend", "adtof", "--model-executable", str(mock_adtof), "--model-revision", "adtof@test", "--no-neural-beats", "--json"],
        capture_output=True, text=True, check=True,
    )
    out_adtof = json.loads(res_adtof.stdout)
    assert out_adtof["analysis"]["backend"] == "adtof"
    assert out_adtof["analysis"]["total_detected_notes"] == 6


# ---------------------------------------------------------------------------
# P1: Reproducible fresh-clone E2E audio-to-score accuracy eval + wrong-answer controls
# ---------------------------------------------------------------------------


def test_end_to_end_reproducible_accuracy_eval_with_wrong_answer_controls(tmp_path: Path) -> None:
    """Fresh-clone E2E eval: raw WAV -> extract_notes -> build_score -> roundtrip verify + wrong-answer control."""
    sr = 22050
    # 4 bars of 4/4 at 120 BPM (quarter = 0.5s, bar = 2.0s) in D major
    gt_pitches = [
        62, 64, 66, 67,  # Bar 1: D4 E4 F#4 G4
        69, 67, 66, 64,  # Bar 2: A4 G4 F#4 E4
        62, 66, 69, 74,  # Bar 3: D4 F#4 A4 D5
        73, 71, 69, 62,  # Bar 4: C#5 B4 A4 D4
    ]
    gt_events = [(p, i * 0.5, i * 0.5 + 0.44) for i, p in enumerate(gt_pitches)]

    bundle = tmp_path / "e2e-eval"
    (bundle / "audio").mkdir(parents=True)
    orig_wav = bundle / "audio" / "full_44k_mono.wav"
    sf.write(str(orig_wav), _synth_melody_wav(gt_events, sr=sr, total_sec=8.2), sr)

    manifest = default_manifest(slug="e2e-eval", title="E2E Eval")
    manifest["musical"].update(
        {"instrument": "flute", "backend": "monophonic", "layout": "lead-sheet", "meter": "4/4", "key_written": "D"}
    )
    save_manifest(bundle, manifest)

    # 1. Extract from raw WAV using the real monophonic pipeline
    subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "extract_notes.py"),
            str(bundle),
            "--backend",
            "monophonic",
            "--meter",
            "4/4",
            "--subdivision",
            "8",
            "--override-eighth-sec",
            "0.25",
            "--no-neural-beats",
            "--no-local-grid",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    quant = json.loads((bundle / "extracted" / "quantized_measures.json").read_text(encoding="utf-8"))

    # 2. Measure exact note-level pitch + onset recovery against ground truth
    recovered: list[tuple[int, float]] = []
    capo = int(quant["analysis"].get("capo", 0) or 0)
    for m in quant["measures"]:
        bar_t0 = float(m["start_sec"])
        for s_idx, slot in enumerate(m["slots"]):
            for n in slot.get("notes", []):
                midi_p = int(n.get("sounding_midi", int(n["written_midi"]) + capo))
                recovered.append((midi_p, bar_t0 + s_idx * 0.25))

    matched = 0
    used: set[int] = set()
    for gp, gt0, _ in gt_events:
        for idx, (rp, rt0) in enumerate(recovered):
            if idx not in used and rp == gp and abs(rt0 - gt0) <= 0.15:
                matched += 1
                used.add(idx)
                break
    precision = matched / max(len(recovered), 1)
    recall = matched / len(gt_events)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    assert f1 >= 0.85, f"Expected E2E note F1 >= 0.85, got {f1:.3f} (P={precision:.2f}, R={recall:.2f})"

    # 3. Build MusicXML and verify engraving invariants
    xml_path = bundle / "score" / "e2e-eval.musicxml"
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    build_musicxml(quant, title="E2E Eval", composer="", key_name="D", layout="lead-sheet").write(
        xml_path, encoding="utf-8", xml_declaration=True
    )
    assert audit_musicxml(xml_path)["status"] == "pass"

    # 4. Closed-loop audio roundtrip: true render vs deliberate wrong-answer control
    true_events = [(rp, rt0, rt0 + 0.44) for rp, rt0 in recovered]
    true_ren = tmp_path / "true_rendered.wav"
    sf.write(str(true_ren), _synth_melody_wav(true_events, sr=sr, total_sec=8.2), sr)
    true_audit = audit_audio_roundtrip(orig_wav, true_ren, quant)
    assert true_audit["summary"]["mean_pitch_exact_similarity"] >= 0.75
    assert true_audit["summary"]["mean_onset_similarity"] >= 0.65

    # Deliberate wrong-answer control: transposed a tritone (+6 semitones) and time-shifted
    wrong_events = [(rp + 6, rt0 + 0.25, rt0 + 0.65) for rp, rt0 in recovered]
    wrong_ren = tmp_path / "wrong_rendered.wav"
    sf.write(str(wrong_ren), _synth_melody_wav(wrong_events, sr=sr, total_sec=8.5), sr)
    wrong_audit = audit_audio_roundtrip(orig_wav, wrong_ren, quant)
    assert wrong_audit["summary"]["mean_pitch_exact_similarity"] < 0.55
    assert wrong_audit["summary"]["mean_pitch_exact_similarity"] < true_audit["summary"]["mean_pitch_exact_similarity"] - 0.25
    assert len(wrong_audit["summary"]["flagged_measures"]) >= 2
