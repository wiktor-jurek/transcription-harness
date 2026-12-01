from __future__ import annotations

import sys
from pathlib import Path

import librosa
import music21
import numpy as np
import soundfile as sf

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from backends import BACKENDS, extract_monophonic, extract_percussion, register_backend, run_backend
from build_score import build_musicxml
from music_theory import resolve_instrument_profile
from verify_score import audit_audio_roundtrip, audit_musicxml


def test_instrument_profile_routing() -> None:
    k_whistle, p_whistle = resolve_instrument_profile("Irish tin whistle")
    assert k_whistle == "tin-whistle"
    assert p_whistle["default_backend"] == "monophonic"
    assert p_whistle["default_layout"] == "lead-sheet"
    assert p_whistle["midi_range"][1] >= 98  # Covers high D7

    k_drum, p_drum = resolve_instrument_profile("rock drum kit")
    assert k_drum == "drum-kit"
    assert p_drum["default_backend"] == "percussion"
    assert p_drum["default_layout"] == "drum-kit"

    k_bass, p_bass = resolve_instrument_profile("electric bass")
    assert k_bass == "bass-guitar"
    assert p_bass["default_layout"] == "bass-tab"


def test_monophonic_tin_whistle_extraction_and_engraving(tmp_path: Path) -> None:
    # Synthesize a crisp 4-note high-register tin whistle phrase: D5 (74), E5 (76), F#5 (78), A5 (81)
    sr = 22050
    note_midis = [74, 76, 78, 81]
    seg_dur = 0.45
    chunks = []
    for m in note_midis:
        t = np.linspace(0, seg_dur, int(sr * seg_dur), endpoint=False)
        hz = float(librosa.midi_to_hz(m))
        env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (seg_dur - t) / 0.03)
        chunks.append((0.6 * np.sin(2 * np.pi * hz * t) + 0.15 * np.sin(4 * np.pi * hz * t)) * env)
        chunks.append(np.zeros(int(sr * 0.05)))
    y = np.concatenate(chunks).astype(np.float32)

    notes, pm, stats = extract_monophonic(y, sr, min_sounding_midi=72, max_sounding_midi=100, midi_program=79)
    assert stats["backend"] == "monophonic"
    detected_midis = [n["sounding_midi"] for n in notes]
    for target in note_midis:
        assert target in detected_midis, f"Missed tin whistle note {target} in {detected_midis}"
    assert len(pm.instruments) == 1 and pm.instruments[0].program == 79

    # Build MusicXML lead-sheet for tin whistle and validate via audit_musicxml + music21
    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": s * 0.25, "notes": []} for s in range(8)]
    for i, m in enumerate(note_midis):
        slots[i * 2]["notes"] = [{"written_midi": m, "written_name": "D5", "dur_slots": 2, "amplitude": 0.9}]
    qdata = {
        "analysis": {
            "instrument": "tin-whistle", "backend": "monophonic", "layout": "lead-sheet",
            "meter": "4/4", "subdivision": 8, "capo": 0, "midi_range_used": [72, 100],
            "grid": {"quarter_bpm": 120.0, "dotted_quarter_bpm": 120.0, "slot_sec": 0.25, "eighth_sec": 0.25},
        },
        "measures": [{"measure": 1, "start_sec": 0.0, "slots": slots}],
    }
    tree = build_musicxml(qdata, title="Whistle Test", composer="", key_name="D", layout="lead-sheet", instrument="tin-whistle")
    out = tmp_path / "whistle.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    audit = audit_musicxml(out)
    assert audit["status"] == "pass"
    parsed = music21.converter.parse(str(out))
    assert len(parsed.parts) == 1


def test_percussion_drum_kit_extraction_engraving_and_3band_verifier(tmp_path: Path) -> None:
    # Synthesize a 2-second 4/4 drum groove: Kick on beat 1 (0.2s) & 3 (1.2s), Snare on beat 2 (0.7s) & 4 (1.7s),
    # Closed hi-hat on every eighth (0.2, 0.45, 0.7, 0.95, 1.2, 1.45, 1.7, 1.95s)
    sr = 44100
    rng = np.random.default_rng(42)
    y = np.zeros(int(sr * 2.4), dtype=np.float32)

    def add_kick(t0: float) -> None:
        n = int(0.14 * sr)
        t = np.linspace(0, 0.14, n, endpoint=False)
        # Pitch-drop sine 110Hz -> 55Hz
        phase = 2 * np.pi * (55 * t + 55 * (1 - np.exp(-25 * t)) / 25)
        sig = 0.9 * np.sin(phase) * np.exp(-20 * t)
        i0 = int(t0 * sr)
        y[i0 : i0 + n] += sig.astype(np.float32)

    def add_snare(t0: float) -> None:
        n = int(0.12 * sr)
        t = np.linspace(0, 0.12, n, endpoint=False)
        body = 0.55 * np.sin(2 * np.pi * 220 * t) * np.exp(-25 * t)
        wires = 0.45 * rng.normal(0, 1, n) * np.exp(-32 * t)
        i0 = int(t0 * sr)
        y[i0 : i0 + n] += (body + wires).astype(np.float32)

    def add_hihat(t0: float) -> None:
        n = int(0.05 * sr)
        t = np.linspace(0, 0.05, n, endpoint=False)
        # High-frequency metallic burst (>6kHz via difference noise)
        noise = rng.normal(0, 1, n + 1)
        hp = np.diff(noise)
        sig = 0.35 * hp * np.exp(-65 * t)
        i0 = int(t0 * sr)
        y[i0 : i0 + n] += sig.astype(np.float32)

    for tk in (0.20, 1.20):
        add_kick(tk)
    for ts in (0.70, 1.70):
        add_snare(ts)
    for th in (0.20, 0.45, 0.70, 0.95, 1.20, 1.45, 1.70, 1.95):
        add_hihat(th)

    notes, pm, stats = extract_percussion(y, sr)
    assert stats["backend"] == "percussion"
    parts_found = {n["drum_part"] for n in notes}
    assert "kick" in parts_found
    assert "snare" in parts_found
    assert "hihat_closed" in parts_found or "hihat_open" in parts_found
    assert pm.instruments[0].is_drum is True

    # Build MusicXML drum-kit score and validate XML invariants + <unpitched> + <notehead>x</notehead>
    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": 0.2 + s * 0.25, "notes": []} for s in range(8)]
    slots[0]["notes"] = [
        {"written_midi": 36, "written_name": "kick", "drum_part": "kick", "dur_slots": 1, "amplitude": 0.9},
        {"written_midi": 42, "written_name": "hihat_closed", "drum_part": "hihat_closed", "dur_slots": 1, "amplitude": 0.7},
    ]
    slots[2]["notes"] = [
        {"written_midi": 38, "written_name": "snare", "drum_part": "snare", "dur_slots": 1, "amplitude": 0.9},
        {"written_midi": 42, "written_name": "hihat_closed", "drum_part": "hihat_closed", "dur_slots": 1, "amplitude": 0.7},
    ]
    qdata = {
        "analysis": {
            "instrument": "drum-kit", "backend": "percussion", "layout": "drum-kit",
            "meter": "4/4", "subdivision": 8, "capo": 0,
            "grid": {"quarter_bpm": 120.0, "dotted_quarter_bpm": 120.0, "slot_sec": 0.25, "eighth_sec": 0.25},
        },
        "measures": [{"measure": 1, "start_sec": 0.2, "slots": slots}],
    }
    tree = build_musicxml(qdata, title="Drum Groove", composer="", key_name="C", layout="drum-kit", instrument="drum-kit")
    out = tmp_path / "drums.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    xml_txt = out.read_text(encoding="utf-8")
    assert "<sign>percussion</sign>" in xml_txt
    assert "<unpitched>" in xml_txt
    assert "<notehead>x</notehead>" in xml_txt
    assert "<midi-channel>10</midi-channel>" in xml_txt

    audit = audit_musicxml(out)
    assert audit["status"] == "pass", f"Drum MusicXML audit failed: {audit}"

    # Test 3-band percussion roundtrip verifier (self-comparison must score ~1.0!)
    orig_wav = tmp_path / "drum_orig.wav"
    ren_wav = tmp_path / "drum_ren.wav"
    sf.write(str(orig_wav), y, sr)
    sf.write(str(ren_wav), y[int(0.2 * sr) :], sr)
    roundtrip = audit_audio_roundtrip(orig_wav, ren_wav, qdata)
    assert roundtrip.get("mode") == "percussion_3band"
    assert roundtrip["summary"]["mean_pitch_exact_similarity"] >= 0.80


def test_bass_tab_layout_valid(tmp_path: Path) -> None:
    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": s * 0.25, "notes": []} for s in range(8)]
    slots[0]["notes"] = [{"written_midi": 28, "written_name": "E1", "dur_slots": 2, "amplitude": 0.9, "string": 4, "fret": 0}]
    slots[4]["notes"] = [{"written_midi": 33, "written_name": "A1", "dur_slots": 2, "amplitude": 0.9, "string": 3, "fret": 0}]
    qdata = {
        "analysis": {
            "instrument": "bass-guitar", "backend": "monophonic", "layout": "bass-tab",
            "tuning": "BASS_4", "meter": "4/4", "subdivision": 8, "capo": 0,
            "grid": {"quarter_bpm": 120.0, "dotted_quarter_bpm": 120.0, "slot_sec": 0.25, "eighth_sec": 0.25},
        },
        "measures": [{"measure": 1, "start_sec": 0.0, "slots": slots}],
    }
    tree = build_musicxml(qdata, title="Bass Line", composer="", key_name="E", layout="bass-tab", instrument="bass-guitar")
    out = tmp_path / "bass.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    xml_txt = out.read_text(encoding="utf-8")
    assert "<staff-lines>4</staff-lines>" in xml_txt
    assert audit_musicxml(out)["status"] == "pass"


def test_ukulele_linked_tab_omits_8vb_octave_change(tmp_path: Path) -> None:
    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": s * 0.25, "notes": []} for s in range(8)]
    slots[0]["notes"] = [{"written_midi": 69, "written_name": "A4", "dur_slots": 2, "amplitude": 0.9, "string": 1, "fret": 0}]
    slots[2]["notes"] = [{"written_midi": 64, "written_name": "E4", "dur_slots": 2, "amplitude": 0.9, "string": 2, "fret": 0}]
    qdata = {
        "analysis": {
            "instrument": "ukulele", "backend": "polyphonic", "layout": "guitar-linked-tab",
            "tuning": "UKULELE", "meter": "4/4", "subdivision": 8, "capo": 0,
            "grid": {"quarter_bpm": 120.0, "dotted_quarter_bpm": 120.0, "slot_sec": 0.25, "eighth_sec": 0.25},
        },
        "measures": [{"measure": 1, "start_sec": 0.0, "slots": slots}],
    }
    tree = build_musicxml(qdata, title="Uke Test", composer="", key_name="C", layout="guitar-linked-tab", instrument="ukulele")
    out = tmp_path / "uke.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    xml_txt = out.read_text(encoding="utf-8")
    assert "<clef-octave-change>" not in xml_txt
    assert "<staff-lines>4</staff-lines>" in xml_txt
    assert audit_musicxml(out)["status"] == "pass"
    parsed = music21.converter.parse(str(out))
    assert len(parsed.parts) == 2


def test_custom_backend_registration_and_dispatch() -> None:
    import pretty_midi

    def dummy_backend(y_analysis: np.ndarray, sr: int, min_sounding_midi: int = 40) -> tuple[list[dict], pretty_midi.PrettyMIDI, dict]:
        note = {
            "start": 0.0,
            "end": 0.25,
            "duration": 0.25,
            "sounding_midi": min_sounding_midi,
            "sounding_name": "E2",
            "written_midi": min_sounding_midi,
            "written_name": "E2",
            "amplitude": 0.9,
            "source_pass": "dummy_test",
        }
        return [note], pretty_midi.PrettyMIDI(), {"backend": "dummy_test", "overtones_suppressed": 0, "bass_pass_added": 0}

    register_backend("dummy_test", dummy_backend)
    try:
        notes, _pm, stats = run_backend(
            "dummy_test",
            analysis_wav=Path("/tmp/unused.wav"),
            y_analysis=np.zeros(100, dtype=np.float32),
            sr=22050,
            min_sounding_midi=52,
            unused_extra_kwarg=True,
        )
        assert stats["backend"] == "dummy_test"
        assert len(notes) == 1 and notes[0]["sounding_midi"] == 52
    finally:
        BACKENDS.pop("dummy_test", None)


def test_inspect_measures_uses_analysis_audio_source(tmp_path: Path) -> None:
    import json
    import subprocess

    bundle = tmp_path / "stem-test"
    for sub in ("audio/stems/htdemucs/full_44k_stereo", "extracted", "renders", "score"):
        (bundle / sub).mkdir(parents=True, exist_ok=True)

    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    # Distinct frequencies: full mix = 220Hz, stem = 660Hz
    sf.write(str(bundle / "audio" / "full_44k_mono.wav"), (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    stem_rel = "audio/stems/htdemucs/full_44k_stereo/other.wav"
    sf.write(str(bundle / stem_rel), (0.5 * np.sin(2 * np.pi * 660 * t)).astype(np.float32), sr)
    sf.write(str(bundle / "renders" / "stem-test_rendered.wav"), (0.5 * np.sin(2 * np.pi * 660 * t)).astype(np.float32), sr)

    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": s * 0.25, "notes": []} for s in range(8)]
    qdata = {
        "analysis": {
            "audio_source": stem_rel,
            "instrument": "acoustic-guitar",
            "meter": "4/4",
            "subdivision": 8,
            "tuning": "EADGBE",
            "capo": 0,
            "grid": {"quarter_bpm": 120.0, "dotted_quarter_bpm": 120.0, "slot_sec": 0.25, "eighth_sec": 0.25},
        },
        "measures": [{"measure": 1, "start_sec": 0.0, "slots": slots}],
    }
    (bundle / "extracted" / "quantized_measures.json").write_text(json.dumps(qdata), encoding="utf-8")

    res = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "inspect_measures.py"), str(bundle), "--measures", "1", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    sliced_wav = Path(payload["inspected"][0]["audio_original"])
    y_slice, slice_sr = sf.read(str(sliced_wav), dtype="float32")
    # Dominant FFT peak of the sliced audio must be ~660Hz (the stem), NOT 220Hz (full mix)
    spectrum = np.abs(np.fft.rfft(y_slice))
    freqs = np.fft.rfftfreq(len(y_slice), 1.0 / slice_sr)
    peak_hz = float(freqs[int(np.argmax(spectrum))])
    assert abs(peak_hz - 660.0) < 20.0, f"Expected stem audio (~660Hz), got {peak_hz:.1f}Hz"


def test_mandolin_profile_gdae_and_simple_meter_half_notes(tmp_path: Path) -> None:
    key, prof = resolve_instrument_profile("mandolin")
    assert key == "mandolin"
    assert prof["tuning"] == "GDAE"
    assert prof["clef"] == "G"

    # 3/4 measure with a half note on beat 1 (dur_slots=4) + two eighths on beat 3
    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": s * 0.125, "notes": []} for s in range(6)]
    slots[0]["notes"] = [{"written_midi": 69, "written_name": "A4", "dur_slots": 4, "amplitude": 0.9, "string": 2, "fret": 0}]
    slots[4]["notes"] = [{"written_midi": 69, "written_name": "A4", "dur_slots": 1, "amplitude": 0.85, "string": 2, "fret": 0}]
    slots[5]["notes"] = [{"written_midi": 71, "written_name": "B4", "dur_slots": 1, "amplitude": 0.85, "string": 2, "fret": 2}]
    qdata = {
        "analysis": {
            "instrument": "mandolin", "backend": "polyphonic", "layout": "guitar-linked-tab",
            "tuning": "GDAE", "meter": "3/4", "subdivision": 8, "capo": 0,
            "grid": {"quarter_bpm": 240.0, "dotted_quarter_bpm": 240.0, "slot_sec": 0.125, "eighth_sec": 0.125},
        },
        "measures": [{"measure": 1, "start_sec": 0.0, "slots": slots}],
    }
    tree = build_musicxml(qdata, title="La Basura", composer="Traditional", key_name="G", layout="guitar-linked-tab", instrument="mandolin")
    out = tmp_path / "mandolin.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    xml_txt = out.read_text(encoding="utf-8")
    assert "<clef-octave-change>" not in xml_txt
    assert "<staff-lines>4</staff-lines>" in xml_txt
    assert "<type>half</type>" in xml_txt
    assert "<tie " not in xml_txt
    assert audit_musicxml(out)["status"] == "pass"
