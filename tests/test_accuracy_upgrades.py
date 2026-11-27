from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from extract_notes import build_phrase_local_grid, calibrate_audio_tuning
from music_theory import diatonic_pitch_classes
from score_ir import diff_sections
from verify_score import audit_audio_roundtrip


def test_diatonic_pitch_classes_f_sharp_minor() -> None:
    pcs = diatonic_pitch_classes("F#m")
    # F#(6), G#(8), A(9), B(11), C#(1), D(2), E(4)
    assert pcs == {6, 8, 9, 11, 1, 2, 4}
    assert 3 not in pcs  # D# is non-diatonic


def test_calibrate_audio_tuning_detects_and_corrects_sharp_capo() -> None:
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    # Synthesize A3 (220Hz) + E4 (329.63Hz) shifted +30 cents sharp
    shift_factor = 2.0 ** (0.30 / 12.0)
    y = (0.5 * np.sin(2 * np.pi * 220.0 * shift_factor * t) + 0.4 * np.sin(2 * np.pi * 329.63 * shift_factor * t)).astype(np.float32)

    y_cal, cents, calibrated = calibrate_audio_tuning(y, sr, threshold_cents=15.0)
    assert calibrated is True
    assert 20.0 <= cents <= 40.0

    # Re-estimate tuning on calibrated audio: should now be close to 0 cents
    rem_cents = float(librosa.estimate_tuning(y=y_cal, sr=sr, bins_per_octave=12)) * 100.0
    assert abs(rem_cents) <= 10.0


def test_phrase_local_grid_tracks_human_tempo_drift() -> None:
    # Simulate 10 bars of 9/8 where eighth-note duration drifts smoothly from 0.200s -> 0.194s
    onsets: list[float] = []
    t = 0.5
    for bar in range(10):
        local_eighth = 0.200 - 0.00065 * bar
        for s in (0, 2, 3, 5, 6, 8):
            onsets.append(t + s * local_eighth)
        t += 9 * local_eighth

    _slots, _offsets, glob_std, local_std, active = build_phrase_local_grid(
        clustered_onsets=onsets,
        anchor_t=0.5,
        slot_sec=0.197,
        bar_slots=9,
        duration_sec=t + 1.0,
    )
    assert active is True
    assert local_std < glob_std * 0.65


def test_pitch_exact_cqt_residual_detects_missing_bass_note(tmp_path: Path) -> None:
    sr = 22050
    dur = 3.2
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # Original has A2 (MIDI 45 = 110Hz) + E4 (MIDI 64 = 329.63Hz)
    # Rendered is missing A2 (has only E4)
    y_e4 = 0.45 * np.sin(2 * np.pi * 329.63 * t)
    y_a2 = 0.55 * np.sin(2 * np.pi * 110.0 * t)
    orig_wav = tmp_path / "orig.wav"
    ren_wav = tmp_path / "ren.wav"
    sf.write(str(orig_wav), (y_a2 + y_e4).astype(np.float32), sr)
    sf.write(str(ren_wav), y_e4.astype(np.float32), sr)

    slots = [{"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": s * 0.2, "notes": []} for s in range(8)]
    qdata = {
        "analysis": {
            "meter": "4/4",
            "subdivision": 8,
            "tuning": "EADGBE",
            "capo": 0,
            "max_fret": 12,
            "grid": {"slot_sec": 0.2, "eighth_sec": 0.2},
        },
        "measures": [
            {"measure": 1, "start_sec": 0.0, "slots": slots},
            {"measure": 2, "start_sec": 1.6, "slots": slots},
        ],
    }

    res = audit_audio_roundtrip(orig_wav, ren_wav, qdata)
    hyps = res["summary"]["top_residual_hypotheses"]
    missing_midis = {h["sounding_midi"] for h in hyps if h["kind"] == "missing_pitch"}
    assert 45 in missing_midis  # Exact A2 bass pitch caught!


def test_diff_sections_spots_missing_bass_and_slot_shift() -> None:
    def make_bar(m_num: int, slot_map: dict[int, list[str]]) -> dict:
        slots = []
        for s in range(9):
            notes = [{"written_name": p, "written_midi": 50} for p in slot_map.get(s, [])]
            slots.append({"beat_eighth": s + 1, "time_sec": 0.0, "notes": notes})
        return {"measure": m_num, "start_sec": 0.0, "slots": slots}

    # Build 16 bars: A (1..8) vs A' (9..16), where M09 has F#2 bass missing in M01 and M10 is shifted +1 slot
    measures = []
    for i in range(1, 17):
        if i == 1:
            measures.append(make_bar(i, {0: ["F#3"], 2: ["C#4"], 3: ["B3"]}))
        elif i == 9:
            measures.append(make_bar(i, {0: ["F#2", "F#3"], 2: ["C#4"], 3: ["B3"]}))
        elif i == 2:
            measures.append(make_bar(i, {0: ["A2"], 3: ["B3"], 6: ["C#4"]}))
        elif i == 10:
            measures.append(make_bar(i, {1: ["A2"], 4: ["B3"], 7: ["C#4"]}))
        else:
            measures.append(make_bar(i, {0: ["A3"]}))

    qdata = {"analysis": {"meter": "9/8", "subdivision": 8}, "measures": measures}
    diffs = diff_sections(qdata, sections={1: "A", 9: "A'"})
    assert len(diffs) == 1
    by_pair = {(b["bar_a"], b["bar_b"]): b for b in diffs[0]["bar_diffs"]}
    assert "F#2" in by_pair[(1, 9)]["only_in_b"]
    assert by_pair[(2, 10)]["shift_hint"] is not None
