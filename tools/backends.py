#!/usr/bin/env python3
"""Pluggable audio-to-note extraction backends for the MuseScore transcription harness.

Built-in backends:
- `polyphonic`: Basic Pitch (ONNX) + overtone suppression + optional dual-band bass recovery
  (guitar, piano, harp, polyphonic stems)
- `monophonic`: librosa pYIN continuous F0 tracking + onset-aware note segmentation
  (tin whistle, flute, fiddle, violin, voice, sax, trumpet, solo bass)
- `percussion`: multi-band zero-phase Butterworth drum-kit onset & hit classifier
  (kick, snare, closed/open hi-hat, toms, crash)

Extension point:
Agents researching specialized SOTA models (e.g. Transkun/Kong for piano, RMVPE/CREPE for
vocals/whistle, ADTOF/madmom for drums) can register new backend functions in `BACKENDS`
returning `(raw_notes, pretty_midi_obj, backend_stats)`.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict
from scipy.signal import butter, sosfiltfilt

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from music_theory import DRUM_KIT_MAP, midi_to_name


def _notes_to_pretty_midi(
    notes: list[dict[str, Any]],
    program: int = 0,
    is_drum: bool = False,
) -> pretty_midi.PrettyMIDI:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=program, is_drum=is_drum)
    for n in notes:
        start = max(0.0, float(n["start"]))
        end = max(start + 0.04, float(n["end"]))
        vel = int(np.clip(round(float(n.get("amplitude", 0.75)) * 120), 25, 127))
        pitch = int(np.clip(int(n["sounding_midi"]), 0, 127))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))
    pm.instruments.append(inst)
    return pm


def extract_polyphonic(
    analysis_wav: Path,
    y_analysis: np.ndarray,
    sr: int,
    *,
    min_sounding_midi: int,
    max_sounding_midi: int,
    capo: int,
    is_guitar_layout: bool,
    open_strings: list[int],
    max_fret: int,
    onset_threshold: float,
    frame_threshold: float,
    min_note_ms: float,
    dual_band: bool,
    compute_cqt_fn: Any,
    dual_band_fn: Any,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Polyphonic extraction using Basic Pitch (ONNX) + overtone suppression + optional dual-band bass pass."""
    min_freq = float(librosa.midi_to_hz(max(21, min_sounding_midi - 1)))
    max_freq = float(librosa.midi_to_hz(min(108, max_sounding_midi + 1)))

    with contextlib.redirect_stdout(io.StringIO()):
        _model_output, midi_data, note_events = predict(
            str(analysis_wav),
            model_or_model_path=ICASSP_2022_MODEL_PATH,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=min_note_ms,
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            melodia_trick=True,
        )

    raw_notes: list[dict[str, Any]] = []
    for start_t, end_t, pitch_midi, amplitude, bends in sorted(note_events, key=lambda x: (x[0], -x[2])):
        p_int = int(round(pitch_midi))
        if p_int < min_sounding_midi or p_int > max_sounding_midi:
            continue
        written_midi = p_int - capo
        rec: dict[str, Any] = {
            "start": round(float(start_t), 4),
            "end": round(float(end_t), 4),
            "duration": round(float(end_t - start_t), 4),
            "sounding_midi": p_int,
            "sounding_name": midi_to_name(p_int),
            "written_midi": written_midi,
            "written_name": midi_to_name(written_midi),
            "amplitude": round(float(amplitude), 4),
            "source_pass": "full_band",
        }
        if bends is not None and len(bends) >= 2 and (max(bends) - min(bends)) >= 3:
            rec["articulation"] = "slide_or_bend"
        raw_notes.append(rec)

    max_normal_written = max(open_strings) + min(max_fret, 10) if is_guitar_layout else max_sounding_midi
    filtered: list[dict[str, Any]] = []
    overtones_dropped = 0
    for n in raw_notes:
        if is_guitar_layout and n["written_midi"] > max_normal_written and n["amplitude"] < 0.55:
            overtones_dropped += 1
            continue
        is_overtone = False
        if n["amplitude"] < 0.52:
            for other in raw_notes:
                if other is n:
                    continue
                if -0.25 <= (n["start"] - other["start"]) <= 0.25:
                    diff = n["sounding_midi"] - other["sounding_midi"]
                    if diff in (12, 19, 24) and other["amplitude"] >= n["amplitude"] * 0.9:
                        is_overtone = True
                        break
        if is_overtone:
            overtones_dropped += 1
        else:
            filtered.append(n)
    raw_notes = filtered

    cqt_mat, frame_times = compute_cqt_fn(raw_notes, y_analysis, sr)

    bass_added = 0
    if dual_band:
        max_bass_midi = min_sounding_midi + 15 if is_guitar_layout else 55
        recovered = dual_band_fn(
            y_analysis, sr, raw_notes, min_sounding_midi, max_bass_midi, capo, cqt_mat, frame_times
        )
        if recovered:
            compute_cqt_fn(recovered, y_analysis, sr)
            raw_notes.extend(recovered)
            raw_notes.sort(key=lambda x: (x["start"], -x["sounding_midi"]))
            bass_added = len(recovered)

    return raw_notes, midi_data, {"backend": "polyphonic", "overtones_suppressed": overtones_dropped, "bass_pass_added": bass_added}


def extract_monophonic(
    y_analysis: np.ndarray,
    sr: int,
    *,
    min_sounding_midi: int,
    max_sounding_midi: int,
    capo: int = 0,
    min_note_ms: float = 45.0,
    midi_program: int = 79,
    compute_cqt_fn: Any = None,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Monophonic pitch-contour extraction via librosa.pyin + onset re-articulation splitting.

    Designed for tin whistle, flute, fiddle, violin, voice, sax, trumpet, and solo bass.
    """
    hop = 256
    # Downsample to 22050Hz for fast, crisp pYIN tracking (Nyquist 11kHz easily covers whistle/piccolo up to E7=2637Hz)
    target_sr = 22050
    y_work = librosa.resample(y_analysis, orig_sr=sr, target_sr=target_sr) if sr != target_sr else y_analysis
    fmin = float(librosa.midi_to_hz(max(24, min_sounding_midi - 1)))
    fmax = float(librosa.midi_to_hz(min(108, max_sounding_midi + 1)))

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y_work,
        fmin=fmin,
        fmax=fmax,
        sr=target_sr,
        hop_length=hop,
        frame_length=2048,
    )
    frame_times = librosa.frames_to_time(np.arange(len(f0)), sr=target_sr, hop_length=hop)
    onset_frames = set(
        int(f)
        for f in librosa.onset.onset_detect(
            y=y_work, sr=target_sr, hop_length=hop, backtrack=True, delta=0.12
        )
    )
    rms = librosa.feature.rms(y=y_work, hop_length=hop)[0]
    rms_p95 = float(np.percentile(rms, 95)) + 1e-8

    # Segment continuous voiced pitch frames into discrete notes (splitting on silence, pitch change, or sharp re-onset)
    raw_notes: list[dict[str, Any]] = []
    min_frames = max(2, int(round((min_note_ms / 1000.0) * target_sr / hop)))

    cur_start: int | None = None
    cur_midis: list[float] = []
    cur_probs: list[float] = []
    cur_rms: list[float] = []

    def flush_segment(end_idx: int) -> None:
        nonlocal cur_start, cur_midis, cur_probs, cur_rms
        if cur_start is None or len(cur_midis) < min_frames:
            cur_start = None
            cur_midis = []
            cur_probs = []
            cur_rms = []
            return
        med_midi = float(np.median(cur_midis))
        p_int = int(round(med_midi))
        if min_sounding_midi <= p_int <= max_sounding_midi:
            t0 = float(frame_times[cur_start])
            t1 = float(frame_times[min(end_idx, len(frame_times) - 1)])
            if t1 - t0 >= (min_note_ms / 1000.0) * 0.85:
                amp = float(np.clip(0.55 * float(np.mean(cur_probs)) + 0.45 * min(1.0, float(np.max(cur_rms)) / rms_p95), 0.15, 0.99))
                excursion = float(np.percentile(cur_midis, 95) - np.percentile(cur_midis, 5))
                w_midi = p_int - capo
                rec: dict[str, Any] = {
                    "start": round(t0, 4),
                    "end": round(t1, 4),
                    "duration": round(t1 - t0, 4),
                    "sounding_midi": p_int,
                    "sounding_name": midi_to_name(p_int),
                    "written_midi": w_midi,
                    "written_name": midi_to_name(w_midi),
                    "amplitude": round(amp, 4),
                    "cqt_confidence": round(amp, 3),
                    "low_confidence": amp < 0.38,
                    "source_pass": "monophonic_pyin",
                }
                if excursion >= 0.85:
                    rec["articulation"] = "slide_or_bend"
                raw_notes.append(rec)
        cur_start = None
        cur_midis = []
        cur_probs = []
        cur_rms = []

    for i in range(len(f0)):
        is_voiced = bool(voiced_flag[i]) and np.isfinite(f0[i]) and float(voiced_prob[i]) >= 0.25 and float(rms[min(i, len(rms) - 1)]) >= rms_p95 * 0.06
        if not is_voiced:
            flush_segment(i)
            continue

        midi_val = float(librosa.hz_to_midi(f0[i]))
        if cur_start is None:
            cur_start = i
            cur_midis = [midi_val]
            cur_probs = [float(voiced_prob[i])]
            cur_rms = [float(rms[min(i, len(rms) - 1)])]
            continue

        cur_med = float(np.median(cur_midis[-6:]))
        pitch_jumped = abs(midi_val - cur_med) >= 0.58
        re_articulated = (i in onset_frames) and (i - cur_start >= min_frames)
        if pitch_jumped or re_articulated:
            flush_segment(i)
            cur_start = i
            cur_midis = [midi_val]
            cur_probs = [float(voiced_prob[i])]
            cur_rms = [float(rms[min(i, len(rms) - 1)])]
        else:
            cur_midis.append(midi_val)
            cur_probs.append(float(voiced_prob[i]))
            cur_rms.append(float(rms[min(i, len(rms) - 1)]) )

    flush_segment(len(f0) - 1)

    if compute_cqt_fn is not None and raw_notes and max_sounding_midi <= 104:
        compute_cqt_fn(raw_notes, y_analysis, sr)

    midi_data = _notes_to_pretty_midi(raw_notes, program=midi_program, is_drum=False)
    return raw_notes, midi_data, {"backend": "monophonic", "overtones_suppressed": 0, "bass_pass_added": 0}


def extract_percussion(
    y_analysis: np.ndarray,
    sr: int,
    *,
    min_gap_sec: float = 0.055,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Multi-band drum-kit onset & hit classifier (kick, snare, closed/open hi-hat, crash, toms).

    Uses zero-phase Butterworth band-pass filters so simultaneous hits (e.g. kick + hi-hat)
    are detected independently on the same beat.
    """
    if len(y_analysis) < sr // 4:
        return [], _notes_to_pretty_midi([], is_drum=True), {"backend": "percussion", "overtones_suppressed": 0, "bass_pass_added": 0}

    nyq = 0.5 * sr
    hop = 256

    def band_filter(lo: float, hi: float) -> np.ndarray:
        lo_n = max(1e-4, min(0.95, lo / nyq))
        hi_n = max(lo_n + 1e-4, min(0.99, hi / nyq))
        sos = butter(4, [lo_n, hi_n], btype="bandpass", output="sos")
        return sosfiltfilt(sos, y_analysis).astype(np.float32)

    y_low = band_filter(30.0, 145.0)       # Kick fundamental
    y_mid = band_filter(170.0, 2400.0)     # Snare body & toms
    y_snap = band_filter(2400.0, 6500.0)   # Snare wire snap
    y_high = band_filter(5500.0, min(16000.0, nyq * 0.96))  # Hi-hat & cymbals

    def detect_band_hits(y_band: np.ndarray, delta: float, min_rel_peak: float) -> list[tuple[float, float]]:
        env = librosa.onset.onset_strength(y=y_band, sr=sr, hop_length=hop)
        if float(np.max(env)) < 1e-6:
            return []
        frames = librosa.onset.onset_detect(
            onset_envelope=env,
            sr=sr,
            hop_length=hop,
            delta=delta,
            wait=max(1, int(round(min_gap_sec * sr / hop))),
            backtrack=False,
        )
        times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
        rms = librosa.feature.rms(y=y_band, hop_length=hop)[0]
        peak_rms = float(np.max(rms)) + 1e-8
        hits: list[tuple[float, float]] = []
        for f, t in zip(frames, times):
            win = rms[max(0, f - 1) : min(len(rms), f + 4)]
            lvl = float(np.max(win)) / peak_rms if win.size else 0.0
            if lvl >= min_rel_peak:
                hits.append((float(t), lvl))
        return hits

    kick_hits = detect_band_hits(y_low, delta=0.18, min_rel_peak=0.22)
    mid_hits = detect_band_hits(y_mid, delta=0.18, min_rel_peak=0.20)
    high_hits = detect_band_hits(y_high, delta=0.15, min_rel_peak=0.16)

    rms_low = librosa.feature.rms(y=y_low, hop_length=hop)[0]
    rms_mid = librosa.feature.rms(y=y_mid, hop_length=hop)[0]
    rms_snap = librosa.feature.rms(y=y_snap, hop_length=hop)[0]
    rms_high = librosa.feature.rms(y=y_high, hop_length=hop)[0]

    raw_notes: list[dict[str, Any]] = []

    def add_drum_event(t: float, part_key: str, amp: float, dur: float = 0.12) -> None:
        spec = DRUM_KIT_MAP[part_key]
        midi = int(spec["midi"])
        raw_notes.append(
            {
                "start": round(t, 4),
                "end": round(t + dur, 4),
                "duration": round(dur, 4),
                "sounding_midi": midi,
                "sounding_name": part_key,
                "written_midi": midi,
                "written_name": part_key,
                "drum_part": part_key,
                "amplitude": round(float(np.clip(amp, 0.25, 0.99)), 4),
                "cqt_confidence": round(float(np.clip(amp, 0.25, 0.99)), 3),
                "low_confidence": amp < 0.32,
                "source_pass": "percussion_multiband",
            }
        )

    # 1. Kicks (suppress false kick triggers caused by loud snare low-end bleed)
    for t, lvl in kick_hits:
        f = min(len(rms_low) - 1, int(round(t * sr / hop)))
        e_low = float(np.max(rms_low[max(0, f - 1) : f + 3]))
        e_mid = float(np.max(rms_mid[max(0, f - 1) : f + 3]))
        if e_low >= e_mid * 0.55:
            add_drum_event(t, "kick", lvl)

    # 2. Snare vs Toms
    for t, lvl in mid_hits:
        f = min(len(rms_mid) - 1, int(round(t * sr / hop)))
        e_mid = float(np.max(rms_mid[max(0, f - 1) : f + 3])) + 1e-8
        e_snap = float(np.max(rms_snap[max(0, f - 1) : f + 3]))
        e_low = float(np.max(rms_low[max(0, f - 1) : f + 3]))
        # Skip mid-bleed from a pure kick hit with no snap
        if e_low > e_mid * 2.2 and e_snap < e_mid * 0.18:
            continue
        if e_snap >= e_mid * 0.20:
            add_drum_event(t, "snare", lvl)
        else:
            # Classify tom height by local spectral centroid
            s0 = max(0, int(round(t * sr)))
            seg = y_mid[s0 : min(len(y_mid), s0 + int(0.08 * sr))]
            cent = float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sr))) if len(seg) > 256 else 350.0
            part = "tom_high" if cent > 450.0 else ("tom_mid" if cent > 260.0 else "tom_floor")
            add_drum_event(t, part, lvl)

    # 3. Hi-Hat Closed vs Open vs Crash Cymbal (distinguished by decay duration & energy)
    for t, lvl in high_hits:
        f = min(len(rms_high) - 1, int(round(t * sr / hop)))
        # Measure how long high-band energy stays above 25% of attack peak
        peak = float(np.max(rms_high[max(0, f - 1) : f + 3])) + 1e-8
        tail_frames = 0
        for k in range(f + 1, min(len(rms_high), f + int(0.45 * sr / hop))):
            if rms_high[k] >= peak * 0.25:
                tail_frames += 1
            else:
                break
        decay_sec = tail_frames * hop / sr
        if decay_sec >= 0.28 and lvl >= 0.60:
            add_drum_event(t, "crash", lvl, dur=0.30)
        elif decay_sec >= 0.13:
            add_drum_event(t, "hihat_open", lvl, dur=0.18)
        else:
            add_drum_event(t, "hihat_closed", lvl, dur=0.08)

    raw_notes.sort(key=lambda x: (x["start"], x["sounding_midi"]))
    midi_data = _notes_to_pretty_midi(raw_notes, program=0, is_drum=True)
    return raw_notes, midi_data, {"backend": "percussion", "overtones_suppressed": 0, "bass_pass_added": 0}


BACKENDS: dict[str, Callable[..., tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]]] = {
    "polyphonic": extract_polyphonic,
    "monophonic": extract_monophonic,
    "percussion": extract_percussion,
}


def register_backend(
    name: str,
    fn: Callable[..., tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]],
) -> None:
    """Register a custom extraction backend into BACKENDS for automatic dispatch."""
    BACKENDS[name] = fn


def run_backend(
    backend_name: str,
    **context: Any,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Dispatch extraction through BACKENDS, forwarding only the kwargs each backend accepts."""
    if backend_name not in BACKENDS:
        raise ValueError(f"Unknown extraction backend {backend_name!r}; registered: {sorted(BACKENDS)}")
    fn = BACKENDS[backend_name]
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return fn(**context)
    filtered = {k: v for k, v in context.items() if k in sig.parameters}
    return fn(**filtered)
