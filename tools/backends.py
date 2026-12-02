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
import csv
import importlib.metadata
import inspect
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import pretty_midi
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict
from scipy.signal import butter, sosfiltfilt

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from music_theory import DRUM_KIT_MAP, DRUM_MIDI_TO_PART, midi_to_name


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
            # Suppress weak 2nd/3rd-harmonic overtones (+12 / +19 st) of newly recovered bass fundamentals
            if is_guitar_layout:
                kept_after_bass: list[dict[str, Any]] = []
                for n in raw_notes:
                    is_bass_ot = False
                    if float(n["amplitude"]) < 0.50:
                        for b in recovered:
                            if abs(float(n["start"]) - float(b["start"])) <= 0.085:
                                diff = int(n["sounding_midi"]) - int(b["sounding_midi"])
                                if diff in (12, 19) and float(b["amplitude"]) >= float(n["amplitude"]) * 0.85:
                                    is_bass_ot = True
                                    break
                    if is_bass_ot:
                        overtones_dropped += 1
                    else:
                        kept_after_bass.append(n)
                raw_notes = kept_after_bass
            raw_notes.extend(recovered)
            raw_notes.sort(key=lambda x: (x["start"], -x["sounding_midi"]))
            bass_added = len(recovered)

    return raw_notes, midi_data, {"backend": "polyphonic", "overtones_suppressed": overtones_dropped, "bass_pass_added": bass_added}


def _run_swiftf0_track(
    y_work: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    hop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Run SwiftF0 (ONNX neural F0 tracker) and align onto the target hop grid."""
    try:
        import swift_f0
    except ImportError:
        return None
    sf_fmin = max(float(fmin), float(swift_f0.FMIN))
    sf_fmax = min(float(fmax), float(swift_f0.FMAX))
    if sf_fmin >= sf_fmax:
        return None
    detector = swift_f0.SwiftF0()
    res = detector.detect(y_work.astype(np.float32), sample_rate=sr, fmin=sf_fmin, fmax=sf_fmax)
    times = np.asarray(res.timestamps, dtype=np.float64)
    hz = np.asarray(res.pitch_hz, dtype=np.float64)
    conf = np.asarray(res.confidence, dtype=np.float64)
    if len(times) < 2:
        return None
    frame_times = librosa.frames_to_time(np.arange(1 + len(y_work) // hop), sr=sr, hop_length=hop)
    closest = np.searchsorted((times[:-1] + times[1:]) / 2.0, frame_times)
    f0 = hz[closest]
    prob = conf[closest]
    voiced_flag = (f0 > 0.0) & (prob >= 0.45) & (frame_times <= times[-1] + hop / sr)
    return f0, voiced_flag, prob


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
    f0_track: tuple[np.ndarray, np.ndarray] | None = None,
    tracker: str = "auto",
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Monophonic pitch-contour extraction via SwiftF0 (neural ONNX) or librosa.pyin + onset re-articulation splitting.

    Designed for tin whistle, flute, fiddle, violin, voice, sax, trumpet, and solo bass.
    """
    hop = 256
    # Downsample to 22050Hz for fast, crisp pitch tracking (Nyquist 11kHz easily covers whistle/piccolo up to E7=2637Hz)
    target_sr = 22050
    y_work = librosa.resample(y_analysis, orig_sr=sr, target_sr=target_sr) if sr != target_sr else y_analysis
    fmin = float(librosa.midi_to_hz(max(24, min_sounding_midi - 1)))
    fmax = float(librosa.midi_to_hz(min(108, max_sounding_midi + 1)))

    used_tracker = "rmvpe"
    if f0_track is not None:
        times, frequencies = f0_track
        frame_times = librosa.frames_to_time(np.arange(1 + len(y_work) // hop), sr=target_sr, hop_length=hop)
        closest = np.searchsorted((times[:-1] + times[1:]) / 2, frame_times)
        f0 = frequencies[closest]
        voiced_flag = (f0 > 0) & (frame_times <= times[-1] + hop / target_sr)
        voiced_prob = voiced_flag.astype(float)
    else:
        swift_res = None
        if tracker == "swiftf0" or (tracker == "auto" and fmin >= 44.0 and fmax <= 2150.0):
            swift_res = _run_swiftf0_track(y_work, target_sr, fmin, fmax, hop)
            if tracker == "swiftf0" and swift_res is None:
                raise ValueError("swift-f0 is not installed or instrument range is outside SwiftF0's 46.9–2093.8 Hz band.")
        if swift_res is not None:
            f0, voiced_flag, voiced_prob = swift_res
            used_tracker = "swiftf0"
        else:
            f0, voiced_flag, voiced_prob = librosa.pyin(
                y_work, fmin=fmin, fmax=fmax, sr=target_sr, hop_length=hop, frame_length=2048
            )
            used_tracker = "monophonic_pyin"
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
        # Trim outer 15% glide/scoop edges on longer sustained segments to measure steady-state sung/played pitch
        if len(cur_midis) >= 6:
            trim = max(1, int(len(cur_midis) * 0.15))
            core_midis = cur_midis[trim:-trim] if (len(cur_midis) - 2 * trim) >= 2 else cur_midis
        else:
            core_midis = cur_midis
        med_midi = float(np.median(core_midis))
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
                    "source_pass": used_tracker,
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
        # Same-pitch re-articulation requires an actual attack rise, not a backtracked onset on a decaying release tail
        local_prev = float(np.median(rms[max(0, i - 3) : i])) if i > 0 else 0.0
        local_next = float(np.max(rms[i : min(len(rms), i + 4)]))
        re_articulated = (i in onset_frames) and (i - cur_start >= min_frames) and (local_next > local_prev * 1.15)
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

    # Merge brief 1-semitone vocal/wind pre-scoops (< 120ms immediately before a longer target note)
    # into the target note so glides don't create chromatic semitone crunches on quantization.
    if len(raw_notes) >= 2:
        merged_notes: list[dict[str, Any]] = []
        i_n = 0
        while i_n < len(raw_notes):
            cur = raw_notes[i_n]
            if i_n + 1 < len(raw_notes):
                nxt = raw_notes[i_n + 1]
                gap = float(nxt["start"]) - float(cur["end"])
                dp = int(nxt["sounding_midi"]) - int(cur["sounding_midi"])
                if (
                    float(cur["duration"]) <= 0.12
                    and gap <= 0.045
                    and abs(dp) == 1
                    and float(nxt["duration"]) >= max(0.15, float(cur["duration"]) * 1.4)
                ):
                    nxt_copy = dict(nxt)
                    nxt_copy["start"] = cur["start"]
                    nxt_copy["duration"] = round(float(nxt["end"]) - float(cur["start"]), 4)
                    if dp > 0 and not nxt_copy.get("articulation"):
                        nxt_copy["articulation"] = "scoop"
                    merged_notes.append(nxt_copy)
                    i_n += 2
                    continue
            merged_notes.append(cur)
            i_n += 1
        raw_notes = merged_notes

    if compute_cqt_fn is not None and raw_notes and max_sounding_midi <= 104:
        compute_cqt_fn(raw_notes, y_analysis, sr)

    midi_data = _notes_to_pretty_midi(raw_notes, program=midi_program, is_drum=False)
    return raw_notes, midi_data, {
        "backend": "monophonic",
        "f0_tracker": used_tracker,
        "overtones_suppressed": 0,
        "bass_pass_added": 0,
    }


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


def _resolve_specialist_bin(backend: str, model_executable: str | None) -> str:
    default_bins = {"transkun": "transkun", "adtof": "adtof-transcribe", "muscriptor": "muscriptor", "rmvpe": "rmvpe-infer"}
    name = model_executable or default_bins.get(backend) or backend
    venv_cand = Path(sys.executable).parent / name
    if venv_cand.exists():
        return str(venv_cand)
    found = shutil.which(name)
    return found or name


def _auto_model_revision(backend: str, model_revision: str | None) -> str | None:
    if model_revision:
        return model_revision
    pkg_map = {"transkun": "transkun", "adtof": "adtof", "muscriptor": "muscriptor", "rmvpe": "rmvpe"}
    pkg = pkg_map.get(backend)
    if pkg:
        try:
            ver = importlib.metadata.version(pkg)
            return f"{pkg}=={ver}"
        except importlib.metadata.PackageNotFoundError:
            return None
    return None


def extract_external(
    backend: str, analysis_wav: Path, notes_midi: Path | None, midi_track: int | None,
    model_executable: str | None, model_revision: str | None, is_percussion: bool,
    min_sounding_midi: int, max_sounding_midi: int, capo: int, **context: Any,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Run an optional specialist executable or ingest a timestamped MIDI candidate."""
    executable = _resolve_specialist_bin(backend, model_executable)
    resolved_revision = model_revision if model_executable else _auto_model_revision(backend, model_revision)
    if backend != "midi" and not resolved_revision:
        raise ValueError(f"{backend} requires --model-revision identifying the installed package and checkpoint.")
    if backend == "midi" and notes_midi is None:
        raise ValueError("The midi backend requires --notes-midi.")
    model_revision = resolved_revision
    with tempfile.TemporaryDirectory(prefix="musescore-specialist-") as temp:
        output = Path(temp) / "notes.mid"
        contour = Path(temp) / "f0.csv"
        commands = {
            "transkun": [executable, str(analysis_wav), str(output)],
            "adtof": [executable, "--audio_path", str(analysis_wav), "--output_path", str(output)]
                     + (["--no-input_is_mix"] if not context["source_is_mix"] else []),
            "muscriptor": [executable, "transcribe", str(analysis_wav), "--output", str(output)],
            "rmvpe": [executable, "-i", str(analysis_wav), "-o", str(contour)],
        }
        if backend != "midi":
            try:
                result = subprocess.run(commands[backend], capture_output=True, text=True, timeout=600)
            except subprocess.TimeoutExpired as exc:
                raise ValueError(f"{backend} timed out after 600s.") from exc
            if result.returncode:
                raise ValueError(f"{backend} failed ({result.returncode}): {(result.stderr or result.stdout)[-1200:]}")
        if backend == "rmvpe":
            with contour.open(newline="") as stream:
                frames = [(float(row["timestamp_s"]), float(row["f0_hz"])) for row in csv.DictReader(stream)]
            if len(frames) < 2:
                raise ValueError("RMVPE returned fewer than two pitch frames.")
            times, hz = np.asarray(frames).T
            notes, midi, stats = extract_monophonic(
                context["y_analysis"], context["sr"], min_sounding_midi=min_sounding_midi,
                max_sounding_midi=max_sounding_midi, capo=capo, min_note_ms=context["min_note_ms"],
                midi_program=context["midi_program"], compute_cqt_fn=context["compute_cqt_fn"],
                f0_track=(times, hz),
            )
            return notes, midi, {**stats, "backend": backend, "model_revision": model_revision}
        midi = pretty_midi.PrettyMIDI(str(notes_midi if backend == "midi" else output))

    if midi_track is not None:
        if not 0 <= midi_track < len(midi.instruments):
            raise ValueError(f"MIDI track index {midi_track} is out of range.")
        selected = midi.instruments[midi_track]
    else:
        tracks = [track for track in midi.instruments if track.notes and track.is_drum == is_percussion]
        if len(tracks) != 1:
            available = ", ".join(f"{i}: {track.name or track.program}" for i, track in enumerate(midi.instruments))
            raise ValueError(f"Select one MIDI track with --midi-track. Available tracks: {available or 'none'}")
        selected = tracks[0]
    midi.instruments = [selected]
    notes = []
    for note in sorted(selected.notes, key=lambda event: (event.start, event.pitch)):
        drum_part = DRUM_MIDI_TO_PART.get(note.pitch) if is_percussion else None
        if is_percussion and drum_part is None:
            continue
        if not is_percussion and not min_sounding_midi <= note.pitch <= max_sounding_midi:
            continue
        written = note.pitch - capo
        notes.append({
            "start": note.start, "end": note.end, "duration": note.end - note.start,
            "amplitude": note.velocity / 127, "written_midi": written, "sounding_midi": note.pitch,
            "written_name": midi_to_name(written), "sounding_name": midi_to_name(note.pitch),
            "drum_part": drum_part, "source_pass": backend,
        })
    if not notes:
        raise ValueError(f"{backend} returned no notes within the target instrument's range and drum map.")
    return notes, midi, {"backend": backend, "model_revision": model_revision}


def extract_swiftf0(y_analysis: np.ndarray, sr: int, **kwargs: Any) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Explicit SwiftF0 neural monophonic backend."""
    sig = inspect.signature(extract_monophonic)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    notes, midi, stats = extract_monophonic(y_analysis, sr, tracker="swiftf0", **filtered)
    return notes, midi, {**stats, "backend": "swiftf0"}


def extract_pyin(y_analysis: np.ndarray, sr: int, **kwargs: Any) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Explicit librosa.pyin monophonic backend."""
    sig = inspect.signature(extract_monophonic)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    notes, midi, stats = extract_monophonic(y_analysis, sr, tracker="pyin", **filtered)
    return notes, midi, {**stats, "backend": "pyin"}


def fuse_note_ensembles(
    candidate_sets: list[tuple[str, list[dict[str, Any]]]],
    *,
    onset_tol_sec: float = 0.075,
    solo_min_confidence: float = 0.48,
    solo_min_duration: float = 0.075,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fuse note hypotheses from 2+ models using onset/pitch consensus and octave-conflict pruning.

    - Notes agreed upon by >= 2 models within ``onset_tol_sec`` and identical sounding MIDI are merged
      with boosted confidence (``consensus_count >= 2``).
    - Simultaneous octave conflicts (+12 / +24 st) where one model detects the lower fundamental and
      another detects a weaker upper harmonic prefer the fundamental.
    - Single-model notes survive only when they clear ``solo_min_confidence`` and ``solo_min_duration``.
    """
    non_empty = [(name, notes) for name, notes in candidate_sets if notes]
    if not non_empty:
        return [], {"models": [], "agreed": 0, "solo_kept": 0, "solo_dropped": 0, "octave_resolved": 0}
    if len(non_empty) == 1:
        name, notes = non_empty[0]
        return [dict(n) for n in notes], {
            "models": [name],
            "agreed": 0,
            "solo_kept": len(notes),
            "solo_dropped": 0,
            "octave_resolved": 0,
        }

    # Tag every note with its originating model
    tagged: list[dict[str, Any]] = []
    for model_name, notes in non_empty:
        for n in notes:
            item = dict(n)
            item["_model"] = model_name
            tagged.append(item)
    tagged.sort(key=lambda x: (float(x["start"]), int(x["sounding_midi"])))

    # Cluster matching (onset, pitch) events across distinct models
    clusters: list[list[dict[str, Any]]] = []
    for note in tagged:
        placed = False
        for cl in reversed(clusters):
            if float(note["start"]) - float(cl[0]["start"]) > onset_tol_sec * 1.5:
                break
            if int(note["sounding_midi"]) == int(cl[0]["sounding_midi"]):
                models_in_cl = {c["_model"] for c in cl}
                if note["_model"] not in models_in_cl and abs(float(note["start"]) - float(cl[0]["start"])) <= onset_tol_sec:
                    cl.append(note)
                    placed = True
                    break
        if not placed:
            clusters.append([note])

    fused: list[dict[str, Any]] = []
    agreed = 0
    solo_kept = 0
    solo_dropped = 0
    for cl in clusters:
        models = sorted({c["_model"] for c in cl})
        if len(models) >= 2:
            agreed += 1
            best = max(cl, key=lambda c: float(c.get("cqt_confidence", c.get("amplitude", 0.5))))
            merged = {k: v for k, v in best.items() if k != "_model"}
            t0 = float(np.median([float(c["start"]) for c in cl]))
            t1 = float(np.median([float(c["end"]) for c in cl]))
            merged["start"] = round(t0, 4)
            merged["end"] = round(max(t0 + 0.04, t1), 4)
            merged["duration"] = round(merged["end"] - merged["start"], 4)
            base_amp = float(np.mean([float(c.get("amplitude", 0.6)) for c in cl]))
            merged["amplitude"] = round(min(0.99, base_amp + 0.12), 4)
            if "cqt_confidence" in merged:
                merged["cqt_confidence"] = round(min(0.99, float(merged["cqt_confidence"]) + 0.10), 3)
            merged["low_confidence"] = False
            merged["consensus_count"] = len(models)
            merged["consensus_models"] = models
            fused.append(merged)
        else:
            only = cl[0]
            conf = float(only.get("cqt_confidence", only.get("amplitude", 0.0)))
            dur = float(only.get("duration", float(only["end"]) - float(only["start"])))
            if conf >= solo_min_confidence and dur >= solo_min_duration:
                solo_kept += 1
                item = {k: v for k, v in only.items() if k != "_model"}
                item["consensus_count"] = 1
                item["consensus_models"] = models
                fused.append(item)
            else:
                solo_dropped += 1

    # Resolve octave blips: drop a solo upper-octave note (+12 / +24 st) when a stronger or agreed
    # fundamental exists at the same onset.
    octave_resolved = 0
    cleaned: list[dict[str, Any]] = []
    for n in fused:
        drop_oct = False
        if int(n.get("consensus_count", 1)) == 1:
            for other in fused:
                if other is n:
                    continue
                if abs(float(n["start"]) - float(other["start"])) <= onset_tol_sec:
                    diff = int(n["sounding_midi"]) - int(other["sounding_midi"])
                    if diff in (12, 24) and (
                        int(other.get("consensus_count", 1)) >= 2
                        or float(other.get("amplitude", 0.0)) >= float(n.get("amplitude", 0.0)) * 0.9
                    ):
                        drop_oct = True
                        break
        if drop_oct:
            octave_resolved += 1
        else:
            cleaned.append(n)

    cleaned.sort(key=lambda x: (float(x["start"]), -int(x["sounding_midi"])))
    return cleaned, {
        "models": [name for name, _ in non_empty],
        "agreed": agreed,
        "solo_kept": solo_kept,
        "solo_dropped": solo_dropped,
        "octave_resolved": octave_resolved,
    }


def extract_monophonic_ensemble(
    y_analysis: np.ndarray,
    sr: int,
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Monophonic ensemble fusing SwiftF0 (neural ONNX) + librosa.pyin (probabilistic HMM)."""
    sig = inspect.signature(extract_monophonic)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters and k != "tracker"}
    candidates: list[tuple[str, list[dict[str, Any]]]] = []
    try:
        sf_notes, _, _ = extract_monophonic(y_analysis, sr, tracker="swiftf0", **filtered)
        candidates.append(("swiftf0", sf_notes))
    except ValueError:
        pass
    pyin_notes, _, _ = extract_monophonic(y_analysis, sr, tracker="pyin", **filtered)
    candidates.append(("pyin", pyin_notes))

    fused, f_stats = fuse_note_ensembles(
        candidates, onset_tol_sec=0.085, solo_min_confidence=0.52, solo_min_duration=0.08
    )
    midi_program = int(filtered.get("midi_program", 79))
    midi_data = _notes_to_pretty_midi(fused, program=midi_program, is_drum=False)
    return fused, midi_data, {
        "backend": "monophonic_ensemble",
        "ensemble": f_stats,
        "overtones_suppressed": f_stats["octave_resolved"],
        "bass_pass_added": 0,
    }


def extract_polyphonic_ensemble(
    analysis_wav: Path,
    y_analysis: np.ndarray,
    sr: int,
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]:
    """Polyphonic ensemble fusing Basic Pitch with an installed specialist (e.g. Transkun/MuScriptor)
    or a high-precision secondary Basic Pitch pass for consensus filtering."""
    bp_sig = inspect.signature(extract_polyphonic)
    bp_kw = {k: v for k, v in kwargs.items() if k in bp_sig.parameters}
    bp_notes, bp_midi, bp_stats = extract_polyphonic(analysis_wav, y_analysis, sr, **bp_kw)
    candidates: list[tuple[str, list[dict[str, Any]]]] = [("basic_pitch", bp_notes)]

    # Secondary model: prefer installed specialist (muscriptor, or transkun on non-guitar/piano)
    # else run a stricter high-precision Basic Pitch pass to isolate high-certainty onsets.
    secondary_added = False
    is_guitar = bool(kwargs.get("is_guitar_layout", False))
    for spec in (("muscriptor",) if is_guitar else ("transkun", "muscriptor")):
        spec_bin = _resolve_specialist_bin(spec, None)
        if Path(spec_bin).exists() or shutil.which(spec_bin):
            try:
                spec_notes, _, _ = extract_external(
                    backend=spec,
                    analysis_wav=analysis_wav,
                    notes_midi=None,
                    midi_track=kwargs.get("midi_track"),
                    model_executable=None,
                    model_revision=None,
                    is_percussion=False,
                    min_sounding_midi=int(kwargs["min_sounding_midi"]),
                    max_sounding_midi=int(kwargs["max_sounding_midi"]),
                    capo=int(kwargs.get("capo", 0)),
                    y_analysis=y_analysis,
                    sr=sr,
                    min_note_ms=float(kwargs.get("min_note_ms", 55.0)),
                    midi_program=int(kwargs.get("midi_program", 0)),
                    compute_cqt_fn=kwargs.get("compute_cqt_fn"),
                    source_is_mix=bool(kwargs.get("source_is_mix", False)),
                )
                if kwargs.get("compute_cqt_fn") is not None and spec_notes:
                    kwargs["compute_cqt_fn"](spec_notes, y_analysis, sr)
                candidates.append((spec, spec_notes))
                secondary_added = True
                break
            except Exception:
                pass

    if not secondary_added:
        strict_kw = dict(bp_kw)
        strict_kw["onset_threshold"] = min(0.75, float(bp_kw.get("onset_threshold", 0.5)) + 0.14)
        strict_kw["frame_threshold"] = min(0.65, float(bp_kw.get("frame_threshold", 0.3)) + 0.12)
        strict_kw["dual_band"] = False
        strict_notes, _, _ = extract_polyphonic(analysis_wav, y_analysis, sr, **strict_kw)
        candidates.append(("basic_pitch_strict", strict_notes))

    fused, f_stats = fuse_note_ensembles(
        candidates, onset_tol_sec=0.075, solo_min_confidence=0.46, solo_min_duration=0.07
    )
    midi_program = int(kwargs.get("midi_program", 26 if is_guitar else 0))
    midi_data = _notes_to_pretty_midi(fused, program=midi_program, is_drum=False)
    return fused, midi_data, {
        "backend": "polyphonic_ensemble",
        "ensemble": f_stats,
        "overtones_suppressed": int(bp_stats.get("overtones_suppressed", 0)) + f_stats["octave_resolved"],
        "bass_pass_added": int(bp_stats.get("bass_pass_added", 0)),
    }


BACKENDS: dict[str, Callable[..., tuple[list[dict[str, Any]], pretty_midi.PrettyMIDI, dict[str, Any]]]] = {
    "polyphonic": extract_polyphonic,
    "polyphonic_ensemble": extract_polyphonic_ensemble,
    "monophonic": extract_monophonic,
    "monophonic_ensemble": extract_monophonic_ensemble,
    "swiftf0": extract_swiftf0,
    "pyin": extract_pyin,
    "percussion": extract_percussion,
    **dict.fromkeys(("midi", "transkun", "adtof", "muscriptor", "rmvpe"), extract_external),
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
        return fn(backend=backend_name, **context) if fn is extract_external else fn(**context)
    filtered = {k: v for k, v in context.items() if k in sig.parameters}
    return fn(**filtered)
