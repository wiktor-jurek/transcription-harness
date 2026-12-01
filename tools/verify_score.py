#!/usr/bin/env python3
"""Closed-loop deterministic score verifier:
1. MusicXML structural, rhythmic, and guitar TAB engraving invariants
2. Extracted MIDI vs. rendered MIDI alignment (pitch bounds, duration, pitch-class cosine)
3. Closed-loop DTW-aligned 60-bin pitch-exact CQT + chroma + bass + onset roundtrip scoring
   against the original recording WAV, producing exact missing/extra pitch hypotheses per bar.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json, load_manifest, save_manifest
from music_theory import beat_group_slots, midi_to_name, parse_meter, resolve_tuning

TYPE_TO_QUARTERS: dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
}

CQT_BASE_MIDI = 36  # C2
CQT_N_BINS = 60     # C2..B6 (MIDI 36..95)


def audit_musicxml(xml_path: Path, max_fret: int = 12, expected_capo: int | None = None) -> dict[str, Any]:
    """Validate MusicXML engraving invariants, measure beat sums, and TAB playability."""
    errors: list[str] = []
    warnings: list[str] = []

    if not xml_path.exists():
        return {"status": "fail", "errors": [f"Missing MusicXML file: {xml_path}"], "warnings": [], "stats": {}}

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        return {"status": "fail", "errors": [f"Malformed MusicXML: {exc}"], "warnings": [], "stats": {}}

    part = root.find("part")
    if part is None:
        return {"status": "fail", "errors": ["No <part> element found in MusicXML"], "warnings": [], "stats": {}}

    divisions = 2
    beats = 4
    beat_type = 4
    has_treble_8vb = False
    has_tab = False
    transpose_chromatic = 0
    transpose_octave = 0

    measures = part.findall("measure")
    total_notes = 0
    fret_vals: list[int] = []
    wide_chords: list[dict[str, Any]] = []
    dup_string_chords: list[dict[str, Any]] = []
    out_of_range_frets: list[dict[str, Any]] = []
    bad_bar_sums: list[dict[str, Any]] = []
    bad_durations: list[dict[str, Any]] = []

    for m_el in measures:
        m_num = int(m_el.attrib.get("number", "0"))
        attrs = m_el.find("attributes")
        if attrs is not None:
            if attrs.findtext("divisions"):
                divisions = int(attrs.findtext("divisions"))
            t_el = attrs.find("time")
            if t_el is not None:
                beats = int(t_el.findtext("beats", str(beats)))
                beat_type = int(t_el.findtext("beat-type", str(beat_type)))
            for clef in attrs.findall("clef"):
                if clef.findtext("sign") == "G" and clef.findtext("clef-octave-change") == "-1":
                    has_treble_8vb = True
                if clef.findtext("sign") == "TAB":
                    has_tab = True
            tr = attrs.find("transpose")
            if tr is not None:
                transpose_chromatic = int(tr.findtext("chromatic", "0"))
                transpose_octave = int(tr.findtext("octave-change", "0"))

        expected_bar_divs = int(round(beats * divisions * (4.0 / beat_type)))

        voice_sums: dict[tuple[str, str], int] = {}
        cur_tab_chord: list[tuple[int, int]] = []
        cur_tab_voice: tuple[str, str] | None = None

        def flush_tab_chord() -> None:
            nonlocal cur_tab_chord
            if not cur_tab_chord:
                return
            strings = [s for s, _ in cur_tab_chord]
            if len(strings) != len(set(strings)):
                dup_string_chords.append({"measure": m_num, "chord": cur_tab_chord})
            fretted = [f for _, f in cur_tab_chord if f > 0]
            if len(fretted) >= 2 and (max(fretted) - min(fretted)) > 5:
                wide_chords.append({"measure": m_num, "span": max(fretted) - min(fretted), "chord": cur_tab_chord})
            cur_tab_chord = []

        for child in m_el:
            if child.tag in ("backup", "forward"):
                flush_tab_chord()
                continue
            if child.tag != "note":
                continue

            is_chord = child.find("chord") is not None
            is_rest = child.find("rest") is not None
            dur_txt = child.findtext("duration")
            dur = int(dur_txt) if dur_txt else 0
            staff = child.findtext("staff", "1")
            voice = child.findtext("voice", "1")
            ntype = child.findtext("type", "")
            dots = len(child.findall("dot"))

            if not is_chord:
                flush_tab_chord()
                voice_sums[(staff, voice)] = voice_sums.get((staff, voice), 0) + dur
                cur_tab_voice = (staff, voice)

            if ntype in TYPE_TO_QUARTERS and dur > 0:
                base_divs = TYPE_TO_QUARTERS[ntype] * divisions
                expected_d = base_divs * (1.5 if dots == 1 else (1.75 if dots == 2 else 1.0))
                if abs(expected_d - dur) > 1e-4:
                    bad_durations.append(
                        {"measure": m_num, "duration": dur, "type": ntype, "dots": dots, "expected": expected_d}
                    )

            if not is_rest:
                total_notes += 1
                tech = child.find("./notations/technical")
                if tech is not None:
                    s_txt = tech.findtext("string")
                    f_txt = tech.findtext("fret")
                    if s_txt is not None and f_txt is not None:
                        s_i, f_i = int(s_txt), int(f_txt)
                        fret_vals.append(f_i)
                        if f_i < 0 or f_i > max_fret:
                            out_of_range_frets.append({"measure": m_num, "string": s_i, "fret": f_i})
                        if cur_tab_voice == (staff, voice):
                            cur_tab_chord.append((s_i, f_i))
        flush_tab_chord()

        for (st, vc), total_d in voice_sums.items():
            if total_d != expected_bar_divs:
                bad_bar_sums.append(
                    {"measure": m_num, "staff": st, "voice": vc, "actual_divs": total_d, "expected_divs": expected_bar_divs}
                )

    if has_treble_8vb and has_tab and transpose_octave != 0:
        errors.append(
            f"Guitar treble-8vb + TAB octave bug detected: <transpose><octave-change>{transpose_octave}</octave-change> "
            "conflicts with <clef-octave-change>-1</clef-octave-change> and shifts TAB +12 frets!"
        )
    if expected_capo is not None and expected_capo > 0 and has_tab and transpose_chromatic != expected_capo:
        warnings.append(
            f"Expected Capo {expected_capo} playback transposition (<chromatic>{expected_capo}</chromatic>), "
            f"found <chromatic>{transpose_chromatic}</chromatic>."
        )
    if bad_bar_sums:
        errors.append(f"{len(bad_bar_sums)} voice-measure(s) do not sum to exact bar duration (first: {bad_bar_sums[0]}).")
    if bad_durations:
        errors.append(f"{len(bad_durations)} note(s) have mismatched <duration>/<type> (first: {bad_durations[0]}).")
    if dup_string_chords:
        errors.append(f"{len(dup_string_chords)} TAB chord(s) assign multiple notes to the same string (first: {dup_string_chords[0]}).")
    if out_of_range_frets:
        warnings.append(f"{len(out_of_range_frets)} TAB note(s) exceed max_fret={max_fret} (first: {out_of_range_frets[0]}).")
    if wide_chords:
        warnings.append(f"{len(wide_chords)} TAB chord(s) require finger span > 5 frets (first: {wide_chords[0]}).")

    return {
        "status": "fail" if errors else ("warn" if warnings else "pass"),
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "measures": len(measures),
            "divisions": divisions,
            "meter": f"{beats}/{beat_type}",
            "total_note_elements": total_notes,
            "has_treble_8vb": has_treble_8vb,
            "has_tab": has_tab,
            "transpose_chromatic": transpose_chromatic,
            "fret_min": min(fret_vals) if fret_vals else None,
            "fret_max": max(fret_vals) if fret_vals else None,
            "bad_bar_sums_count": len(bad_bar_sums),
            "bad_durations_count": len(bad_durations),
            "wide_chords_count": len(wide_chords),
            "dup_string_chords_count": len(dup_string_chords),
        },
    }


def audit_midi_alignment(extracted_mid: Path, rendered_mid: Path, capo: int = 0) -> dict[str, Any]:
    """Compare extracted Basic Pitch MIDI against MuseScore-rendered MIDI."""
    errors: list[str] = []
    warnings: list[str] = []

    if not rendered_mid.exists():
        return {"status": "fail", "errors": [f"Missing rendered MIDI: {rendered_mid}"], "warnings": [], "stats": {}}
    if not extracted_mid.exists():
        return {"status": "warn", "errors": [], "warnings": [f"Missing extracted MIDI: {extracted_mid}"], "stats": {}}

    ext_pm = pretty_midi.PrettyMIDI(str(extracted_mid))
    ren_pm = pretty_midi.PrettyMIDI(str(rendered_mid))

    ext_notes = sorted([n for inst in ext_pm.instruments for n in inst.notes], key=lambda n: (n.start, -n.pitch))
    ren_notes = sorted([n for inst in ren_pm.instruments for n in inst.notes], key=lambda n: (n.start, -n.pitch))

    if not ren_notes:
        return {"status": "fail", "errors": ["Rendered MIDI contains zero notes!"], "warnings": [], "stats": {}}

    ext_pitches = [n.pitch for n in ext_notes]
    ren_pitches = [n.pitch for n in ren_notes]
    ext_dur = ext_pm.get_end_time()
    ren_dur = ren_pm.get_end_time()

    ext_min, ext_max = (min(ext_pitches), max(ext_pitches)) if ext_pitches else (0, 0)
    ren_min, ren_max = min(ren_pitches), max(ren_pitches)

    if ext_pitches:
        med_diff = float(np.median(ren_pitches) - np.median(ext_pitches))
        if abs(med_diff) >= 9.0:
            errors.append(
                f"Major sounding pitch shift detected: rendered median MIDI is {med_diff:+.1f} semitones vs extracted "
                f"(extracted {midi_to_name(ext_min)}..{midi_to_name(ext_max)}, rendered {midi_to_name(ren_min)}..{midi_to_name(ren_max)})."
            )
        elif abs(med_diff) >= 2.5:
            warnings.append(f"Rendered median MIDI differs by {med_diff:+.1f} semitones from extracted MIDI (check Capo={capo}).")

    if ext_dur > 1.0:
        dur_ratio = ren_dur / ext_dur
        if dur_ratio < 0.65 or dur_ratio > 1.45:
            warnings.append(
                f"Duration mismatch: rendered={ren_dur:.2f}s vs extracted={ext_dur:.2f}s (ratio={dur_ratio:.2f}). "
                "Tempo or meter multiplier may be off by 2x."
            )

    ext_hist = np.bincount([p % 12 for p in ext_pitches], minlength=12).astype(float)
    ren_hist = np.bincount([p % 12 for p in ren_pitches], minlength=12).astype(float)
    pc_sim = float(np.dot(ext_hist, ren_hist) / ((np.linalg.norm(ext_hist) + 1e-8) * (np.linalg.norm(ren_hist) + 1e-8)))
    if pc_sim < 0.85:
        warnings.append(f"Low MIDI pitch-class similarity ({pc_sim:.3f}) between extracted and rendered MIDI.")

    return {
        "status": "fail" if errors else ("warn" if warnings else "pass"),
        "errors": errors,
        "warnings": warnings,
        "stats": {
            "extracted_note_count": len(ext_notes),
            "rendered_note_count": len(ren_notes),
            "extracted_pitch_range": [ext_min, ext_max],
            "extracted_pitch_names": [midi_to_name(ext_min), midi_to_name(ext_max)] if ext_pitches else [],
            "rendered_pitch_range": [ren_min, ren_max],
            "rendered_pitch_names": [midi_to_name(ren_min), midi_to_name(ren_max)],
            "extracted_duration_sec": round(ext_dur, 2),
            "rendered_duration_sec": round(ren_dur, 2),
            "pitch_class_cosine": round(pc_sim, 4),
            "opening_rendered_pitches": [midi_to_name(n.pitch) for n in ren_notes[:12]],
            "opening_extracted_pitches": [midi_to_name(n.pitch) for n in ext_notes[:12]],
        },
    }


def _estimate_lag_sec(y_orig_slice: np.ndarray, y_ren: np.ndarray, sr: int, max_lag_sec: float = 0.35) -> float:
    hop = 512
    o1 = librosa.onset.onset_strength(y=y_orig_slice, sr=sr, hop_length=hop)
    o2 = librosa.onset.onset_strength(y=y_ren, sr=sr, hop_length=hop)
    n = min(len(o1), len(o2))
    if n < 20:
        return 0.0
    o1 = (o1[:n] - np.mean(o1[:n])) / (np.std(o1[:n]) + 1e-8)
    o2 = (o2[:n] - np.mean(o2[:n])) / (np.std(o2[:n]) + 1e-8)
    max_frames = int(round(max_lag_sec * sr / hop))
    best_lag = 0
    best_val = -1e9
    for lag in range(-max_frames, max_frames + 1):
        if lag >= 0:
            v = float(np.dot(o1[lag:], o2[: n - lag])) / max(1, n - lag)
        else:
            v = float(np.dot(o1[: n + lag], o2[-lag:])) / max(1, n + lag)
        if v > best_val:
            best_val = v
            best_lag = lag
    return float(best_lag * hop / sr)


def _extract_pitch_residuals(
    v_orig: np.ndarray,
    v_ren: np.ndarray,
    capo: int,
    min_sounding_midi: int,
    max_sounding_midi: int,
    beat_num: int,
    cqt_base_midi: int = CQT_BASE_MIDI,
    pos_thresh: float = 0.24,
    neg_thresh: float = -0.26,
) -> list[dict[str, Any]]:
    """Detect exact missing or extra MIDI pitches from normalized 60-bin pitch-exact CQT residual."""
    no = float(np.linalg.norm(v_orig))
    nr = float(np.linalg.norm(v_ren))
    if no < 1e-7 or nr < 1e-7:
        return []
    uo = v_orig / no
    ur = v_ren / nr
    diff = uo - ur

    lo_bin = max(0, min_sounding_midi - cqt_base_midi)
    hi_bin = min(len(diff) - 1, max_sounding_midi - cqt_base_midi)
    hyps: list[dict[str, Any]] = []

    for b in range(lo_bin, hi_bin + 1):
        val = float(diff[b])
        if val >= pos_thresh:
            left = float(diff[b - 1]) if b > 0 else -1.0
            right = float(diff[b + 1]) if b + 1 < len(diff) else -1.0
            if val < left or val < right:
                continue
            if (b >= 12 and ur[b - 12] > 0.25 and val < 0.38) or (b >= 19 and ur[b - 19] > 0.28 and val < 0.38):
                continue
            s_midi = cqt_base_midi + b
            hyps.append(
                {
                    "kind": "missing_pitch",
                    "beat": beat_num,
                    "sounding_midi": s_midi,
                    "sounding_name": midi_to_name(s_midi),
                    "written_name": midi_to_name(s_midi - capo),
                    "residual": round(val, 3),
                }
            )
        elif val <= neg_thresh:
            left = float(diff[b - 1]) if b > 0 else 1.0
            right = float(diff[b + 1]) if b + 1 < len(diff) else 1.0
            if val > left or val > right:
                continue
            s_midi = cqt_base_midi + b
            hyps.append(
                {
                    "kind": "extra_pitch",
                    "beat": beat_num,
                    "sounding_midi": s_midi,
                    "sounding_name": midi_to_name(s_midi),
                    "written_name": midi_to_name(s_midi - capo),
                    "residual": round(val, 3),
                }
            )

    hyps.sort(key=lambda h: abs(float(h["residual"])), reverse=True)
    return hyps[:3]


def _audit_percussion_roundtrip(
    y_orig_aligned: np.ndarray,
    y_ren: np.ndarray,
    sr: int,
    hop: int,
    measures: list[dict[str, Any]],
    aligned_anchor: float,
    bar_dur: float,
    lag_sec: float,
    anchor_sec: float,
) -> dict[str, Any]:
    """3-band onset-envelope verification for unpitched drum-kit/percussion scores."""
    from scipy.signal import butter, sosfiltfilt

    nyq = 0.5 * sr

    def band_onset(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
        sos = butter(4, [max(1e-4, lo / nyq), min(0.98, hi / nyq)], btype="bandpass", output="sos")
        yb = sosfiltfilt(sos, y)
        return librosa.onset.onset_strength(y=yb, sr=sr, hop_length=hop)

    bands = [(30.0, 150.0), (170.0, 2400.0), (4500.0, min(10500.0, nyq * 0.96))]
    o_bands = [band_onset(y_orig_aligned, lo, hi) for lo, hi in bands]
    r_bands = [band_onset(y_ren, lo, hi) for lo, hi in bands]

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-8 and nb < 1e-8:
            return 1.0
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    rows: list[dict[str, Any]] = []
    for idx, m in enumerate(measures):
        m_num = int(m["measure"])
        t0_r = idx * bar_dur
        t1_r = t0_r + bar_dur
        f0 = max(0, int(round(t0_r * sr / hop)))
        f1 = max(f0 + 4, int(round(t1_r * sr / hop)))
        b_sims = []
        for ob, rb in zip(o_bands, r_bands):
            s_o = ob[f0 : min(f1, len(ob))]
            s_r = rb[f0 : min(f1, len(rb))]
            n = min(len(s_o), len(s_r))
            b_sims.append(cos_sim(s_o[:n], s_r[:n]) if n >= 4 else 0.0)
        mean_b = float(np.mean(b_sims))
        rows.append(
            {
                "measure": m_num,
                "orig_start_sec": round(aligned_anchor + t0_r, 3),
                "orig_end_sec": round(aligned_anchor + t1_r, 3),
                "rendered_start_sec": round(t0_r, 3),
                "rendered_end_sec": round(t1_r, 3),
                "pitch_exact_similarity": round(mean_b, 4),
                "beat_min_similarity": round(float(np.min(b_sims)), 4),
                "chroma_similarity": round(mean_b, 4),
                "bass_similarity": round(b_sims[0], 4),
                "onset_similarity": round(mean_b, 4),
                "flagged": mean_b < 0.45,
                "reasons": ["drum_band_mismatch"] if mean_b < 0.45 else [],
                "residual_hypotheses": [],
            }
        )

    mean_all = float(np.mean([r["pitch_exact_similarity"] for r in rows])) if rows else 0.0
    flagged = [r["measure"] for r in rows if r["flagged"]]
    worst = sorted(rows, key=lambda r: r["pitch_exact_similarity"])[:5]
    return {
        "status": "warn" if flagged else "pass",
        "mode": "percussion_3band",
        "warnings": [f"{len(flagged)} drum bar(s) scored below 0.45: {flagged}"] if flagged else [],
        "alignment": {
            "dtw_used": False,
            "orig_tuning_offset_cents": 0.0,
            "grid_anchor_sec": round(anchor_sec, 4),
            "estimated_lag_sec": round(lag_sec, 4),
            "aligned_start_sec": round(aligned_anchor, 4),
            "bar_duration_sec": round(bar_dur, 4),
        },
        "summary": {
            "mean_pitch_exact_similarity": round(mean_all, 4),
            "mean_chroma_similarity": round(mean_all, 4),
            "mean_bass_similarity": round(float(np.mean([r["bass_similarity"] for r in rows])), 4) if rows else 0.0,
            "mean_onset_similarity": round(mean_all, 4),
            "flagged_measures": flagged,
            "worst_measures": [
                {"measure": w["measure"], "pitch_exact": w["pitch_exact_similarity"], "beat_min": w["beat_min_similarity"], "chroma": w["chroma_similarity"], "bass": w["bass_similarity"], "reasons": w["reasons"], "top_residuals": []}
                for w in worst
            ],
            "top_residual_hypotheses": [],
        },
        "measures": rows,
    }


def audit_audio_roundtrip(
    orig_wav: Path,
    rendered_wav: Path,
    quant_data: dict[str, Any],
    flag_threshold: float = 0.65,
    pitch_threshold: float = 0.62,
) -> dict[str, Any]:
    """DTW-aligned 60-bin pitch-exact CQT + chroma + bass + onset verification per measure."""
    if not orig_wav.exists():
        return {"status": "warn", "warnings": [f"Missing original WAV: {orig_wav}"], "measures": []}
    if not rendered_wav.exists():
        return {
            "status": "warn",
            "warnings": [f"Missing rendered WAV: {rendered_wav}. Run render_verify.py (without --no-wav) to enable audio roundtrip checks."],
            "measures": [],
        }

    sr = 22050
    hop = 512
    y_orig, _ = librosa.load(str(orig_wav), sr=sr, mono=True)
    y_ren, _ = librosa.load(str(rendered_wav), sr=sr, mono=True)

    measures = quant_data.get("measures", [])
    if not measures:
        return {"status": "warn", "warnings": ["No measures found in quantized_measures.json"], "measures": []}

    analysis = quant_data["analysis"]
    capo = int(analysis.get("capo", 0))
    is_percussion = analysis.get("backend") == "percussion" or analysis.get("layout") == "drum-kit"
    if analysis.get("midi_range_used"):
        min_sounding, max_sounding = int(analysis["midi_range_used"][0]), int(analysis["midi_range_used"][1])
    else:
        try:
            _, _, open_strings = resolve_tuning(analysis.get("tuning") or "EADGBE")
            min_sounding = min(open_strings) + capo
            max_sounding = max(open_strings) + capo + int(analysis.get("max_fret") or 12) + 2
        except Exception:
            min_sounding, max_sounding = 36, 90

    meter_num, meter_den = parse_meter(analysis.get("meter", "4/4"))
    subdivision = int(analysis.get("subdivision", 8))
    group_sz = beat_group_slots(meter_num, meter_den, subdivision)
    bar_slots = len(measures[0]["slots"])
    beats_per_bar = max(1, bar_slots // group_sz)

    anchor_sec = float(measures[0]["start_sec"])
    orig_start_sample = max(0, int(round(anchor_sec * sr)))
    lag_sec = _estimate_lag_sec(y_orig[orig_start_sample:], y_ren, sr=sr)
    aligned_anchor = max(0.0, anchor_sec + lag_sec)

    a0_samp = min(len(y_orig) - 1, int(round(aligned_anchor * sr)))
    y_orig_aligned = y_orig[a0_samp:]
    if len(y_orig_aligned) < hop * 4 or len(y_ren) < hop * 4:
        return {"status": "warn", "warnings": ["Audio too short for roundtrip CQT analysis."], "measures": []}

    grid = analysis["grid"]
    slot_sec = float(grid.get("slot_sec", grid.get("eighth_sec", 0.2)))
    bar_dur = slot_sec * bar_slots

    if is_percussion:
        return _audit_percussion_roundtrip(
            y_orig_aligned, y_ren, sr, hop, measures, aligned_anchor, bar_dur, lag_sec, anchor_sec
        )

    # Shift CQT window up for high-register instruments (e.g. tin whistle / flute up to E7)
    cqt_base_midi = 48 if min_sounding >= 55 else CQT_BASE_MIDI
    cqt_n_bins = min(CQT_N_BINS, max(36, 108 - cqt_base_midi))

    # Estimate original tuning offset so capo sharpness aligns bin-for-bin with MuseScore's A4=440Hz CQT
    orig_tuning = float(librosa.estimate_tuning(y=y_orig, sr=sr, bins_per_octave=12)) if float(np.max(np.abs(y_orig))) > 1e-6 else 0.0

    cqt_orig = np.abs(
        librosa.cqt(
            y=y_orig_aligned,
            sr=sr,
            hop_length=hop,
            fmin=librosa.midi_to_hz(cqt_base_midi),
            n_bins=cqt_n_bins,
            bins_per_octave=12,
            tuning=orig_tuning,
        )
    )
    cqt_ren = np.abs(
        librosa.cqt(
            y=y_ren,
            sr=sr,
            hop_length=hop,
            fmin=librosa.midi_to_hz(cqt_base_midi),
            n_bins=cqt_n_bins,
            bins_per_octave=12,
            tuning=0.0,
        )
    )

    # Frame-wise L2-normalized 60-bin CQT for DTW alignment (Sakoe-Chiba constrained)
    norm_o = cqt_orig / (np.linalg.norm(cqt_orig, axis=0, keepdims=True) + 1e-8)
    norm_r = cqt_ren / (np.linalg.norm(cqt_ren, axis=0, keepdims=True) + 1e-8)
    try:
        _, wp = librosa.sequence.dtw(X=norm_r, Y=norm_o, metric="cosine", band_rad=0.12)
        # wp rows are (ren_frame, orig_frame) from end to start -> map each rendered frame -> median orig frame
        ren_to_orig = np.arange(norm_r.shape[1], dtype=int)
        buckets: dict[int, list[int]] = {}
        for rf, of in wp:
            buckets.setdefault(int(rf), []).append(int(of))
        for rf, ofs in buckets.items():
            if 0 <= rf < len(ren_to_orig):
                ren_to_orig[rf] = int(np.median(ofs))
        dtw_used = True
    except Exception:
        ren_to_orig = np.clip(np.arange(norm_r.shape[1], dtype=int), 0, norm_o.shape[1] - 1)
        dtw_used = False

    def fold_chroma(cqt_mat: np.ndarray, max_bins: int | None = None) -> np.ndarray:
        sub = cqt_mat[:max_bins] if max_bins else cqt_mat
        chroma = np.zeros((12, sub.shape[1]), dtype=float)
        for b in range(sub.shape[0]):
            chroma[b % 12] += sub[b]
        return chroma

    ch_orig = fold_chroma(cqt_orig)
    ch_ren = fold_chroma(cqt_ren)
    bass_orig = fold_chroma(cqt_orig, max_bins=24)  # C2..B3
    bass_ren = fold_chroma(cqt_ren, max_bins=24)

    onset_orig = librosa.onset.onset_strength(y=y_orig_aligned, sr=sr, hop_length=hop)
    onset_ren = librosa.onset.onset_strength(y=y_ren, sr=sr, hop_length=hop)

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    rows: list[dict[str, Any]] = []
    all_hypotheses: list[dict[str, Any]] = []

    for idx, m in enumerate(measures):
        m_num = int(m["measure"])
        t0_ren = idx * bar_dur
        t1_ren = t0_ren + bar_dur

        f0_r = max(0, min(cqt_ren.shape[1] - 1, int(round(t0_ren * sr / hop))))
        f1_r = max(f0_r + 1, min(cqt_ren.shape[1], int(round(t1_ren * sr / hop))))
        mapped_orig_frames = np.clip(ren_to_orig[f0_r:f1_r], 0, cqt_orig.shape[1] - 1)
        f0_o = int(mapped_orig_frames[0])
        f1_o = max(f0_o + 1, min(cqt_orig.shape[1], int(mapped_orig_frames[-1]) + 1))

        t0_orig = aligned_anchor + (f0_o * hop / sr)
        t1_orig = aligned_anchor + (f1_o * hop / sr)

        # Measure-level chroma & bass over DTW-aligned windows
        c_sim = cos_sim(np.mean(ch_orig[:, mapped_orig_frames], axis=1), np.mean(ch_ren[:, f0_r:f1_r], axis=1))
        b_orig_vec = np.mean(bass_orig[:, mapped_orig_frames], axis=1)
        b_ren_vec = np.mean(bass_ren[:, f0_r:f1_r], axis=1)
        b_sim = cos_sim(b_orig_vec, b_ren_vec)

        # Beat-level 60-bin pitch-exact CQT similarity & signed residual hypotheses
        beat_sims: list[float] = []
        bar_hyps: list[dict[str, Any]] = []
        beat_dur = bar_dur / beats_per_bar
        for b_i in range(beats_per_bar):
            bt0 = t0_ren + b_i * beat_dur
            bt1 = bt0 + beat_dur
            bf0_r = max(0, min(cqt_ren.shape[1] - 1, int(round(bt0 * sr / hop))))
            bf1_r = max(bf0_r + 1, min(cqt_ren.shape[1], int(round(bt1 * sr / hop))))
            b_orig_idx = np.clip(ren_to_orig[bf0_r:bf1_r], 0, cqt_orig.shape[1] - 1)
            vo = np.mean(cqt_orig[:, b_orig_idx], axis=1)
            vr = np.mean(cqt_ren[:, bf0_r:bf1_r], axis=1)
            beat_sims.append(cos_sim(vo, vr))
            hyps = _extract_pitch_residuals(
                vo, vr, capo, min_sounding, max_sounding, beat_num=b_i + 1, cqt_base_midi=cqt_base_midi
            )
            for h in hyps:
                bar_hyps.append({"measure": m_num, **h})

        pe_sim = float(np.mean(beat_sims)) if beat_sims else 0.0
        beat_min = float(np.min(beat_sims)) if beat_sims else 0.0

        # Onset envelope correlation over DTW-aligned rendered frames
        oo = onset_orig[mapped_orig_frames]
        or_ = onset_ren[f0_r:f1_r]
        m_len = min(len(oo), len(or_))
        o_sim = cos_sim(oo[:m_len], or_[:m_len]) if m_len >= 4 else 0.0

        bar_hyps.sort(key=lambda h: abs(float(h["residual"])), reverse=True)
        top_bar_hyps = bar_hyps[:4]
        all_hypotheses.extend(top_bar_hyps)

        reasons: list[str] = []
        if pe_sim < pitch_threshold:
            reasons.append("low_pitch_exact_match")
        if beat_min < 0.45:
            reasons.append("beat_level_mismatch")
        if c_sim < flag_threshold:
            reasons.append("low_chroma_match")
        if b_sim < 0.50 and float(np.sum(b_orig_vec)) > 1e-3:
            reasons.append("bass_mismatch")
        if o_sim < 0.40:
            reasons.append("onset_mismatch")

        is_flagged = (pe_sim < pitch_threshold) or (c_sim < flag_threshold) or (beat_min < 0.45)

        rows.append(
            {
                "measure": m_num,
                "orig_start_sec": round(t0_orig, 3),
                "orig_end_sec": round(t1_orig, 3),
                "rendered_start_sec": round(t0_ren, 3),
                "rendered_end_sec": round(t1_ren, 3),
                "pitch_exact_similarity": round(pe_sim, 4),
                "beat_min_similarity": round(beat_min, 4),
                "chroma_similarity": round(c_sim, 4),
                "bass_similarity": round(b_sim, 4),
                "onset_similarity": round(o_sim, 4),
                "flagged": is_flagged,
                "reasons": reasons,
                "residual_hypotheses": top_bar_hyps,
            }
        )

    mean_pe = float(np.mean([r["pitch_exact_similarity"] for r in rows]))
    mean_chroma = float(np.mean([r["chroma_similarity"] for r in rows]))
    mean_bass = float(np.mean([r["bass_similarity"] for r in rows]))
    mean_onset = float(np.mean([r["onset_similarity"] for r in rows]))
    flagged = [r["measure"] for r in rows if r["flagged"]]
    worst = sorted(rows, key=lambda r: r["pitch_exact_similarity"])[:5]

    all_hypotheses.sort(key=lambda h: abs(float(h["residual"])), reverse=True)

    warnings: list[str] = []
    if flagged:
        warnings.append(
            f"{len(flagged)}/{len(rows)} measure(s) flagged (pitch_exact < {pitch_threshold:.2f} or chroma < {flag_threshold:.2f} or beat_min < 0.45): {flagged}. "
            "Run tools/inspect_measures.py <bundle> --flagged to audit A/B audio, beat frames, and residual pitch hypotheses."
        )

    return {
        "status": "warn" if flagged else "pass",
        "warnings": warnings,
        "alignment": {
            "dtw_used": dtw_used,
            "orig_tuning_offset_cents": round(orig_tuning * 100.0, 1),
            "grid_anchor_sec": round(anchor_sec, 4),
            "estimated_lag_sec": round(lag_sec, 4),
            "aligned_start_sec": round(aligned_anchor, 4),
            "bar_duration_sec": round(bar_dur, 4),
        },
        "summary": {
            "mean_pitch_exact_similarity": round(mean_pe, 4),
            "mean_chroma_similarity": round(mean_chroma, 4),
            "mean_bass_similarity": round(mean_bass, 4),
            "mean_onset_similarity": round(mean_onset, 4),
            "flagged_measures": flagged,
            "worst_measures": [
                {
                    "measure": w["measure"],
                    "pitch_exact": w["pitch_exact_similarity"],
                    "beat_min": w["beat_min_similarity"],
                    "chroma": w["chroma_similarity"],
                    "bass": w["bass_similarity"],
                    "reasons": w["reasons"],
                    "top_residuals": w["residual_hypotheses"][:2],
                }
                for w in worst
            ],
            "top_residual_hypotheses": all_hypotheses[:10],
        },
        "measures": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop structural, MIDI, and DTW pitch-exact audio verifier")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--chroma-threshold", type=float, default=0.65, help="Flag bars below this chroma cosine (default: 0.65)")
    parser.add_argument("--pitch-threshold", type=float, default=0.62, help="Flag bars below this 60-bin pitch-exact cosine (default: 0.62)")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report to stdout")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    mus = manifest["musical"]
    stem = bundle.name

    xml_path = bundle / "score" / f"{stem}.musicxml"
    ext_mid = bundle / "extracted" / "basic_pitch.mid"
    ren_mid = bundle / "renders" / f"{stem}_rendered.mid"
    ren_wav = bundle / "renders" / f"{stem}_rendered.wav"
    quant_path = bundle / "extracted" / "quantized_measures.json"

    if not quant_path.exists():
        emit_error(f"Missing {quant_path}", hint="Run tools/extract_notes.py first.", as_json=args.json)
        return 1

    quant_data = json.loads(quant_path.read_text(encoding="utf-8"))
    audio_rel = quant_data.get("analysis", {}).get("audio_source", "audio/full_44k_mono.wav")
    orig_wav = (bundle / audio_rel) if not Path(audio_rel).is_absolute() else Path(audio_rel)
    if not orig_wav.exists():
        orig_wav = bundle / "audio" / "full_44k_mono.wav"

    max_fret = int(mus.get("max_fret", quant_data["analysis"].get("max_fret", 12)))
    capo = int(mus.get("capo", quant_data["analysis"].get("capo", 0)))

    xml_audit = audit_musicxml(xml_path, max_fret=max_fret, expected_capo=capo)
    midi_audit = audit_midi_alignment(ext_mid, ren_mid, capo=capo)
    audio_audit = audit_audio_roundtrip(
        orig_wav,
        ren_wav,
        quant_data,
        flag_threshold=args.chroma_threshold,
        pitch_threshold=args.pitch_threshold,
    )

    statuses = [xml_audit["status"], midi_audit["status"], audio_audit["status"]]
    overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")

    report = {
        "status": overall,
        "bundle": str(bundle),
        "musicxml": xml_audit,
        "midi_alignment": midi_audit,
        "audio_roundtrip": audio_audit,
    }

    report_path = bundle / "renders" / "verification_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest["artifacts"]["verification_report"] = "renders/verification_report.json"
    save_manifest(bundle, manifest)

    if args.json:
        emit_json(report)
    else:
        print(f"=== Score Verification Report: {stem} [{overall.upper()}] ===")
        print(f"1. MusicXML Engraving:  {xml_audit['status'].upper()} | {xml_audit.get('stats', {})}")
        for e in xml_audit.get("errors", []):
            print(f"   [FAIL] {e}")
        for w in xml_audit.get("warnings", []):
            print(f"   [WARN] {w}")

        print(
            f"2. MIDI Alignment:      {midi_audit['status'].upper()} | "
            f"range={midi_audit.get('stats', {}).get('rendered_pitch_names')} vs {midi_audit.get('stats', {}).get('extracted_pitch_names')} | "
            f"pc_cos={midi_audit.get('stats', {}).get('pitch_class_cosine')}"
        )
        for e in midi_audit.get("errors", []):
            print(f"   [FAIL] {e}")
        for w in midi_audit.get("warnings", []):
            print(f"   [WARN] {w}")

        a_sum = audio_audit.get("summary", {})
        a_aln = audio_audit.get("alignment", {})
        print(
            f"3. Audio Roundtrip:     {audio_audit['status'].upper()} | "
            f"pitch_exact={a_sum.get('mean_pitch_exact_similarity')} chroma={a_sum.get('mean_chroma_similarity')} "
            f"bass={a_sum.get('mean_bass_similarity')} onset={a_sum.get('mean_onset_similarity')} "
            f"(dtw={a_aln.get('dtw_used')}, orig_tuning={a_aln.get('orig_tuning_offset_cents')}c) | flagged={a_sum.get('flagged_measures')}"
        )
        if a_sum.get("worst_measures"):
            print("   Lowest-scoring bars (by 60-bin pitch-exact CQT):")
            for w in a_sum["worst_measures"]:
                res_str = ", ".join(
                    f"b{h['beat']}:{'+' if h['kind']=='missing_pitch' else '-'}{h['written_name']}({h['residual']:+.2f})"
                    for h in w.get("top_residuals", [])
                )
                print(
                    f"     M{w['measure']:02d}: pe={w['pitch_exact']:.3f} beat_min={w['beat_min']:.3f} "
                    f"chroma={w['chroma']:.3f} bass={w['bass']:.3f} {w['reasons']}"
                    + (f" | residuals: [{res_str}]" if res_str else "")
                )
        for w in audio_audit.get("warnings", []):
            print(f"   [WARN] {w}")
        print(f"\nSaved full report: {report_path}")

    if overall == "fail":
        return 1
    if args.strict and overall == "warn":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
