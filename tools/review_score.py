#!/usr/bin/env python3
"""Post-verification score weirdness detector, 5-dimension scoring rubric, and anti-spiral stop gate.

Inspects the produced score (patched quantized_measures.json, MusicXML, verification_report.json,
and manifest.json) for musical, rhythmic, playability, and structural anomalies ("weird things")
that pass hard MusicXML legality checks yet degrade sheet-music quality.

Rubric (0-100 points = 5 dimensions x 20 points each):
1. pitch_sanity           (0-20): semitone crunches, out-of-key spikes, octave blips, range & low-conf notes
2. rhythm_cleanliness     (0-20): same-pitch re-trigger stutters, empty interior bars, ending stubs, tie clutter
3. playability_idiom      (0-20): string hops, fret whiplash, crowded chords, wide spans, mono polyphony, drum limbs
4. structural_consistency (0-20): repeated-section slot shifts and high-divergence parallel bars
5. audio_fidelity         (0-20): anchored to verification_report.json (XML/MIDI/CQT similarity & residuals)

Anti-spiral guardrails (persisted in manifest.json["review"]):
- Bounded polish passes (default: max 2 refinement passes after baseline pass 0)
- Good-enough ship threshold (default: >= 85/100 with 0 high-severity findings)
- Diminishing-returns stop gate (default: stop if a pass gains < +3.0 rubric points)
- Top-K triage cap (surfaces at most 5 highest-impact actions per pass)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import (
    compute_stage_hash,
    emit_error,
    emit_json,
    load_manifest,
    save_manifest,
    utc_now_iso,
)
from music_theory import (
    DRUM_MIDI_TO_PART,
    diatonic_pitch_classes,
    midi_to_name,
    resolve_instrument_profile,
    resolve_tuning,
    single_glyph_span,
    split_duration_to_xml,
)
from score_ir import apply_patches, diff_sections, load_patches, simplify_strum_measures
from verification_evidence import (
    audition_evidence,
    preflight_inputs,
    review_evidence,
    verification_is_current,
)

import policy
from policy import evaluate_stop_gate  # noqa: F401  (re-exported; the stop gate lives in policy.py)

DEFAULT_SHIP_THRESHOLD = policy.SHIP_THRESHOLD
DEFAULT_MAX_PASSES = policy.MAX_PASSES
DEFAULT_MIN_GAIN = policy.MIN_GAIN
DEFAULT_TOP_ACTIONS = policy.TOP_ACTIONS

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
FRETTED_LAYOUTS = {"guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab"}
MONOPHONIC_LAYOUTS = {"lead-sheet", "bass-staff"}


def _finding(
    category: str,
    code: str,
    severity: str,
    measure: int | None,
    slot: int | None,
    summary: str,
    suggested_action: str,
    penalty: float,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "category": category,
        "code": code,
        "severity": severity,
        "measure": measure,
        "slot": slot,
        "summary": summary,
        "suggested_action": suggested_action,
        "penalty": round(float(penalty), 2),
        **({"details": details} if details else {}),
    }


def _apply_capped_penalties(
    findings: list[dict[str, Any]],
    caps: dict[str, float],
    max_score: float = 20.0,
) -> float:
    by_code: dict[str, float] = {}
    for f in findings:
        code = str(f["code"])
        by_code[code] = by_code.get(code, 0.0) + float(f["penalty"])
    total_penalty = sum(min(val, caps.get(code, 8.0)) for code, val in by_code.items())
    return round(max(0.0, max_score - total_penalty), 2)


def _count_awkward_rhythms(m_el: ET.Element, divisions: int, compound_meter: bool) -> int:
    """Count sight-reading-hostile rhythm tokens on staff 1 of one MusicXML measure.

    Tokens: 16th/32nd rests, dotted 16th notes, dotted 8th-or-shorter rests in simple meter, and long
    (>= dotted-8th) notes starting on an off-8th 16th position (hidden syncopation the eye must decode).
    """
    s16 = max(1, divisions // 4)
    pos = 0
    count = 0
    for el in m_el:
        if el.tag == "backup":
            pos -= int(el.findtext("duration", "0") or 0)
            continue
        if el.tag == "forward":
            pos += int(el.findtext("duration", "0") or 0)
            continue
        if el.tag != "note" or el.find("chord") is not None or el.find("grace") is not None:
            continue
        dur = int(el.findtext("duration", "0") or 0)
        start = pos
        pos += dur
        if el.findtext("staff", "1") != "1":
            continue
        is_rest = el.find("rest") is not None
        dotted = el.find("dot") is not None
        ntype = el.findtext("type", "")
        if is_rest:
            if ntype in ("16th", "32nd") or (dotted and not compound_meter and ntype in ("eighth", "16th")):
                count += 1
        elif dotted and ntype in ("16th", "32nd"):
            count += 1
        elif divisions >= 4 and start % (2 * s16) == s16 and dur >= 3 * s16:
            count += 1
    return count


def _split_note_values(m_el: ET.Element, divisions: int, meter: tuple[int, int]) -> list[dict[str, int]]:
    """Tie chains on staff 1 that convention writes as ONE note (e.g. two tied quarters on beat 3 of 4/4)."""
    num, den = meter
    group = divisions * 3 // 2 if (den == 8 and num % 3 == 0) else divisions * 4 // den
    bar = num * divisions * 4 // den
    pos, chains, open_chains = 0, [], {}
    for el in m_el:
        if el.tag in ("backup", "forward"):
            d = int(el.findtext("duration", "0") or 0)
            pos += -d if el.tag == "backup" else d
            continue
        if el.tag != "note" or el.find("grace") is not None:
            continue
        dur = int(el.findtext("duration", "0") or 0)
        if el.find("chord") is not None:
            continue
        start, pos = pos, pos + dur
        if el.findtext("staff", "1") != "1" or el.find("rest") is not None:
            continue
        step = el.findtext("pitch/step", "") + el.findtext("pitch/alter", "0") + el.findtext("pitch/octave", "")
        key = (el.findtext("voice", "1"), step)
        ties = {t.attrib.get("type") for t in el.findall("tie")}
        chain = open_chains.pop(key, None)
        if chain is not None and "stop" in ties and chain["end"] == start:
            chain["end"], chain["notes"] = start + dur, chain["notes"] + 1
        else:
            chain = {"start": start, "end": start + dur, "notes": 1}
        if "start" in ties:
            open_chains[key] = chain
        elif chain["notes"] > 1:
            chains.append(chain)
    out = []
    for c in chains:
        total = c["end"] - c["start"]
        head = single_glyph_span(c["start"], total, group, divisions, bar)
        if not head:
            continue
        ideal = 1 + (len(split_duration_to_xml(total - head, divisions)) if total > head else 0)
        if c["notes"] > ideal:
            out.append({"start": c["start"], "dur": total, "notes": c["notes"], "standard_notes": ideal})
    return out


def _inspect_xml_readability(xml_path: Path | None) -> dict[str, Any]:
    """Inspect rendered MusicXML for sight-reading clutter: ties, 16th rests, dual-voice rest soup, missing TAB frets."""
    empty = {
        "measures": 0,
        "ties_by_measure": {},
        "ties_per_bar": 0.0,
        "sixteenth_rests_per_bar": 0.0,
        "sixteenth_events_per_bar": 0.0,
        "dual_voice_rest_ratio": 0.0,
        "missing_tab_frets": 0,
        "awkward_by_measure": {},
        "awkward_rhythms_per_bar": 0.0,
        "split_values_by_measure": {},
    }
    if not xml_path or not xml_path.exists():
        return empty
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return empty
    part = root.find("part")
    if part is None:
        return empty

    measures = part.findall("measure")
    if not measures:
        return empty

    # Detect which staff number (if any) is TAB
    tab_staves: set[str] = set()
    first_attrs = measures[0].find("attributes")
    if first_attrs is not None:
        for clef in first_attrs.findall("clef"):
            if clef.findtext("sign") == "TAB":
                tab_staves.add(clef.attrib.get("number", "1"))

    ties_by_measure: dict[int, int] = {}
    awkward_by_measure: dict[int, int] = {}
    divisions = 4
    compound_meter = False
    meter = (4, 4)
    split_values_by_measure: dict[int, list[dict[str, int]]] = {}
    total_tie_events = 0
    rests_16 = 0
    events_16 = 0
    dual_voice_rest_bars = 0
    missing_tab_frets = 0

    for m_el in measures:
        m_num = int(m_el.attrib.get("number", "0"))
        attrs = m_el.find("attributes")
        if attrs is not None:
            if attrs.findtext("divisions"):
                divisions = max(1, int(attrs.findtext("divisions") or 4))
            beats_txt, beat_type_txt = attrs.findtext("time/beats"), attrs.findtext("time/beat-type")
            if beats_txt and beat_type_txt and beats_txt.isdigit():
                compound_meter = beat_type_txt == "8" and int(beats_txt) % 3 == 0
                if beat_type_txt.isdigit():
                    meter = (int(beats_txt), int(beat_type_txt))
        awkward_by_measure[m_num] = _count_awkward_rhythms(m_el, divisions, compound_meter)
        split = _split_note_values(m_el, divisions, meter)
        if split:
            split_values_by_measure[m_num] = split
        tie_starts = 0
        has_v2_rest = False
        has_v2_note = False
        for note in m_el.findall("note"):
            staff = note.findtext("staff", "1")
            voice = note.findtext("voice", "1")
            ntype = note.findtext("type", "")
            is_rest = note.find("rest") is not None
            is_chord_member = note.find("chord") is not None

            if staff in tab_staves and not is_rest:
                tech = note.find("notations/technical")
                if tech is None or tech.find("fret") is None:
                    missing_tab_frets += 1

            if staff != "1":
                continue

            if is_rest:
                if voice != "1":
                    has_v2_rest = True
                if ntype in ("16th", "32nd"):
                    rests_16 += 1
            else:
                if voice != "1":
                    has_v2_note = True
                has_tie_start = any(t.attrib.get("type") == "start" for t in note.findall("tie"))
                if has_tie_start:
                    tie_starts += 1
                if not is_chord_member:
                    if has_tie_start:
                        total_tie_events += 1
                    if ntype in ("16th", "32nd"):
                        events_16 += 1

        ties_by_measure[m_num] = tie_starts
        if has_v2_rest and has_v2_note:
            dual_voice_rest_bars += 1

    n_m = len(measures)
    return {
        "measures": n_m,
        "ties_by_measure": ties_by_measure,
        "ties_per_bar": round(total_tie_events / n_m, 3),
        "sixteenth_rests_per_bar": round(rests_16 / n_m, 3),
        "sixteenth_events_per_bar": round(events_16 / n_m, 3),
        "dual_voice_rest_ratio": round(dual_voice_rest_bars / n_m, 3),
        "missing_tab_frets": missing_tab_frets,
        "awkward_by_measure": awkward_by_measure,
        "awkward_rhythms_per_bar": round(sum(awkward_by_measure.values()) / n_m, 3),
        "split_values_by_measure": split_values_by_measure,
    }


def _count_xml_ties_by_measure(xml_path: Path | None) -> dict[int, int]:
    """Count <tie type='start'/> elements per measure on Staff 1 (or all staves if single-staff)."""
    return dict(_inspect_xml_readability(xml_path)["ties_by_measure"])


def _extract_verification_maps(
    verification_report: dict[str, Any] | None,
) -> tuple[dict[int, dict[str, Any]], dict[int, set[str]]]:
    if not verification_report:
        return {}, {}
    audio = verification_report.get("audio_roundtrip", {})
    by_measure = {int(r["measure"]): r for r in audio.get("measures", []) if "measure" in r}
    extra_by_measure: dict[int, set[str]] = {}
    for m_num, row in by_measure.items():
        extras = {
            str(h.get("written_name"))
            for h in (row.get("residual_hypotheses") or [])
            if h.get("kind") == "extra_pitch" and h.get("written_name")
        }
        if extras:
            extra_by_measure[m_num] = extras
    return by_measure, extra_by_measure


def _audit_pitch_sanity(
    measures: list[dict[str, Any]],
    analysis: dict[str, Any],
    manifest: dict[str, Any],
    layout: str,
    is_percussion: bool,
    bar_scores: dict[int, dict[str, Any]],
    extra_by_measure: dict[int, set[str]],
) -> tuple[float, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    if is_percussion:
        return 20.0, findings

    mus = manifest.get("musical", {})
    capo = int(mus.get("capo", analysis.get("capo", 0)) or 0)
    key_written = str(mus.get("key_written") or analysis.get("key_written") or "").strip()
    diatonic_pcs: set[int] | None = None
    if key_written:
        try:
            diatonic_pcs = diatonic_pitch_classes(key_written)
        except ValueError:
            diatonic_pcs = None

    _, profile = resolve_instrument_profile(str(mus.get("instrument") or analysis.get("instrument") or "acoustic-guitar"))
    prof_lo, prof_hi = profile.get("midi_range", (21, 108))  # type: ignore[misc]
    min_sounding = int(prof_lo)
    max_sounding = int(prof_hi)
    min_written_fretted: int | None = None
    if layout in FRETTED_LAYOUTS and (mus.get("tuning") or analysis.get("tuning")):
        try:
            _, _, open_strings = resolve_tuning(str(mus.get("tuning") or analysis.get("tuning")))
            min_written_fretted = min(open_strings)
            min_sounding = min(open_strings) + capo
            max_fret = int(mus.get("max_fret", analysis.get("max_fret", 15)) or 15)
            max_sounding = max(open_strings) + capo + max_fret + 4
        except ValueError:
            pass

    top_line: list[tuple[int, int, int, str]] = []  # (measure, slot_1based, written_midi, written_name)
    is_polyphonic_layout = layout in FRETTED_LAYOUTS - {"bass-tab"} or layout == "piano-grand-staff"
    bass_split_midi = 60 if layout == "piano-grand-staff" else 52

    # Identify recurring strong modal/borrowed pitch classes (e.g. #4 in Lydian, b7 in Mixolydian):
    # if a non-diatonic pitch class appears >= 4 times with strong CQT confidence, treat it as modal
    # rather than spamming medium transcription-error penalties.
    recurring_modal_pcs: set[int] = set()
    if diatonic_pcs is not None:
        ook_strong_counts: dict[int, int] = {}
        for m in measures:
            for sl in m.get("slots", []):
                for n in sl.get("notes", []):
                    pc = int(n["written_midi"]) % 12
                    if pc not in diatonic_pcs and float(n.get("cqt_confidence", n.get("amplitude", 0.5))) >= 0.70:
                        ook_strong_counts[pc] = ook_strong_counts.get(pc, 0) + 1
        recurring_modal_pcs = {pc for pc, cnt in ook_strong_counts.items() if cnt >= 4}

    for m in measures:
        m_num = int(m["measure"])
        b_score = bar_scores.get(m_num, {})
        pe_sim = b_score.get("pitch_exact_similarity")
        bar_flagged = bool(b_score.get("flagged", False))
        extra_names = extra_by_measure.get(m_num, set())

        for s_idx, sl in enumerate(m.get("slots", []), start=1):
            notes = sorted(sl.get("notes", []), key=lambda n: int(n["written_midi"]))
            if not notes:
                continue

            top_n = notes[-1]
            top_midi = int(top_n["written_midi"])
            # In polyphonic guitar/piano, a slot containing ONLY a bass thumb / LH note is normal
            # alternating accompaniment, not a downward octave blip in the melody line.
            if not is_polyphonic_layout or top_midi > bass_split_midi:
                top_line.append((m_num, s_idx, top_midi, str(top_n.get("written_name") or midi_to_name(top_midi))))

            # 1. Semitone crunches in simultaneous notes
            for a, b in zip(notes, notes[1:]):
                if int(b["written_midi"]) - int(a["written_midi"]) == 1:
                    sev = "medium" if layout == "piano-grand-staff" else "high"
                    pen = 2.0 if sev == "medium" else 4.0
                    na = a.get("written_name") or midi_to_name(int(a["written_midi"]))
                    nb = b.get("written_name") or midi_to_name(int(b["written_midi"]))
                    findings.append(
                        _finding(
                            category="pitch_sanity",
                            code="semitone_crunch",
                            severity=sev,
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: simultaneous minor-2nd clash ({na}+{nb}).",
                            suggested_action=f"Check M{m_num:02d} audio via inspect_measures.py; delete the weaker bleed note with patch_score.py try-patch.",
                            penalty=pen,
                            details={"pitches": [na, nb]},
                        )
                    )

            for n in notes:
                w_midi = int(n["written_midi"])
                s_midi = w_midi + capo
                w_name = str(n.get("written_name") or midi_to_name(w_midi))

                # 2. Out-of-range pitches
                if min_written_fretted is not None and w_midi < min_written_fretted:
                    findings.append(
                        _finding(
                            category="pitch_sanity",
                            code="out_of_range_pitch",
                            severity="high",
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: {w_name} is below the lowest open string ({midi_to_name(min_written_fretted)}).",
                            suggested_action=f"Delete or raise {w_name} by an octave in M{m_num:02d} slot {s_idx} via patch_score.py try-patch.",
                            penalty=3.5,
                            details={"written_midi": w_midi, "min_written": min_written_fretted},
                        )
                    )
                elif s_midi < (min_sounding - 2) or s_midi > (max_sounding + 2):
                    findings.append(
                        _finding(
                            category="pitch_sanity",
                            code="out_of_range_pitch",
                            severity="medium",
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: {w_name} (sounding {midi_to_name(s_midi)}) is outside instrument range ({midi_to_name(min_sounding)}..{midi_to_name(max_sounding)}).",
                            suggested_action=f"Verify octave of {w_name} in M{m_num:02d}; likely harmonic/sub-octave tracking artifact.",
                            penalty=2.5,
                            details={"sounding_midi": s_midi, "range": [min_sounding, max_sounding]},
                        )
                    )

                # 3. Out-of-key accidental spikes (audio-aware severity)
                if diatonic_pcs is not None and (w_midi % 12) not in diatonic_pcs:
                    if n.get("slide_approach"):
                        sev, pen = "low", 0.1
                        reason = "chromatic slide-approach chord tone"
                    elif w_name in extra_names:
                        sev, pen = "high", 3.0
                        reason = "also flagged as extra_pitch by audio CQT residual"
                    elif n.get("low_confidence") or n.get("out_of_key"):
                        sev, pen = "medium", 1.5
                        reason = "marked low-confidence/out-of-key during extraction"
                    elif (w_midi % 12) in recurring_modal_pcs:
                        sev, pen = "low", 0.25
                        reason = "recurring strong modal/borrowed tone (check if relative/modal key signature fits better)"
                    elif pe_sim is not None and float(pe_sim) >= 0.80 and not bar_flagged:
                        sev, pen = "low", 0.4
                        reason = "bar audio match is strong (likely real chromaticism)"
                    else:
                        sev, pen = "medium", 1.2
                        reason = f"non-diatonic in {key_written}"
                    findings.append(
                        _finding(
                            category="pitch_sanity",
                            code="out_of_key_note",
                            severity=sev,
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: out-of-key note {w_name} in {key_written} ({reason}).",
                            suggested_action=(
                                f"Test deleting or respelling {w_name} in M{m_num:02d} slot {s_idx} via patch_score.py try-patch "
                                "(keep if try-patch rolls back)."
                            ),
                            penalty=pen,
                            details={"pitch": w_name, "key_written": key_written},
                        )
                    )

                # 4. Unresolved low-confidence notes
                if n.get("low_confidence"):
                    sev = "medium" if (bar_flagged or (pe_sim is not None and float(pe_sim) < 0.75)) else "low"
                    pen = 1.5 if sev == "medium" else 0.5
                    findings.append(
                        _finding(
                            category="pitch_sanity",
                            code="low_confidence_note",
                            severity=sev,
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: low-confidence note {w_name}? remains in score.",
                            suggested_action=f"Test removing {w_name} in M{m_num:02d} slot {s_idx} via patch_score.py try-patch.",
                            penalty=pen,
                            details={"pitch": w_name, "cqt_confidence": n.get("cqt_confidence")},
                        )
                    )

    # 5. Isolated octave blips (sudden >=15 semitone spike in upper voice that immediately snaps back)
    for idx in range(1, len(top_line) - 1):
        pm, ps, p_midi, p_name = top_line[idx - 1]
        cm, cs, c_midi, c_name = top_line[idx]
        nm, ns, n_midi, n_name = top_line[idx + 1]
        jump_in = abs(c_midi - p_midi)
        jump_out = abs(n_midi - c_midi)
        neighbor_close = abs(n_midi - p_midi) <= 7
        same_dir_return = (c_midi - p_midi) * (c_midi - n_midi) > 0
        # On polyphonic guitar/piano, a lone downward accompaniment note between two high melody notes
        # (e.g. D5 -> G3 -> C#5) is normal fingerstyle counterpoint, not an octave harmonic blip.
        if is_polyphonic_layout and c_midi < p_midi and c_midi < n_midi:
            continue
        if jump_in >= 15 and jump_out >= 15 and neighbor_close and same_dir_return:
            sev = "high" if (jump_in >= 18 or layout in MONOPHONIC_LAYOUTS) else "medium"
            pen = 4.0 if sev == "high" else 2.0
            findings.append(
                _finding(
                    category="pitch_sanity",
                    code="octave_blip",
                    severity=sev,
                    measure=cm,
                    slot=cs,
                    summary=f"M{cm:02d} slot {cs}: isolated register spike {p_name} -> {c_name} -> {n_name} ({jump_in} st leap and return).",
                    suggested_action=f"Inspect M{cm:02d}; likely an octave/harmonic detection blip on {c_name}.",
                    penalty=pen,
                    details={"prev": p_name, "curr": c_name, "next": n_name, "leap_semitones": jump_in},
                )
            )

    score = _apply_capped_penalties(
        findings,
        caps={
            "semitone_crunch": 8.0,
            "out_of_range_pitch": 8.0,
            "out_of_key_note": 7.0,
            "low_confidence_note": 4.0,
            "octave_blip": 8.0,
        },
    )
    return score, findings


def _audit_rhythm_cleanliness(
    measures: list[dict[str, Any]],
    is_percussion: bool,
    xml_ties: dict[int, int],
    analysis: dict[str, Any] | None = None,
    xml_readability: dict[str, Any] | None = None,
    layout: str = "guitar-linked-tab",
) -> tuple[float, list[dict[str, Any]], bool]:
    findings: list[dict[str, Any]] = []
    if not measures:
        return 0.0, [
            _finding(
                category="rhythm_cleanliness",
                code="empty_score",
                severity="high",
                measure=None,
                slot=None,
                summary="Score contains zero measures.",
                suggested_action="Re-run extract_notes.py and build_score.py.",
                penalty=20.0,
            )
        ], False

    subdivision = int((analysis or {}).get("subdivision", 8) or 8)
    has_unplayable_clutter = False
    shatter_pairs = 0
    off8_onsets = 0
    total_onsets = 0
    chord_bars = 0

    bar_note_counts: list[tuple[int, int]] = []
    for m in measures:
        m_num = int(m["measure"])
        slots = m.get("slots", [])
        n_count = sum(len(sl.get("notes", [])) for sl in slots)
        bar_note_counts.append((m_num, n_count))

        # Track strum-shatter on 1/16 chordal guitar scores
        if not is_percussion and subdivision == 16 and layout in FRETTED_LAYOUTS:
            bar_has_chord = any(len(sl.get("notes", [])) >= 2 for sl in slots)
            if bar_has_chord:
                chord_bars += 1
            for s_i, sl in enumerate(slots):
                ns = sl.get("notes", [])
                if not ns:
                    continue
                total_onsets += 1
                if s_i % 2 == 1:
                    off8_onsets += 1
                if s_i + 1 < len(slots) and slots[s_i + 1].get("notes"):
                    ns2 = slots[s_i + 1]["notes"]
                    st1 = {n.get("string") for n in ns if n.get("string") is not None}
                    st2 = {n.get("string") for n in ns2 if n.get("string") is not None}
                    if st1 and st2 and len(st1 & st2) == 0 and (len(ns) + len(ns2) >= 3):
                        shatter_pairs += 1

        # 1. Same-pitch re-trigger stutter on consecutive slots (non-percussion)
        style_mode = str((analysis or {}).get("style") or "auto")
        if not is_percussion and len(slots) >= 2:
            stutter_streaks: dict[int, list[int]] = {}
            for s_idx in range(len(slots) - 1):
                cur_notes = slots[s_idx].get("notes", [])
                nxt_notes = slots[s_idx + 1].get("notes", [])
                # In strum mode, adjacent multi-note chords are intentional down/up strums, not stutters.
                if style_mode == "strum" and len(cur_notes) >= 2 and len(nxt_notes) >= 2:
                    continue
                cur_by_p = {int(n["written_midi"]): n for n in cur_notes}
                nxt_by_p = {int(n["written_midi"]): n for n in nxt_notes}
                for midi, n_cur in cur_by_p.items():
                    if midi in nxt_by_p:
                        dur_cur = int(n_cur.get("dur_slots", n_cur.get("dur_eighths", 1)) or 1)
                        if dur_cur >= 2:
                            stutter_streaks.setdefault(midi, []).append(s_idx + 1)

            for midi, start_slots in stutter_streaks.items():
                p_name = midi_to_name(midi)
                if len(start_slots) >= 2:
                    sev, pen = "high", 3.0
                else:
                    sev, pen = "medium", 1.2
                slot_list = ", ".join(str(s) for s in start_slots)
                findings.append(
                    _finding(
                        category="rhythm_cleanliness",
                        code="retrigger_stutter",
                        severity=sev,
                        measure=m_num,
                        slot=start_slots[0],
                        summary=(
                            f"M{m_num:02d} slot(s) {slot_list}: sustained {p_name} immediately re-triggered "
                            "on adjacent slot while still ringing."
                        ),
                        suggested_action=(
                            f"Merge duration and delete redundant {p_name} re-attack in M{m_num:02d} slot {start_slots[0] + 1} "
                            "via patch_score.py try-patch."
                        ),
                        penalty=pen,
                        details={"pitch": p_name, "slots": start_slots},
                    )
                )

        # 2. Excessive MusicXML tie clutter
        ties = xml_ties.get(m_num, 0)
        if ties >= 6:
            sev = "high" if ties >= 9 else "medium"
            pen = 3.0 if sev == "high" else 1.5
            findings.append(
                _finding(
                    category="rhythm_cleanliness",
                    code="excessive_ties",
                    severity=sev,
                    measure=m_num,
                    slot=None,
                    summary=f"M{m_num:02d}: {ties} tie-starts on Staff 1 (dense syncopated/fragmented notation).",
                    suggested_action=f"Check M{m_num:02d} durations and subdivision; simplify overly fragmented notes if audio allows.",
                    penalty=pen,
                    details={"tie_starts": ties},
                )
            )

    # 3. Empty interior bars & density cliffs
    non_empty_counts = [cnt for _, cnt in bar_note_counts if cnt > 0]
    med_density = float(statistics.median(non_empty_counts)) if non_empty_counts else 0.0
    first_active_idx = next((i for i, (_, cnt) in enumerate(bar_note_counts) if cnt > 0), len(bar_note_counts))
    last_active_idx = next((i for i in range(len(bar_note_counts) - 1, -1, -1) if bar_note_counts[i][1] > 0), -1)

    for idx, (m_num, cnt) in enumerate(bar_note_counts):
        if first_active_idx < idx < last_active_idx:
            if cnt == 0:
                findings.append(
                    _finding(
                        category="rhythm_cleanliness",
                        code="empty_interior_bar",
                        severity="high",
                        measure=m_num,
                        slot=None,
                        summary=f"M{m_num:02d}: completely empty interior measure surrounded by active music.",
                        suggested_action=f"Inspect M{m_num:02d} audio via inspect_measures.py --measures {m_num} to check for missed passage.",
                        penalty=5.0,
                    )
                )
            elif med_density >= 8 and cnt <= max(1, int(round(0.25 * med_density))):
                findings.append(
                    _finding(
                        category="rhythm_cleanliness",
                        code="density_cliff",
                        severity="medium",
                        measure=m_num,
                        slot=None,
                        summary=f"M{m_num:02d}: abrupt density drop ({cnt} note(s) vs median {med_density:.0f}/bar).",
                        suggested_action=f"Inspect M{m_num:02d} audio via inspect_measures.py --measures {m_num} for dropped notes or an interior pause/restart.",
                        penalty=2.0,
                        details={"note_count": cnt, "median_bar_notes": med_density},
                    )
                )

    # 4. Abrupt ending stub bar (only final measure with tiny un-sustained beat-1 hit)
    last_m = measures[-1]
    last_num = int(last_m["measure"])
    last_slots = last_m.get("slots", [])
    if len(last_slots) >= 6 and len(measures) >= 4:
        active_last = [(i + 1, sl["notes"]) for i, sl in enumerate(last_slots) if sl.get("notes")]
        if len(active_last) == 1 and active_last[0][0] == 1:
            max_dur = max(int(n.get("dur_slots", n.get("dur_eighths", 1)) or 1) for n in active_last[0][1])
            if max_dur <= 2:
                findings.append(
                    _finding(
                        category="rhythm_cleanliness",
                        code="ending_stub_bar",
                        severity="medium",
                        measure=last_num,
                        slot=1,
                        summary=(
                            f"M{last_num:02d}: final measure has only a short {max_dur}-slot hit at beat 1 "
                            f"followed by {len(last_slots) - max_dur} slots of rest."
                        ),
                        suggested_action=(
                            f"Extend final note/chord duration in M{last_num:02d} slot 1 via set_duration "
                            f"(e.g. dur_slots={len(last_slots)}) if the ending rings out."
                        ),
                        penalty=2.5,
                        details={"max_dur_slots": max_dur, "bar_slots": len(last_slots)},
                    )
                )

    # 5. Piece-wide strum-shatter & sight-reading clutter gate (catches unplayable 16th-note strum messes!)
    n_bars = len(measures)
    if not is_percussion and subdivision == 16 and layout in FRETTED_LAYOUTS and n_bars >= 4:
        shatter_rate = shatter_pairs / n_bars
        off8_ratio = off8_onsets / max(1, total_onsets)
        chord_bar_ratio = chord_bars / n_bars
        if chord_bar_ratio >= 0.65 and ((shatter_rate >= 0.75 and off8_ratio >= 0.44) or (shatter_rate >= 0.55 and off8_ratio >= 0.48)):
            has_unplayable_clutter = True
            findings.append(
                _finding(
                    category="rhythm_cleanliness",
                    code="strum_shatter",
                    severity="high",
                    measure=None,
                    slot=None,
                    summary=(
                        f"Systemic 16th-note strum-shatter ({shatter_rate:.2f} split chords/bar, "
                        f"{off8_ratio:.0%} off-8th attacks across {n_bars} bars) makes this chordal guitar score unplayable to sight-read."
                    ),
                    suggested_action=(
                        "Rebuild with `tools/build_score.py <bundle> --style strum` "
                        "(coalesces pick-sweep 16th shatter onto a clean 1/8 strum grid with single-voice chords & chord symbols)."
                    ),
                    penalty=8.5,
                    details={
                        "shatter_per_bar": round(shatter_rate, 3),
                        "off8_ratio": round(off8_ratio, 3),
                        "chord_bar_ratio": round(chord_bar_ratio, 3),
                    },
                )
            )

    if xml_readability and int(xml_readability.get("measures", 0)) >= 4 and not is_percussion:
        ties_pb = float(xml_readability.get("ties_per_bar", 0.0))
        rests16_pb = float(xml_readability.get("sixteenth_rests_per_bar", 0.0))
        ev16_pb = float(xml_readability.get("sixteenth_events_per_bar", 0.0))
        dual_v2 = float(xml_readability.get("dual_voice_rest_ratio", 0.0))
        if (
            ties_pb >= 1.5
            or (rests16_pb >= 1.0 and dual_v2 >= 0.70 and ev16_pb >= 6.0)
            or (rests16_pb >= 1.0 and dual_v2 >= 0.75 and ev16_pb >= 3.5)
        ):
            has_unplayable_clutter = True
            findings.append(
                _finding(
                    category="rhythm_cleanliness",
                    code="unreadable_rhythm_clutter",
                    severity="high",
                    measure=None,
                    slot=None,
                    summary=(
                        f"Severe sight-reading clutter ({ev16_pb:.1f} 16th hits/bar, {rests16_pb:.2f} 16th rests/bar, "
                        f"{ties_pb:.2f} ties/bar, {dual_v2:.0%} dual-voice rest bars). Score is not realistically sight-readable."
                    ),
                    suggested_action=(
                        "Switch to `tools/build_score.py <bundle> --style strum` (single-voice 1/8 strummed layout + chord symbols) "
                        "or re-extract on a 1/8 grid."
                    ),
                    penalty=9.0,
                    details={
                        "ties_per_bar": ties_pb,
                        "sixteenth_rests_per_bar": rests16_pb,
                        "sixteenth_events_per_bar": ev16_pb,
                        "dual_voice_rest_ratio": dual_v2,
                    },
                )
            )

    if xml_readability and int(xml_readability.get("measures", 0)) >= 4 and not is_percussion and not has_unplayable_clutter:
        awk_pb = float(xml_readability.get("awkward_rhythms_per_bar", 0.0))
        if awk_pb >= 0.6:
            per_bar = xml_readability.get("awkward_by_measure", {}) or {}
            worst = sorted(per_bar.items(), key=lambda kv: -int(kv[1]))[:4]
            findings.append(
                _finding(
                    category="rhythm_cleanliness",
                    code="fussy_rhythm_notation",
                    severity="medium" if awk_pb < 1.5 else "high",
                    measure=None,
                    slot=None,
                    summary=(
                        f"{awk_pb:.2f} awkward rhythm tokens/bar (16th rests, dotted-16ths, dotted short rests, "
                        f"off-8th syncopated long notes); worst bars {[int(k) for k, _ in worst]}."
                    ),
                    suggested_action=(
                        "Prefer coarser quantization (extract_notes.py --sixteenth-snap-tol 0.3+, or a 1/8 grid) "
                        "and check tempo/downbeat alignment; only keep 16ths the audio clearly demands."
                    ),
                    penalty=round(min(6.0, 4.0 * (awk_pb - 0.4)), 2),
                    details={"awkward_rhythms_per_bar": awk_pb, "worst_bars": dict(worst)},
                )
            )

    if xml_readability and not is_percussion:
        for m_num, chains in sorted((xml_readability.get("split_values_by_measure") or {}).items()):
            findings.append(
                _finding(
                    category="rhythm_cleanliness",
                    code="split_note_value",
                    severity="low",
                    measure=int(m_num),
                    slot=None,
                    summary=(
                        f"{len(chains)} sustained note(s) written as tied beats where one note value is standard "
                        "(e.g. two tied quarters on beat 3 of 4/4 instead of a half note)."
                    ),
                    suggested_action="Rebuild with `th build` (the builder merges on-beat sustains); if it persists, "
                    "check the bar's grid against the meter.",
                    penalty=0.75 * len(chains),
                    details={"chains": chains},
                )
            )

    score = _apply_capped_penalties(
        findings,
        caps={
            "split_note_value": 4.0,
            "fussy_rhythm_notation": 6.0,
            "retrigger_stutter": 7.0,
            "excessive_ties": 6.0,
            "empty_interior_bar": 10.0,
            "density_cliff": 6.0,
            "ending_stub_bar": 3.0,
            "strum_shatter": 9.0,
            "unreadable_rhythm_clutter": 9.0,
        },
    )
    return score, findings, has_unplayable_clutter


def _audit_video_positions(data: dict[str, Any], manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Fretting-hand positions read from the video (position_check.py) vs. the TAB."""
    from position_check import compare_observations

    if not (manifest.get("media") or {}).get("has_video"):
        return []
    vp = manifest.get("video_positions") or {}
    observations = vp.get("observations") or []
    if not observations:
        return [
            _finding(
                category="playability_idiom",
                code="position_check_pending",
                severity="low",
                measure=None,
                slot=None,
                summary="Video available but TAB hand positions have not been checked against it.",
                suggested_action="Run `tools/position_check.py <bundle> plan`, read the crops, record observations, then `report`.",
                penalty=0.5,
            )
        ]
    out: list[dict[str, Any]] = []
    comparisons = compare_observations(data, observations)
    auto_only = all(o.get("source") == "mediapipe_video_tracker" for o in observations)
    cal = vp.get("calibration") or {}
    if auto_only and not cal.get("used_projective_anchor") and len(comparisons) >= 4:
        signed_diffs = [int(c["index_fret"]) - int(c["tab_index_fret"]) for c in comparisons]
        med_bias = float(statistics.median(signed_diffs))
        if abs(med_bias) >= 2.0:
            out.append(
                _finding(
                    category="playability_idiom",
                    code="video_calibration_bias",
                    severity="medium",
                    measure=None,
                    slot=None,
                    summary=(
                        f"Auto-tracked video frets show a systematic {med_bias:+.1f}-fret offset vs. TAB "
                        "without a 3rd projective anchor (likely neck tilt or wide-angle perspective distortion)."
                    ),
                    suggested_action=(
                        "Inspect frames/neck_calibration.jpg and re-run video_tracker.py with 3-point calibration "
                        "(--nut-xy, --ref-xy, --anchor-xy, --anchor-fret --write-observations --force)."
                    ),
                    penalty=2.0,
                    details={"median_signed_bias": round(med_bias, 2), "compared": len(comparisons)},
                )
            )
    for c in comparisons:
        if c["status"] == "match":
            continue
        major = c["status"] == "major_mismatch"
        bars = sorted({int(m["measure"]) for m in data["measures"] for sl in m.get("slots", []) if abs(float(sl.get("time_sec", -99)) - float(c["time_sec"])) <= 0.4})
        out.append(
            _finding(
                category="playability_idiom",
                code="video_position_mismatch",
                severity="medium",
                measure=bars[0] if bars else None,
                slot=None,
                summary=(
                    f"{c['id']}: video shows the index finger at fret {c['index_fret']} ({c.get('confidence')}), "
                    f"TAB places the hand at fret {c['tab_index_fret']} (bars {bars})."
                ),
                suggested_action="Re-run extract_notes.py (applies video position priors) or set_fret patches for those bars.",
                penalty=2.5 if major else 1.2,
                details={k: c[k] for k in ("id", "index_fret", "tab_index_fret", "fret_diff", "window_sec")},
            )
        )
    return out


def _audit_playability_idiom(
    measures: list[dict[str, Any]],
    analysis: dict[str, Any],
    manifest: dict[str, Any],
    layout: str,
    is_percussion: bool,
    xml_readability: dict[str, Any] | None = None,
    has_unplayable_clutter: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    mus = manifest.get("musical", {})
    max_fret = int(mus.get("max_fret", analysis.get("max_fret", 12)) or 12)
    backend = str(analysis.get("backend") or mus.get("backend") or "auto")
    style = str(analysis.get("style") or mus.get("style") or "auto")

    if is_percussion:
        for m in measures:
            m_num = int(m["measure"])
            for s_idx, sl in enumerate(m.get("slots", []), start=1):
                notes = sl.get("notes", [])
                if len(notes) > 4:
                    findings.append(
                        _finding(
                            category="playability_idiom",
                            code="drum_limb_overflow",
                            severity="high",
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: {len(notes)} simultaneous drum hits (> 4 limbs).",
                            suggested_action=f"Remove weakest simultaneous drum hit in M{m_num:02d} slot {s_idx} via patch_score.py try-patch.",
                            penalty=4.0,
                        )
                    )
                for n in notes:
                    midi = int(n["written_midi"])
                    if midi not in DRUM_MIDI_TO_PART and not n.get("drum_part"):
                        findings.append(
                            _finding(
                                category="playability_idiom",
                                code="unknown_drum_midi",
                                severity="medium",
                                measure=m_num,
                                slot=s_idx,
                                summary=f"M{m_num:02d} slot {s_idx}: unmapped drum MIDI pitch {midi}.",
                                suggested_action="Map pitch into DRUM_KIT_MAP or remove stray trigger.",
                                penalty=2.0,
                            )
                        )
        score = _apply_capped_penalties(findings, caps={"drum_limb_overflow": 10.0, "unknown_drum_midi": 6.0})
        return score, findings

    if layout in FRETTED_LAYOUTS:
        max_poly = 2 if layout == "bass-tab" else (5 if style == "strum" else 6)
        prev_fretted_pos: tuple[int, float] | None = None  # (global_slot_idx, median_fret)
        global_slot = 0

        for m in measures:
            m_num = int(m["measure"])
            seen_pitch_coords: dict[int, tuple[int, int, int, set[int]]] = {}  # midi -> (string, fret, first_slot, slot_strings)
            bar_hopped_pitches: set[int] = set()

            for s_idx, sl in enumerate(m.get("slots", []), start=1):
                global_slot += 1
                notes = sl.get("notes", [])
                if not notes:
                    continue

                slot_strings = {int(n["string"]) for n in notes if n.get("string") is not None}

                if len(notes) > max_poly:
                    findings.append(
                        _finding(
                            category="playability_idiom",
                            code="crowded_chord",
                            severity="medium",
                            measure=m_num,
                            slot=s_idx,
                            summary=(
                                f"M{m_num:02d} slot {s_idx}: {len(notes)} simultaneous notes "
                                f"(exceeds {max_poly}-note cap; build_score silently drops extras)."
                            ),
                            suggested_action=(
                                f"Prune weakest bleed note(s) in M{m_num:02d} slot {s_idx} via patch_score.py try-patch "
                                "so the intended voicing is explicit."
                            ),
                            penalty=1.8,
                            details={"note_count": len(notes), "cap": max_poly},
                        )
                    )

                coords: list[tuple[int, int]] = []
                fretted_vals: list[int] = []
                for n in notes:
                    st = n.get("string")
                    fr = n.get("fret")
                    midi = int(n["written_midi"])
                    if st is None or fr is None:
                        continue
                    st_i, fr_i = int(st), int(fr)
                    coords.append((st_i, fr_i))
                    if fr_i > 0:
                        fretted_vals.append(fr_i)
                    if fr_i > max_fret or fr_i < 0:
                        findings.append(
                            _finding(
                                category="playability_idiom",
                                code="out_of_range_fret",
                                severity="medium",
                                measure=m_num,
                                slot=s_idx,
                                summary=f"M{m_num:02d} slot {s_idx}: fret {fr_i} on string {st_i} exceeds max_fret={max_fret}.",
                                suggested_action=f"Refret {midi_to_name(midi)} in M{m_num:02d} slot {s_idx} via set_fret.",
                                penalty=2.0,
                            )
                        )

                    # Same-pitch string hopping within the same bar (ignore hops forced by a simultaneous chord on that string)
                    if midi in seen_pitch_coords:
                        prev_s, prev_f, prev_slot, prev_strings = seen_pitch_coords[midi]
                        if (prev_s, prev_f) != (st_i, fr_i) and midi not in bar_hopped_pitches:
                            forced_by_chord = (prev_s in slot_strings) or (st_i in prev_strings)
                            fret_diff = abs(fr_i - prev_f)
                            if not (forced_by_chord and fret_diff <= 3):
                                bar_hopped_pitches.add(midi)
                                findings.append(
                                    _finding(
                                        category="playability_idiom",
                                        code="string_hop",
                                        severity="medium",
                                        measure=m_num,
                                        slot=s_idx,
                                        summary=(
                                            f"M{m_num:02d} slot {s_idx}: {midi_to_name(midi)} jumps from "
                                            f"({prev_s}:{prev_f}) at slot {prev_slot} to ({st_i}:{fr_i})."
                                        ),
                                        suggested_action=(
                                            f"Unify fingering for {midi_to_name(midi)} in M{m_num:02d} using "
                                            "patch_score.py add/try-patch with set_fret (audio-neutral)."
                                        ),
                                        penalty=1.3,
                                        details={"pitch": midi_to_name(midi), "from": [prev_s, prev_f], "to": [st_i, fr_i]},
                                    )
                                )
                    else:
                        seen_pitch_coords[midi] = (st_i, fr_i, s_idx, slot_strings)

                # Duplicate strings & wide chord finger spans
                strings = [s for s, _ in coords]
                if len(strings) != len(set(strings)):
                    findings.append(
                        _finding(
                            category="playability_idiom",
                            code="duplicate_string_chord",
                            severity="high",
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: multiple simultaneous notes assigned to the same string ({coords}).",
                            suggested_action=f"Reassign one note to an adjacent string in M{m_num:02d} slot {s_idx} via set_fret.",
                            penalty=4.5,
                        )
                    )
                if len(fretted_vals) >= 2:
                    span = max(fretted_vals) - min(fretted_vals)
                    if span >= 5:
                        sev = "high" if span > 5 else "medium"
                        pen = 4.0 if sev == "high" else 1.8
                        findings.append(
                            _finding(
                                category="playability_idiom",
                                code="wide_fret_span",
                                severity=sev,
                                measure=m_num,
                                slot=s_idx,
                                summary=f"M{m_num:02d} slot {s_idx}: chord requires a {span}-fret finger stretch ({min(fretted_vals)}..{max(fretted_vals)}).",
                                suggested_action=f"Check alternate string/fret voicings in M{m_num:02d} slot {s_idx} via set_fret.",
                                penalty=pen,
                                details={"span": span, "frets": fretted_vals},
                            )
                        )

                # Fret position whiplash between nearby active slots
                if fretted_vals:
                    cur_centroid = float(statistics.median(fretted_vals))
                    if prev_fretted_pos is not None:
                        prev_slot_g, prev_centroid = prev_fretted_pos
                        gap = global_slot - prev_slot_g
                        jump = abs(cur_centroid - prev_centroid)
                        if gap <= 2 and jump >= 5.5:
                            sev = "high" if jump >= 7.5 else "medium"
                            pen = 3.0 if sev == "high" else 1.4
                            findings.append(
                                _finding(
                                    category="playability_idiom",
                                    code="fret_whiplash",
                                    severity=sev,
                                    measure=m_num,
                                    slot=s_idx,
                                    summary=(
                                        f"M{m_num:02d} slot {s_idx}: abrupt hand-position jump "
                                        f"(fret ~{prev_centroid:.1f} -> ~{cur_centroid:.1f} in {gap} slot(s))."
                                    ),
                                    suggested_action=f"Check video frames or unify position in M{m_num:02d} slot {s_idx} via set_fret.",
                                    penalty=pen,
                                    details={"prev_fret": prev_centroid, "curr_fret": cur_centroid, "slot_gap": gap},
                                )
                            )
                    prev_fretted_pos = (global_slot, cur_centroid)

        if xml_readability and int(xml_readability.get("missing_tab_frets", 0)) > 0:
            missing_n = int(xml_readability["missing_tab_frets"])
            findings.append(
                _finding(
                    category="playability_idiom",
                    code="missing_tab_fret",
                    severity="high",
                    measure=None,
                    slot=None,
                    summary=f"{missing_n} TAB note(s) lack explicit <string>/<fret> tags (MuseScore may auto-assign unplayable high frets).",
                    suggested_action="Ensure every guitar note has assigned string/fret coordinates before building MusicXML.",
                    penalty=5.0,
                    details={"missing_tab_frets": missing_n},
                )
            )

        if has_unplayable_clutter:
            findings.append(
                _finding(
                    category="playability_idiom",
                    code="sight_reading_unplayable",
                    severity="high",
                    measure=None,
                    slot=None,
                    summary="Score is not realistically playable to sight-read due to systemic 16th-note strum-shatter and dual-voice rest/tie clutter.",
                    suggested_action="Rebuild with `tools/build_score.py <bundle> --style strum` for playable 8th-note single-voice chords and chord symbols.",
                    penalty=10.0,
                )
            )

        findings.extend(_audit_video_positions({"measures": measures}, manifest))

        score = _apply_capped_penalties(
            findings,
            caps={
                "position_check_pending": 0.5,
                "video_position_mismatch": 6.0,
                "crowded_chord": 5.0,
                "out_of_range_fret": 5.0,
                "string_hop": 6.0,
                "duplicate_string_chord": 8.0,
                "wide_fret_span": 7.0,
                "fret_whiplash": 6.0,
                "missing_tab_fret": 5.0,
                "sight_reading_unplayable": 10.0,
            },
        )
        return score, findings

    if layout == "piano-grand-staff":
        for m in measures:
            m_num = int(m["measure"])
            for s_idx, sl in enumerate(m.get("slots", []), start=1):
                notes = sl.get("notes", [])
                rh = sorted(int(n["written_midi"]) for n in notes if int(n["written_midi"]) >= 60)
                lh = sorted(int(n["written_midi"]) for n in notes if int(n["written_midi"]) < 60)
                for hand_lbl, hand in (("RH", rh), ("LH", lh)):
                    if len(hand) >= 2 and (hand[-1] - hand[0]) > 14:
                        span = hand[-1] - hand[0]
                        sev = "high" if span > 16 else "medium"
                        pen = 4.0 if sev == "high" else 2.0
                        findings.append(
                            _finding(
                                category="playability_idiom",
                                code="wide_hand_span",
                                severity=sev,
                                measure=m_num,
                                slot=s_idx,
                                summary=f"M{m_num:02d} slot {s_idx}: {hand_lbl} spans {span} semitones ({midi_to_name(hand[0])}..{midi_to_name(hand[-1])}).",
                                suggested_action=f"Check hand split or remove spurious octave bleed in M{m_num:02d} slot {s_idx}.",
                                penalty=pen,
                            )
                        )
                    if len(hand) > 5:
                        findings.append(
                            _finding(
                                category="playability_idiom",
                                code="excessive_polyphony",
                                severity="medium",
                                measure=m_num,
                                slot=s_idx,
                                summary=f"M{m_num:02d} slot {s_idx}: {hand_lbl} has {len(hand)} simultaneous notes (> 5 fingers).",
                                suggested_action=f"Prune weakest bleed note(s) in M{m_num:02d} slot {s_idx} via patch_score.py try-patch.",
                                penalty=2.0,
                            )
                        )
        score = _apply_capped_penalties(findings, caps={"wide_hand_span": 8.0, "excessive_polyphony": 6.0})
        return score, findings

    # Monophonic layouts (lead-sheet / bass-staff)
    if layout in MONOPHONIC_LAYOUTS or backend == "monophonic":
        prev_midi: int | None = None
        for m in measures:
            m_num = int(m["measure"])
            for s_idx, sl in enumerate(m.get("slots", []), start=1):
                notes = sorted(sl.get("notes", []), key=lambda n: int(n["written_midi"]))
                if not notes:
                    continue
                if len(notes) > 1:
                    findings.append(
                        _finding(
                            category="playability_idiom",
                            code="monophonic_polyphony",
                            severity="medium",
                            measure=m_num,
                            slot=s_idx,
                            summary=f"M{m_num:02d} slot {s_idx}: {len(notes)} simultaneous notes in a single-voice layout (lower notes dropped by builder).",
                            suggested_action=f"Keep only the true melody note in M{m_num:02d} slot {s_idx} via patch_score.py try-patch.",
                            penalty=1.8,
                        )
                    )
                cur_midi = int(notes[-1]["written_midi"])
                if prev_midi is not None and abs(cur_midi - prev_midi) >= 16:
                    findings.append(
                        _finding(
                            category="playability_idiom",
                            code="extreme_register_leap",
                            severity="medium",
                            measure=m_num,
                            slot=s_idx,
                            summary=(
                                f"M{m_num:02d} slot {s_idx}: large {abs(cur_midi - prev_midi)}-semitone leap "
                                f"({midi_to_name(prev_midi)} -> {midi_to_name(cur_midi)})."
                            ),
                            suggested_action=f"Verify octave continuity in M{m_num:02d} slot {s_idx}.",
                            penalty=1.8,
                        )
                    )
                prev_midi = cur_midi

        score = _apply_capped_penalties(findings, caps={"monophonic_polyphony": 7.0, "extreme_register_leap": 7.0})
        return score, findings

    return 20.0, findings


def _audit_structural_consistency(
    patched_data: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    findings: list[dict[str, Any]] = []
    measures = patched_data.get("measures", [])
    sections = manifest.get("musical", {}).get("sections") or {}

    # Coverage: a score that silently drops most of the recording (e.g. an over-eager "take" trim on a
    # continuous performance) can look clean bar-by-bar while being the wrong deliverable.
    source_dur = float((manifest.get("media") or {}).get("duration_sec") or 0.0)
    trim = ((manifest.get("stages") or {}).get("extract_audio") or {}).get("params") or {}
    t_start = float(trim.get("start") or 0.0)
    t_end = float(trim.get("end") or 0.0) or source_dur
    if source_dur >= 8.0 and (t_start > 0.0 or t_end < source_dur):
        coverage = max(0.0, min(t_end, source_dur) - t_start) / source_dur
        if coverage < 0.75:
            sev = "high" if coverage < 0.5 else "medium"
            findings.append(
                _finding(
                    category="structural_consistency",
                    code="partial_source_coverage",
                    severity=sev,
                    measure=None,
                    slot=None,
                    summary=(
                        f"Only {coverage:.0%} of the {source_dur:.1f}s source is transcribed "
                        f"(audio trimmed to {t_start:.2f}s..{t_end:.2f}s)."
                    ),
                    suggested_action=(
                        "Confirm with the user that the dropped material is a false start/duplicate take; otherwise "
                        "re-run extract_audio.py without --start/--end (a quiet bar is not a take break)."
                    ),
                    penalty=8.0 if sev == "high" else 4.0,
                    details={"coverage": round(coverage, 3), "trim_start": t_start, "trim_end": t_end},
                )
            )

    if len(measures) >= 16 and not sections:
        findings.append(
            _finding(
                category="structural_consistency",
                code="missing_sections_metadata",
                severity="low",
                measure=None,
                slot=None,
                summary=f"Score has {len(measures)} bars but no rehearsal section marks in manifest.json.",
                suggested_action="Add rehearsal marks via build_score.py --sections (e.g. '1:A,9:B,17:A\\'').",
                penalty=1.0,
            )
        )

    sec_diffs = diff_sections(patched_data, sections=sections or None)
    for d in sec_diffs:
        diverged_bars: list[int] = []
        for b in d.get("bar_diffs", []):
            bar_a = int(b["bar_a"])
            bar_b = int(b["bar_b"])
            if b.get("shift_hint"):
                findings.append(
                    _finding(
                        category="structural_consistency",
                        code="section_slot_shift",
                        severity="high",
                        measure=bar_b,
                        slot=None,
                        summary=f"M{bar_b:02d} vs M{bar_a:02d} ({d['section_a']} vs {d['section_b']}): {b['shift_hint']}.",
                        suggested_action=f"Inspect M{bar_b:02d} alignment via inspect_measures.py --measures {bar_b}; shift or copy motif if drifted.",
                        penalty=5.0,
                        details={"bar_a": bar_a, "bar_b": bar_b},
                    )
                )
            diff_n = len(b.get("only_in_a") or []) + len(b.get("only_in_b") or [])
            if diff_n >= 4:
                diverged_bars.append(bar_b)
                findings.append(
                    _finding(
                        category="structural_consistency",
                        code="section_divergence",
                        severity="medium",
                        measure=bar_b,
                        slot=None,
                        summary=(
                            f"M{bar_b:02d} diverges heavily from parallel M{bar_a:02d} "
                            f"(only M{bar_a:02d}: {b['only_in_a']}; only M{bar_b:02d}: {b['only_in_b']})."
                        ),
                        suggested_action=f"Compare M{bar_a:02d} and M{bar_b:02d} audio; patch missing bass/melody notes if unintended.",
                        penalty=1.8,
                        details={"bar_a": bar_a, "bar_b": bar_b, "only_in_a": b["only_in_a"], "only_in_b": b["only_in_b"]},
                    )
                )
        if len(diverged_bars) >= 3:
            findings.append(
                _finding(
                    category="structural_consistency",
                    code="section_collapse",
                    severity="high",
                    measure=diverged_bars[0],
                    slot=None,
                    summary=(
                        f"{len(diverged_bars)} bars in {d['section_b']} ({diverged_bars}) diverge heavily from "
                        f"{d['section_a']} — likely systemic tempo/grid drift or misaligned section boundary."
                    ),
                    suggested_action="Check tempo, pickup slots, and elastic grid alignment or re-extract a clean single take.",
                    penalty=5.0,
                    details={"diverged_bars": diverged_bars, "section_a": d["section_a"], "section_b": d["section_b"]},
                )
            )

    score = _apply_capped_penalties(
        findings,
        caps={
            "missing_sections_metadata": 1.0,
            "partial_source_coverage": 8.0,
            "section_slot_shift": 10.0,
            "section_divergence": 8.0,
            "section_collapse": 6.0,
        },
    )
    return score, findings


def _audit_audio_fidelity(
    verification_report: dict[str, Any] | None,
) -> tuple[float, list[dict[str, Any]], bool]:
    """Score alignment against verification_report.json. Returns (score, findings, has_hard_failure)."""
    findings: list[dict[str, Any]] = []
    if not verification_report:
        findings.append(
            _finding(
                category="audio_fidelity",
                code="verification_missing",
                severity="high",
                measure=None,
                slot=None,
                summary="renders/verification_report.json not found; audio-score fidelity is unverified.",
                suggested_action="Run tools/render_verify.py and tools/verify_score.py before applying rubric patches.",
                penalty=6.0,
            )
        )
        return 0.0, findings, True

    has_hard_failure = False
    xml_rep = verification_report.get("musicxml", {})
    midi_rep = verification_report.get("midi_alignment", {})
    audio_rep = verification_report.get("audio_roundtrip", {})

    if xml_rep.get("status") == "fail":
        has_hard_failure = True
        findings.append(
            _finding(
                category="audio_fidelity",
                code="musicxml_fail",
                severity="high",
                measure=None,
                slot=None,
                summary=f"MusicXML structural audit FAILED: {xml_rep.get('errors', [])[:2]}",
                suggested_action="Fix structural MusicXML errors reported by verify_score.py immediately.",
                penalty=10.0,
            )
        )
    elif xml_rep.get("status") == "warn":
        findings.append(
            _finding(
                category="audio_fidelity",
                code="musicxml_warn",
                severity="medium",
                measure=None,
                slot=None,
                summary=f"MusicXML structural audit warnings: {xml_rep.get('warnings', [])[:2]}",
                suggested_action="Review MusicXML warnings in verification_report.json.",
                penalty=2.0,
            )
        )

    if midi_rep.get("status") == "fail":
        has_hard_failure = True
        findings.append(
            _finding(
                category="audio_fidelity",
                code="midi_fail",
                severity="high",
                measure=None,
                slot=None,
                summary=f"MIDI alignment audit FAILED: {midi_rep.get('errors', [])[:2]}",
                suggested_action="Check capo/octave transposition and meter multiplier.",
                penalty=8.0,
            )
        )
    elif midi_rep.get("status") == "warn":
        findings.append(
            _finding(
                category="audio_fidelity",
                code="midi_warn",
                severity="medium",
                measure=None,
                slot=None,
                summary=f"MIDI alignment warnings: {midi_rep.get('warnings', [])[:2]}",
                suggested_action="Check pitch/duration drift in verification_report.json.",
                penalty=2.0,
            )
        )

    summ = audio_rep.get("summary", {})
    if not audio_rep.get("measures") or "mean_pitch_exact_similarity" not in summ:
        findings.append(
            _finding(
                category="audio_fidelity",
                code="audio_evidence_missing",
                severity="high",
                measure=None,
                slot=None,
                summary="The current score has no usable source-to-render audio comparison.",
                suggested_action="Render WAV and verify against the extraction source.",
                penalty=20.0,
            )
        )
        return 0.0, findings, True
    mean_pe = summ.get("mean_pitch_exact_similarity")
    if mean_pe is not None:
        pe_val = float(mean_pe)
        if pe_val < 0.75:
            pen = min(8.0, (0.75 - pe_val) * 25.0)
            sev = "high" if pe_val < 0.60 else "medium"
            findings.append(
                _finding(
                    category="audio_fidelity",
                    code="low_global_pitch_exact",
                    severity=sev,
                    measure=None,
                    slot=None,
                    summary=f"Mean pitch-exact CQT similarity is {pe_val:.3f} (target >= 0.75).",
                    suggested_action="Run inspect_measures.py --flagged and patch worst bars via try-patch.",
                    penalty=pen,
                )
            )

    mean_onset = summ.get("mean_onset_similarity")
    if mean_onset is not None:
        onset_val = float(mean_onset)
        if onset_val < policy.MIN_ONSET_SIMILARITY and policy.onset_gap_is_timbre(verification_report):
            fit = verification_report.get("grid_fit") or {}
            findings.append(
                _finding(
                    category="audio_fidelity",
                    code="onset_timbre_mismatch",
                    severity="low",
                    measure=None,
                    slot=None,
                    summary=(
                        f"Rendered onsets match the original weakly (mean_onset={onset_val:.3f}), but "
                        f"{float(fit['on_grid_fraction']):.0%} of detected onsets sit on their grid slots and the "
                        "notes match: the gap is attack timbre (SoundFont vs. source), not timing."
                    ),
                    suggested_action="No re-extraction needed; confirm the groove in the opening A/B audition.",
                    penalty=1.0,
                    details={"mean_onset_similarity": onset_val, "grid_fit": fit},
                )
            )
        elif onset_val < policy.MIN_ONSET_SIMILARITY:
            sev = "high" if onset_val < 0.40 else "medium"
            pen = 5.0 if sev == "high" else 3.0
            findings.append(
                _finding(
                    category="audio_fidelity",
                    code="low_onset_alignment",
                    severity=sev,
                    measure=None,
                    slot=None,
                    summary=f"Low rhythmic onset alignment (mean_onset={onset_val:.3f} < 0.50): groove or grid is out of phase.",
                    suggested_action="Audit tempo, meter, pickup slots, or elastic grid tracking; audition opening_ab.mp3.",
                    penalty=pen,
                    details={"mean_onset_similarity": onset_val},
                )
            )

    dtw_gap = summ.get("dtw_vs_linear_gap")
    if dtw_gap is not None and float(dtw_gap) > policy.MAX_DTW_LINEAR_GAP:
        gap_val = float(dtw_gap)
        sev = "high" if gap_val > 0.20 else "medium"
        pen = 5.0 if sev == "high" else 3.0
        findings.append(
            _finding(
                category="audio_fidelity",
                code="tempo_drift_masked_by_dtw",
                severity=sev,
                measure=None,
                slot=None,
                summary=(
                    f"DTW stretched away large timing drift (DTW-vs-linear pitch gap {gap_val:+.3f}): "
                    "tempo mismatch or interior pause/restart likely."
                ),
                suggested_action="Check extract_notes.py pause_gaps/tempo warnings and re-extract with elastic grid or single-take trim.",
                penalty=pen,
                details={"dtw_vs_linear_gap": gap_val},
            )
        )

    warped_ms = summ.get("warped_measures") or []
    if len(warped_ms) >= 2:
        sev = "high" if len(warped_ms) >= 4 else "medium"
        pen = 4.0 if sev == "high" else 2.0
        findings.append(
            _finding(
                category="audio_fidelity",
                code="dtw_bar_warp",
                severity=sev,
                measure=int(warped_ms[0]),
                slot=None,
                summary=f"{len(warped_ms)} interior bar(s) needed heavy DTW warping (outside 0.78x..1.25x): {warped_ms}.",
                suggested_action="Tempo or barlines drifted across the clip; check take boundaries and elastic grid.",
                penalty=pen,
                details={"warped_measures": warped_ms},
            )
        )

    rows_by_m = {int(r["measure"]): r for r in audio_rep.get("measures", []) if "measure" in r}
    for m_num in summ.get("flagged_measures", []):
        row = rows_by_m.get(int(m_num), {})
        pe = float(row.get("pitch_exact_similarity", 0.0))
        hyps = row.get("residual_hypotheses") or []
        hint = ""
        if hyps:
            top = hyps[0]
            kind = "MISSING" if top.get("kind") == "missing_pitch" else "EXTRA"
            hint = f" (top residual: beat {top.get('beat')} {kind} {top.get('written_name')})"
        sev = "high" if pe < 0.55 else "medium"
        findings.append(
            _finding(
                category="audio_fidelity",
                code="audio_flagged_bar",
                severity=sev,
                measure=int(m_num),
                slot=None,
                summary=f"M{int(m_num):02d}: audio roundtrip flagged (pitch_exact={pe:.3f}){hint}.",
                suggested_action=f"Run inspect_measures.py --measures {int(m_num)} and test fix with patch_score.py try-patch.",
                penalty=2.5 if sev == "high" else 1.5,
            )
        )

    # Surface up to 3 strongest unresolved audio residuals even on non-flagged bars
    flagged_set = {int(m) for m in summ.get("flagged_measures", [])}
    strong_res = [
        h for h in (summ.get("top_residual_hypotheses") or [])
        if abs(float(h.get("residual", 0.0))) >= 0.42 and int(h.get("measure", 0)) not in flagged_set
    ]
    for h in strong_res[:3]:
        m_num = int(h["measure"])
        kind = "MISSING" if h.get("kind") == "missing_pitch" else "EXTRA"
        findings.append(
            _finding(
                category="audio_fidelity",
                code="strong_pitch_residual",
                severity="low",
                measure=m_num,
                slot=None,
                summary=(
                    f"M{m_num:02d} beat {h.get('beat')}: strong CQT residual suggests "
                    f"{kind} {h.get('written_name')} ({float(h['residual']):+.2f})."
                ),
                suggested_action=f"Optionally audition M{m_num:02d} via inspect_measures.py --measures {m_num} and test via try-patch.",
                penalty=0.5,
            )
        )

    score = _apply_capped_penalties(
        findings,
        caps={
            "musicxml_fail": 10.0,
            "musicxml_warn": 3.0,
            "midi_fail": 8.0,
            "midi_warn": 3.0,
            "low_global_pitch_exact": 8.0,
            "low_onset_alignment": 5.0,
            "tempo_drift_masked_by_dtw": 5.0,
            "dtw_bar_warp": 4.0,
            "audio_flagged_bar": 6.0,
            "strong_pitch_residual": 1.5,
        },
    )
    return score, findings, has_hard_failure


UPSTREAM_BLOCKER_CODES = {
    "partial_source_coverage",
    "grid_too_coarse",
    "verification_missing",
    "audio_evidence_missing",
    "low_onset_alignment",
    "tempo_drift_masked_by_dtw",
    "unconfirmed_meter_mismatch",
    "ambiguous_meter",
    "unconfirmed_tuning_mismatch",
}


def _upstream_blockers(findings: list[dict[str, Any]]) -> list[str]:
    """Findings that block release before bar-level polishing."""
    return [str(f["code"]) for f in findings if f.get("code") in UPSTREAM_BLOCKER_CODES]


def _blocker_details(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Code -> suggested value (e.g. meter/tuning) for templated remediation commands."""
    out: dict[str, Any] = {}
    for f in findings:
        det = f.get("details") or {}
        if f.get("code") in UPSTREAM_BLOCKER_CODES and ("suggested" in det or "configured" in det):
            out.setdefault(str(f["code"]), {k: det[k] for k in ("suggested", "configured") if k in det})
    return out



def _same_pulse_family(a: str, b: str) -> bool:
    """True when two meters share a beat and differ only in bar length (2/4~4/4~2/2, 6/8~12/8)."""
    def parse(m: str) -> tuple[int, int] | None:
        try:
            n, d = (int(x) for x in m.split("/"))
            return n, d
        except (ValueError, AttributeError):
            return None

    pa, pb = parse(a), parse(b)
    if not pa or not pb:
        return False
    duple = {(2, 4), (4, 4), (2, 2), (4, 2)}
    compound = {(6, 8), (12, 8)}
    return (pa in duple and pb in duple) or (pa in compound and pb in compound)


def _is_compound(meter: str | None) -> bool:
    try:
        n, d = (int(x) for x in str(meter).split("/"))
    except ValueError:
        return False
    return d == 8 and n % 3 == 0


WEAK_METER_MARGIN = 0.08


def _weak_meter_support(votes: list[tuple[str, str]], margin: float | None, division: str | None) -> bool:
    """True when the only support for an unconfirmed meter is a near-tie bar-periodicity vote (or nothing)."""
    if division:
        return False
    if any(src != "harmonic/accent periodicity" for _, src in votes):
        return False
    return margin is None or margin < WEAK_METER_MARGIN


def _audit_unconfirmed_facts(analysis: dict[str, Any], manifest: dict[str, Any], layout: str) -> list[dict[str, Any]]:
    """Block when a defaulted/unknown intake fact is contradicted by decisive audio evidence.

    User-confirmed facts and agent overrides only produce extraction warnings (never a block), so the
    agent always has an exit: re-extract with the suggested value, or pass the current value explicitly
    (`th extract <bundle> --meter 4/4`) to record an `agent_override`.
    """
    findings: list[dict[str, Any]] = []
    prov = manifest.get("provenance") or {}
    mus = manifest.get("musical") or {}

    meter = str(analysis.get("meter") or mus.get("meter") or "")
    if meter and prov.get("meter", policy.DEFAULT) in policy.UNCONFIRMED_PROVENANCE:
        # Collect every source, including ones that agree with the configured meter: dropping agreeing
        # evidence let a lone dissenting vote look unanimous.
        cands = analysis.get("meter_candidates") or []
        top = str(cands[0]["meter"]) if cands and cands[0].get("meter") else None
        margin = None
        if top and len(cands) >= 2:
            margin = float(cands[0].get("score", 0)) - float(cands[1].get("score", 0))
        pulse = str((analysis.get("pulse_meter_suggestion") or {}).get("meter") or "") or None
        bd = analysis.get("beat_division") or {}
        division = bd.get("division") if bd.get("division") in ("ternary", "binary") else None
        division_meter = str(bd["meter"]) if division == "ternary" and bd.get("meter") else None
        if division == "ternary":
            # Harmonic/accent candidates only model simple meters (3/4, 4/4) on a quarter-note beat, and the
            # beat tracker's subdivision call depends on the level it locked onto (one beat per bar in fast
            # jigs): a confident groups-of-three tatum supersedes both.
            top, margin = None, None
            if pulse and not _is_compound(pulse):
                pulse = None
        elif division == "binary" and pulse and _is_compound(pulse):
            pulse = None
        if pulse and (_same_pulse_family(pulse, division_meter or top or meter) or pulse == division_meter):
            # A beat tracker can't tell 2/4 from 4/4 (it often locks onto half time); bar-level
            # harmonic/accent periodicity decides the bar length.
            pulse = None
        votes: list[tuple[str, str]] = []
        if division_meter:
            votes.append((division_meter, "groups-of-three running notes"))
        elif division == "binary" and _is_compound(meter):
            votes.append((top or "4/4", "groups-of-two running notes"))
        if pulse:
            votes.append((pulse, "beat pulse"))
        if top:
            votes.append((top, "harmonic/accent periodicity"))
        if division_meter and _same_pulse_family(division_meter, meter):
            votes = [(meter if v == division_meter else v, src) for v, src in votes]
        suggestions = {v for v, _ in votes}
        dissent = [(v, src) for v, src in votes if v != meter]
        # Nobody stated this meter, so a default must not win a near tie: any disagreement forces a decision.
        if dissent and len(suggestions) == 1:
            votes = dissent
            suggested = next(iter(suggestions))
            strength = "weakly " if (margin is not None and margin < 0.08 and len(votes) == 1) else ""
            findings.append(
                _finding(
                    "structural_consistency",
                    "unconfirmed_meter_mismatch",
                    "high",
                    None,
                    None,
                    f"Meter {meter} was never confirmed ({prov.get('meter', policy.DEFAULT)}) and "
                    f"{' + '.join(src for _, src in votes)} {strength}favor {suggested}.",
                    f"Re-extract with `--meter {suggested}`, or pass `--meter {meter}` explicitly if you have "
                    "checked and the evidence is wrong.",
                    6.0,
                    details={"configured": meter, "suggested": suggested, "evidence": [s for _, s in votes]},
                )
            )
        elif not dissent and (cands or bd) and _weak_meter_support(votes, margin, division):
            # Nothing stated this meter and nothing measured it confidently either (e.g. a tempo-drifting
            # slip jig): writing it down would be a guess, so the user decides.
            alt = str(cands[1]["meter"]) if len(cands) >= 2 and cands[1].get("meter") else None
            options = sorted({meter, *(o for o in (alt, "6/8", "9/8") if o)})
            findings.append(
                _finding(
                    "structural_consistency",
                    "ambiguous_meter",
                    "high",
                    None,
                    None,
                    f"Meter {meter} was never confirmed and the audio evidence for it is weak "
                    f"(bar-periodicity margin {margin if margin is not None else 'n/a'}, beat division "
                    f"{bd.get('division') or 'unmeasured'}).",
                    "Ask the user for the meter (or the tune type: reel, jig, slip jig, waltz...), or audition the "
                    "opening and pass `--meter` explicitly.",
                    2.0,
                    details={"configured": meter, "candidates": options},
                )
            )
        elif len(suggestions) > 1:
            findings.append(
                _finding(
                    "structural_consistency",
                    "ambiguous_meter",
                    "high",
                    None,
                    None,
                    f"Meter {meter} was never confirmed and the evidence disagrees ({', '.join(sorted(suggestions))}).",
                    "Ask the user for the meter, or audition the opening and pass `--meter` explicitly.",
                    2.0,
                    details={"configured": meter, "candidates": sorted(suggestions)},
                )
            )

    col = analysis.get("grid_onset_collisions") or {}
    if (
        analysis.get("backend") == "monophonic"
        and int(analysis.get("subdivision") or 8) < 16
        and float(col.get("fraction") or 0.0) >= policy.MAX_GRID_ONSET_COLLISIONS
    ):
        findings.append(
            _finding(
                "rhythm_cleanliness",
                "grid_too_coarse",
                "high",
                None,
                None,
                f"{col['collided']}/{col['onsets']} melody onsets ({col['fraction']:.0%}) share a grid slot with the "
                "previous note, so they are merged or dropped: the grid runs a metrical level too slow for the melody.",
                "Re-extract with `--subdivision 16` (or lock the faster tempo with `--override-eighth-sec`).",
                6.0,
                details=dict(col),
            )
        )

    tuning = str(analysis.get("tuning") or mus.get("tuning") or "")
    if (
        tuning
        and layout in FRETTED_LAYOUTS
        and prov.get("tuning", policy.DEFAULT) in policy.UNCONFIRMED_PROVENANCE
    ):
        tc = analysis.get("tuning_candidates") or []
        cur = next((t for t in tc if t.get("tuning") == tuning), None)
        ambiguous = [t["tuning"] for t in tc if t.get("ambiguous_with_best")]
        if (
            len(tc) >= 2
            and cur is not None
            and tc[0].get("tuning") != tuning
            and float(cur.get("score", 0)) - float(tc[0].get("score", 0)) >= 0.25
            and len(ambiguous) < 2
        ):
            suggested = str(tc[0]["tuning"])
            findings.append(
                _finding(
                    "playability_idiom",
                    "unconfirmed_tuning_mismatch",
                    "high",
                    None,
                    None,
                    f"Tuning {tuning} was never confirmed ({prov.get('tuning', policy.DEFAULT)}) and {suggested} "
                    "plays these notes much more naturally.",
                    f"Check the video or ask the player, then re-extract with `--tuning {suggested}` (or pass "
                    f"`--tuning {tuning}` explicitly to keep it).",
                    6.0,
                    details={"configured": tuning, "suggested": suggested},
                )
            )
    return findings


def review_score_data(
    patched_data: dict[str, Any],
    manifest: dict[str, Any],
    xml_path: Path | None = None,
    verification_report: dict[str, Any] | None = None,
    ship_threshold: float = DEFAULT_SHIP_THRESHOLD,
    max_passes: int = DEFAULT_MAX_PASSES,
    min_gain: float = DEFAULT_MIN_GAIN,
    top_k: int = DEFAULT_TOP_ACTIONS,
    refinement_passes_used: int = 0,
    delta_from_previous: float | None = None,
) -> dict[str, Any]:
    """Run all 5 rubric dimensions over patched score data and return the structured review report."""
    analysis = patched_data.get("analysis", {})
    measures = patched_data.get("measures", [])
    mus = manifest.get("musical", {})
    layout = str(mus.get("layout") or analysis.get("layout") or "guitar-linked-tab")
    is_percussion = (layout == "drum-kit") or (str(analysis.get("backend") or mus.get("backend")) in ("percussion", "adtof"))

    bar_scores, extra_by_measure = _extract_verification_maps(verification_report)
    xml_readability = _inspect_xml_readability(xml_path)
    xml_ties = dict(xml_readability["ties_by_measure"])

    s_pitch, f_pitch = _audit_pitch_sanity(
        measures, analysis, manifest, layout, is_percussion, bar_scores, extra_by_measure
    )
    s_rhythm, f_rhythm, has_unplayable_clutter = _audit_rhythm_cleanliness(
        measures, is_percussion, xml_ties, analysis=analysis, xml_readability=xml_readability, layout=layout
    )
    s_play, f_play = _audit_playability_idiom(
        measures,
        analysis,
        manifest,
        layout,
        is_percussion,
        xml_readability=xml_readability,
        has_unplayable_clutter=has_unplayable_clutter,
    )
    s_struct, f_struct = _audit_structural_consistency(patched_data, manifest)
    s_audio, f_audio, has_hard_failure = _audit_audio_fidelity(verification_report)

    dimensions = {
        "pitch_sanity": {"score": s_pitch, "max": 20.0, "findings_count": len(f_pitch)},
        "rhythm_cleanliness": {"score": s_rhythm, "max": 20.0, "findings_count": len(f_rhythm)},
        "playability_idiom": {"score": s_play, "max": 20.0, "findings_count": len(f_play)},
        "structural_consistency": {"score": s_struct, "max": 20.0, "findings_count": len(f_struct)},
        "audio_fidelity": {"score": s_audio, "max": 20.0, "findings_count": len(f_audio)},
    }
    total_score = round(s_pitch + s_rhythm + s_play + s_struct + s_audio, 1)

    all_findings = f_pitch + f_rhythm + f_play + f_struct + f_audio + _audit_unconfirmed_facts(analysis, manifest, layout)
    all_findings.sort(
        key=lambda f: (
            SEVERITY_ORDER.get(str(f["severity"]), 3),
            -float(f["penalty"]),
            f["measure"] if f["measure"] is not None else 9999,
            f["slot"] if f["slot"] is not None else 9999,
        )
    )

    high_count = sum(1 for f in all_findings if f["severity"] == "high")
    medium_count = sum(1 for f in all_findings if f["severity"] == "medium")
    low_count = sum(1 for f in all_findings if f["severity"] == "low")

    # Select top actionable items (high & medium first; cap per bar to avoid cluttering one bar)
    actionable = [f for f in all_findings if f["severity"] in ("high", "medium")]
    top_actions: list[dict[str, Any]] = []
    seen_bar_code: set[tuple[int | None, str]] = set()
    for f in actionable:
        key = (f["measure"], str(f["code"]))
        if key in seen_bar_code:
            continue
        seen_bar_code.add(key)
        top_actions.append(f)
        if len(top_actions) >= top_k:
            break

    stop_gate = evaluate_stop_gate(
        total_score=total_score,
        high_count=high_count,
        medium_count=medium_count,
        has_hard_failure=has_hard_failure,
        refinement_passes_used=refinement_passes_used,
        max_passes=max_passes,
        delta_from_previous=delta_from_previous,
        ship_threshold=ship_threshold,
        min_gain=min_gain,
        has_unplayable_clutter=has_unplayable_clutter,
        upstream_blockers=_upstream_blockers(all_findings),
    )

    return {
        "rubric_version": 1,
        "layout": layout,
        "total_score": total_score,
        "max_score": 100.0,
        "delta_from_previous": round(delta_from_previous, 1) if delta_from_previous is not None else None,
        "dimensions": dimensions,
        "counts": {
            "total": len(all_findings),
            "high": high_count,
            "medium": medium_count,
            "low": low_count,
        },
        "stop_gate": stop_gate,
        "upstream_blockers": _upstream_blockers(all_findings),
        "blocker_details": _blocker_details(all_findings),
        "top_actions": top_actions,
        "findings": all_findings,
    }


def pre_engrave_review(
    quant_data: dict[str, Any],
    manifest: dict[str, Any],
    top_k: int = DEFAULT_TOP_ACTIONS,
) -> dict[str, Any]:
    """Fast Stage 2.5 preflight gate over extracted/quantized_measures.json before MuseScore runs.

    Catches upstream extraction blockers (strum-shatter, partial source coverage, section collapse,
    meter/key/tuning/take warnings) without requiring MusicXML or verification_report.json, and
    without consuming polish pass budget.
    """
    analysis = quant_data.get("analysis", {})
    measures = quant_data.get("measures", [])
    mus = manifest.get("musical", {})
    layout = str(mus.get("layout") or analysis.get("layout") or "guitar-linked-tab")
    is_percussion = (layout == "drum-kit") or (str(analysis.get("backend") or mus.get("backend")) in ("percussion", "adtof"))

    xml_readability = _inspect_xml_readability(None)
    s_pitch, f_pitch = _audit_pitch_sanity(measures, analysis, manifest, layout, is_percussion, {}, {})
    s_rhythm, f_rhythm, has_unplayable_clutter = _audit_rhythm_cleanliness(
        measures, is_percussion, {}, analysis=analysis, xml_readability=xml_readability, layout=layout
    )
    s_play, f_play = _audit_playability_idiom(
        measures,
        analysis,
        manifest,
        layout,
        is_percussion,
        xml_readability=xml_readability,
        has_unplayable_clutter=has_unplayable_clutter,
    )
    s_struct, f_struct = _audit_structural_consistency(quant_data, manifest)

    all_findings = f_pitch + f_rhythm + f_play + f_struct + _audit_unconfirmed_facts(analysis, manifest, layout)
    all_findings.sort(
        key=lambda f: (
            SEVERITY_ORDER.get(str(f["severity"]), 3),
            -float(f["penalty"]),
            f["measure"] if f["measure"] is not None else 9999,
            f["slot"] if f["slot"] is not None else 9999,
        )
    )
    upstream_blockers = _upstream_blockers(all_findings)
    diag_warnings = list((analysis.get("diagnostics") or {}).get("warnings") or [])

    high_count = sum(1 for f in all_findings if f["severity"] == "high")
    medium_count = sum(1 for f in all_findings if f["severity"] == "medium")
    low_count = sum(1 for f in all_findings if f["severity"] == "low")
    pre_score = round(s_pitch + s_rhythm + s_play + s_struct, 1)

    if has_unplayable_clutter:
        verdict = "rearrange"
        message = (
            "BLOCK (PRE-ENGRAVE REARRANGE): Systemic 16th-note strum-shatter detected before engraving. "
            "Build with `th build <bundle> --style strum` or re-extract with `--subdivision 8`."
        )
    elif upstream_blockers:
        verdict = "block_reextract"
        message = (
            f"BLOCK (PRE-ENGRAVE RE-EXTRACT): Upstream blocker(s) {upstream_blockers} detected. "
            "Fix extraction parameters (take trim, meter, tempo, tuning, or backend) before engraving."
        )
    elif diag_warnings or high_count > 0:
        verdict = "warn"
        message = (
            f"PROCEED WITH CAUTION: {len(diag_warnings)} diagnostic warning(s) and {high_count} high finding(s). "
            "Review warnings below before engraving."
        )
    else:
        verdict = "proceed"
        message = "PROCEED: Extraction preflight is clean; ready for position check (if fretted+video) and engraving."

    return {
        "mode": "pre_engrave",
        "layout": layout,
        "pre_engrave_score": pre_score,
        "max_score": 80.0,
        "verdict": verdict,
        "should_block": verdict in ("rearrange", "block_reextract"),
        "message": message,
        "upstream_blockers": upstream_blockers,
        "blocker_details": _blocker_details(all_findings),
        "diagnostic_warnings": diag_warnings,
        "counts": {"total": len(all_findings), "high": high_count, "medium": medium_count, "low": low_count},
        "dimensions": {
            "pitch_sanity": {"score": s_pitch, "max": 20.0, "findings_count": len(f_pitch)},
            "rhythm_cleanliness": {"score": s_rhythm, "max": 20.0, "findings_count": len(f_rhythm)},
            "playability_idiom": {"score": s_play, "max": 20.0, "findings_count": len(f_play)},
            "structural_consistency": {"score": s_struct, "max": 20.0, "findings_count": len(f_struct)},
        },
        "top_actions": [f for f in all_findings if f["severity"] in ("high", "medium")][:top_k],
        "findings": all_findings,
    }


def _extraction_id(manifest: dict[str, Any]) -> str:
    """Identity of the extraction the score was built from (input hash + run time of extract_notes)."""
    st = (manifest.get("stages") or {}).get("extract_notes") or {}
    return f"{st.get('input_hash', '')}@{st.get('completed_at', '')}"


def _update_review_history(
    manifest: dict[str, Any],
    score_hash: str,
    report: dict[str, Any],
    max_passes: int,
    ship_threshold: float,
    min_gain: float,
    reset_budget: bool,
) -> tuple[int, float | None, list[dict[str, Any]]]:
    """Update idempotent pass history keyed by score_hash so read-only re-runs don't burn passes.

    Polish passes are patches on top of one extraction: a fresh extract_notes run starts a new baseline.
    """
    rev = manifest.setdefault("review", {})
    history: list[dict[str, Any]] = [] if reset_budget else list(rev.get("history") or [])
    extraction_id = _extraction_id(manifest)
    if history and history[-1].get("extraction_id") != extraction_id:
        history = []

    snap = {
        "pass_index": len(history),
        "score_hash": score_hash,
        "extraction_id": extraction_id,
        "total_score": report["total_score"],
        "dimensions": {k: v["score"] for k, v in report["dimensions"].items()},
        "high_count": report["counts"]["high"],
        "medium_count": report["counts"]["medium"],
        "low_count": report["counts"]["low"],
        "recorded_at": utc_now_iso(),
    }

    if not history:
        history.append(snap)
    elif history[-1].get("score_hash") == score_hash:
        # Same score state -> refresh snapshot in place without burning another pass
        snap["pass_index"] = history[-1].get("pass_index", len(history) - 1)
        history[-1] = snap
    else:
        history.append(snap)

    refinement_passes_used = max(0, len(history) - 1)
    delta = (
        round(float(history[-1]["total_score"]) - float(history[-2]["total_score"]), 1)
        if len(history) >= 2
        else None
    )

    rev["max_passes"] = max_passes
    rev["ship_threshold"] = ship_threshold
    rev["min_gain"] = min_gain
    rev["passes_completed"] = refinement_passes_used
    rev["history"] = history
    return refinement_passes_used, delta, history


def compact_review(report: dict[str, Any], bundle: Path) -> dict[str, Any]:
    """Agent-facing summary: verdict, scores, and top actions; the full report stays on disk."""
    return {
        "bundle": str(bundle),
        "report_path": str(bundle / "renders" / "score_review.json"),
        "total_score": report["total_score"],
        "delta_from_previous": report.get("delta_from_previous"),
        "stop_gate": report["stop_gate"],
        "counts": report["counts"],
        "dimensions": {k: v["score"] for k, v in report["dimensions"].items()},
        "upstream_blockers": report.get("upstream_blockers", []),
        "blocker_details": report.get("blocker_details", {}),
        "opening_auditioned": report.get("opening_auditioned"),
        "opening_auditioned_by": report.get("opening_auditioned_by"),
        "top_actions": [
            {k: a.get(k) for k in ("severity", "code", "measure", "slot", "summary", "suggested_action")}
            for a in report.get("top_actions", [])
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect a produced score for musical/notation weirdness using a 5-dimension rubric with anti-spiral guardrails"
    )
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--max-passes", type=int, default=DEFAULT_MAX_PASSES, help=f"Max polish passes after baseline (default: {DEFAULT_MAX_PASSES})")
    parser.add_argument("--ship-threshold", type=float, default=DEFAULT_SHIP_THRESHOLD, help=f"Score threshold to ship with 0 high issues (default: {DEFAULT_SHIP_THRESHOLD})")
    parser.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN, help=f"Min rubric point gain required to continue polishing (default: {DEFAULT_MIN_GAIN})")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_ACTIONS, help=f"Max top actions to surface per pass (default: {DEFAULT_TOP_ACTIONS})")
    parser.add_argument("--no-record", action="store_true", help="Do not update manifest.json review pass history or write renders/score_review.json")
    parser.add_argument("--reset-budget", action="store_true", help="Reset review pass history in manifest.json and start a fresh baseline")
    parser.add_argument(
        "--pre-engrave",
        action="store_true",
        help="Fast Stage 2.5 extraction preflight gate over quantized_measures.json before MuseScore runs (does not consume polish passes)",
    )
    parser.add_argument("--auditioned", action="store_true", help="Record a successful review of the current opening A/B")
    parser.add_argument(
        "--auditioned-by",
        choices=("agent", "human", "visual_fallback"),
        default=None,
        help="Who auditioned the current opening A/B (implies --auditioned; use 'human' or 'visual_fallback' in text-only harnesses)",
    )
    parser.add_argument(
        "--audition-notes",
        default="",
        help="Required with --auditioned/--auditioned-by: what was checked and found (quote the user for human auditions)",
    )
    parser.add_argument("--json", action="store_true", help="Emit a compact JSON summary to stdout (full report is saved to disk)")
    parser.add_argument("--full", action="store_true", help="With --json, emit the full report including every finding")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    stem = bundle.name

    quant_path = bundle / "extracted" / "quantized_measures.json"
    if not quant_path.exists():
        emit_error(f"Missing {quant_path}", hint="Run tools/extract_notes.py first.", as_json=args.json)
        return 1

    quant_data = json.loads(quant_path.read_text(encoding="utf-8"))
    patches_doc = load_patches(bundle)
    patched_data, _ = apply_patches(quant_data, patches_doc)
    mus = manifest.get("musical", {})
    style = str(mus.get("style") or patched_data.get("analysis", {}).get("style") or "auto")
    layout = str(mus.get("layout") or patched_data.get("analysis", {}).get("layout") or "guitar-linked-tab")
    if style == "strum" and layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab"):
        key_written = str(mus.get("key_written") or "C")
        patched_data = simplify_strum_measures(patched_data, key_name=key_written)

    if args.pre_engrave:
        pre = pre_engrave_review(patched_data, manifest, top_k=args.top_k)
        pre["bundle"] = str(bundle)
        if not args.no_record:
            record = {
                "verdict": pre["verdict"],
                "should_block": pre["should_block"],
                "upstream_blockers": pre["upstream_blockers"],
                "blocker_details": pre["blocker_details"],
                "pre_engrave_score": pre["pre_engrave_score"],
                "counts": pre["counts"],
                "recorded_at": utc_now_iso(),
                "inputs": preflight_inputs(bundle, manifest),
            }
            (bundle / "extracted" / "preflight.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            manifest["artifacts"]["preflight"] = "extracted/preflight.json"
            save_manifest(bundle, manifest)
        if args.json:
            emit_json(pre if args.full else {k: v for k, v in pre.items() if k != "findings"})
        else:
            print(f"=== Extraction Preflight Gate (--pre-engrave): {stem} ===")
            print(f"Pre-Engrave Score: {pre['pre_engrave_score']:.1f} / 80.0 | Verdict: {pre['verdict'].upper()}")
            print(f"Gate: {pre['message']}")
            if pre["diagnostic_warnings"]:
                print("\nExtraction Diagnostics:")
                for w in pre["diagnostic_warnings"]:
                    print(f"  - {w}")
            if pre["top_actions"]:
                print(f"\nTop {len(pre['top_actions'])} Pre-Engrave Findings:")
                for idx, act in enumerate(pre["top_actions"], start=1):
                    print(f"  {idx}. [{act['severity'].upper()}] ({act['code']}) {act['summary']}")
                    print(f"     -> {act['suggested_action']}")
        return 2 if pre["should_block"] else 0

    xml_path = bundle / "score" / f"{stem}.musicxml"
    patches_path = bundle / "score" / "patches.json"
    ver_path = bundle / "renders" / "verification_report.json"
    ver_report = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else None
    if ver_report and (
        not verification_is_current(bundle, ver_report)
        or not ver_report.get("evidence", {}).get("render_current")
        or not ver_report.get("evidence", {}).get("extraction_source_current")
    ):
        ver_report = None

    current_audition = audition_evidence(bundle) if ver_report else None
    record_audition = bool(args.auditioned or args.auditioned_by)
    if record_audition:
        by = args.auditioned_by or "agent"
        notes = (args.audition_notes or "").strip()
        problem = None
        if not current_audition or args.no_record:
            problem = "A current opening A/B (`th render`) and verification report (`th verify`) are required to record an audition."
        elif len(notes) < policy.MIN_AUDITION_NOTE_CHARS:
            problem = (
                f"--audition-notes is required (>= {policy.MIN_AUDITION_NOTE_CHARS} chars): say what you checked "
                "(meter, tempo, start offset, pitch/capo, groove) and what you found. For a human audition, quote the user."
            )
        elif by == "visual_fallback" and not current_audition.get("overlay_sha256"):
            problem = (
                f"visual_fallback needs renders/{stem}_opening_ab.png (onset + chroma overlay). Re-run `th render` "
                "to generate it, then inspect the image before recording."
            )
        if problem:
            emit_error(problem, as_json=args.json)
            return 1
        manifest.setdefault("review", {})["audition"] = {
            **current_audition,
            "by": by,
            "notes": notes,
            "recorded_at": utc_now_iso(),
        }

    score_hash = compute_stage_hash(
        [quant_path, patches_path, xml_path],
        {
            "layout": manifest["musical"].get("layout"),
            "style": manifest["musical"].get("style", "auto"),
            "key_written": manifest["musical"].get("key_written"),
            "capo": manifest["musical"].get("capo"),
            "tuning": manifest["musical"].get("tuning"),
            "sections": manifest["musical"].get("sections"),
        },
    )

    # First compute rubric scores
    prev_hist = [] if args.reset_budget else list(manifest.get("review", {}).get("history") or [])
    if prev_hist and prev_hist[-1].get("extraction_id") != _extraction_id(manifest):
        prev_hist = []
    if prev_hist and prev_hist[-1].get("score_hash") == score_hash:
        est_passes = max(0, len(prev_hist) - 1)
        est_delta = (
            round(float(prev_hist[-1]["total_score"]) - float(prev_hist[-2]["total_score"]), 1)
            if len(prev_hist) >= 2
            else None
        )
    else:
        est_passes = len(prev_hist)
        est_delta = None  # will be computed right after total_score is known

    report = review_score_data(
        patched_data=patched_data,
        manifest=manifest,
        xml_path=xml_path if xml_path.exists() else None,
        verification_report=ver_report,
        ship_threshold=args.ship_threshold,
        max_passes=args.max_passes,
        min_gain=args.min_gain,
        top_k=args.top_k,
        refinement_passes_used=est_passes,
        delta_from_previous=est_delta,
    )

    # Recompute exact delta + stop gate with updated pass history
    if not args.no_record:
        passes_used, delta, history = _update_review_history(
            manifest=manifest,
            score_hash=score_hash,
            report=report,
            max_passes=args.max_passes,
            ship_threshold=args.ship_threshold,
            min_gain=args.min_gain,
            reset_budget=args.reset_budget,
        )
    else:
        history = prev_hist
        passes_used = max(0, len(history) - 1) if (history and history[-1].get("score_hash") == score_hash) else len(history)
        if history and history[-1].get("score_hash") == score_hash:
            delta = (
                round(report["total_score"] - float(history[-2]["total_score"]), 1)
                if len(history) >= 2
                else None
            )
        elif history:
            delta = round(report["total_score"] - float(history[-1]["total_score"]), 1)
        else:
            delta = None

    has_hard_failure = any(f["code"] in ("musicxml_fail", "midi_fail") for f in report["findings"])
    has_unplayable_clutter = any(
        f["code"] in ("strum_shatter", "unreadable_rhythm_clutter", "sight_reading_unplayable")
        for f in report["findings"]
    )
    report["delta_from_previous"] = delta
    report["score_hash"] = score_hash
    report["bundle"] = str(bundle)
    report["stop_gate"] = evaluate_stop_gate(
        total_score=report["total_score"],
        high_count=report["counts"]["high"],
        medium_count=report["counts"]["medium"],
        has_hard_failure=has_hard_failure,
        refinement_passes_used=passes_used,
        max_passes=args.max_passes,
        delta_from_previous=delta,
        ship_threshold=args.ship_threshold,
        min_gain=args.min_gain,
        has_unplayable_clutter=has_unplayable_clutter,
        upstream_blockers=_upstream_blockers(report["findings"]),
    )
    report["history"] = history
    stored_audition = manifest.get("review", {}).get("audition") or {}
    report["opening_auditioned"] = bool(
        current_audition
        and stored_audition.get("opening_sha256") == current_audition["opening_sha256"]
        and stored_audition.get("verification_sha256") == current_audition["verification_sha256"]
    )
    report["opening_auditioned_by"] = stored_audition.get("by", "agent") if report["opening_auditioned"] else None
    report["audition_notes"] = stored_audition.get("notes") if report["opening_auditioned"] else None
    policy.apply_delivery_requirements(report["stop_gate"], report["total_score"], report["opening_auditioned"])
    report["evidence"] = review_evidence(bundle)

    if not args.no_record:
        out_path = bundle / "renders" / "score_review.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        manifest["artifacts"]["score_review"] = "renders/score_review.json"
        save_manifest(bundle, manifest)

    if args.json:
        emit_json(report if args.full else compact_review(report, bundle))
    else:
        sg = report["stop_gate"]
        delta_s = f" ({delta:+.1f} vs prev)" if delta is not None else " (baseline)"
        print(f"=== Score Weirdness & Quality Review: {stem} ===")
        print(f"Rubric Total: {report['total_score']:.1f} / 100.0{delta_s} | Verdict: {sg['verdict'].upper()}")
        print("Dimensions (20 pts each):")
        for dim_name, dim_val in report["dimensions"].items():
            label = dim_name.replace("_", " ").title()
            print(f"  - {label:24s}: {dim_val['score']:5.1f} / 20.0  ({dim_val['findings_count']} finding(s))")
        print(
            f"Findings: {report['counts']['high']} high, {report['counts']['medium']} medium, "
            f"{report['counts']['low']} low (total {report['counts']['total']})"
        )
        print(f"Stop Gate: {sg['message']}")
        if report["top_actions"] and not sg["should_stop"]:
            print(f"\nTop {len(report['top_actions'])} Priority Actions (apply via patch_score.py try-patch):")
            for idx, act in enumerate(report["top_actions"], start=1):
                print(f"  {idx}. [{act['severity'].upper()}] ({act['code']}) {act['summary']}")
                print(f"     -> {act['suggested_action']}")
        elif report["top_actions"] and sg["should_stop"]:
            print("\nRemaining notes (optional / left as-is due to stop gate):")
            for idx, act in enumerate(report["top_actions"][:3], start=1):
                print(f"  - [{act['severity'].upper()}] {act['summary']}")
        if not args.no_record:
            print(f"\nSaved full review: {bundle / 'renders' / 'score_review.json'}")

    # Same contract as --pre-engrave: a blocking verdict exits 2 so run logs and evals see the gate.
    return 2 if report["stop_gate"]["verdict"] in policy.BLOCKING_VERDICTS else 0


if __name__ == "__main__":
    raise SystemExit(main())
