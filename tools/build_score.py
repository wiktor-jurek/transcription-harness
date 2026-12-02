#!/usr/bin/env python3
"""Build a MuseScore-ready MusicXML score from extracted quantized measures (+ non-destructive patches).

Supports general multi-instrument layouts:
- guitar-linked-tab (Treble-8vb + custom-tuning TAB)
- guitar-standard   (Treble-8vb only)
- guitar-tab        (TAB only)
- bass-tab          (Bass-8vb + 4-string TAB)
- bass-staff        (Single Bass clef staff: cello, upright bass, trombone)
- piano-grand-staff (Treble + Bass Grand Staff)
- lead-sheet        (Instrument-aware Treble staff: tin whistle, flute, fiddle, voice, sax, trumpet, etc.)
- drum-kit          (5-line Percussion clef with GM channel-10 unpitched kit notation & X noteheads)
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
    VALID_LAYOUTS,
    VALID_STYLES,
    compute_stage_hash,
    emit_error,
    emit_json,
    load_manifest,
    parse_sections_arg,
    record_stage,
    save_manifest,
)
from verification_evidence import build_evidence
from music_theory import (
    DRUM_KIT_MAP,
    DRUM_MIDI_TO_PART,
    beat_group_slots,
    key_to_fifths_and_mode,
    midi_to_pitch,
    parse_meter,
    resolve_instrument_profile,
    resolve_tuning,
    single_glyph_span,
    split_duration_to_xml,
)
from piano_hands import split_piano_hands_viterbi
from score_ir import apply_patches, load_patches, render_compact_view, simplify_strum_measures


def dur_eighths_to_xml(d: int) -> tuple[str, bool]:
    chunks = split_duration_to_xml(d, divisions=2)
    return chunks[0][1], chunks[0][2]


def _pack_voice_with_ties(
    voice_slots: list[list[dict[str, Any]]],
    group_size: int,
    divisions: int,
    respect_extracted_dur: bool = True,
    allow_ties: bool = True,
    meter_num: int = 4,
    meter_den: int = 4,
    strum_sustain: bool = False,
) -> list[dict[str, Any]]:
    """Pack slot arrays into valid rhythmic events respecting beat-group boundaries and ties."""
    n_slots = len(voice_slots)
    raw_spans: list[dict[str, Any]] = []
    idx = 0
    while idx < n_slots:
        cur = voice_slots[idx]
        if cur:
            next_onset = idx + 1
            while next_onset < n_slots and not voice_slots[next_onset]:
                next_onset += 1

            group_end = min(n_slots, ((idx // group_size) + 1) * group_size)
            if strum_sustain:
                # In strum mode, let chords ring cleanly to the next strum (eliminating chop-rests)
                # while keeping bass walk single notes compact within their beat group if empty space follows.
                if len(cur) >= 2:
                    desired_end = next_onset
                else:
                    desired_end = min(next_onset, max(group_end, min(n_slots, idx + 2)))
            elif respect_extracted_dur:
                ext_dur = max(int(n.get("dur_slots", n.get("dur_eighths", 1))) for n in cur)
                desired_end = max(min(group_end, next_onset), min(idx + ext_dur, next_onset))
            else:
                desired_end = min(group_end, next_onset)

            span_dur = max(1, desired_end - idx)
            raw_spans.append({"kind": "chord", "start": idx, "dur": span_dur, "notes": cur})
            idx += span_dur
        else:
            next_onset = idx + 1
            while next_onset < n_slots and not voice_slots[next_onset]:
                next_onset += 1
            raw_spans.append({"kind": "rest", "start": idx, "dur": next_onset - idx, "notes": []})
            idx = next_onset

    events: list[dict[str, Any]] = []
    for sp in raw_spans:
        pos = sp["start"]
        rem = sp["dur"]
        piece_list: list[dict[str, Any]] = []
        while rem > 0:
            g_idx = pos // group_size
            g_start = g_idx * group_size
            g_end = min(n_slots, g_start + group_size)
            room = g_end - pos
            # On-beat multi-beat sustains are one half / dotted-half / whole note in every meter (6/8, 9/8
            # dotted halves included); 4/4 keeps the tie across the middle of the bar (single_glyph_span).
            take = single_glyph_span(pos, rem, group_size, divisions, n_slots) or min(rem, room)
            for chunk_dur, note_type, dotted in split_duration_to_xml(take, divisions=divisions):
                piece_list.append(
                    {
                        "kind": sp["kind"],
                        "notes": sp["notes"],
                        "dur": chunk_dur,
                        "note_type": note_type,
                        "dotted": dotted,
                        "start": pos,
                        "group_start": pos == g_start,
                        "group_end": (pos + chunk_dur) == g_end,
                        "tie_start": False,
                        "tie_stop": False,
                    }
                )
                pos += chunk_dur
            rem -= take

        if allow_ties and sp["kind"] == "chord" and len(piece_list) > 1:
            for pi in range(len(piece_list)):
                if pi > 0:
                    piece_list[pi]["tie_stop"] = True
                if pi < len(piece_list) - 1:
                    piece_list[pi]["tie_start"] = True

        events.extend(piece_list)

    return events


def split_voice_events(
    slots: list[dict[str, Any]],
    meter_num: int,
    meter_den: int,
    subdivision: int = 8,
    layout: str = "guitar-linked-tab",
    style: str = "auto",
    sustained_voices: tuple[dict, dict] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate a measure into Voice 1 (upper/melody/RH/hands) and Voice 2 (bass/drone/LH/feet)."""
    bar_slots = len(slots)
    group_size = beat_group_slots(meter_num, meter_den, subdivision)
    divisions = subdivision // 4

    v1_slots: list[list[dict[str, Any]]] = [[] for _ in range(bar_slots)]
    v2_slots: list[list[dict[str, Any]]] = [[] for _ in range(bar_slots)]

    is_strum_guitar = style == "strum" and layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab")

    if layout == "piano-grand-staff":
        v1_slots, v2_slots = split_piano_hands_viterbi(slots)
    else:
        for i, sl in enumerate(slots):
            notes = sorted(sl["notes"], key=lambda n: n["written_midi"])
            if not notes:
                continue

            if layout == "drum-kit":
                # Voice 1 (stems up): hi-hat, cymbals, snare, high/mid toms; Voice 2 (stems down): kick, floor tom
                for n in notes:
                    part_key = n.get("drum_part") or DRUM_MIDI_TO_PART.get(int(n["written_midi"]), "snare")
                    if part_key in ("kick", "tom_floor"):
                        v2_slots[i].append(n)
                    else:
                        v1_slots[i].append(n)
                continue

            if layout == "lead-sheet" and sustained_voices is not None:
                v1_slots[i].extend(notes)
                continue

            if layout in ("lead-sheet", "bass-staff", "bass-tab"):
                v1_slots[i].append(notes[-1])
                continue

            if is_strum_guitar:
                # Single-voice rhythm guitar: keep full strummed chord (up to 5 strings) + bass walks in Voice 1
                if len(notes) > 5:
                    low = notes[0]
                    high = notes[-1]
                    mid = sorted(notes[1:-1], key=lambda n: n["amplitude"], reverse=True)[:3]
                    notes = sorted([low, *mid, high], key=lambda n: n["written_midi"])
                v1_slots[i].extend(notes)
                continue

            # Fingerstyle / polyphonic guitar layouts: a guitar sounds at most one note per string, and the fret
            # optimiser already guarantees distinct strings, so keep every audio-confirmed chord tone up to 6.
            # Only thin chords that cannot be real (more notes than strings, or duplicated strings).
            strings_used = [n.get("string") for n in notes if n.get("string") is not None]
            if len(notes) > 6 or len(strings_used) != len(set(strings_used)):
                low = notes[0]
                high = notes[-1]
                mid = sorted(notes[1:-1], key=lambda n: n["amplitude"], reverse=True)[:2]
                notes = sorted([low, *mid, high], key=lambda n: n["written_midi"])

            if len(notes) == 1:
                v1_slots[i].append(notes[0])
            else:
                bass = [n for n in notes if (n.get("string") in (5, 6) or n["written_midi"] <= 52)]
                upper = [n for n in notes if n not in bass]
                if not upper:
                    upper = [bass.pop()]
                v1_slots[i].extend(upper)
                v2_slots[i].extend(bass)

    # Collapse unnecessary Voice 2 splits on fretted guitar measures when bass notes do NOT
    # genuinely sustain independently beneath moving upper-voice notes. This eliminates ugly
    # floating Voice-2 rests while preserving true Travis-picking / drone bass counterpoint.
    if layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab") and not is_strum_guitar:
        v2_active_slots = [i for i, ns in enumerate(v2_slots) if ns]
        if v2_active_slots:
            min_sustain = 4 if subdivision == 16 else 3
            has_independent_sustain = False
            for bi in v2_active_slots:
                max_bass_dur = max(int(n.get("dur_slots", n.get("dur_eighths", 1)) or 1) for n in v2_slots[bi])
                # Does this bass note ring over a *later* upper-voice attack before the next bass hit?
                next_upper = next((ui for ui in range(bi + 1, min(bar_slots, bi + max_bass_dur)) if v1_slots[ui]), None)
                if next_upper is not None and max_bass_dur >= min_sustain:
                    has_independent_sustain = True
                    break
            if not has_independent_sustain and len(v2_active_slots) < 3:
                for bi in v2_active_slots:
                    merged = sorted([*v1_slots[bi], *v2_slots[bi]], key=lambda n: n["written_midi"])
                    v1_slots[bi] = merged
                    v2_slots[bi] = []

    is_drum = layout == "drum-kit"
    if sustained_voices is not None:
        return (
            _pack_sustained_voice(v1_slots, sustained_voices[0], group_size, divisions),
            _pack_sustained_voice(v2_slots, sustained_voices[1], group_size, divisions),
        )
    return (
        _pack_voice_with_ties(
            v1_slots,
            group_size=group_size,
            divisions=divisions,
            respect_extracted_dur=not (is_drum or is_strum_guitar),
            allow_ties=not is_drum,
            meter_num=meter_num,
            meter_den=meter_den,
            strum_sustain=is_strum_guitar,
        ),
        _pack_voice_with_ties(
            v2_slots,
            group_size=group_size,
            divisions=divisions,
            respect_extracted_dur=not is_drum,
            allow_ties=not is_drum,
            meter_num=meter_num,
            meter_den=meter_den,
        ),
    )


def _pack_sustained_voice(
    slots: list[list[dict[str, Any]]], carried: dict, group_size: int, divisions: int
) -> list[dict[str, Any]]:
    """Keep note-specific releases and ties even when a chord changes mid-sustain."""
    events = []
    active = {pitch: (note, -1, end) for pitch, (note, end) in carried.items()}
    carried.clear()
    idx = 0
    while idx < len(slots):
        active = {pitch: span for pitch, span in active.items() if span[2] > idx}
        for note in slots[idx]:
            pitch = int(note["written_midi"])
            duration = int(note.get("dur_slots", note.get("dur_eighths", 1)))
            active[pitch] = (note, idx, idx + max(1, duration))

        group_end = min(len(slots), (idx // group_size + 1) * group_size)
        next_attack = next((pos for pos in range(idx + 1, group_end) if slots[pos]), group_end)
        boundary = min([next_attack, *(end for _, _, end in active.values())])
        if active and boundary == group_end and idx % group_size == 0:
            # A sustain that starts on a beat and runs past it is one half / dotted-half / whole note,
            # not quarters tied beat by beat (convention in single_glyph_span).
            later = next((pos for pos in range(group_end, len(slots)) if slots[pos]), len(slots))
            sustain_end = min([later, len(slots), *(end for _, _, end in active.values())])
            take = single_glyph_span(idx, sustain_end - idx, group_size, divisions, len(slots))
            if take > boundary - idx:
                boundary = idx + take
        for duration, note_type, dotted in split_duration_to_xml(boundary - idx, divisions):
            notes = [
                {**note, "tie_stop": start < idx, "tie_start": end > idx + duration}
                for note, start, end in active.values()
            ]
            events.append({
                "kind": "chord" if notes else "rest",
                "start": idx,
                "dur": duration,
                "notes": notes,
                "note_type": note_type,
                "dotted": dotted,
                "group_start": idx % group_size == 0,
                "group_end": (idx + duration) % group_size == 0 or idx + duration == len(slots),
            })
            idx += duration
    carried.update({
        pitch: (note, end - len(slots))
        for pitch, (note, _, end) in active.items() if end > len(slots)
    })
    return events


def _clip_rearticulated_sustain(measures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy slots and clip releases at the next attack of the same pitch or score end."""
    next_attack: dict[int, int] = {}
    end = sum(len(measure["slots"]) for measure in measures)
    position = end
    result = []
    for measure in reversed(measures):
        slots = []
        for slot in reversed(measure["slots"]):
            position -= 1
            notes = []
            for note in slot["notes"]:
                pitch = int(note["written_midi"])
                duration = int(note.get("dur_slots", note.get("dur_eighths", 1)))
                duration = min(duration, next_attack.get(pitch, end) - position)
                notes.append({**note, "dur_slots": max(1, duration)})
                next_attack[pitch] = position
            slots.append({**slot, "notes": notes})
        result.append({**measure, "slots": list(reversed(slots))})
    return list(reversed(result))


def _beam_level_state(events: list[dict[str, Any]], i: int, max_dur: int) -> str | None:
    ev = events[i]
    if ev["kind"] != "chord" or ev["dur"] > max_dur:
        return None
    prev_ok = (
        i > 0
        and not ev["group_start"]
        and events[i - 1]["kind"] == "chord"
        and events[i - 1]["dur"] <= max_dur
    )
    next_ok = (
        i + 1 < len(events)
        and not ev["group_end"]
        and events[i + 1]["kind"] == "chord"
        and events[i + 1]["dur"] <= max_dur
    )
    if prev_ok and next_ok:
        return "continue"
    if next_ok:
        return "begin"
    if prev_ok:
        return "end"
    return None


def _collect_paired_articulations(
    events: list[dict[str, Any]],
) -> tuple[dict[tuple[int, int], list[tuple[str, int]]], dict[tuple[int, int], list[tuple[str, int]]]]:
    """Pair destination-tagged legato/slide articulations with their immediately preceding note in the same voice."""
    starts: dict[tuple[int, int], list[tuple[str, int]]] = {}
    stops: dict[tuple[int, int], list[tuple[str, int]]] = {}

    for i, ev in enumerate(events):
        if i == 0 or ev["kind"] != "chord" or ev.get("tie_stop"):
            continue
        prev_ev = events[i - 1]
        if prev_ev["kind"] != "chord" or not prev_ev["notes"]:
            continue

        span_num = 1
        for j, note in enumerate(ev["notes"]):
            if note.get("tie_stop"):
                continue
            art = note.get("articulation")
            if art not in ("hammer_on", "pull_off", "slide"):
                continue
            target_str = note.get("string")
            prev_j: int | None = None
            if target_str is not None:
                for pj, pnote in enumerate(prev_ev["notes"]):
                    if pnote.get("string") == target_str:
                        prev_j = pj
                        break
            if prev_j is None:
                prev_j = min(
                    range(len(prev_ev["notes"])),
                    key=lambda pj: abs(int(prev_ev["notes"][pj]["written_midi"]) - int(note["written_midi"])),
                )
            starts.setdefault((i - 1, prev_j), []).append((art, span_num))
            stops.setdefault((i, j), []).append((art, span_num))
            span_num = (span_num % 6) + 1

    return starts, stops


_SIMPLE_ARTICULATION_TAGS: dict[str, str] = {
    "staccato": "staccato",
    "accent": "accent",
    "tenuto": "tenuto",
    "marcato": "strong-accent",
    "scoop": "scoop",
}


def _emit_harmony(measure_el: ET.Element, chord_info: dict[str, Any], mute_playback: bool = True) -> None:
    """Emit a chord symbol above Staff 1.

    When mute_playback=True (default for guitar audio verification), emits crisp bold chord-symbol text
    via <direction><words> so MuseScore 4 renders clean chord symbols without auto-synthesizing a loud
    background piano chord track over the acoustic guitar WAV/MIDI playback.
    """
    if mute_playback:
        d_el = ET.SubElement(measure_el, "direction", placement="above")
        dt = ET.SubElement(d_el, "direction-type")
        ET.SubElement(dt, "words", **{"font-weight": "bold", "font-size": "11"}).text = str(chord_info["text"])
        ET.SubElement(d_el, "staff").text = "1"
        return

    harm = ET.SubElement(measure_el, "harmony", **{"print-frame": "no"})
    root = ET.SubElement(harm, "root")
    ET.SubElement(root, "root-step").text = str(chord_info["root_step"])
    r_alt = int(chord_info.get("root_alter", 0) or 0)
    if r_alt != 0:
        ET.SubElement(root, "root-alter").text = str(r_alt)
    suffix = str(chord_info.get("suffix", ""))
    kind_el = ET.SubElement(harm, "kind", text=suffix)
    kind_el.text = str(chord_info.get("kind", "major"))
    if chord_info.get("bass_step"):
        bass = ET.SubElement(harm, "bass")
        ET.SubElement(bass, "bass-step").text = str(chord_info["bass_step"])
        b_alt = int(chord_info.get("bass_alter", 0) or 0)
        if b_alt != 0:
            ET.SubElement(bass, "bass-alter").text = str(b_alt)


def add_events_to_measure(
    measure_el: ET.Element,
    events: list[dict[str, Any]],
    staff_num: int,
    voice_num: int,
    use_flats: bool,
    include_tab_tech: bool,
    stem_dir: str | None,
    divisions: int = 2,
    is_percussion: bool = False,
    harmonies: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Emit MusicXML <note> elements (pitched or unpitched percussion, ties, beaming, TAB tech, articulations)."""
    eighth_divs = divisions // 2
    pair_starts, pair_stops = ({}, {}) if is_percussion else _collect_paired_articulations(events)
    emitted_harm_slots: set[int] = set()

    def emit_time_modification(note: ET.Element, duration: int, note_type: str, dotted: bool) -> None:
        quarters = {"whole": 4, "half": 2, "quarter": 1, "eighth": 0.5, "16th": 0.25}
        nominal = quarters[note_type] * (1.5 if dotted else 1) * divisions
        if duration != nominal:
            modification = ET.SubElement(note, "time-modification")
            ET.SubElement(modification, "actual-notes").text = "3"
            ET.SubElement(modification, "normal-notes").text = "2"

    for i, ev in enumerate(events):
        dur = ev["dur"]
        note_type = ev["note_type"]
        dotted = ev["dotted"]
        ev_start = int(ev.get("start", 0))

        # Emit any <harmony> chord symbol at or spanned by this event (Staff 1, Voice 1 only)
        if harmonies and staff_num == 1 and voice_num == 1:
            for h_slot in sorted(harmonies):
                if h_slot not in emitted_harm_slots and ev_start <= h_slot < (ev_start + dur):
                    _emit_harmony(measure_el, harmonies[h_slot])
                    emitted_harm_slots.add(h_slot)

        if ev["kind"] == "rest":
            n_el = ET.SubElement(measure_el, "note")
            ET.SubElement(n_el, "rest")
            ET.SubElement(n_el, "duration").text = str(dur)
            ET.SubElement(n_el, "voice").text = str(voice_num)
            ET.SubElement(n_el, "type").text = note_type
            if dotted:
                ET.SubElement(n_el, "dot")
            emit_time_modification(n_el, dur, note_type, dotted)
            ET.SubElement(n_el, "staff").text = str(staff_num)
            continue

        beam1 = _beam_level_state(events, i, max_dur=eighth_divs)
        beam2 = _beam_level_state(events, i, max_dur=1) if divisions == 4 else None

        for j, note in enumerate(ev["notes"]):
            tie_stop = note.get("tie_stop", ev.get("tie_stop", False))
            tie_start = note.get("tie_start", ev.get("tie_start", False))
            n_el = ET.SubElement(measure_el, "note")
            if j > 0:
                ET.SubElement(n_el, "chord")

            drum_spec: dict[str, object] | None = None
            if is_percussion:
                part_key = note.get("drum_part") or DRUM_MIDI_TO_PART.get(int(note["written_midi"]), "snare")
                drum_spec = DRUM_KIT_MAP.get(str(part_key), DRUM_KIT_MAP["snare"])
                unp = ET.SubElement(n_el, "unpitched")
                ET.SubElement(unp, "display-step").text = str(drum_spec["display_step"])
                ET.SubElement(unp, "display-octave").text = str(drum_spec["display_octave"])
            else:
                step, alter, octave = midi_to_pitch(note["written_midi"], use_flats=use_flats)
                # NOTE (Guitar Treble-8vb + TAB invariant):
                # When Staff 1 uses <clef-octave-change>-1</clef-octave-change> and Staff 2 uses
                # un-capoed <staff-tuning>, <pitch> holds true un-capoed octaves (NOT octave+1).
                p_el = ET.SubElement(n_el, "pitch")
                ET.SubElement(p_el, "step").text = step
                if alter != 0:
                    ET.SubElement(p_el, "alter").text = str(alter)
                ET.SubElement(p_el, "octave").text = str(octave)

            ET.SubElement(n_el, "duration").text = str(dur)
            if drum_spec is not None:
                ET.SubElement(n_el, "instrument", id=str(drum_spec["id"]))
            if tie_stop:
                ET.SubElement(n_el, "tie", type="stop")
            if tie_start:
                ET.SubElement(n_el, "tie", type="start")

            ET.SubElement(n_el, "voice").text = str(voice_num)
            ET.SubElement(n_el, "type").text = note_type
            if dotted:
                ET.SubElement(n_el, "dot")
            emit_time_modification(n_el, dur, note_type, dotted)
            art = None if (is_percussion or tie_stop) else note.get("articulation")
            if stem_dir:
                ET.SubElement(n_el, "stem").text = stem_dir
            if drum_spec is not None and str(drum_spec["notehead"]) != "normal":
                ET.SubElement(n_el, "notehead").text = str(drum_spec["notehead"])
            elif art == "harmonic" and not include_tab_tech:
                ET.SubElement(n_el, "notehead").text = "diamond"
            elif art in ("dead", "ghost", "mute"):
                ET.SubElement(n_el, "notehead").text = "x"
            ET.SubElement(n_el, "staff").text = str(staff_num)

            if j == 0:
                if beam1:
                    ET.SubElement(n_el, "beam", number="1").text = beam1
                if beam2:
                    ET.SubElement(n_el, "beam", number="2").text = beam2

            note_starts = pair_starts.get((i, j), [])
            note_stops = pair_stops.get((i, j), [])
            simple_art_tag = _SIMPLE_ARTICULATION_TAGS.get(str(art)) if art else None
            has_bend = (art == "bend") and include_tab_tech
            has_harmonic = art == "harmonic"
            has_tied_notations = tie_stop or tie_start
            has_tech = (
                (include_tab_tech and note.get("string") is not None and note.get("fret") is not None)
                or has_bend
                or has_harmonic
                or (include_tab_tech and any(a in ("hammer_on", "pull_off") for a, _ in [*note_starts, *note_stops]))
            )
            has_notations = has_tied_notations or has_tech or bool(note_starts) or bool(note_stops) or bool(simple_art_tag)

            if has_notations:
                notations = ET.SubElement(n_el, "notations")
                if tie_stop:
                    ET.SubElement(notations, "tied", type="stop")
                if tie_start:
                    ET.SubElement(notations, "tied", type="start")
                for a_kind, num in note_stops:
                    if a_kind in ("hammer_on", "pull_off"):
                        ET.SubElement(notations, "slur", type="stop", number=str(num))
                    elif a_kind == "slide":
                        ET.SubElement(notations, "slide", type="stop", number=str(num))
                for a_kind, num in note_starts:
                    if a_kind in ("hammer_on", "pull_off"):
                        ET.SubElement(notations, "slur", type="start", number=str(num))
                    elif a_kind == "slide":
                        ET.SubElement(notations, "slide", type="start", **{"line-type": "solid"}, number=str(num))
                if has_tech:
                    tech = ET.SubElement(notations, "technical")
                    if include_tab_tech and note.get("string") is not None and note.get("fret") is not None:
                        ET.SubElement(tech, "string").text = str(note["string"])
                        ET.SubElement(tech, "fret").text = str(note["fret"])
                    if has_harmonic:
                        h_el = ET.SubElement(tech, "harmonic")
                        ET.SubElement(h_el, "natural")
                    if include_tab_tech:
                        for a_kind, num in note_stops:
                            if a_kind == "hammer_on":
                                ET.SubElement(tech, "hammer-on", type="stop", number=str(num))
                            elif a_kind == "pull_off":
                                ET.SubElement(tech, "pull-off", type="stop", number=str(num))
                        for a_kind, num in note_starts:
                            if a_kind == "hammer_on":
                                ET.SubElement(tech, "hammer-on", type="start", number=str(num)).text = "H"
                            elif a_kind == "pull_off":
                                ET.SubElement(tech, "pull-off", type="start", number=str(num)).text = "P"
                    if has_bend:
                        bend_el = ET.SubElement(tech, "bend")
                        ET.SubElement(bend_el, "bend-alter").text = str(note.get("bend_alter", 1))
                if simple_art_tag:
                    art_el = ET.SubElement(notations, "articulations")
                    ET.SubElement(art_el, simple_art_tag)


TEMPO_MARK_CHANGE = 0.12
"""A printed tempo mark changes only when the tempo moves this far (fraction) and stays there for the next bar."""


def visible_tempo_marks(bar_bpms: list[float], default_bpm: float) -> list[float | None]:
    """Per bar: the quarter-note BPM to print, or None to keep the tempo change silent (playback only).

    Rubato extraction measures a tempo for every bar; printing each one (`♩ = 103.27`, `♩ = 99.8`, ...) makes
    an unreadable part. Print the opening tempo, then only sustained changes of at least TEMPO_MARK_CHANGE
    (a real section tempo change, an accelerando landing), averaged over the bars it holds for.
    """
    bpms = [b if b > 0 else 0.0 for b in bar_bpms]
    out: list[float | None] = [None] * len(bpms)
    shown: float | None = None
    last = default_bpm
    for i, b in enumerate(bpms):
        cur = b or last
        last = cur
        if shown is None:
            shown = _settled_bpm(bpms, i, cur)
            out[i] = shown
            continue
        nxt = bpms[i + 1] if i + 1 < len(bpms) and bpms[i + 1] > 0 else cur
        if abs(cur - shown) / shown >= TEMPO_MARK_CHANGE and abs(nxt - shown) / shown >= TEMPO_MARK_CHANGE and (cur - shown) * (nxt - shown) > 0:
            shown = _settled_bpm(bpms, i, cur)
            out[i] = shown
    return out


def _settled_bpm(bpms: list[float], i: int, cur: float, span: int = 4) -> float:
    """Whole-number mean of the next few bars that stay within TEMPO_MARK_CHANGE of bar i."""
    window = [cur]
    for x in bpms[i + 1:i + span]:
        if x <= 0 or abs(x - cur) / cur >= TEMPO_MARK_CHANGE:
            break
        window.append(x)
    return float(round(sum(window) / len(window)))


def build_musicxml(
    quant_data: dict[str, Any],
    title: str,
    composer: str,
    key_name: str,
    section_marks: dict[int, str] | None = None,
    layout: str = "guitar-linked-tab",
    instrument: str | None = None,
    arranger: str = "",
    style: str = "auto",
) -> ET.ElementTree:
    if layout not in VALID_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; expected one of {sorted(VALID_LAYOUTS)}")
    if style not in VALID_STYLES:
        raise ValueError(f"Unsupported style {style!r}; expected one of {sorted(VALID_STYLES)}")

    is_strum_guitar = style == "strum" and layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab")
    if is_strum_guitar and quant_data.get("analysis", {}).get("style") != "strum":
        quant_data = simplify_strum_measures(quant_data, key_name=key_name)

    analysis = quant_data["analysis"]
    measures = quant_data["measures"]
    sustained_voices = None
    if layout in ("piano-grand-staff", "lead-sheet", "bass-staff"):
        measures = _clip_rearticulated_sustain(measures)
        sustained_voices = ({}, {})
    harmonies_by_measure: dict[int, dict[int, dict[str, Any]]] = {}
    for ch in quant_data.get("chords", []):
        m_k = int(ch["measure"])
        s_k = int(ch["slot"])
        harmonies_by_measure.setdefault(m_k, {})[s_k] = ch
    meter_num, meter_den = parse_meter(analysis["meter"])
    subdivision = int(analysis.get("subdivision", 8))
    divisions = subdivision // 4

    inst_name_raw = instrument or analysis.get("instrument") or ("drum-kit" if layout == "drum-kit" else "acoustic-guitar")
    _canon_inst, inst_profile = resolve_instrument_profile(str(inst_name_raw))

    is_fretted = layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab")
    default_t = "BASS_4" if layout == "bass-tab" else "EADGBE"
    tuning_label, tuning_spec, _open_midis = resolve_tuning(analysis.get("tuning") or default_t)
    capo = int(analysis.get("capo", 0)) if is_fretted else 0
    _canon_key, fifths, key_mode, use_flats = key_to_fifths_and_mode(key_name)

    grid = analysis.get("grid", {})
    if meter_den == 8 and meter_num % 3 == 0:
        display_bpm = int(round(float(grid.get("dotted_quarter_bpm", 100))))
        quarter_bpm = int(round(display_bpm * 1.5))
    else:
        display_bpm = int(round(float(grid.get("quarter_bpm", 120))))
        quarter_bpm = display_bpm

    score = ET.Element("score-partwise", version="4.0")

    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = title

    ident = ET.SubElement(score, "identification")
    arranger_clean = (arranger or "").strip()
    composer_clean = (composer or "").strip()
    if arranger_clean:
        arr_line = (
            arranger_clean
            if arranger_clean.lower().startswith(("arranged by", "arr."))
            else f"Arranged by {arranger_clean}"
        )
        composer_display = f"{composer_clean}\n{arr_line}" if composer_clean else arr_line
    else:
        composer_display = composer
    creator = ET.SubElement(ident, "creator", type="composer")
    creator.text = composer_display
    if arranger_clean:
        arr_el = ET.SubElement(ident, "creator", type="arranger")
        arr_el.text = arranger_clean
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "MuseScore Transcription Harness"

    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")

    if layout == "drum-kit":
        ET.SubElement(sp, "part-name").text = "Drumset"
        ET.SubElement(sp, "part-abbreviation").text = "Dr."
        for spec in DRUM_KIT_MAP.values():
            si = ET.SubElement(sp, "score-instrument", id=str(spec["id"]))
            ET.SubElement(si, "instrument-name").text = str(spec["name"])
        for spec in DRUM_KIT_MAP.values():
            mi = ET.SubElement(sp, "midi-instrument", id=str(spec["id"]))
            ET.SubElement(mi, "midi-channel").text = "10"
            ET.SubElement(mi, "midi-program").text = "1"
            ET.SubElement(mi, "midi-unpitched").text = str(spec["midi"])
    else:
        if layout == "piano-grand-staff":
            part_name, part_abbr, inst_disp, inst_sound, midi_prog = (
                "Piano", "Pno.", "Acoustic Grand Piano", "keyboard.piano", "1"
            )
        elif is_fretted:
            base_name = str(inst_profile.get("display_name", "Acoustic Guitar"))
            part_name = f"{base_name} ({tuning_label})"
            part_abbr = str(inst_profile.get("abbr", "Guit."))
            inst_disp = base_name
            inst_sound = str(inst_profile.get("sound", "pluck.guitar.acoustic"))
            midi_prog = str(inst_profile.get("midi_program", 26))
        else:
            part_name = str(inst_profile.get("display_name", "Lead Instrument"))
            part_abbr = str(inst_profile.get("abbr", "Mel."))
            inst_disp = part_name
            inst_sound = str(inst_profile.get("sound", "keyboard.piano"))
            midi_prog = str(inst_profile.get("midi_program", 1))

        ET.SubElement(sp, "part-name").text = part_name
        ET.SubElement(sp, "part-abbreviation").text = part_abbr
        si = ET.SubElement(sp, "score-instrument", id="P1-I1")
        ET.SubElement(si, "instrument-name").text = inst_disp
        ET.SubElement(si, "instrument-sound").text = inst_sound
        mi = ET.SubElement(sp, "midi-instrument", id="P1-I1")
        ET.SubElement(mi, "midi-channel").text = "1"
        ET.SubElement(mi, "midi-program").text = midi_prog

    part = ET.SubElement(score, "part", id="P1")
    meter = analysis["meter"]
    last_tempo = None
    visible_tempo = visible_tempo_marks([float(m.get("quarter_bpm", 0) or 0) for m in measures], quarter_bpm)

    for idx, m in enumerate(measures):
        m_num = int(m["measure"])
        m_el = ET.SubElement(part, "measure", number=str(m_num))
        next_meter = m.get("meter", meter)
        meter_changed = next_meter != meter
        meter = next_meter
        meter_num, meter_den = parse_meter(meter)
        bar_divs = len(m["slots"])
        if bar_divs != meter_num * subdivision / meter_den:
            raise ValueError(f"Measure {m_num} has {bar_divs} slots for {meter} at subdivision {subdivision}.")

        if idx > 0 and meter_changed:
            time_el = ET.SubElement(ET.SubElement(m_el, "attributes"), "time")
            ET.SubElement(time_el, "beats").text = str(meter_num)
            ET.SubElement(time_el, "beat-type").text = str(meter_den)

        if idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(divisions)
            if layout != "drum-kit":
                key_el = ET.SubElement(attrs, "key")
                ET.SubElement(key_el, "fifths").text = str(fifths)
                ET.SubElement(key_el, "mode").text = key_mode

            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(meter_num)
            ET.SubElement(time_el, "beat-type").text = str(meter_den)

            clef_spec = str(inst_profile.get("clef", "F-8vb" if layout == "bass-tab" else "G-8vb"))
            use_8vb = clef_spec.endswith("-8vb")

            if layout in ("guitar-linked-tab", "bass-tab"):
                ET.SubElement(attrs, "staves").text = "2"
                c1 = ET.SubElement(attrs, "clef", number="1")
                if layout == "bass-tab":
                    ET.SubElement(c1, "sign").text = "F"
                    ET.SubElement(c1, "line").text = "4"
                    if use_8vb:
                        ET.SubElement(c1, "clef-octave-change").text = "-1"
                else:
                    ET.SubElement(c1, "sign").text = "G"
                    ET.SubElement(c1, "line").text = "2"
                    if use_8vb:
                        ET.SubElement(c1, "clef-octave-change").text = "-1"

                c2 = ET.SubElement(attrs, "clef", number="2")
                ET.SubElement(c2, "sign").text = "TAB"
                ET.SubElement(c2, "line").text = "5"

                sd = ET.SubElement(attrs, "staff-details", number="2")
                ET.SubElement(sd, "staff-lines").text = str(len(tuning_spec))
                for line_num, (t_step, t_alter, t_oct) in enumerate(tuning_spec, start=1):
                    st = ET.SubElement(sd, "staff-tuning", line=str(line_num))
                    ET.SubElement(st, "tuning-step").text = t_step
                    if t_alter != 0:
                        ET.SubElement(st, "tuning-alter").text = str(t_alter)
                    ET.SubElement(st, "tuning-octave").text = str(t_oct)
                if capo > 0:
                    ET.SubElement(sd, "capo").text = str(capo)

            elif layout == "guitar-standard":
                ET.SubElement(attrs, "staves").text = "1"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "G"
                ET.SubElement(c1, "line").text = "2"
                if use_8vb:
                    ET.SubElement(c1, "clef-octave-change").text = "-1"

            elif layout == "guitar-tab":
                ET.SubElement(attrs, "staves").text = "1"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "TAB"
                ET.SubElement(c1, "line").text = "5"
                sd = ET.SubElement(attrs, "staff-details", number="1")
                ET.SubElement(sd, "staff-lines").text = str(len(tuning_spec))
                for line_num, (t_step, t_alter, t_oct) in enumerate(tuning_spec, start=1):
                    st = ET.SubElement(sd, "staff-tuning", line=str(line_num))
                    ET.SubElement(st, "tuning-step").text = t_step
                    if t_alter != 0:
                        ET.SubElement(st, "tuning-alter").text = str(t_alter)
                    ET.SubElement(st, "tuning-octave").text = str(t_oct)
                if capo > 0:
                    ET.SubElement(sd, "capo").text = str(capo)

            elif layout == "piano-grand-staff":
                ET.SubElement(attrs, "staves").text = "2"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "G"
                ET.SubElement(c1, "line").text = "2"
                c2 = ET.SubElement(attrs, "clef", number="2")
                ET.SubElement(c2, "sign").text = "F"
                ET.SubElement(c2, "line").text = "4"

            elif layout == "bass-staff":
                ET.SubElement(attrs, "staves").text = "1"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "F"
                ET.SubElement(c1, "line").text = "4"

            elif layout == "drum-kit":
                ET.SubElement(attrs, "staves").text = "1"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "percussion"
                ET.SubElement(c1, "line").text = "2"

            elif layout == "lead-sheet":
                ET.SubElement(attrs, "staves").text = "1"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "G"
                ET.SubElement(c1, "line").text = "2"
                # Male/tenor vocal register (< C4 median) uses Treble-8vb clef so melody sits cleanly on the staff
                if _canon_inst == "voice":
                    all_midis = [
                        int(n["written_midi"])
                        for mm in measures
                        for sl in mm.get("slots", [])
                        for n in sl.get("notes", [])
                        if n.get("written_midi") is not None
                    ]
                    if all_midis and statistics.median(all_midis) < 60:
                        ET.SubElement(c1, "clef-octave-change").text = "-1"

            if capo > 0:
                tr = ET.SubElement(attrs, "transpose")
                ET.SubElement(tr, "diatonic").text = "0"
                ET.SubElement(tr, "chromatic").text = str(capo)

            if is_fretted:
                d2 = ET.SubElement(m_el, "direction", placement="above")
                dt2 = ET.SubElement(d2, "direction-type")
                capo_label = f"Tuning: {tuning_label}" + (f" — Capo {capo}" if capo > 0 else "")
                ET.SubElement(dt2, "words", **{"font-weight": "bold"}).text = capo_label
                ET.SubElement(d2, "staff").text = "1"

        tempo = float(m.get("quarter_bpm", last_tempo or quarter_bpm))
        if tempo <= 0:
            raise ValueError(f"Measure {m_num} has an invalid tempo {tempo}.")
        if tempo != last_tempo:
            # Playback follows every bar's measured tempo; the printed mark only shows the opening tempo and
            # real tempo changes, as whole numbers (rubato bar-to-bar drift is invisible).
            direction = ET.SubElement(m_el, "direction", placement="above")
            shown = visible_tempo[idx]
            met_attrs = {} if shown else {"print-object": "no"}
            met = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome", **met_attrs)
            ET.SubElement(met, "beat-unit").text = "quarter"
            compound = meter_den == 8 and meter_num % 3 == 0
            if compound:
                ET.SubElement(met, "beat-unit-dot")
            ET.SubElement(met, "per-minute").text = f"{round((shown or tempo) / (1.5 if compound else 1))}"
            ET.SubElement(direction, "staff").text = "1"
            ET.SubElement(direction, "sound", tempo=f"{tempo:g}")
            last_tempo = tempo

        if section_marks and m_num in section_marks:
            d_sec = ET.SubElement(m_el, "direction", placement="above")
            dt_sec = ET.SubElement(d_sec, "direction-type")
            ET.SubElement(dt_sec, "rehearsal").text = section_marks[m_num]
            ET.SubElement(d_sec, "staff").text = "1"

        v1_events, v2_events = split_voice_events(
            m["slots"], meter_num, meter_den, subdivision=subdivision, layout=layout, style=style,
            sustained_voices=sustained_voices,
        )
        has_v2 = any(e["kind"] == "chord" for e in v2_events)
        m_harmonies = harmonies_by_measure.get(m_num)
        v1_stem = None if not has_v2 else "up"
        tab_v1_stem = "down" if not has_v2 else None

        if layout in ("guitar-linked-tab", "bass-tab"):
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=False, stem_dir=v1_stem, divisions=divisions, harmonies=m_harmonies)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=1, voice_num=2, use_flats=use_flats, include_tab_tech=False, stem_dir="down", divisions=divisions)

            ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
            add_events_to_measure(m_el, v1_events, staff_num=2, voice_num=5, use_flats=use_flats, include_tab_tech=True, stem_dir=tab_v1_stem, divisions=divisions)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=2, voice_num=6, use_flats=use_flats, include_tab_tech=True, stem_dir=None, divisions=divisions)

        elif layout == "guitar-standard":
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=False, stem_dir=v1_stem, divisions=divisions, harmonies=m_harmonies)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=1, voice_num=2, use_flats=use_flats, include_tab_tech=False, stem_dir="down", divisions=divisions)

        elif layout == "guitar-tab":
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=True, stem_dir=tab_v1_stem, divisions=divisions, harmonies=m_harmonies)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=1, voice_num=2, use_flats=use_flats, include_tab_tech=True, stem_dir=None, divisions=divisions)

        elif layout == "piano-grand-staff":
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=False, stem_dir=None, divisions=divisions)
            ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
            add_events_to_measure(m_el, v2_events, staff_num=2, voice_num=2, use_flats=use_flats, include_tab_tech=False, stem_dir=None, divisions=divisions)

        elif layout == "drum-kit":
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=False, include_tab_tech=False, stem_dir="up", divisions=divisions, is_percussion=True)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=1, voice_num=2, use_flats=False, include_tab_tech=False, stem_dir="down", divisions=divisions, is_percussion=True)

        elif layout in ("lead-sheet", "bass-staff"):
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=False, stem_dir=None, divisions=divisions)

        if idx == len(measures) - 1:
            bl = ET.SubElement(m_el, "barline", location="right")
            ET.SubElement(bl, "bar-style").text = "light-heavy"

    for part_number, extra in enumerate(quant_data.get("parts", []), start=2):
        extra_measures = extra["measures"]
        if [m["measure"] for m in extra_measures] != [m["measure"] for m in measures]:
            raise ValueError(f"Ensemble part {part_number} must cover the shared measure sequence.")
        shared_measures = [
            {**part_measure, **{key: clock_measure[key] for key in ("meter", "quarter_bpm") if key in clock_measure}}
            for clock_measure, part_measure in zip(measures, extra_measures)
        ]
        extra_analysis = {
            **extra["analysis"], "meter": analysis["meter"], "grid": analysis.get("grid", {}),
        }
        extra_score = build_musicxml(
            {**extra, "analysis": extra_analysis, "measures": shared_measures},
            title=title, composer=composer, key_name=extra.get("key", key_name),
            layout=extra_analysis.get("layout", "lead-sheet"),
            instrument=extra_analysis.get("instrument"), style=extra_analysis.get("style", "auto"),
        ).getroot()
        part_id = f"P{part_number}"
        score_part = extra_score.find("./part-list/score-part")
        additional_part = extra_score.find("part")
        for node in (*score_part.iter(), *additional_part.iter()):
            if node.get("id", "").startswith("P1"):
                node.set("id", part_id + node.get("id")[2:])
        for direction in additional_part.findall("./measure/direction"):
            if direction.find("sound[@tempo]") is not None:
                # The primary part owns global playback tempo.
                for measure in additional_part.findall("measure"):
                    if direction in measure:
                        measure.remove(direction)
                        break
        part_list.append(score_part)
        score.append(additional_part)

    ET.indent(score, space="  ")
    return ET.ElementTree(score)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MusicXML score from extracted measures (+ patches)")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--title", help="Score title (default: from manifest.json)")
    parser.add_argument("--composer", help="Composer (default: from manifest.json)")
    parser.add_argument("--arranger", help="Arranger credit, rendered as 'Arranged by ...' (default: from manifest.json)")
    parser.add_argument("--key", help="Written key relative to capo (default: from manifest.json)")
    parser.add_argument("--sections", help="Comma-separated bar:label marks, e.g. 1:A,9:B,17:A'")
    parser.add_argument("--layout", choices=sorted(VALID_LAYOUTS), help="Score layout template")
    parser.add_argument("--style", choices=sorted(VALID_STYLES), help="Guitar arrangement style (auto, fingerstyle, strum)")
    parser.add_argument("--instrument", help="Instrument profile override (e.g. tin-whistle, drum-kit, piano)")
    parser.add_argument("--no-patches", action="store_true", help="Ignore score/patches.json")
    parser.add_argument("--force", action="store_true", help="Allow overwriting MusicXML even if live MCP handoff is active")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    mus = manifest["musical"]

    if manifest.get("live_mcp", {}).get("source_of_truth") == "mscz" and not args.force:
        emit_error(
            "Live MuseScore MCP handoff is active (.mscz is currently the source of truth).",
            hint="Pass --force to regenerate MusicXML from extracted+patches, or use render_verify.py --input score/<slug>.mscz --export-xml to preserve live GUI edits.",
            as_json=args.json,
        )
        return 1

    quant_path = bundle / "extracted" / "quantized_measures.json"
    if not quant_path.exists():
        emit_error(f"Missing {quant_path}.", hint="Run tools/extract_notes.py first.", as_json=args.json)
        return 1

    quant_data = json.loads(quant_path.read_text(encoding="utf-8"))
    patch_log: list[dict[str, Any]] = []
    patches_path = bundle / "score" / "patches.json"
    if not args.no_patches and patches_path.exists():
        patches_doc = load_patches(bundle)
        quant_data, patch_log = apply_patches(quant_data, patches_doc)

    title = args.title if args.title is not None else (manifest.get("title") or bundle.name)
    composer = args.composer if args.composer is not None else manifest.get("composer", "")
    arranger = args.arranger if args.arranger is not None else manifest.get("arranger", "")
    key_name = args.key or mus.get("key_written") or "C"
    instrument = args.instrument or mus.get("instrument") or quant_data["analysis"].get("instrument") or "acoustic-guitar"
    layout = args.layout or mus.get("layout") or quant_data["analysis"].get("layout") or "guitar-linked-tab"
    style = args.style or mus.get("style") or quant_data["analysis"].get("style") or "auto"

    if style == "strum" and layout in ("guitar-linked-tab", "guitar-standard", "guitar-tab"):
        quant_data = simplify_strum_measures(quant_data, key_name=key_name)

    if args.sections is not None:
        sec_str_map = parse_sections_arg(args.sections)
    else:
        sec_str_map = mus.get("sections") or {}
    sec_marks = {int(k): v for k, v in sec_str_map.items()}

    try:
        tree = build_musicxml(
            quant_data,
            title=title,
            composer=composer,
            key_name=key_name,
            section_marks=sec_marks,
            layout=layout,
            instrument=instrument,
            arranger=arranger,
            style=style,
        )
    except ValueError as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    score_dir = bundle / "score"
    score_dir.mkdir(parents=True, exist_ok=True)
    out_xml = score_dir / f"{bundle.name}.musicxml"
    with open(out_xml, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(
            b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            b'"http://www.musicxml.org/dtds/partwise.dtd">\n'
        )
        tree.write(f, encoding="utf-8", xml_declaration=False)

    view_path = score_dir / "score_view.txt"
    view_path.write_text(render_compact_view(quant_data, sections=sec_marks), encoding="utf-8")

    manifest["title"] = title
    manifest["composer"] = composer
    manifest["arranger"] = arranger
    mus["instrument"] = instrument
    mus["key_written"] = key_name
    mus["layout"] = layout
    mus["style"] = style
    if sec_str_map:
        mus["sections"] = sec_str_map
    manifest["artifacts"]["musicxml"] = f"score/{bundle.name}.musicxml"
    manifest["artifacts"]["score_view_patched"] = "score/score_view.txt"
    stage_inputs = [quant_path] + ([patches_path] if patches_path.exists() and not args.no_patches else [])
    stage_params = {"title": title, "composer": composer, "arranger": arranger, "key": key_name, "layout": layout, "style": style, "instrument": instrument, "sections": sec_str_map}
    record_stage(manifest, "build_score", compute_stage_hash(stage_inputs, stage_params), stage_params)
    manifest["build_evidence"] = build_evidence(bundle)
    save_manifest(bundle, manifest)

    if args.json:
        emit_json(
            {
                "status": "ok",
                "musicxml": str(out_xml),
                "score_view": str(view_path),
                "instrument": instrument,
                "layout": layout,
                "key": key_name,
                "measures": len(quant_data["measures"]),
                "patches_applied": len(patch_log),
                "patch_warnings": [p for p in patch_log if "warning" in p],
            }
        )
    else:
        print(f"Wrote MusicXML score ({instrument} / {layout}, {len(quant_data['measures'])} bars): {out_xml}")
        if patch_log:
            print(f"Applied {len(patch_log)} patch(es) from score/patches.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
