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
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import (
    VALID_LAYOUTS,
    compute_stage_hash,
    emit_error,
    emit_json,
    load_manifest,
    parse_sections_arg,
    record_stage,
    save_manifest,
)
from music_theory import (
    DRUM_KIT_MAP,
    DRUM_MIDI_TO_PART,
    beat_group_slots,
    key_to_fifths_and_mode,
    midi_to_pitch,
    parse_meter,
    resolve_instrument_profile,
    resolve_tuning,
    split_duration_to_xml,
)
from score_ir import apply_patches, load_patches, render_compact_view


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
            if respect_extracted_dur:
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

    # Single-glyph multi-beat durations allowed on beat boundaries in simple meters (half, dotted-half, whole)
    whole_durs = {2 * divisions, 3 * divisions, 4 * divisions}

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
            # In simple meters (3/4, 4/4, 2/4), keep on-beat half / dotted-half / whole notes unsplit
            # (never crossing the midpoint of a 4/4 bar from beat 2 into beat 3).
            crosses_44_mid = meter_den == 4 and meter_num == 4 and pos == group_size and (pos + rem) > 2 * group_size
            if meter_den == 4 and pos == g_start and rem in whole_durs and not crosses_44_mid:
                take = rem
            else:
                take = min(rem, room)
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate a measure into Voice 1 (upper/melody/RH/hands) and Voice 2 (bass/drone/LH/feet)."""
    bar_slots = len(slots)
    group_size = beat_group_slots(meter_num, meter_den, subdivision)
    divisions = 4 if subdivision == 16 else 2

    v1_slots: list[list[dict[str, Any]]] = [[] for _ in range(bar_slots)]
    v2_slots: list[list[dict[str, Any]]] = [[] for _ in range(bar_slots)]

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

        if layout in ("lead-sheet", "bass-staff", "bass-tab"):
            v1_slots[i].append(notes[-1])
            continue

        if layout == "piano-grand-staff":
            rh = [n for n in notes if n["written_midi"] >= 60]
            lh = [n for n in notes if n["written_midi"] < 60]
            v1_slots[i].extend(rh)
            v2_slots[i].extend(lh)
            continue

        # Guitar layouts
        if len(notes) > 4:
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

    is_drum = layout == "drum-kit"
    return (
        _pack_voice_with_ties(
            v1_slots,
            group_size=group_size,
            divisions=divisions,
            respect_extracted_dur=not is_drum,
            allow_ties=not is_drum,
            meter_num=meter_num,
            meter_den=meter_den,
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
        if i == 0 or ev["kind"] != "chord" or ev["tie_stop"]:
            continue
        prev_ev = events[i - 1]
        if prev_ev["kind"] != "chord" or not prev_ev["notes"]:
            continue

        span_num = 1
        for j, note in enumerate(ev["notes"]):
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
) -> None:
    """Emit MusicXML <note> elements (pitched or unpitched percussion, ties, beaming, TAB tech, articulations)."""
    eighth_divs = divisions // 2
    pair_starts, pair_stops = ({}, {}) if is_percussion else _collect_paired_articulations(events)

    for i, ev in enumerate(events):
        dur = ev["dur"]
        note_type = ev["note_type"]
        dotted = ev["dotted"]

        if ev["kind"] == "rest":
            n_el = ET.SubElement(measure_el, "note")
            ET.SubElement(n_el, "rest")
            ET.SubElement(n_el, "duration").text = str(dur)
            ET.SubElement(n_el, "voice").text = str(voice_num)
            ET.SubElement(n_el, "type").text = note_type
            if dotted:
                ET.SubElement(n_el, "dot")
            ET.SubElement(n_el, "staff").text = str(staff_num)
            continue

        beam1 = _beam_level_state(events, i, max_dur=eighth_divs) if not include_tab_tech else None
        beam2 = _beam_level_state(events, i, max_dur=1) if (divisions == 4 and not include_tab_tech) else None

        for j, note in enumerate(ev["notes"]):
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
            if ev["tie_stop"]:
                ET.SubElement(n_el, "tie", type="stop")
            if ev["tie_start"]:
                ET.SubElement(n_el, "tie", type="start")

            ET.SubElement(n_el, "voice").text = str(voice_num)
            ET.SubElement(n_el, "type").text = note_type
            if dotted:
                ET.SubElement(n_el, "dot")
            if not include_tab_tech and stem_dir:
                ET.SubElement(n_el, "stem").text = stem_dir
            if drum_spec is not None and str(drum_spec["notehead"]) != "normal":
                ET.SubElement(n_el, "notehead").text = str(drum_spec["notehead"])
            ET.SubElement(n_el, "staff").text = str(staff_num)

            if j == 0 and not include_tab_tech:
                if beam1:
                    ET.SubElement(n_el, "beam", number="1").text = beam1
                if beam2:
                    ET.SubElement(n_el, "beam", number="2").text = beam2

            art = None if (is_percussion or ev["tie_stop"]) else note.get("articulation")
            note_starts = pair_starts.get((i, j), [])
            note_stops = pair_stops.get((i, j), [])
            simple_art_tag = _SIMPLE_ARTICULATION_TAGS.get(str(art)) if art else None
            has_bend = (art == "bend") and include_tab_tech
            has_tied_notations = ev["tie_stop"] or ev["tie_start"]
            has_tech = (
                (include_tab_tech and note.get("string") is not None and note.get("fret") is not None)
                or has_bend
                or (include_tab_tech and any(a in ("hammer_on", "pull_off") for a, _ in [*note_starts, *note_stops]))
            )
            has_notations = has_tied_notations or has_tech or bool(note_starts) or bool(note_stops) or bool(simple_art_tag)

            if has_notations:
                notations = ET.SubElement(n_el, "notations")
                if ev["tie_stop"]:
                    ET.SubElement(notations, "tied", type="stop")
                if ev["tie_start"]:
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


def build_musicxml(
    quant_data: dict[str, Any],
    title: str,
    composer: str,
    key_name: str,
    section_marks: dict[int, str] | None = None,
    layout: str = "guitar-linked-tab",
    instrument: str | None = None,
    arranger: str = "",
) -> ET.ElementTree:
    if layout not in VALID_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; expected one of {sorted(VALID_LAYOUTS)}")

    analysis = quant_data["analysis"]
    measures = quant_data["measures"]
    meter_num, meter_den = parse_meter(analysis["meter"])
    subdivision = int(analysis.get("subdivision", 8))
    divisions = 4 if subdivision == 16 else 2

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
    bar_divs = int(round(meter_num * (subdivision / meter_den)))

    for idx, m in enumerate(measures):
        m_num = int(m["measure"])
        m_el = ET.SubElement(part, "measure", number=str(m_num))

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

            if capo > 0:
                tr = ET.SubElement(attrs, "transpose")
                ET.SubElement(tr, "diatonic").text = "0"
                ET.SubElement(tr, "chromatic").text = str(capo)

            direction = ET.SubElement(m_el, "direction", placement="above")
            dt = ET.SubElement(direction, "direction-type")
            met = ET.SubElement(dt, "metronome")
            if meter_den == 8 and meter_num % 3 == 0:
                ET.SubElement(met, "beat-unit").text = "quarter"
                ET.SubElement(met, "beat-unit-dot")
                ET.SubElement(met, "per-minute").text = str(display_bpm)
            else:
                ET.SubElement(met, "beat-unit").text = "quarter"
                ET.SubElement(met, "per-minute").text = str(display_bpm)
            ET.SubElement(direction, "staff").text = "1"
            ET.SubElement(direction, "sound", tempo=str(quarter_bpm))

            if is_fretted:
                d2 = ET.SubElement(m_el, "direction", placement="above")
                dt2 = ET.SubElement(d2, "direction-type")
                capo_label = f"Tuning: {tuning_label}" + (f" — Capo {capo}" if capo > 0 else "")
                ET.SubElement(dt2, "words", **{"font-weight": "bold"}).text = capo_label
                ET.SubElement(d2, "staff").text = "1"

        if section_marks and m_num in section_marks:
            d_sec = ET.SubElement(m_el, "direction", placement="above")
            dt_sec = ET.SubElement(d_sec, "direction-type")
            ET.SubElement(dt_sec, "rehearsal").text = section_marks[m_num]
            ET.SubElement(d_sec, "staff").text = "1"

        v1_events, v2_events = split_voice_events(
            m["slots"], meter_num, meter_den, subdivision=subdivision, layout=layout
        )
        has_v2 = any(e["kind"] == "chord" for e in v2_events)

        if layout in ("guitar-linked-tab", "bass-tab"):
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=False, stem_dir="up", divisions=divisions)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=1, voice_num=2, use_flats=use_flats, include_tab_tech=False, stem_dir="down", divisions=divisions)

            ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
            add_events_to_measure(m_el, v1_events, staff_num=2, voice_num=5, use_flats=use_flats, include_tab_tech=True, stem_dir=None, divisions=divisions)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=2, voice_num=6, use_flats=use_flats, include_tab_tech=True, stem_dir=None, divisions=divisions)

        elif layout == "guitar-standard":
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=False, stem_dir="up", divisions=divisions)
            if has_v2:
                ET.SubElement(ET.SubElement(m_el, "backup"), "duration").text = str(bar_divs)
                add_events_to_measure(m_el, v2_events, staff_num=1, voice_num=2, use_flats=use_flats, include_tab_tech=False, stem_dir="down", divisions=divisions)

        elif layout == "guitar-tab":
            add_events_to_measure(m_el, v1_events, staff_num=1, voice_num=1, use_flats=use_flats, include_tab_tech=True, stem_dir=None, divisions=divisions)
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
    if sec_str_map:
        mus["sections"] = sec_str_map
    manifest["artifacts"]["musicxml"] = f"score/{bundle.name}.musicxml"
    manifest["artifacts"]["score_view_patched"] = "score/score_view.txt"
    stage_inputs = [quant_path] + ([patches_path] if patches_path.exists() and not args.no_patches else [])
    stage_params = {"title": title, "composer": composer, "arranger": arranger, "key": key_name, "layout": layout, "instrument": instrument, "sections": sec_str_map}
    record_stage(manifest, "build_score", compute_stage_hash(stage_inputs, stage_params), stage_params)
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
