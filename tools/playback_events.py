"""Compare engraved events with MIDI playback in quarter-note coordinates."""

from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import pretty_midi


_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def musicxml_events(xml_path: Path) -> list[tuple[int, float, float]]:
    root = ET.parse(xml_path).getroot()
    instruments = {
        instrument.get("id"): int(instrument.findtext("midi-unpitched")) - 1
        for instrument in root.findall("./part-list/score-part/midi-instrument")
        if instrument.find("midi-unpitched") is not None
    }
    events = []
    for part in root.findall("part"):
        divisions = 1
        transpose = 0
        bar_start = 0.0
        ties = {}
        tab_staves = {
            clef.get("number", "1")
            for clef in part.findall("./measure/attributes/clef")
            if clef.findtext("sign") == "TAB"
        }
        linked_tab = bool(tab_staves) and any(
            clef.findtext("sign") != "TAB" for clef in part.findall("./measure/attributes/clef")
        )
        for measure in part.findall("measure"):
            cursor = last_onset = bar_end = bar_start
            for child in measure:
                if child.tag == "attributes":
                    divisions = int(child.findtext("divisions", str(divisions)))
                    transposition = child.find("transpose")
                    if transposition is not None:
                        transpose = int(transposition.findtext("chromatic", "0")) + 12 * int(
                            transposition.findtext("octave-change", "0")
                        )
                elif child.tag in ("backup", "forward"):
                    delta = int(child.findtext("duration", "0")) / divisions
                    cursor += delta if child.tag == "forward" else -delta
                    bar_end = max(bar_end, cursor)
                elif child.tag == "note" and child.find("grace") is None:
                    duration = int(child.findtext("duration", "0")) / divisions
                    if child.find("chord") is None:
                        last_onset = cursor
                        cursor += duration
                        bar_end = max(bar_end, cursor)
                    staff = child.findtext("staff", "1")
                    if linked_tab and staff in tab_staves:
                        continue
                    pitch = child.find("pitch")
                    instrument = child.find("instrument")
                    if pitch is not None:
                        midi = (
                            12 * (int(pitch.findtext("octave")) + 1)
                            + _STEPS[pitch.findtext("step")]
                            + int(pitch.findtext("alter", "0"))
                            + transpose
                        )
                    elif instrument is not None and instrument.get("id") in instruments:
                        midi = instruments[instrument.get("id")]
                    else:
                        continue
                    key = (staff, child.findtext("voice", "1"), midi)
                    types = {tie.get("type") for tie in child.findall("tie")}
                    start = ties.pop(key, last_onset) if "stop" in types else last_onset
                    if "start" in types:
                        ties[key] = start
                    else:
                        events.append((midi, start, last_onset + duration))
            bar_start = bar_end
    return events


def midi_events(midi: pretty_midi.PrettyMIDI) -> list[tuple[int, float, float]]:
    return [
        (note.pitch, midi.time_to_tick(note.start) / midi.resolution, midi.time_to_tick(note.end) / midi.resolution)
        for part in midi.instruments
        for note in part.notes
    ]


def compare_events(expected, rendered, onset_tolerance: float = 0.08) -> dict:
    """Match same-pitch events in order. Report offsets separately from attacks."""
    by_pitch = defaultdict(list)
    for pitch, start, end in rendered:
        by_pitch[pitch].append((start, end))
    for notes in by_pitch.values():
        notes.sort(reverse=True)

    missing = []
    extra = []
    offset_mismatches = 0
    for pitch, start, end in sorted(expected, key=lambda event: event[1]):
        available = by_pitch[pitch]
        while available and available[-1][0] < start - onset_tolerance:
            earlier, _ = available.pop()
            extra.append((pitch, round(earlier, 4)))
        if not available or available[-1][0] > start + onset_tolerance:
            missing.append((pitch, round(start, 4)))
            continue
        _, actual_end = available.pop()
        if abs(actual_end - end) > max(0.08, (end - start) * 0.20):
            offset_mismatches += 1
    extra.extend((pitch, round(start, 4)) for pitch, notes in by_pitch.items() for start, _ in notes)
    matches = len(expected) - len(missing)
    return {
        "expected_events": len(expected),
        "rendered_events": len(rendered),
        "matched_events": matches,
        "missing_event_count": len(missing),
        "extra_event_count": len(extra),
        "offset_mismatch_count": offset_mismatches,
        "missing_events": missing[:12],
        "extra_events": extra[:12],
    }
