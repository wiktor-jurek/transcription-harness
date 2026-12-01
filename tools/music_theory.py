#!/usr/bin/env python3
"""Canonical music theory utilities shared across extraction, engraving, and verification.

Single source of truth for:
- Guitar/string tunings (named + arbitrary pitch specs like "D2,A2,D3,G3,A3,D4")
- Key signatures, enharmonic spelling, and Krumhansl-Schmuckler key estimation
- Exact MusicXML duration decomposition (eliminating invalid note-type fallbacks)
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Mapping

# Pitch spelling tables indexed by MIDI pitch class (0=C .. 11=B)
SHARP_SPELL: list[tuple[str, int]] = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]

FLAT_SPELL: list[tuple[str, int]] = [
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]

NOTE_NAMES_SHARP: list[str] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT: list[str] = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

STEP_TO_SEMITONE: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Canonical key signatures: canonical key name -> MusicXML fifths (-7..+7)
KEY_FIFTHS: dict[str, int] = {
    "C": 0, "Am": 0,
    "G": 1, "Em": 1,
    "D": 2, "Bm": 2,
    "A": 3, "F#m": 3,
    "E": 4, "C#m": 4,
    "B": 5, "G#m": 5,
    "F#": 6, "D#m": 6,
    "C#": 7, "A#m": 7,
    "F": -1, "Dm": -1,
    "Bb": -2, "Gm": -2,
    "Eb": -3, "Cm": -3,
    "Ab": -4, "Fm": -4,
    "Db": -5, "Bbm": -5,
    "Gb": -6, "Ebm": -6,
    "Cb": -7, "Abm": -7,
}

# Canonical named tunings: string N (lowest) -> string 1 (highest), un-capoed pitches
# Stored as (step, alter, octave) so both MusicXML <staff-tuning> and MIDI stay 100% in sync.
TUNING_SPECS: dict[str, list[tuple[str, int, int]]] = {
    "EADGBE": [("E", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("E", 0, 4)],
    "DADGAD": [("D", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("A", 0, 3), ("D", 0, 4)],
    "DROP_D": [("D", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("E", 0, 4)],
    "DADGBE": [("D", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("E", 0, 4)],
    "DOUBLE_DROP_D": [("D", 0, 2), ("A", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("D", 0, 4)],
    "OPEN_D": [("D", 0, 2), ("A", 0, 2), ("D", 0, 3), ("F", 1, 3), ("A", 0, 3), ("D", 0, 4)],
    "OPEN_G": [("D", 0, 2), ("G", 0, 2), ("D", 0, 3), ("G", 0, 3), ("B", 0, 3), ("D", 0, 4)],
    "OPEN_C": [("C", 0, 2), ("G", 0, 2), ("C", 0, 3), ("G", 0, 3), ("C", 0, 4), ("E", 0, 4)],
    "CGDGAD": [("C", 0, 2), ("G", 0, 2), ("D", 0, 3), ("G", 0, 3), ("A", 0, 3), ("D", 0, 4)],
    "BASS_4": [("E", 0, 1), ("A", 0, 1), ("D", 0, 2), ("G", 0, 2)],
    "UKULELE": [("G", 0, 4), ("C", 0, 4), ("E", 0, 4), ("A", 0, 4)],
    "GDAE": [("G", 0, 3), ("D", 0, 4), ("A", 0, 4), ("E", 0, 5)],
    "MANDOLIN": [("G", 0, 3), ("D", 0, 4), ("A", 0, 4), ("E", 0, 5)],
}

# Standard General MIDI Drum Kit notation mapping (channel 10):
# part_key -> {midi, name, display_step, display_octave, notehead, stem, id}
DRUM_KIT_MAP: dict[str, dict[str, object]] = {
    "kick": {"midi": 36, "name": "Bass Drum 1", "display_step": "F", "display_octave": 4, "notehead": "normal", "stem": "down", "id": "P1-I36"},
    "snare": {"midi": 38, "name": "Acoustic Snare", "display_step": "C", "display_octave": 5, "notehead": "normal", "stem": "up", "id": "P1-I38"},
    "hihat_closed": {"midi": 42, "name": "Closed Hi-Hat", "display_step": "G", "display_octave": 5, "notehead": "x", "stem": "up", "id": "P1-I42"},
    "hihat_open": {"midi": 46, "name": "Open Hi-Hat", "display_step": "G", "display_octave": 5, "notehead": "circle-x", "stem": "up", "id": "P1-I46"},
    "tom_high": {"midi": 48, "name": "Hi-Mid Tom", "display_step": "E", "display_octave": 5, "notehead": "normal", "stem": "up", "id": "P1-I48"},
    "tom_mid": {"midi": 45, "name": "Low Tom", "display_step": "D", "display_octave": 5, "notehead": "normal", "stem": "up", "id": "P1-I45"},
    "tom_floor": {"midi": 41, "name": "Low Floor Tom", "display_step": "A", "display_octave": 4, "notehead": "normal", "stem": "down", "id": "P1-I41"},
    "crash": {"midi": 49, "name": "Crash Cymbal 1", "display_step": "A", "display_octave": 5, "notehead": "x", "stem": "up", "id": "P1-I49"},
    "ride": {"midi": 51, "name": "Ride Cymbal 1", "display_step": "F", "display_octave": 5, "notehead": "x", "stem": "up", "id": "P1-I51"},
}

DRUM_MIDI_TO_PART: dict[int, str] = {int(v["midi"]): k for k, v in DRUM_KIT_MAP.items()}

# Canonical instrument profiles: guide default backend, layout, pitch range, clef, and GM sound.
# Agents can expand this registry whenever adding support for new instrument families.
INSTRUMENT_PROFILES: dict[str, dict[str, object]] = {
    "acoustic-guitar": {
        "display_name": "Acoustic Guitar", "abbr": "Guit.", "sound": "pluck.guitar.acoustic",
        "midi_program": 26, "default_backend": "polyphonic", "default_layout": "guitar-linked-tab",
        "midi_range": (36, 88), "clef": "G-8vb", "tuning": "EADGBE",
    },
    "electric-guitar": {
        "display_name": "Electric Guitar", "abbr": "E.Guit.", "sound": "pluck.guitar.electric",
        "midi_program": 28, "default_backend": "polyphonic", "default_layout": "guitar-linked-tab",
        "midi_range": (36, 88), "clef": "G-8vb", "tuning": "EADGBE",
    },
    "bass-guitar": {
        "display_name": "Bass Guitar", "abbr": "Bass", "sound": "pluck.bass.electric",
        "midi_program": 34, "default_backend": "monophonic", "default_layout": "bass-tab",
        "midi_range": (28, 67), "clef": "F-8vb", "tuning": "BASS_4",
    },
    "ukulele": {
        "display_name": "Ukulele", "abbr": "Uke.", "sound": "pluck.ukulele",
        "midi_program": 25, "default_backend": "polyphonic", "default_layout": "guitar-linked-tab",
        "midi_range": (60, 88), "clef": "G", "tuning": "UKULELE",
    },
    "mandolin": {
        "display_name": "Mandolin", "abbr": "Mando.", "sound": "pluck.mandolin",
        "midi_program": 25, "default_backend": "polyphonic", "default_layout": "guitar-linked-tab",
        "midi_range": (55, 96), "clef": "G", "tuning": "GDAE",
    },
    "piano": {
        "display_name": "Piano", "abbr": "Pno.", "sound": "keyboard.piano",
        "midi_program": 1, "default_backend": "polyphonic", "default_layout": "piano-grand-staff",
        "midi_range": (21, 108), "clef": "grand",
    },
    "tin-whistle": {
        "display_name": "Tin Whistle", "abbr": "Whist.", "sound": "wind.flutes.whistle.tin",
        "midi_program": 79, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (72, 100), "clef": "G",
    },
    "flute": {
        "display_name": "Flute", "abbr": "Fl.", "sound": "wind.flutes.flute",
        "midi_program": 74, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (60, 98), "clef": "G",
    },
    "fiddle": {
        "display_name": "Fiddle / Violin", "abbr": "Vln.", "sound": "strings.violin",
        "midi_program": 41, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (55, 100), "clef": "G",
    },
    "violin": {
        "display_name": "Violin", "abbr": "Vln.", "sound": "strings.violin",
        "midi_program": 41, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (55, 100), "clef": "G",
    },
    "cello": {
        "display_name": "Cello", "abbr": "Vc.", "sound": "strings.cello",
        "midi_program": 43, "default_backend": "monophonic", "default_layout": "bass-staff",
        "midi_range": (36, 76), "clef": "F",
    },
    "voice": {
        "display_name": "Voice", "abbr": "Voc.", "sound": "voice.vocals",
        "midi_program": 53, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (45, 86), "clef": "G",
    },
    "saxophone": {
        "display_name": "Alto Saxophone", "abbr": "A.Sax.", "sound": "wind.reed.saxophone.alto",
        "midi_program": 66, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (49, 82), "clef": "G",
    },
    "trumpet": {
        "display_name": "Trumpet", "abbr": "Tpt.", "sound": "brass.trumpet",
        "midi_program": 57, "default_backend": "monophonic", "default_layout": "lead-sheet",
        "midi_range": (54, 86), "clef": "G",
    },
    "drum-kit": {
        "display_name": "Drumset", "abbr": "Dr.", "sound": "drum.group.set",
        "midi_program": 1, "midi_channel": 10, "default_backend": "percussion", "default_layout": "drum-kit",
        "midi_range": (35, 81), "clef": "percussion",
    },
    "percussion": {
        "display_name": "Percussion", "abbr": "Perc.", "sound": "drum.group.set",
        "midi_program": 1, "midi_channel": 10, "default_backend": "percussion", "default_layout": "drum-kit",
        "midi_range": (35, 81), "clef": "percussion",
    },
}


def resolve_instrument_profile(instrument: str) -> tuple[str, dict[str, object]]:
    """Match a free-form instrument name ('whistle', 'Irish tin whistle', 'drums', 'solo piano') to a canonical profile."""
    raw = (instrument or "acoustic-guitar").strip().lower()
    norm = re.sub(r"[\s_]+", "-", raw)
    if norm in INSTRUMENT_PROFILES:
        return norm, INSTRUMENT_PROFILES[norm]

    # Friendly keyword matching so users/agents can write natural instrument descriptions
    keyword_map = [
        (("drum", "percussion", "kit", "snare", "bodhran", "cajon"), "drum-kit"),
        (("whistle", "pennywhistle", "recorder", "ocarina"), "tin-whistle"),
        (("flute", "piccolo", "bansuri"), "flute"),
        (("fiddle",), "fiddle"),
        (("violin", "viola"), "violin"),
        (("cello", "double bass", "upright bass"), "cello"),
        (("bass guitar", "electric bass", "bass"), "bass-guitar"),
        (("piano", "keyboard", "rhodes", "synth", "harp", "accordion"), "piano"),
        (("ukulele", "uke"), "ukulele"),
        (("mandolin",), "mandolin"),
        (("electric guitar",), "electric-guitar"),
        (("guitar", "banjo", "bouzouki", "lute"), "acoustic-guitar"),
        (("vocal", "voice", "sing", "soprano", "alto", "tenor", "baritone"), "voice"),
        (("sax", "clarinet", "oboe"), "saxophone"),
        (("trumpet", "horn", "cornet", "brass"), "trumpet"),
    ]
    for keywords, key in keyword_map:
        if any(kw in raw for kw in keywords):
            return key, INSTRUMENT_PROFILES[key]

    return norm, {
        "display_name": instrument.strip().title() if instrument else "Instrument",
        "abbr": "Inst.",
        "sound": "keyboard.piano",
        "midi_program": 1,
        "default_backend": "polyphonic",
        "default_layout": "lead-sheet",
        "midi_range": (21, 108),
        "clef": "G",
    }

# Krumhansl-Schmuckler tonal profiles (C=0 .. B=11)
KS_MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KS_MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

_PITCH_RE = re.compile(r"^([A-Ga-g])([#b♯♭]?)(-?\d+)$")


def pitch_tuple_to_midi(step: str, alter: int, octave: int) -> int:
    return (octave + 1) * 12 + STEP_TO_SEMITONE[step.upper()] + alter


def name_to_pitch_tuple(name: str) -> tuple[str, int, int]:
    """Parse a pitch name like 'F#3', 'Bb2', 'D4' into (step, alter, octave)."""
    m = _PITCH_RE.match(name.strip())
    if not m:
        raise ValueError(f"Invalid pitch name: {name!r} (expected e.g. 'D2', 'F#3', 'Bb4')")
    step = m.group(1).upper()
    acc = m.group(2)
    alter = 1 if acc in ("#", "♯") else (-1 if acc in ("b", "♭") else 0)
    octave = int(m.group(3))
    return step, alter, octave


def name_to_midi(name: str) -> int:
    step, alter, octave = name_to_pitch_tuple(name)
    return pitch_tuple_to_midi(step, alter, octave)


def midi_to_pitch(midi: int, use_flats: bool = False) -> tuple[str, int, int]:
    spell = FLAT_SPELL if use_flats else SHARP_SPELL
    step, alter = spell[midi % 12]
    octave = (midi // 12) - 1
    return step, alter, octave


def midi_to_name(midi: int, use_flats: bool = False) -> str:
    names = NOTE_NAMES_FLAT if use_flats else NOTE_NAMES_SHARP
    return f"{names[midi % 12]}{(midi // 12) - 1}"


def tuning_spec_to_midi(spec: list[tuple[str, int, int]]) -> list[int]:
    return [pitch_tuple_to_midi(s, a, o) for (s, a, o) in spec]


TUNINGS: dict[str, list[int]] = {name: tuning_spec_to_midi(spec) for name, spec in TUNING_SPECS.items()}


def resolve_tuning(tuning_str: str) -> tuple[str, list[tuple[str, int, int]], list[int]]:
    """Resolve a named tuning ('DADGAD', 'Drop D') or custom pitch list ('D2,A2,D3,G3,A3,D4').

    Returns (canonical_label, tuning_spec_tuples, open_string_midis) ordered lowest string -> highest string.
    """
    raw = (tuning_str or "EADGBE").strip()
    norm = re.sub(r"[\s\-]+", "_", raw.upper())
    if norm in TUNING_SPECS:
        spec = TUNING_SPECS[norm]
        return norm, spec, tuning_spec_to_midi(spec)

    # Try custom comma/space-separated pitch tokens (e.g. "D2,A2,D3,G3,A3,D4")
    tokens = [tok for tok in re.split(r"[,\s]+", raw) if tok]
    if len(tokens) >= 4:
        try:
            spec = [name_to_pitch_tuple(tok) for tok in tokens]
            label = "".join(f"{s}{'#' if a == 1 else ('b' if a == -1 else '')}" for s, a, _ in spec)
            return label, spec, tuning_spec_to_midi(spec)
        except ValueError:
            pass

    raise ValueError(
        f"Unknown tuning {tuning_str!r}. Supported named tunings: {', '.join(sorted(TUNING_SPECS))} "
        "or pass explicit pitches lowest-to-highest like 'D2,A2,D3,G3,A3,D4'."
    )


def normalize_key_name(key_str: str) -> str:
    """Normalize key inputs like 'F# minor', 'f#m', 'E major', 'Bb' into canonical KEY_FIFTHS keys."""
    if not key_str:
        return "C"
    s = key_str.strip().replace("♯", "#").replace("♭", "b")
    m = re.match(r"^([A-Ga-g])([#b]?)\s*(m|min|minor|maj|major)?$", s, re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized key signature: {key_str!r}")
    tonic = m.group(1).upper() + (m.group(2) or "")
    qual = (m.group(3) or "").lower()
    is_minor = qual in ("m", "min", "minor")
    cand = f"{tonic}m" if is_minor else tonic
    if cand in KEY_FIFTHS:
        return cand
    # Enharmonic fallback (e.g., Gb minor -> F#m, D# major -> Eb)
    enharmonics = {
        "Gbm": "F#m", "Dbm": "C#m", "D#": "Eb", "G#": "Ab", "A#": "Bb",
        "E#": "F", "B#": "C", "Fb": "E", "Cb": "B", "E#m": "Fm", "B#m": "Cm",
    }
    if cand in enharmonics and enharmonics[cand] in KEY_FIFTHS:
        return enharmonics[cand]
    raise ValueError(f"Unsupported key signature: {key_str!r} (parsed {cand!r})")


def key_to_fifths_and_mode(key_str: str) -> tuple[str, int, str, bool]:
    """Return (canonical_key, fifths, mode, use_flats)."""
    canon = normalize_key_name(key_str)
    fifths = KEY_FIFTHS[canon]
    mode = "minor" if canon.endswith("m") else "major"
    use_flats = fifths < 0
    return canon, fifths, mode, use_flats


def diatonic_pitch_classes(key_str: str) -> set[int]:
    """Return the 7 diatonic pitch classes (0=C .. 11=B) for a major or natural minor key."""
    canon, _fifths, mode, _use_flats = key_to_fifths_and_mode(key_str)
    tonic_str = canon[:-1] if mode == "minor" else canon
    if tonic_str in NOTE_NAMES_SHARP:
        root = NOTE_NAMES_SHARP.index(tonic_str)
    else:
        root = NOTE_NAMES_FLAT.index(tonic_str)
    intervals = (0, 2, 3, 5, 7, 8, 10) if mode == "minor" else (0, 2, 4, 5, 7, 9, 11)
    return {(root + iv) % 12 for iv in intervals}


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return num / (den_x * den_y)


def estimate_key_candidates(
    pitch_class_counts: Mapping[str, float] | Iterable[tuple[str, float]] | list[float],
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Estimate top major/minor key candidates using Krumhansl-Schmuckler correlation."""
    vec = [0.0] * 12
    if isinstance(pitch_class_counts, list) and len(pitch_class_counts) == 12 and all(isinstance(v, (int, float)) for v in pitch_class_counts):
        vec = [float(v) for v in pitch_class_counts]
    else:
        items = pitch_class_counts.items() if isinstance(pitch_class_counts, Mapping) else pitch_class_counts
        for pc_name, count in items:
            s = str(pc_name).strip().replace("♯", "#").replace("♭", "b")
            # Strip trailing octave if accidentally passed
            s = re.sub(r"-?\d+$", "", s)
            if s in NOTE_NAMES_SHARP:
                vec[NOTE_NAMES_SHARP.index(s)] += float(count)
            elif s in NOTE_NAMES_FLAT:
                vec[NOTE_NAMES_FLAT.index(s)] += float(count)

    if sum(vec) <= 0:
        return []

    # Preferred tonic names per pitch class for major and minor keys
    major_names = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    minor_names = ["Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"]

    scored: list[dict[str, object]] = []
    for root in range(12):
        rotated = [vec[(root + i) % 12] for i in range(12)]
        r_maj = _pearson(rotated, KS_MAJOR_PROFILE)
        r_min = _pearson(rotated, KS_MINOR_PROFILE)
        scored.append({"key": major_names[root], "mode": "major", "correlation": round(r_maj, 4)})
        scored.append({"key": minor_names[root], "mode": "minor", "correlation": round(r_min, 4)})

    scored.sort(key=lambda item: float(item["correlation"]), reverse=True)
    return scored[:top_k]


def split_duration_to_xml(dur_divs: int, divisions: int = 2) -> list[tuple[int, str, bool]]:
    """Decompose any positive integer duration (in MusicXML divisions) into valid (divs, type, dotted) chunks.

    Guarantees sum(chunk_divs) == dur_divs for any dur_divs >= 1.
    Supports divisions=2 (1 div = eighth) and divisions=4 (1 div = 16th).
    """
    if dur_divs <= 0:
        raise ValueError(f"Duration must be positive, got {dur_divs}")

    if divisions == 2:
        # 2 divs = quarter note
        table = [
            (8, "whole", False),
            (6, "half", True),
            (4, "half", False),
            (3, "quarter", True),
            (2, "quarter", False),
            (1, "eighth", False),
        ]
    elif divisions == 4:
        # 4 divs = quarter note
        table = [
            (16, "whole", False),
            (12, "half", True),
            (8, "half", False),
            (6, "quarter", True),
            (4, "quarter", False),
            (3, "eighth", True),
            (2, "eighth", False),
            (1, "16th", False),
        ]
    else:
        raise ValueError(f"Unsupported MusicXML divisions={divisions}; expected 2 or 4")

    chunks: list[tuple[int, str, bool]] = []
    rem = dur_divs
    while rem > 0:
        for d, note_type, dotted in table:
            if d <= rem:
                chunks.append((d, note_type, dotted))
                rem -= d
                break
    return chunks


def parse_meter(meter_str: str) -> tuple[int, int]:
    parts = meter_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid meter {meter_str!r}; expected NUM/DEN like '9/8' or '4/4'")
    num, den = int(parts[0]), int(parts[1])
    if num <= 0 or den not in (2, 4, 8, 16):
        raise ValueError(f"Unsupported meter {meter_str!r}")
    return num, den


def slots_per_measure(meter_num: int, meter_den: int, subdivision: int = 8) -> int:
    """Number of grid slots per bar for subdivision=8 (eighths) or 16 (sixteenths)."""
    if subdivision not in (8, 16):
        raise ValueError(f"Unsupported subdivision={subdivision}; expected 8 or 16")
    val = meter_num * (subdivision / meter_den)
    if abs(val - round(val)) > 1e-6:
        raise ValueError(f"Meter {meter_num}/{meter_den} does not divide evenly into 1/{subdivision} slots")
    return int(round(val))


def beat_group_slots(meter_num: int, meter_den: int, subdivision: int = 8) -> int:
    """Default beaming/beat-group size in grid slots (e.g., 3 eighths in 9/8 or 6/8; 2 eighths in 4/4)."""
    scale = subdivision // 8  # 1 for 8th grid, 2 for 16th grid
    if meter_den == 8 and meter_num % 3 == 0:
        return 3 * scale
    return 2 * scale
