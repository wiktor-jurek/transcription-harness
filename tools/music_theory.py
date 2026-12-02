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
    elif divisions in (3, 6):
        types = [(4.0, "whole"), (2.0, "half"), (1.0, "quarter"), (0.5, "eighth"), (0.25, "16th")]
        table = []
        triplets = []
        for quarters, name in types:
            for stretch, dotted in ((1.5, True), (1.0, False)):
                nominal = quarters * stretch * divisions
                if nominal.is_integer():
                    table.append((int(nominal), name, dotted))
            triplet = quarters * divisions * 2 / 3
            if triplet.is_integer() and triplet > 0:
                triplets.append((int(triplet), name, False))
        table = sorted(table, reverse=True) + triplets
    else:
        raise ValueError(f"Unsupported MusicXML divisions={divisions}")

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
    if subdivision not in (8, 12, 16, 24):
        raise ValueError(f"Unsupported subdivision={subdivision}; expected 8, 12, 16 or 24")
    val = meter_num * (subdivision / meter_den)
    if abs(val - round(val)) > 1e-6:
        raise ValueError(f"Meter {meter_num}/{meter_den} does not divide evenly into 1/{subdivision} slots")
    return int(round(val))


def single_glyph_span(pos: int, span: int, group: int, divisions: int, bar: int) -> int:
    """Longest prefix of a sustained note, starting at `pos`, that convention writes as ONE note value.

    Units are grid slots/divisions throughout; `group` is one beat (group) and `bar` the bar length. Returns 0
    when the note should stay tied beat by beat. Rules: it must start on a beat, cover >= 2 beats, map to a
    single (optionally dotted) value, and not hide the middle of an even-beat bar unless it starts the bar
    (4/4: half on 1 or 3, dotted half / whole from 1; 6/8, 9/8: dotted half on a beat; 12/8: on groups 1 and 3).
    """
    if group <= 0 or pos % group or span < 2 * group:
        return 0
    beat, beats_in_bar = pos // group, bar // group
    for k in range(min(span // group, beats_in_bar - beat), 1, -1):
        mid = beats_in_bar // 2
        if beats_in_bar % 2 == 0 and beats_in_bar >= 4 and beat != 0 and beat < mid < beat + k:
            continue
        if len(split_duration_to_xml(k * group, divisions)) == 1:
            return k * group
    return 0


def beat_group_slots(meter_num: int, meter_den: int, subdivision: int = 8) -> int:
    """Default beaming/beat-group size in grid slots (e.g., 3 eighths in 9/8 or 6/8; 2 eighths in 4/4)."""
    if meter_den == 8 and meter_num % 3 == 0:
        return int(3 * subdivision / 8)
    return subdivision // 4


# Chord quality templates: (musicxml_kind, display_suffix, intervals_from_root, complexity_penalty)
CHORD_TEMPLATES: list[tuple[str, str, tuple[int, ...], float]] = [
    ("major", "", (0, 4, 7), 0.0),
    ("minor", "m", (0, 3, 7), 0.0),
    ("dominant", "7", (0, 4, 7, 10), 0.16),
    ("minor-seventh", "m7", (0, 3, 7, 10), 0.18),
    ("major-seventh", "maj7", (0, 4, 7, 11), 0.22),
    ("suspended-fourth", "sus4", (0, 5, 7), 0.20),
    ("suspended-second", "sus2", (0, 2, 7), 0.20),
    ("power", "5", (0, 7), 0.24),
    ("diminished", "dim", (0, 3, 6), 0.22),
]

# Standard EADGBE idiomatic open / low-position voicings: chord_name -> {string_1to6: fret}
OPEN_GUITAR_SHAPES: dict[str, dict[int, int]] = {
    "G": {6: 3, 5: 2, 4: 0, 3: 0, 2: 0, 1: 3},
    "C": {5: 3, 4: 2, 3: 0, 2: 1, 1: 0},
    "D": {4: 0, 3: 2, 2: 3, 1: 2},
    "Em": {6: 0, 5: 2, 4: 2, 3: 0, 2: 0, 1: 0},
    "Am": {5: 0, 4: 2, 3: 2, 2: 1, 1: 0},
    "E": {6: 0, 5: 2, 4: 2, 3: 1, 2: 0, 1: 0},
    "A": {5: 0, 4: 2, 3: 2, 2: 2, 1: 0},
    "Dm": {4: 0, 3: 2, 2: 3, 1: 1},
    "F": {6: 1, 5: 3, 4: 3, 3: 2, 2: 1, 1: 1},
    "Bm": {5: 2, 4: 4, 3: 4, 2: 3, 1: 2},
    "A7": {5: 0, 4: 2, 3: 0, 2: 2, 1: 0},
    "D7": {4: 0, 3: 2, 2: 1, 1: 2},
    "E7": {6: 0, 5: 2, 4: 0, 3: 1, 2: 0, 1: 0},
    "G7": {6: 3, 5: 2, 4: 0, 3: 0, 2: 0, 1: 1},
    "C7": {5: 3, 4: 2, 3: 3, 2: 1, 1: 0},
    "B7": {5: 2, 4: 1, 3: 2, 2: 0, 1: 2},
    "Am7": {5: 0, 4: 2, 3: 0, 2: 1, 1: 0},
    "Em7": {6: 0, 5: 2, 4: 2, 3: 0, 2: 3, 1: 0},
    "Dm7": {4: 0, 3: 2, 2: 1, 1: 1},
    "G/B": {5: 2, 4: 0, 3: 0, 2: 0, 1: 3},
    "D/F#": {6: 2, 4: 0, 3: 2, 2: 3, 1: 2},
    "C/G": {6: 3, 5: 3, 4: 2, 3: 0, 2: 1, 1: 0},
}


def detect_chord_symbol(
    pc_weights: Mapping[int, float],
    bass_pc: int | None = None,
    key_name: str = "C",
) -> dict[str, object] | None:
    """Infer the best MusicXML chord symbol from weighted pitch classes (0=C..11=B).

    Returns dict with keys: root_step, root_alter, kind, suffix, text, bass_step, bass_alter, score.
    """
    total = sum(float(v) for v in pc_weights.values() if float(v) > 0)
    if total <= 0:
        return None

    _canon, _fifths, _mode, use_flats = key_to_fifths_and_mode(key_name)
    diatonic = diatonic_pitch_classes(key_name)
    spell_table = FLAT_SPELL if use_flats else SHARP_SPELL

    best_score = -1e9
    best: dict[str, object] | None = None

    for root in range(12):
        for xml_kind, suffix, intervals, comp_pen in CHORD_TEMPLATES:
            tones = {(root + iv) % 12 for iv in intervals}
            matched = sum(float(pc_weights.get(pc, 0.0)) for pc in tones)
            coverage = matched / total
            # Reward distinct chord tones actually present (prevents 1-note power chords beating full triads)
            present_tones = sum(1 for pc in tones if float(pc_weights.get(pc, 0.0)) > 0.08 * total)
            completeness = present_tones / len(tones)
            # Strong bonus when the bass pitch is the chord root (or a chord tone for slash chords)
            bass_bonus = 0.0
            if bass_pc is not None:
                if bass_pc == root:
                    bass_bonus = 0.24
                elif bass_pc in tones:
                    bass_bonus = 0.08
                else:
                    bass_bonus = -0.14
            # Gentle diatonic preference so strummy songs spell G/C/D/Em/Am cleanly over accidental ghosts
            diatonic_bonus = 0.10 if tones.issubset(diatonic) else -0.05
            score = 0.68 * coverage + 0.24 * completeness + bass_bonus + diatonic_bonus - comp_pen
            if score > best_score:
                best_score = score
                r_step, r_alter = spell_table[root]
                r_str = r_step + ("#" if r_alter == 1 else ("b" if r_alter == -1 else ""))
                # Add slash bass only for clear first/second inversions on triads
                bass_step: str | None = None
                bass_alter = 0
                text = f"{r_str}{suffix}"
                if (
                    bass_pc is not None
                    and bass_pc != root
                    and bass_pc in tones
                    and xml_kind in ("major", "minor")
                    and float(pc_weights.get(bass_pc, 0.0)) >= 0.30 * total
                ):
                    b_step, b_alt = spell_table[bass_pc]
                    b_str = b_step + ("#" if b_alt == 1 else ("b" if b_alt == -1 else ""))
                    bass_step, bass_alter = b_step, b_alt
                    text = f"{r_str}{suffix}/{b_str}"
                best = {
                    "root_pc": root,
                    "root_step": r_step,
                    "root_alter": r_alter,
                    "kind": xml_kind,
                    "suffix": suffix,
                    "text": text,
                    "bass_step": bass_step,
                    "bass_alter": bass_alter,
                    "chord_pcs": sorted(tones),
                    "score": round(float(score), 4),
                }

    if best is None or float(best["score"]) < 0.45:
        return None
    return best


def infer_measure_chords(
    measures: list[dict[str, object]],
    key_name: str = "C",
) -> dict[tuple[int, int], dict[str, object]]:
    """Infer chord symbols keyed by (measure_number, slot_index_0based) for a piece.

    Evaluates each bar as a whole and also checks if beats 3-4 clearly shift to a new chord,
    suppressing redundant repeats when the chord matches the previous harmony.
    """
    raw_spans: list[tuple[int, int, dict[str, object] | None]] = []

    def _window_chord(slots_slice: list[dict[str, object]]) -> dict[str, object] | None:
        pc_w: dict[int, float] = {}
        bass_votes: dict[int, float] = {}
        for idx, sl in enumerate(slots_slice):
            notes = sl.get("notes", [])  # type: ignore[assignment]
            if not notes:
                continue
            notes_sorted = sorted(notes, key=lambda n: int(n["written_midi"]))  # type: ignore[index]
            beat_w = 1.4 if idx == 0 else 1.0
            for j, n in enumerate(notes_sorted):
                midi = int(n["written_midi"])  # type: ignore[index]
                amp = float(n.get("amplitude", 0.6))  # type: ignore[union-attr]
                dur = min(4.0, float(n.get("dur_slots", 1)))  # type: ignore[union-attr]
                w = amp * (0.6 + 0.25 * dur) * beat_w * (1.5 if j == 0 else 1.0)
                pc = midi % 12
                pc_w[pc] = pc_w.get(pc, 0.0) + w
                if j == 0 and midi <= 55:
                    bass_votes[pc] = bass_votes.get(pc, 0.0) + w * (1.6 if idx == 0 else 1.0)
        if not pc_w:
            return None
        bass_pc = max(bass_votes.items(), key=lambda kv: kv[1])[0] if bass_votes else None
        return detect_chord_symbol(pc_w, bass_pc=bass_pc, key_name=key_name)

    for m in measures:
        m_num = int(m["measure"])  # type: ignore[arg-type]
        slots: list[dict[str, object]] = m.get("slots", [])  # type: ignore[assignment]
        if not slots:
            continue
        half = len(slots) // 2
        whole_c = _window_chord(slots)
        if half >= 2:
            c1 = _window_chord(slots[:half])
            c2 = _window_chord(slots[half:])
            # Emit a mid-bar chord change only when both halves are confident, distinct, and clearly beat whole-bar fit
            if (
                c1
                and c2
                and c1["text"] != c2["text"]
                and float(c1["score"]) >= 0.78
                and float(c2["score"]) >= 0.78
                and whole_c is not None
                and (0.5 * (float(c1["score"]) + float(c2["score"])) - float(whole_c["score"])) >= 0.14
            ):
                raw_spans.append((m_num, 0, c1))
                raw_spans.append((m_num, half, c2))
                continue
        raw_spans.append((m_num, 0, whole_c))

    # Deduplicate consecutive identical chord labels so sheet music stays clean
    chords: dict[tuple[int, int], dict[str, object]] = {}
    last_text: str | None = None
    for m_num, s_idx, ch in raw_spans:
        if ch is None:
            continue
        text = str(ch["text"])
        if text != last_text:
            chords[(m_num, s_idx)] = ch
            last_text = text
    return chords
