from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from music_theory import (
    TUNING_SPECS,
    TUNINGS,
    estimate_key_candidates,
    key_to_fifths_and_mode,
    midi_to_name,
    name_to_midi,
    normalize_key_name,
    resolve_tuning,
    split_duration_to_xml,
)


def test_named_and_custom_tunings_stay_in_sync() -> None:
    assert set(TUNINGS.keys()) == set(TUNING_SPECS.keys())
    assert "CGDGAD" in TUNINGS
    label, spec, midis = resolve_tuning("CGDGAD")
    assert label == "CGDGAD"
    assert len(spec) == 6
    assert midis == [36, 43, 50, 55, 57, 62]

    # Arbitrary custom tuning string
    c_label, c_spec, c_midis = resolve_tuning("D2,A2,D3,G3,A3,D4")
    assert c_label == "DADGAD"
    assert c_midis == TUNINGS["DADGAD"]
    assert len(c_spec) == 6


def test_key_normalization_and_fifths() -> None:
    assert normalize_key_name("F# minor") == "F#m"
    assert normalize_key_name("E minor") == "Em"
    assert normalize_key_name("Bb major") == "Bb"
    canon, fifths, mode, use_flats = key_to_fifths_and_mode("F# minor")
    assert (canon, fifths, mode, use_flats) == ("F#m", 3, "minor", False)
    canon2, fifths2, mode2, use_flats2 = key_to_fifths_and_mode("Gm")
    assert (canon2, fifths2, mode2, use_flats2) == ("Gm", -2, "minor", True)


def test_krumhansl_schmuckler_key_estimation() -> None:
    # Written pitch classes from Farewell to Whalley Range (F# minor in DADGAD)
    pcs = {"B": 62, "A": 45, "C#": 42, "F#": 41, "E": 37, "D": 22, "G#": 6}
    cands = estimate_key_candidates(pcs, top_k=3)
    top_keys = [c["key"] for c in cands]
    assert "F#m" in top_keys or "Bm" in top_keys or "A" in top_keys
    assert cands[0]["correlation"] > 0.5


@pytest.mark.parametrize("divisions", [2, 4])
def test_split_duration_to_xml_exhaustive(divisions: int) -> None:
    valid_types = {"whole", "half", "quarter", "eighth", "16th"}
    for d in range(1, 17):
        chunks = split_duration_to_xml(d, divisions=divisions)
        assert sum(c[0] for c in chunks) == d
        for _dur, ntype, _dot in chunks:
            assert ntype in valid_types
    # Specifically check the previously broken d=5 case in divisions=2
    chunks_5 = split_duration_to_xml(5, divisions=2)
    assert sum(c[0] for c in chunks_5) == 5
    assert len(chunks_5) == 2


def test_midi_name_roundtrip() -> None:
    for midi in (38, 45, 50, 54, 60, 66, 73):
        assert name_to_midi(midi_to_name(midi)) == midi
