"""Accuracy fixes from the Tune Companion field trial: stem routing, compound meters, modal keys, tempo marks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_score import visible_tempo_marks
from extract_audio import DEFAULT_ROFORMER_MODEL, choose_separation
from extract_notes import classify_beat_division, grid_onset_collisions, ioi_tatum
from music_theory import diatonic_pitch_classes, estimate_key_candidates, key_to_fifths_and_mode, normalize_key_name
from review_score import _audit_unconfirmed_facts

# ---------------------------------------------------------------------------
# Stem routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("instrument", "model", "separator", "roformer", "expected"),
    [
        ("flute", None, "auto", True, ("demucs", "htdemucs_6s")),  # melody over accompaniment
        ("acoustic-guitar", None, "auto", True, ("demucs", "htdemucs_6s")),
        ("voice", None, "auto", True, ("roformer", DEFAULT_ROFORMER_MODEL)),
        ("voice", None, "auto", False, ("demucs", "htdemucs")),
        ("drum-kit", None, "auto", True, ("demucs", "htdemucs")),
        ("flute", "htdemucs", "auto", True, ("demucs", "htdemucs")),  # explicit model wins
        ("flute", None, "roformer", True, ("roformer", DEFAULT_ROFORMER_MODEL)),
    ],
)
def test_mix_separation_follows_the_instrument(instrument, model, separator, roformer, expected) -> None:
    assert choose_separation(instrument, model, separator, roformer) == expected


# ---------------------------------------------------------------------------
# Modal keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "canon", "fifths", "mode"),
    [
        ("E dorian", "Edor", 2, "dorian"),
        ("Amix", "Amix", 2, "mixolydian"),
        ("G Mixolydian", "Gmix", 0, "mixolydian"),
        ("D", "D", 2, "major"),
        ("E aeolian", "Em", 1, "minor"),
        ("f#m", "F#m", 3, "minor"),
    ],
)
def test_modal_key_names_map_to_their_signature(name, canon, fifths, mode) -> None:
    assert key_to_fifths_and_mode(name)[:3] == (canon, fifths, mode)


def test_modal_key_diatonic_set_is_the_parent_scale() -> None:
    assert diatonic_pitch_classes("Edor") == diatonic_pitch_classes("D")
    with pytest.raises(ValueError):
        normalize_key_name("H dorian")


def _pcs(**counts: int) -> dict[str, int]:
    return {k.replace("s", "#"): v for k, v in counts.items()}


def test_key_signature_follows_scale_coverage_not_the_tonal_profile() -> None:
    # E dorian reel: E/A/B heavy, C# and G natural, no G#. Krumhansl alone picked A major (3 sharps).
    dorian = _pcs(E=40, Fs=20, G=22, A=30, B=35, Cs=18, D=25)
    assert key_to_fifths_and_mode(str(estimate_key_candidates(dorian)[0]["key"]))[1] == 2


def test_key_estimate_tolerates_a_few_stray_notes() -> None:
    # G minor riff with a couple of blue notes (Ab, C#): stays on 2 flats.
    riff = _pcs(G=19, D=16, F=11, C=10, As=9, Gs=2, Cs=2)
    assert estimate_key_candidates(riff)[0]["key"] == "Gm"


# ---------------------------------------------------------------------------
# Beat division (compound meters)
# ---------------------------------------------------------------------------


def _acf_for_groups(group: int, tatum_sec: float = 0.18, frame: float = 0.01, n_bars: int = 40) -> np.ndarray:
    """Onset envelope with every tatum struck and the group head accented."""
    length = int(n_bars * 2 * group * tatum_sec / frame)
    env = np.zeros(length)
    for k in range(int(length * frame / tatum_sec)):
        i = int(round(k * tatum_sec / frame))
        if i < length:
            env[i] = 1.0 if k % group == 0 else 0.35
            if k % (2 * group) == 0:
                env[i] += 0.3
    env -= env.mean()
    ac = np.correlate(env, env, "full")[length - 1:]
    return ac / ac[0]


def test_beat_division_tells_jigs_from_reels() -> None:
    jig = classify_beat_division(_acf_for_groups(3), 0.01, 0.18)
    reel = classify_beat_division(_acf_for_groups(2), 0.01, 0.18)
    assert jig["division"] == "ternary" and jig["meter"] == "6/8"
    assert reel["division"] == "binary" and reel["meter"] is None


def test_ioi_tatum_is_the_running_note_value() -> None:
    rng = np.random.default_rng(0)
    starts = np.cumsum(np.where(rng.random(120) < 0.8, 0.18, 0.36) + rng.normal(0, 0.005, 120))
    assert ioi_tatum(starts.tolist()) == pytest.approx(0.18, abs=0.01)
    assert ioi_tatum([0.0, 0.5]) is None


def _analysis(meter: str, **extra) -> dict:
    return {"meter": meter, **extra}


def _manifest() -> dict:
    return {"provenance": {"meter": "unknown"}, "musical": {"meter": "4/4"}}


def _codes(findings: list[dict]) -> dict[str, dict]:
    return {f["code"]: f.get("details") or {} for f in findings}


def test_groups_of_three_override_simple_meter_votes() -> None:
    # A fast jig: the beat tracker locked onto one beat per bar (binary 2/4) and the harmonic candidates
    # only know 3/4 and 4/4. The running-note grouping decides.
    an = _analysis(
        "4/4",
        meter_candidates=[{"meter": "4/4", "score": 0.32}, {"meter": "3/4", "score": 0.25}],
        pulse_meter_suggestion={"meter": "2/4"},
        beat_division={"division": "ternary", "meter": "6/8", "ternary_score": 0.37},
    )
    found = _codes(_audit_unconfirmed_facts(an, _manifest(), "lead-sheet"))
    assert found["unconfirmed_meter_mismatch"]["suggested"] == "6/8"


def test_compound_pulse_in_the_same_family_agrees_with_the_division() -> None:
    an = _analysis("4/4", pulse_meter_suggestion={"meter": "12/8"}, beat_division={"division": "ternary", "meter": "6/8"})
    found = _codes(_audit_unconfirmed_facts(an, _manifest(), "lead-sheet"))
    assert found["unconfirmed_meter_mismatch"]["suggested"] == "6/8"
    settled = _analysis("6/8", pulse_meter_suggestion={"meter": "12/8"}, beat_division={"division": "ternary", "meter": "6/8"})
    assert _audit_unconfirmed_facts(settled, {**_manifest(), "musical": {"meter": "6/8"}}, "lead-sheet") == []


def test_weak_meter_evidence_goes_to_the_user() -> None:
    # Tempo-drifting slip jig: no division, pulse in 4/4's family, a near-tie bar periodicity.
    an = _analysis(
        "4/4",
        meter_candidates=[{"meter": "4/4", "score": 0.349}, {"meter": "3/4", "score": 0.321}],
        pulse_meter_suggestion={"meter": "2/4"},
        beat_division={"division": "ambiguous", "meter": None},
    )
    found = _codes(_audit_unconfirmed_facts(an, _manifest(), "lead-sheet"))
    assert "ambiguous_meter" in found and "9/8" in found["ambiguous_meter"]["candidates"]
    strong = _analysis("4/4", meter_candidates=[{"meter": "4/4", "score": 0.6}, {"meter": "3/4", "score": 0.3}],
                       beat_division={"division": "binary", "meter": None})
    assert _audit_unconfirmed_facts(strong, _manifest(), "lead-sheet") == []


# ---------------------------------------------------------------------------
# Grid a metrical level too slow
# ---------------------------------------------------------------------------


def test_grid_too_coarse_when_running_notes_share_slots() -> None:
    notes = [{"start": i * 0.172, "amplitude": 0.8} for i in range(120)]
    coarse = grid_onset_collisions(notes, [i * 0.34 for i in range(70)])
    fine = grid_onset_collisions(notes, [i * 0.172 for i in range(130)])
    assert coarse["fraction"] > 0.4 and fine["fraction"] == 0.0
    an = {"meter": "4/4", "backend": "monophonic", "subdivision": 8, "grid_onset_collisions": coarse}
    manifest = {"provenance": {"meter": "user_intake"}, "musical": {"meter": "4/4"}}
    assert "grid_too_coarse" in _codes(_audit_unconfirmed_facts(an, manifest, "lead-sheet"))
    assert "grid_too_coarse" not in _codes(_audit_unconfirmed_facts({**an, "subdivision": 16}, manifest, "lead-sheet"))


# ---------------------------------------------------------------------------
# Rubato tempo marks
# ---------------------------------------------------------------------------


def test_rubato_drift_prints_one_whole_number_tempo() -> None:
    assert visible_tempo_marks([103.27, 99.8, 105.1, 101.2, 104.0, 100.3], 104) == [102.0, None, None, None, None, None]


def test_sustained_tempo_changes_are_still_printed() -> None:
    assert visible_tempo_marks([120, 121, 119, 90, 91, 89], 120) == [120.0, None, None, 90.0, None, None]
    assert visible_tempo_marks([120, 90, 121, 119], 120) == [120.0, None, None, None]  # a one-bar wobble
