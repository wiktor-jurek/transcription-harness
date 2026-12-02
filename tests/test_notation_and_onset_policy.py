"""Note-value spelling (no tied beats where one note is standard), timbre-aware onset gate, remediation loops."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cli
import policy
from build_score import _pack_sustained_voice
from music_theory import single_glyph_span
from review_score import _audit_audio_fidelity, _split_note_values
from verify_score import grid_onset_fit


# ---------------------------------------------------------------------------
# single_glyph_span: the shared convention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pos", "span", "group", "divisions", "bar", "expected"),
    [
        (0, 4, 2, 2, 8, 4),  # 4/4 half on beat 1
        (4, 4, 2, 2, 8, 4),  # 4/4 half on beat 3
        (2, 4, 2, 2, 8, 0),  # 4/4 half on beat 2 hides the middle of the bar: stays tied
        (0, 6, 2, 2, 8, 6),  # 4/4 dotted half from beat 1
        (0, 8, 2, 2, 8, 8),  # 4/4 whole
        (0, 7, 2, 2, 8, 6),  # 3.5 beats: dotted half, then a tie
        (1, 4, 2, 2, 8, 0),  # off the beat
        (2, 4, 2, 2, 6, 4),  # 3/4 half on beat 2
        (0, 6, 3, 2, 6, 6),  # 6/8 dotted half
        (3, 6, 3, 2, 9, 6),  # 9/8 dotted half from the 2nd group
        (3, 6, 3, 2, 12, 0),  # 12/8 groups 2-3 cross the middle
        (8, 8, 4, 4, 16, 8),  # 4/4 on a 1/16 grid
    ],
)
def test_single_glyph_span_follows_engraving_convention(pos, span, group, divisions, bar, expected) -> None:
    assert single_glyph_span(pos, span, group, divisions, bar) == expected


def _note(midi: int, dur: int) -> dict:
    return {"written_midi": midi, "dur_slots": dur}


def _spell(events: list[dict]) -> list[str]:
    out = []
    for ev in events:
        name = ev["note_type"] + ("." if ev["dotted"] else "")
        ties = "~" if any(n.get("tie_start") for n in ev["notes"]) else ""
        out.append(("r:" if ev["kind"] == "rest" else "") + name + ties)
    return out


def test_sustained_voice_writes_half_and_dotted_half_notes_not_tied_quarters() -> None:
    # 4/4, 1/8 grid: | G q  B q  A h |  and  | D (3.5 beats) . |
    bar1 = [[_note(79, 2)], [], [_note(83, 2)], [], [_note(81, 4)], [], [], []]
    bar2 = [[_note(74, 7)], [], [], [], [], [], [], []]
    assert _spell(_pack_sustained_voice(bar1, {}, group_size=2, divisions=2)) == ["quarter", "quarter", "half"]
    assert _spell(_pack_sustained_voice(bar2, {}, group_size=2, divisions=2)) == ["half.~", "eighth", "r:eighth"]


def test_sustained_voice_keeps_tie_across_the_middle_of_a_44_bar() -> None:
    bar = [[_note(74, 2)], [], [_note(76, 4)], [], [], [], [_note(78, 2)], []]
    assert _spell(_pack_sustained_voice(bar, {}, group_size=2, divisions=2)) == ["quarter", "quarter~", "quarter", "quarter"]


def test_sustained_voice_compound_meter_dotted_half() -> None:
    bar = [[_note(67, 6)], [], [], [], [], []]  # 6/8, one note for the whole bar
    assert _spell(_pack_sustained_voice(bar, {}, group_size=3, divisions=2)) == ["half."]


# ---------------------------------------------------------------------------
# review: split_note_value detection
# ---------------------------------------------------------------------------


def _measure(notes: list[tuple[str, int, str, list[str]]]) -> ET.Element:
    m = ET.Element("measure", number="1")
    for step_oct, dur, ntype, ties in notes:
        n = ET.SubElement(m, "note")
        if step_oct == "r":
            ET.SubElement(n, "rest")
        else:
            p = ET.SubElement(n, "pitch")
            ET.SubElement(p, "step").text = step_oct[0]
            ET.SubElement(p, "octave").text = step_oct[1]
        ET.SubElement(n, "duration").text = str(dur)
        for t in ties:
            ET.SubElement(n, "tie", type=t)
        ET.SubElement(n, "type").text = ntype
    return m


def test_split_note_value_flags_tied_quarters_on_beat_three_only() -> None:
    tied = _measure([("G5", 2, "quarter", []), ("B5", 2, "quarter", []), ("A5", 2, "quarter", ["start"]), ("A5", 2, "quarter", ["stop"])])
    clean = _measure([("G5", 2, "quarter", []), ("B5", 2, "quarter", []), ("A5", 4, "half", [])])
    syncopated = _measure([("D5", 2, "quarter", []), ("E5", 2, "quarter", ["start"]), ("E5", 2, "quarter", ["stop"]), ("F5", 2, "quarter", [])])
    assert _split_note_values(tied, 2, (4, 4)) == [{"start": 4, "dur": 4, "notes": 2, "standard_notes": 1}]
    assert _split_note_values(clean, 2, (4, 4)) == []
    assert _split_note_values(syncopated, 2, (4, 4)) == []  # beat 2 across the middle: the tie is correct


def test_split_note_value_flags_overlong_chains() -> None:
    chain = _measure([("D5", 2, "quarter", ["start"]), ("D5", 2, "quarter", ["stop", "start"]),
                      ("D5", 2, "quarter", ["stop", "start"]), ("D5", 1, "eighth", ["stop"]), ("r", 1, "eighth", [])])
    standard = _measure([("D5", 6, "half", ["start"]), ("D5", 1, "eighth", ["stop"]), ("r", 1, "eighth", [])])
    assert _split_note_values(chain, 2, (4, 4))[0]["standard_notes"] == 2
    assert _split_note_values(standard, 2, (4, 4)) == []


# ---------------------------------------------------------------------------
# onset gate: timbre vs. timing
# ---------------------------------------------------------------------------


def _quant(residual_slots: float, n: int = 20, slot: float = 0.25) -> dict:
    slots = [{"time_sec": i * slot, "notes": [{"start_sec": i * slot + residual_slots * slot}]} for i in range(n)]
    return {"analysis": {"grid": {"slot_sec": slot}}, "measures": [{"slots": slots}]}


def test_grid_onset_fit_separates_tight_and_drifting_grids() -> None:
    assert grid_onset_fit(_quant(0.02))["on_grid_fraction"] == 1.0
    assert grid_onset_fit(_quant(0.45))["on_grid_fraction"] == 0.0
    assert grid_onset_fit({"measures": []})["on_grid_fraction"] is None


def _report(onset: float, on_grid: float | None, pe: float = 0.9, gap: float = 0.03) -> dict:
    return {
        "musicxml": {"status": "pass"},
        "midi_alignment": {"status": "pass"},
        "audio_roundtrip": {"status": "pass", "measures": [{"measure": 1, "flagged": False, "reasons": []}], "summary": {
            "mean_onset_similarity": onset, "mean_pitch_exact_similarity": pe, "dtw_vs_linear_gap": gap,
            "mean_chroma_similarity": 0.95, "mean_bass_similarity": 0.9, "flagged_measures": []}},
        "grid_fit": {"notes": 40, "on_grid_fraction": on_grid, "median_residual_slots": 0.02},
    }


@pytest.mark.parametrize(
    ("on_grid", "pe", "gap", "timbre"),
    [
        (0.95, 0.90, 0.03, True),  # on time, right notes: the SoundFont attack is the difference
        (0.60, 0.90, 0.03, False),  # onsets off their slots: a real grid problem
        (0.95, 0.60, 0.03, False),  # wrong notes: not just timbre
        (0.95, 0.90, 0.20, False),  # DTW hiding drift
        (None, 0.90, 0.03, False),  # legacy report without grid evidence
    ],
)
def test_low_onset_blocks_only_when_timing_is_implicated(on_grid, pe, gap, timbre) -> None:
    rep = _report(0.47, on_grid, pe, gap)
    assert policy.onset_gap_is_timbre(rep) is timbre
    ship_blocks = any("mean_onset_similarity" in b for b in policy.ship_metric_blockers(rep))
    assert ship_blocks is (not timbre)
    codes = {f["code"] for f in _audit_audio_fidelity(rep)[1]}
    assert ("low_onset_alignment" in codes) is (not timbre)
    assert ("onset_timbre_mismatch" in codes) is timbre


# ---------------------------------------------------------------------------
# remediation never repeats an extraction already in effect
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "params", "applied"),
    [
        ("th extract b --feel rubato", {"feel": "rubato"}, True),
        ("th extract b --feel rubato", {"feel": "steady"}, False),
        ("th extract b --no-local-grid", {"local_grid": True}, False),
        ("th extract b --no-local-grid", {"local_grid": False}, True),
        ("th extract b --subdivision 16", {"subdivision": 16}, True),
        ("th extract b --meter 3/4", {"meter": "4/4"}, False),
        ("th extract b --pickup-slots <n>  # if the grid phase is off", {"pickup_slots": 0}, False),
        ("th build b --style strum", {"feel": "rubato"}, False),
        ("th extract b --feel rubato --mystery-flag", {"feel": "rubato"}, False),
    ],
)
def test_remediation_already_applied(cmd: str, params: dict, applied: bool) -> None:
    assert policy.remediation_already_applied(cmd, params) is applied


def test_exhausted_remediation_hands_over_to_the_user() -> None:
    manifest = {"stages": {"extract_notes": {"params": {"feel": "rubato", "local_grid": False, "subdivision": 16}}}}
    codes = ["low_onset_alignment", "tempo_drift_masked_by_dtw"]
    cmds = policy.remediation_for(codes, "transcriptions/x")
    fresh, extra = cli._untried_remediation(cmds, manifest, "transcriptions/x", codes)
    assert all("<" in c for c in fresh) or extra.get("needs_user")
    manifest["stages"]["extract_notes"]["params"]["local_grid"] = True
    fresh, extra = cli._untried_remediation(cmds, manifest, "transcriptions/x", codes)
    assert any("--no-local-grid" in c for c in fresh) and not extra
    assert not any("--feel rubato" in c for c in fresh)


def test_status_escalates_once_every_fix_is_in_effect() -> None:
    manifest = {"stages": {"extract_notes": {"params": {"feel": "rubato", "local_grid": False, "subdivision": 16}}}}
    cmds = ["th extract transcriptions/x --feel rubato", "th extract transcriptions/x --no-local-grid"]
    fresh, extra = cli._untried_remediation(cmds, manifest, "transcriptions/x", ["tempo_drift_masked_by_dtw"])
    assert extra["needs_user"] is True and "already in effect" in extra["user_prompt"]
    assert fresh == ["th review transcriptions/x --json --full  # read the findings with the user"]


def test_refine_steps_advance_instead_of_repeating(tmp_path) -> None:
    import json as _json

    b = tmp_path / "x"
    b.mkdir()
    log = b / "run_log.jsonl"

    def write(*rows):
        log.write_text("".join(_json.dumps(r) + "\n" for r in rows))

    review = {"cmd": "review", "args": [str(b)], "returncode": 0}
    write(review)
    assert cli._ran_since_last_review(b) == set()
    write(review, {"cmd": "inspect", "args": [str(b), "--flagged"], "returncode": 0})
    assert cli._ran_since_last_review(b) == {"inspect"}
    write(review, {"cmd": "inspect", "returncode": 0}, {"cmd": "auto-refine", "returncode": 0})
    assert cli._ran_since_last_review(b) == {"inspect", "auto-refine"}
    # A new review starts the polish steps again; pre-engrave reviews do not count.
    write({"cmd": "inspect", "returncode": 0}, review, {"cmd": "review", "args": ["--pre-engrave"], "returncode": 0})
    assert cli._ran_since_last_review(b) == set()


def test_refine_keeps_the_patch_fill_in_once_automatic_steps_ran(tmp_path) -> None:
    patch = "th patch b try-patch --per-bar --patch '<json patch ops from top_actions>'"
    review = "th review b  # after patches"
    # Default: a fill-in yields to a runnable alternative ...
    routed = cli._result(tmp_path, "refine_needed", patch, [], alternatives=["th inspect b --flagged", review])
    assert "inspect" in routed["next_command"] and not routed["next_command_needs_input"]
    # ... but once inspect/auto-refine ran, the judgment call is the next step, not a repeat of what ran.
    kept = cli._result(tmp_path, "refine_needed", patch, [], alternatives=[review], fill_in_is_next=True)
    assert "try-patch" in kept["next_command"] and kept["next_command_needs_input"]
    assert "fill_in_is_next" not in kept


def test_bar_level_block_moves_to_a_patch_then_to_the_user(tmp_path) -> None:
    import json as _json

    b = tmp_path / "x"
    b.mkdir()
    log = b / "run_log.jsonl"
    log.write_text(_json.dumps({"cmd": "review", "args": [str(b)], "returncode": 0}) + "\n")
    first = cli._bar_level_judgment(b, "transcriptions/x")
    assert "try-patch" in first["next_command"] and first["fill_in_is_next"] and not first.get("needs_user")
    assert not any("--json --full" in first["next_command"] for _ in [0])  # reading findings is never the step
    with log.open("a") as fh:
        fh.write(_json.dumps({"cmd": "patch", "args": [str(b), "try-patch"], "returncode": 0}) + "\n")
    after = cli._bar_level_judgment(b, "transcriptions/x")
    assert after["needs_user"] is True and "caveats" in after["user_prompt"]
