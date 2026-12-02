from __future__ import annotations

import sys
from pathlib import Path

import music21
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_score import build_musicxml
from score_ir import apply_patches, render_compact_view
from verify_score import audit_musicxml


def _synthetic_quant_data(meter: str = "9/8", subdivision: int = 8, capo: int = 2) -> dict:
    bar_slots = 9 if (meter == "9/8" and subdivision == 8) else (16 if subdivision == 16 else 8)
    slots = []
    for s in range(bar_slots):
        notes = []
        if s == 0:
            # Bass drone sustaining 5 slots (tests invalid d=5 decomposition + tie!) + melody
            notes = [
                {"written_midi": 38, "written_name": "D2", "sounding_name": "E2", "dur_slots": 5, "dur_eighths": 5, "amplitude": 0.9, "string": 6, "fret": 0},
                {"written_midi": 57, "written_name": "A3", "sounding_name": "B3", "dur_slots": 1, "dur_eighths": 1, "amplitude": 0.85, "string": 2, "fret": 0},
            ]
        elif s == 1:
            notes = [{"written_midi": 59, "written_name": "B3", "sounding_name": "C#4", "dur_slots": 1, "dur_eighths": 1, "amplitude": 0.8, "string": 2, "fret": 2}]
        elif s == 2:
            notes = [{"written_midi": 61, "written_name": "C#4", "sounding_name": "D#4", "dur_slots": 1, "dur_eighths": 1, "amplitude": 0.8, "string": 2, "fret": 4}]
        elif s == 5:
            notes = [{"written_midi": 45, "written_name": "A2", "sounding_name": "B2", "dur_slots": 4, "dur_eighths": 4, "amplitude": 0.8, "string": 5, "fret": 0}]
        slots.append({"beat_eighth": s + 1, "slot_index": s + 1, "time_sec": round(s * 0.2, 3), "notes": notes})

    return {
        "analysis": {
            "meter": meter,
            "subdivision": subdivision,
            "tuning": "DADGAD",
            "capo": capo,
            "max_fret": 12,
            "grid": {"dotted_quarter_bpm": 107.0, "quarter_bpm": 120.0, "eighth_sec": 0.187, "slot_sec": 0.187},
        },
        "measures": [
            {"measure": 1, "start_sec": 0.5, "slots": slots},
            {"measure": 2, "start_sec": 2.18, "slots": [dict(sl, notes=list(sl["notes"])) for sl in slots]},
        ],
    }


@pytest.mark.parametrize(
    "layout,meter,subdivision",
    [
        ("guitar-linked-tab", "9/8", 8),
        ("guitar-standard", "9/8", 8),
        ("guitar-tab", "9/8", 8),
        ("piano-grand-staff", "4/4", 16),
        ("lead-sheet", "4/4", 8),
    ],
)
def test_build_musicxml_all_layouts_and_subdivisions_valid(tmp_path: Path, layout: str, meter: str, subdivision: int) -> None:
    qdata = _synthetic_quant_data(meter=meter, subdivision=subdivision, capo=2 if layout.startswith("guitar") else 0)
    tree = build_musicxml(qdata, title="Test Piece", composer="Harness", key_name="F#m", section_marks={1: "A"}, layout=layout)
    out = tmp_path / f"{layout}.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)

    audit = audit_musicxml(out, max_fret=12, expected_capo=2 if layout.startswith("guitar") else 0)
    assert audit["status"] == "pass", f"Audit failed for {layout}: {audit}"
    assert audit["stats"]["bad_bar_sums_count"] == 0
    assert audit["stats"]["bad_durations_count"] == 0

    # Also verify music21 parses the generated MusicXML cleanly (2-staff parts become 2 PartStaff entries)
    parsed = music21.converter.parse(str(out))
    expected_staves = 2 if layout in ("guitar-linked-tab", "piano-grand-staff") else 1
    assert len(parsed.parts) == expected_staves


def test_ties_emitted_for_cross_beat_group_sustains(tmp_path: Path) -> None:
    qdata = _synthetic_quant_data(meter="9/8", subdivision=8, capo=2)
    tree = build_musicxml(qdata, title="Tie Test", composer="", key_name="F#m", layout="guitar-linked-tab")
    root = tree.getroot()
    ties = root.findall(".//tie")
    assert len(ties) >= 2  # D2 sustaining 5 eighths in 9/8 must tie across beat groups (3 + 2)!


def test_non_destructive_patches_and_compact_view() -> None:
    qdata = _synthetic_quant_data(meter="9/8", subdivision=8, capo=2)
    patches = {
        "version": 1,
        "patches": [
            {"op": "delete_note", "measure": 1, "slot": 2, "pitch": "B3"},
            {"op": "add_note", "measure": 1, "slot": 4, "pitch": "F#3", "dur_slots": 2},
            {"op": "set_fret", "measure": 1, "slot": 3, "pitch": "C#4", "string": 3, "fret": 6},
            {"op": "copy_measure", "from_measure": 1, "to_measure": 2},
        ],
    }
    patched, log = apply_patches(qdata, patches)
    assert all(entry["applied"] for entry in log)
    # Original must stay untouched (non-destructive)
    assert len(qdata["measures"][0]["slots"][1]["notes"]) == 1
    assert len(patched["measures"][0]["slots"][1]["notes"]) == 0
    assert patched["measures"][0]["slots"][2]["notes"][0]["string"] == 3
    assert patched["measures"][0]["slots"][2]["notes"][0]["fret"] == 6
    assert patched["measures"][1]["slots"][3]["notes"][0]["written_name"] == "F#3"

    view = render_compact_view(patched, sections={1: "A"})
    assert "M01 @" in view
    assert "F#3(" in view
    assert "*" in view


def test_build_musicxml_arranger_credit() -> None:
    qdata = _synthetic_quant_data(meter="9/8", subdivision=8, capo=2)
    tree = build_musicxml(
        qdata,
        title="Scarborough Fair",
        composer="Traditional",
        arranger="Jane Doe",
        key_name="F#m",
        layout="guitar-linked-tab",
    )
    root = tree.getroot()
    composer_el = root.find("./identification/creator[@type='composer']")
    arranger_el = root.find("./identification/creator[@type='arranger']")
    assert composer_el is not None
    assert composer_el.text == "Traditional\nArranged by Jane Doe"
    assert arranger_el is not None
    assert arranger_el.text == "Jane Doe"


def test_articulations_emitted_into_valid_musicxml(tmp_path: Path) -> None:
    qdata = _synthetic_quant_data(meter="9/8", subdivision=8, capo=2)
    # Tag slot 2 (B3 on string 2) as hammer_on from slot 1 (A3 on string 2), slot 3 (C#4) as slide, slot 6 (A2) as accent
    qdata["measures"][0]["slots"][1]["notes"][0]["articulation"] = "hammer_on"
    qdata["measures"][0]["slots"][2]["notes"][0]["articulation"] = "slide"
    qdata["measures"][0]["slots"][5]["notes"][0]["articulation"] = "accent"

    tree = build_musicxml(qdata, title="Articulation Test", composer="", key_name="F#m", layout="guitar-linked-tab")
    out = tmp_path / "articulations.musicxml"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    xml_txt = out.read_text(encoding="utf-8")

    assert '<slur type="start"' in xml_txt
    assert '<slur type="stop"' in xml_txt
    assert '<hammer-on type="start"' in xml_txt
    assert '<hammer-on type="stop"' in xml_txt
    assert '<slide type="start"' in xml_txt
    assert '<slide type="stop"' in xml_txt
    assert "<accent />" in xml_txt or "<accent/>" in xml_txt

    audit = audit_musicxml(out, max_fret=12, expected_capo=2)
    assert audit["status"] == "pass", f"Articulation MusicXML audit failed: {audit}"
    parsed = music21.converter.parse(str(out))
    assert len(parsed.parts) == 2


def test_new_patch_ops_shift_delete_insert_and_articulation() -> None:
    qdata = _synthetic_quant_data(meter="9/8", subdivision=8, capo=2)
    patches = {
        "version": 1,
        "patches": [
            {"op": "shift_measure", "measure": 1, "slots": 1},
            {"op": "set_articulation", "measure": 1, "slot": 3, "pitch": "B3", "articulation": "pull_off"},
            {"op": "insert_measure", "after_measure": 1},
            {"op": "delete_measure", "measure": 3},
        ],
    }
    patched, log = apply_patches(qdata, patches)
    assert all(entry["applied"] for entry in log), f"Unexpected patch failure: {log}"
    # Measure 1 shifted +1 slot: slot 1 empty, slot 2 has D2+A3, slot 3 has B3 with pull_off
    m1_slots = patched["measures"][0]["slots"]
    assert len(m1_slots[0]["notes"]) == 0
    assert {n["written_name"] for n in m1_slots[1]["notes"]} == {"D2", "A3"}
    assert m1_slots[2]["notes"][0]["articulation"] == "pull_off"
    # Inserted empty bar at M2 and deleted old M3 -> 2 measures total, M2 empty
    assert len(patched["measures"]) == 2
    assert [m["measure"] for m in patched["measures"]] == [1, 2]
    assert all(len(sl["notes"]) == 0 for sl in patched["measures"][1]["slots"])
    view = render_compact_view(patched)
    assert "B3(2:2)p*" in view


def test_patch_score_snapshot_and_restore(tmp_path: Path) -> None:
    from patch_score import _restore_bundle_state, _snapshot_bundle_state

    bundle = tmp_path / "snap-demo"
    (bundle / "score").mkdir(parents=True)
    (bundle / "renders").mkdir(parents=True)
    (bundle / "score" / "patches.json").write_text('{"version": 1, "patches": []}\n', encoding="utf-8")
    (bundle / "renders" / "verification_report.json").write_text('{"status": "pass"}\n', encoding="utf-8")
    (bundle / "manifest.json").write_text('{"slug": "snap-demo"}\n', encoding="utf-8")

    snap = tmp_path / "snap"
    snap.mkdir()
    _snapshot_bundle_state(bundle, snap)

    # Mutate bundle state
    (bundle / "score" / "patches.json").write_text('{"version": 1, "patches": [{"op": "clear_measure"}]}\n', encoding="utf-8")
    (bundle / "renders" / "extra.png").write_text("junk", encoding="utf-8")
    (bundle / "manifest.json").write_text('{"slug": "mutated"}\n', encoding="utf-8")

    _restore_bundle_state(bundle, snap)
    assert '"patches": []' in (bundle / "score" / "patches.json").read_text(encoding="utf-8")
    assert not (bundle / "renders" / "extra.png").exists()
    assert '"slug": "snap-demo"' in (bundle / "manifest.json").read_text(encoding="utf-8")


def test_player_confirmed_dadgad_chord_survives_engraving(tmp_path):
    data = _synthetic_quant_data()
    patch = {"op": "replace_slot", "confirmed_tab": True, "measure": 1, "slot": 1, "notes": [
        {"pitch": "A2", "string": 5, "fret": 0, "dur_slots": 5},
        {"pitch": "A3", "string": 4, "fret": 7},
        {"pitch": "B3", "string": 3, "fret": 4},
    ]}
    xml = tmp_path / "tab.musicxml"
    def audit(notes):
        corrected, _ = apply_patches(data, {"patches": [dict(patch, notes=notes)]})
        tree = build_musicxml(corrected, title="Grip", composer="", key_name="F#m", layout="guitar-linked-tab")
        tree.write(xml, encoding="utf-8")
        return audit_musicxml(xml, confirmed_shapes=[patch])

    assert audit(patch["notes"])["status"] == "pass"
    bass, middle, high = patch["notes"]
    for wrong in (
        [bass, dict(middle, string=2, fret=0), high],
        [bass, dict(middle, pitch="G#3"), high],
        [bass, {"pitch": "G#3", "string": 3, "fret": 1}, dict(high, string=2, fret=2),
         {"pitch": "E4", "string": 1, "fret": 2}],
    ):
        assert any("Confirmed TAB mismatch" in e for e in audit(wrong)["errors"])
