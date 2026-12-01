from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_score import build_musicxml
from manifest import load_manifest
from verify_score import audit_audio_roundtrip, audit_midi_alignment, audit_musicxml

GOLDEN_BUNDLE = ROOT / "transcriptions" / "farewell-to-whalley-range"


@pytest.mark.skipif(not GOLDEN_BUNDLE.exists(), reason="Reference golden bundle not present")
def test_golden_farewell_to_whalley_range_invariants(tmp_path: Path) -> None:
    manifest = load_manifest(GOLDEN_BUNDLE)
    assert manifest["musical"]["meter"] == "9/8"
    assert manifest["musical"]["tuning"] == "DADGAD"
    assert manifest["musical"]["capo"] == 2

    quant_data = json.loads((GOLDEN_BUNDLE / "extracted" / "quantized_measures.json").read_text(encoding="utf-8"))
    tree = build_musicxml(
        quant_data,
        title=manifest["title"],
        composer=manifest["composer"],
        key_name="F#m",
        section_marks={1: "A", 9: "B", 17: "A'"},
        layout="guitar-linked-tab",
    )
    out_xml = tmp_path / "golden.musicxml"
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)

    xml_audit = audit_musicxml(out_xml, max_fret=12, expected_capo=2)
    assert xml_audit["status"] == "pass", f"Golden MusicXML audit failed: {xml_audit}"
    assert xml_audit["stats"]["measures"] == 25
    assert xml_audit["stats"]["fret_min"] == 0
    assert xml_audit["stats"]["fret_max"] <= 12

    ext_mid = GOLDEN_BUNDLE / "extracted" / "basic_pitch.mid"
    ren_mid = GOLDEN_BUNDLE / "renders" / "farewell-to-whalley-range_rendered.mid"
    if ext_mid.exists() and ren_mid.exists():
        midi_audit = audit_midi_alignment(ext_mid, ren_mid, capo=2)
        assert midi_audit["status"] != "fail", f"Golden MIDI audit failed: {midi_audit}"
        assert midi_audit["stats"]["pitch_class_cosine"] >= 0.90

    orig_wav = GOLDEN_BUNDLE / "audio" / "full_44k_mono.wav"
    ren_wav = GOLDEN_BUNDLE / "renders" / "farewell-to-whalley-range_rendered.wav"
    if orig_wav.exists() and ren_wav.exists():
        audio_audit = audit_audio_roundtrip(orig_wav, ren_wav, quant_data)
        assert audio_audit["summary"]["mean_chroma_similarity"] >= 0.65
