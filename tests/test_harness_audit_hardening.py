"""Tests for ADR-019 harness hardening, cross-harness portability, and unified `th` CLI."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cli
import manifest as manifest_mod
import verification_evidence as ve


def test_atomic_save_manifest_and_content_stage_hash(tmp_path: Path) -> None:
    bundle = tmp_path / "demo-tune"
    m = manifest_mod.default_manifest("demo-tune", title="Demo")
    saved = manifest_mod.save_manifest(bundle, m)
    assert saved.is_file()
    assert json.loads(saved.read_text(encoding="utf-8"))["title"] == "Demo"
    # No leftover temp files
    assert not list(bundle.glob(".manifest.*.tmp"))

    # Content-based stage hash must change even if file is rewritten within the same second
    sample = bundle / "sample.txt"
    sample.write_text("first-version", encoding="utf-8")
    h1 = manifest_mod.compute_stage_hash([sample], {"k": 1})
    sample.write_text("second-version", encoding="utf-8")
    h2 = manifest_mod.compute_stage_hash([sample], {"k": 1})
    assert h1 != h2


def test_mscore_env_sets_offscreen_on_headless_linux(monkeypatch) -> None:
    monkeypatch.setattr(manifest_mod.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    env = manifest_mod.mscore_env()
    assert env["QT_QPA_PLATFORM"] == "offscreen"

    # Respects explicit override
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    assert manifest_mod.mscore_env()["QT_QPA_PLATFORM"] == "xcb"


def test_append_run_log_writes_valid_jsonl(tmp_path: Path) -> None:
    bundle = tmp_path / "log-test"
    p = manifest_mod.append_run_log(bundle, {"cmd": "verify", "returncode": 0, "duration_sec": 1.2})
    assert p.is_file()
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["cmd"] == "verify"
    assert "ts" in rows[0]


def test_cli_status_and_ship_state_machine(tmp_path: Path) -> None:
    bundle = tmp_path / "state-tune"
    # 1. Missing manifest -> init_needed
    st = cli.compute_bundle_status(bundle)
    assert st["stage"] == "init_needed"
    assert not st["ready_to_ship"]

    # 2. Manifest exists, no audio -> audio_needed
    m = manifest_mod.default_manifest("state-tune")
    manifest_mod.save_manifest(bundle, m)
    st = cli.compute_bundle_status(bundle)
    assert st["stage"] == "audio_needed"
    assert "th audio" in st["next_command"]

    # 3. Audio exists, no extracted notes -> extract_needed
    (bundle / "audio").mkdir(parents=True)
    (bundle / "audio" / "full_44k_mono.wav").write_bytes(b"RIFFdemo")
    st = cli.compute_bundle_status(bundle)
    assert st["stage"] == "extract_needed"

    # 4. Extracted + score + renders + fresh verification + approved review -> ready_to_ship
    (bundle / "extracted").mkdir(parents=True)
    (bundle / "score").mkdir(parents=True)
    (bundle / "renders").mkdir(parents=True)
    (bundle / "extracted" / "quantized_measures.json").write_text("{}", encoding="utf-8")
    (bundle / "score" / "state-tune.musicxml").write_text("<score-partwise/>", encoding="utf-8")
    (bundle / "score" / "state-tune.mscz").write_bytes(b"PK")
    (bundle / "renders" / "state-tune_rendered.mid").write_bytes(b"MThd")
    (bundle / "renders" / "state-tune_rendered.wav").write_bytes(b"RIFF")
    (bundle / "renders" / "state-tune-1.png").write_bytes(b"PNG")
    (bundle / "renders" / "state-tune_opening_ab.mp3").write_bytes(b"ID3")

    ver_report = {
        "musicxml": {"status": "pass"},
        "audio_roundtrip": {"summary": {"mean_onset_similarity": 0.72, "dtw_vs_linear_gap": 0.04}},
        "evidence": {
            "source": "audio/full_44k_mono.wav",
            "source_sha256": ve.fingerprint(bundle / "audio" / "full_44k_mono.wav"),
            "mix_sha256": ve.fingerprint(bundle / "audio" / "full_44k_mono.wav"),
            "render": ve.render_evidence(bundle),
            "render_current": True,
            "extraction_source_current": True,
        },
    }
    (bundle / "renders" / "verification_report.json").write_text(json.dumps(ver_report), encoding="utf-8")

    manifest_mod.save_manifest(bundle, {**manifest_mod.load_manifest(bundle), "render_evidence": ve.render_evidence(bundle)})

    # Un-auditioned review -> audition_needed & ship blocked
    rev = {
        "total_score": 90.0,
        "stop_gate": {"verdict": "needs_audition", "should_stop": True},
        "evidence": ve.review_evidence(bundle),
    }
    (bundle / "renders" / "score_review.json").write_text(json.dumps(rev), encoding="utf-8")
    assert cli.compute_bundle_status(bundle)["stage"] == "audition_needed"
    assert not cli.evaluate_ship_gate(bundle)["can_ship"]

    # Audition recorded against the current opening A/B + verification, review re-run -> ready_to_ship
    m = manifest_mod.load_manifest(bundle)
    m["review"]["audition"] = {**ve.audition_evidence(bundle), "by": "human", "notes": "User: 3/4, right tempo and key."}
    manifest_mod.save_manifest(bundle, m)
    rev["stop_gate"] = {"verdict": "ship", "should_stop": True}
    (bundle / "renders" / "score_review.json").write_text(json.dumps(rev), encoding="utf-8")
    assert cli.compute_bundle_status(bundle)["stage"] == "ready_to_ship"
    ship = cli.evaluate_ship_gate(bundle)
    assert ship["can_ship"] is True
    assert ship["status"] == "ship"

    # Re-verifying changes the evidence: the old review and audition no longer count
    (bundle / "renders" / "verification_report.json").write_text(json.dumps({**ver_report, "status": "warn"}), encoding="utf-8")
    assert cli.compute_bundle_status(bundle)["stage"] == "review_needed"


def test_cross_harness_contracts() -> None:
    # Claude Code native @AGENTS.md import + .claude/skills symlink
    claude_md = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "@AGENTS.md" in claude_md
    claude_skills = ROOT / ".claude" / "skills"
    assert claude_skills.exists()
    assert (claude_skills / "transcribe" / "SKILL.md").is_file()

    # All `th` subcommand scripts exist
    for name, (script_name, _) in cli.SUBCOMMANDS.items():
        assert (TOOLS_DIR / script_name).is_file(), f"Missing script for th {name}: {script_name}"

    # Every subprocess.run in tools/*.py (except cli.py interactive pass-through) specifies timeout=
    missing_timeout: list[str] = []
    for py_file in sorted(TOOLS_DIR.glob("*.py")):
        if py_file.name in ("cli.py",):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
            ):
                kw_names = {kw.arg for kw in node.keywords}
                if "timeout" not in kw_names:
                    missing_timeout.append(f"{py_file.name}:{node.lineno}")
    assert not missing_timeout, f"subprocess.run calls missing timeout=: {missing_timeout}"
