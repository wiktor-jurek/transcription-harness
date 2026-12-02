"""Agent-facing contract (ADR-020): one delivery policy, a state machine with an exit at every stage,
honest fact provenance, evidence-bound reviews/auditions, compact tool output, and the MCP server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cli
import policy
import verification_evidence as ve
from agent_eval import grade_run, note_f1
from manifest import default_manifest, load_manifest, save_manifest
from review_score import _audit_unconfirmed_facts, pre_engrave_review

PY = sys.executable


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _bundle(tmp_path: Path, slug: str = "tune", **musical: Any) -> Path:
    b = tmp_path / slug
    m = default_manifest(slug)
    m["musical"].update(musical)
    save_manifest(b, m)
    return b


def _touch(b: Path, rel: str, data: bytes = b"x") -> Path:
    p = b / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _extracted(b: Path) -> None:
    _touch(b, "audio/full_44k_mono.wav", b"RIFF")
    _touch(b, "extracted/quantized_measures.json", b'{"analysis": {}, "measures": []}')


def _rendered_and_verified(b: Path, verdict: str, score: float = 90.0, auditioned: bool = False) -> None:
    stem = b.name
    _extracted(b)
    for rel in (f"score/{stem}.musicxml", f"score/{stem}.mscz", f"renders/{stem}_rendered.mid",
                f"renders/{stem}_rendered.wav", f"renders/{stem}-1.png", f"renders/{stem}_opening_ab.mp3"):
        _touch(b, rel)
    m = load_manifest(b)
    m["render_evidence"] = ve.render_evidence(b)
    save_manifest(b, m)
    ver = {
        "musicxml": {"status": "pass"},
        "audio_roundtrip": {"summary": {"mean_onset_similarity": 0.7, "dtw_vs_linear_gap": 0.02}},
        "evidence": {
            "source": "audio/full_44k_mono.wav",
            "source_sha256": ve.fingerprint(b / "audio" / "full_44k_mono.wav"),
            "mix_sha256": ve.fingerprint(b / "audio" / "full_44k_mono.wav"),
            "render": ve.render_evidence(b),
            "render_current": True,
            "extraction_source_current": True,
        },
    }
    (b / "renders" / "verification_report.json").write_text(json.dumps(ver), encoding="utf-8")
    review = {
        "total_score": score,
        "stop_gate": {"verdict": verdict, "should_stop": verdict != policy.IMPROVE, "passes_used": 0, "max_passes": 2},
        "upstream_blockers": [],
        "evidence": ve.review_evidence(b),
    }
    (b / "renders" / "score_review.json").write_text(json.dumps(review), encoding="utf-8")
    if auditioned:
        m = load_manifest(b)
        m["review"]["audition"] = {**ve.audition_evidence(b), "by": "agent", "notes": "3/4 at 96 bpm, starts on beat 1"}
        save_manifest(b, m)


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


def test_stop_gate_floor_is_the_critic_minimum() -> None:
    # 73.0 used to pass the stop gate (72-point floor) and only get blocked later by a separate 75 check.
    g = policy.evaluate_stop_gate(73.0, 1, 2, False, 2, 2, 4.0)
    assert g["verdict"] == policy.BLOCK_REEXTRACT
    g = policy.evaluate_stop_gate(78.0, 1, 2, False, 2, 2, 4.0)
    assert g["verdict"] == policy.STOP_BUDGET


def test_delivery_requirements_apply_to_every_deliverable_verdict() -> None:
    for verdict in policy.DELIVERABLE_VERDICTS:
        gate = {"verdict": verdict, "should_stop": True}
        policy.apply_delivery_requirements(gate, 80.0, opening_auditioned=False)
        assert gate["verdict"] == policy.NEEDS_AUDITION, verdict
        gate = {"verdict": verdict, "should_stop": True}
        policy.apply_delivery_requirements(gate, 74.0, opening_auditioned=True)
        assert gate["verdict"] == policy.BLOCK_REEXTRACT, verdict


def test_remediation_is_concrete_and_root_cause_first() -> None:
    cmds = policy.remediation_for(
        ["low_onset_alignment", "unconfirmed_meter_mismatch"],
        "transcriptions/x",
        {"unconfirmed_meter_mismatch": {"suggested": "3/4", "configured": "4/4"}},
    )
    assert cmds[0] == "th extract transcriptions/x --meter 3/4"
    assert "th extract transcriptions/x --meter 4/4  # keep it: only after auditioning or asking the user" in cmds


# ---------------------------------------------------------------------------
# th status: every stage has a way forward
# ---------------------------------------------------------------------------


def test_improve_verdict_routes_to_refinement(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    _rendered_and_verified(b, policy.IMPROVE, score=70.0)
    st = cli.compute_bundle_status(b)
    assert st["stage"] == "refine_needed"
    assert st["next_command"].startswith("./th inspect")


def test_position_check_is_skippable_not_a_dead_end(tmp_path: Path) -> None:
    b = _bundle(tmp_path, layout="guitar-linked-tab")
    m = load_manifest(b)
    m["media"]["has_video"] = True
    save_manifest(b, m)
    _extracted(b)
    pre = {"verdict": "proceed", "should_block": False, "inputs": ve.preflight_inputs(b, load_manifest(b))}
    (b / "extracted" / "preflight.json").write_text(json.dumps(pre), encoding="utf-8")

    st = cli.compute_bundle_status(b)
    assert st["stage"] == "position_check_recommended"
    assert st["skippable"] and st["skip_command"].startswith("./th skip")
    assert "--pre-engrave" not in st["next_command"]

    with pytest.raises(ValueError):
        cli.record_skip(b, "position-check", "no")  # a reason is required
    cli.record_skip(b, "position-check", "fretboard is out of frame for the whole video")
    m = load_manifest(b)
    pre["inputs"] = ve.preflight_inputs(b, m)
    (b / "extracted" / "preflight.json").write_text(json.dumps(pre), encoding="utf-8")
    assert cli.compute_bundle_status(b)["stage"] == "build_needed"


def test_preflight_gates_engraving_and_blocks_with_runnable_fix(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    _extracted(b)
    assert cli.compute_bundle_status(b)["stage"] == "preflight_needed"

    pre = {
        "verdict": "block_reextract",
        "should_block": True,
        "upstream_blockers": ["low_onset_alignment"],
        "blocker_details": {},
        "inputs": ve.preflight_inputs(b, load_manifest(b)),
    }
    (b / "extracted" / "preflight.json").write_text(json.dumps(pre), encoding="utf-8")
    st = cli.compute_bundle_status(b)
    assert st["stage"] == "preflight_blocked"
    assert "<" not in st["next_command"], "the first remediation must run verbatim"
    assert st["next_command_needs_input"] is False
    assert any("<n>" in a for a in st["alternatives"])

    # A new extraction makes the preflight stale -> must re-run before building
    _touch(b, "extracted/quantized_measures.json", b'{"measures": []}')
    assert cli.compute_bundle_status(b)["stage"] == "preflight_needed"


def test_stale_build_and_audio_only_render_are_detected(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    _rendered_and_verified(b, policy.SHIP, auditioned=True)
    m = load_manifest(b)
    m["build_evidence"] = ve.build_evidence(b)
    m["full_render_inputs"] = ve.score_inputs(b)
    save_manifest(b, m)
    assert cli.compute_bundle_status(b)["stage"] == "ready_to_ship"

    _touch(b, "extracted/quantized_measures.json", b'{"measures": [1]}')  # re-extracted
    assert cli.compute_bundle_status(b)["stage"] == "build_needed"


def test_audition_stage_offers_every_modality(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    _rendered_and_verified(b, policy.NEEDS_AUDITION)
    st = cli.compute_bundle_status(b)
    assert st["stage"] == "audition_needed"
    joined = " ".join([st["next_command"], *st["alternatives"]])
    for by in ("agent", "human", "visual_fallback"):
        assert f"--auditioned-by {by}" in joined
    assert st["user_prompt"]


def test_status_commands_run_verbatim_from_repo_root(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    for setup in (lambda: None, lambda: _touch(b, "audio/full_44k_mono.wav")):
        setup()
        cmd = cli.compute_bundle_status(b)["next_command"]
        assert cmd.startswith("./th "), cmd
    assert (ROOT / "th").is_file() and os.access(ROOT / "th", os.X_OK)


def test_unknown_verdict_forces_fresh_review(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    _rendered_and_verified(b, "continue")  # legacy vocabulary
    assert cli.compute_bundle_status(b)["stage"] == "review_needed"


# ---------------------------------------------------------------------------
# init: provenance + no silent overwrite
# ---------------------------------------------------------------------------


def _run_init(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "TH_TRANSCRIPTIONS_DIR": str(tmp_path / "t")}
    return subprocess.run([PY, str(TOOLS_DIR / "init_transcription.py"), *args, "--json"],
                          capture_output=True, text=True, env=env, timeout=60)


def test_init_records_honest_provenance_and_refuses_overwrite(tmp_path: Path) -> None:
    from synth_fixture import write_fixture

    media, _ = write_fixture("waltz-in-g", tmp_path)
    res = _run_init(tmp_path, str(media), "--copy", "--slug", "clip", "--instrument", "flute", "--meter", "unknown")
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["provenance"]["instrument"] == policy.USER_INTAKE
    assert out["provenance"]["meter"] == policy.UNKNOWN
    assert out["provenance"]["key_written"] == policy.DEFAULT  # never stated -> never "user_intake"
    b = tmp_path / "t" / "clip"
    assert load_manifest(b)["musical"]["key_written"] == ""  # extraction estimates it
    assert "unknown" in (b / "intake.md").read_text(encoding="utf-8")

    m = load_manifest(b)
    m["review"]["history"] = [{"pass_index": 0}]
    save_manifest(b, m)
    again = _run_init(tmp_path, str(media), "--copy", "--slug", "clip", "--instrument", "flute")
    assert again.returncode == 2
    assert load_manifest(b)["review"]["history"] == [{"pass_index": 0}]

    forced = _run_init(tmp_path, str(media), "--copy", "--slug", "clip", "--instrument", "flute", "--meter", "3/4", "--force")
    assert forced.returncode == 0, forced.stderr
    archived = Path(json.loads(forced.stdout)["archived_previous_state"])
    assert json.loads((archived / "manifest.json").read_text())["review"]["history"] == [{"pass_index": 0}]
    assert load_manifest(b)["provenance"]["meter"] == policy.USER_INTAKE


# ---------------------------------------------------------------------------
# review: unconfirmed facts vs evidence
# ---------------------------------------------------------------------------


def _analysis(meter: str = "4/4") -> dict[str, Any]:
    return {
        "meter": meter,
        "meter_candidates": [{"meter": "3/4", "score": 0.30}, {"meter": "4/4", "score": 0.25}],
        "pulse_meter_suggestion": {"meter": None},
    }


@pytest.mark.parametrize(
    ("prov", "blocks"),
    [(policy.DEFAULT, True), (policy.UNKNOWN, True), (policy.USER_INTAKE, False), (policy.AGENT_OVERRIDE, False)],
)
def test_unconfirmed_meter_cannot_win_a_near_tie(prov: str, blocks: bool) -> None:
    m = default_manifest("x")
    m["provenance"] = {"meter": prov}
    codes = [f["code"] for f in _audit_unconfirmed_facts(_analysis(), m, "lead-sheet")]
    assert ("unconfirmed_meter_mismatch" in codes) is blocks


def test_pre_engrave_blocks_and_reports_suggested_meter() -> None:
    m = default_manifest("x")
    m["provenance"] = {"meter": policy.UNKNOWN}
    m["musical"]["layout"] = "lead-sheet"
    quant = {"analysis": _analysis(), "measures": [{"measure": 1, "start_sec": 0.0, "slots": []}]}
    pre = pre_engrave_review(quant, m)
    assert pre["verdict"] == policy.BLOCK_REEXTRACT
    assert pre["blocker_details"]["unconfirmed_meter_mismatch"]["suggested"] == "3/4"



@pytest.mark.parametrize(
    ("configured", "pulse", "top", "expected"),
    [
        # Half-time pulse (2/4) under a 4/4 bar candidate is the same binary pulse: nothing to settle.
        ("4/4", "2/4", "4/4", None),
        # Agreeing bar-level evidence must be counted, so a lone dissenting pulse is a conflict, not a vote.
        ("4/4", "3/4", "4/4", "ambiguous_meter"),
        # Both sources agree against the default.
        ("4/4", "3/4", "3/4", "unconfirmed_meter_mismatch"),
        # Compatible pulse defers to the bar-level candidate, which disagrees with the default.
        ("3/4", "2/4", "4/4", "unconfirmed_meter_mismatch"),
        ("6/8", "12/8", "12/8", "unconfirmed_meter_mismatch"),
    ],
)
def test_meter_evidence_counts_agreement_and_pulse_families(configured, pulse, top, expected) -> None:
    m = default_manifest("x")
    m["provenance"] = {"meter": policy.DEFAULT}
    analysis = {
        "meter": configured,
        "meter_candidates": [{"meter": top, "score": 0.31}, {"meter": "3/4" if top != "3/4" else "4/4", "score": 0.13}],
        "pulse_meter_suggestion": {"meter": pulse},
    }
    codes = [f["code"] for f in _audit_unconfirmed_facts(analysis, m, "lead-sheet")]
    assert codes == ([expected] if expected else [])
    if expected == "unconfirmed_meter_mismatch":
        f = _audit_unconfirmed_facts(analysis, m, "lead-sheet")[0]
        assert f["details"]["suggested"] == top


def test_ambiguous_meter_stops_for_the_user_instead_of_grid_fixing(tmp_path: Path) -> None:
    res = cli._result(
        tmp_path, "preflight_blocked", "th extract x --meter <ask the user, or audition the opening>", [],
        alternatives=["th extract x --feel rubato"], needs_user=True,
    )
    assert res["needs_user"] is True
    assert res["next_command_needs_input"] is True
    assert "--meter <" in res["next_command"]


# ---------------------------------------------------------------------------
# audition: evidence-bound and stated
# ---------------------------------------------------------------------------


def test_audition_requires_notes_and_visual_fallback_requires_overlay(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    _rendered_and_verified(b, policy.NEEDS_AUDITION)

    def review(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([PY, str(TOOLS_DIR / "review_score.py"), str(b), "--json", *args],
                              capture_output=True, text=True, timeout=120)

    short = review("--auditioned-by", "agent", "--audition-notes", "fine")
    assert short.returncode == 1 and "audition-notes" in short.stdout
    visual = review("--auditioned-by", "visual_fallback", "--audition-notes", "onsets sit on the bar lines throughout")
    assert visual.returncode == 1 and "opening_ab.png" in visual.stdout
    ok = review("--auditioned-by", "human", "--audition-notes", "User: right meter, tempo and key; starts on time.")
    # The thin fixture scores below the delivery floor, so the review itself is a gate block (exit 2);
    # the audition must still be recorded.
    assert ok.returncode in (0, 2), ok.stdout + ok.stderr
    assert load_manifest(b)["review"]["audition"]["by"] == "human"
    compact = json.loads(ok.stdout)
    assert (ok.returncode == 2) == (compact["stop_gate"]["verdict"] in policy.BLOCKING_VERDICTS)
    assert "findings" not in compact and compact["report_path"].endswith("score_review.json")


# ---------------------------------------------------------------------------
# agent eval
# ---------------------------------------------------------------------------


def test_eval_detects_loops_and_scores_notes(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    rows = [{"cmd": "extract", "args": [str(b)], "returncode": 0, "duration_sec": 1.0}] * 3
    rows.append({"cmd": "review", "args": [str(b), "--pre-engrave"], "returncode": 2, "duration_sec": 0.1})
    (b / "run_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = grade_run(b)
    assert res["loops"] and res["loops"][0]["count"] == 3
    assert res["efficiency"]["failed_commands"] == 0 and res["efficiency"]["gate_blocks"] == 1
    assert res["passed"] is False

    f = note_f1([{"start": 0.50, "sounding_midi": 60}, {"start": 1.0, "sounding_midi": 61}],
                [{"start": 0.52, "midi": 60}, {"start": 1.0, "midi": 62}])
    assert f["matched"] == 1 and f["f1"] == 0.5


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------


def test_mcp_server_tools_and_sandbox() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    import asyncio

    import th_mcp

    server = th_mcp.build_server()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"workspace_status", "bundle_status", "run_stage", "try_patch", "record_audition", "view_image", "ship"} <= names
    with pytest.raises(ValueError):
        th_mcp._resolve_inside("/etc/hosts")
    assert th_mcp.run_stage_impl("rm", ["-rf", "/"])["status"] == "error"


# ---------------------------------------------------------------------------
# docs stay on the single CLI dialect
# ---------------------------------------------------------------------------


def test_skills_use_th_not_raw_scripts() -> None:
    offenders = []
    for skill in sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md")):
        text = skill.read_text(encoding="utf-8")
        if "tools/.venv/bin/python tools/" in text:
            offenders.append(skill.parent.name)
        front = text.split("---")[1]
        assert "Use when" in front or "use when" in front, f"{skill.parent.name}: description must say when to use it"
    assert not offenders, f"skills still call raw scripts: {offenders}"
