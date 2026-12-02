#!/usr/bin/env python3
"""Unified CLI driver (`th`) for the MuseScore Transcription Harness.

The agent loop is: `th status <bundle> --json` -> run `next_command` -> repeat, until `th ship` approves.

- `th status [<bundle>] [--json]`: deterministic pipeline state machine. Every stage has an exit:
  a `next_command`, `alternatives`, a `skip_command` (optional steps), or a `user_prompt` when only
  the user can answer. With no bundle, lists ingest/ media and every bundle's stage.
- `th ship <bundle> [--json]`: programmatic delivery gate (thresholds live in `tools/policy.py`).
- `th skip <bundle> <step> --reason "..."`: record a deliberate skip of an optional step.
- `th eval <bundle>`: grade the agent's run from `run_log.jsonl` (loops, failures, outcome).
- `th serve`: run the harness as an MCP server (stdio) for any MCP-capable agent.
- Pass-through dispatch to every stage tool with automatic `run_log.jsonl` telemetry.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import policy
from manifest import append_run_log, emit_error, emit_json, load_manifest, save_manifest, utc_now_iso
from verification_evidence import (
    audition_is_current,
    build_evidence,
    render_evidence,
    score_inputs,
    preflight_is_current,
    review_is_current,
    verification_is_current,
)

SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "doctor": ("doctor.py", "Environment, plugin, and capability health check"),
    "init": ("init_transcription.py", "Initialize a transcription bundle from ingest/"),
    "audio": ("extract_audio.py", "Extract 44.1kHz WAV (+ optional BS-RoFormer/Demucs stems)"),
    "frames": ("extract_frames.py", "Sample annotated video frames and contact sheet"),
    "extract": ("extract_notes.py", "Run note extraction, tempo grid, and Viterbi fretting"),
    "track-video": ("video_tracker.py", "Dense MediaPipe 3-point neck calibration and hand tracking"),
    "positions": ("position_check.py", "Blind video fretboard checkpoint plan/record/report"),
    "build": ("build_score.py", "Build MusicXML score from quantized measures + patches"),
    "ensemble": ("build_ensemble.py", "Merge multiple part bundles into a conductor score"),
    "render": ("render_verify.py", "Render .mscz, PNGs, PDF, MIDI, WAV, opening A/B mp3 + overlay"),
    "verify": ("verify_score.py", "Run closed-loop MusicXML + MIDI + DTW CQT verification"),
    "review": ("review_score.py", "Pre-engrave gate, 5-dimension rubric, stop gate, audition record"),
    "inspect": ("inspect_measures.py", "Bundle A/B WAV slices and beat strips for flagged bars"),
    "patch": ("patch_score.py", "View Score IR, diff sections, and run monotonic try-patch"),
    "auto-refine": ("auto_refine.py", "Automated batched residual self-healing via try-patch"),
    "benchmark": ("benchmark.py", "Cross-bundle quality and regression benchmark"),
    "mcp": ("mscore_mcp_bridge.py", "Direct WebSocket bridge to live MuseScore 4 API Server"),
}

FRETTED_LAYOUTS = {"guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab"}
SKIPPABLE_STEPS = {
    "position-check": "Video fretboard position check before engraving (fretted layouts with video).",
}
MEDIA_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".aif", ".aiff"}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _rel(bundle: Path) -> str:
    try:
        return str(bundle.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(bundle)


TH_CMD = os.environ.get("TH_CMD", "./th")


def has_placeholder(cmd: str) -> bool:
    """True when the command part (before any `#` comment) contains a <fill-in> slot."""
    return "<" in cmd.split("  #", 1)[0]


def runnable(cmd: str | None) -> str | None:
    """Commands `th status` prints must run verbatim from the repo root: `th ...` -> `./th ...`."""
    if cmd and cmd.startswith("th "):
        return f"{TH_CMD} {cmd[3:]}"
    return cmd


def _result(bundle: Path, stage: str, next_command: str | None, blockers: list[str], **extra: Any) -> dict[str, Any]:
    if "skip_command" in extra:
        extra["skip_command"] = runnable(extra["skip_command"])
    alternatives = [runnable(a) for a in extra.pop("alternatives", [])]
    next_command = runnable(next_command)
    # Prefer a command that runs verbatim; fill-in slots (<...>) go after runnable alternatives -- unless the
    # slot is a decision only the user can make, which must not be routed around (e.g. grid-fixing an unsettled meter).
    keep_fill_in = extra.pop("fill_in_is_next", False)
    if next_command and has_placeholder(next_command) and not extra.get("needs_user") and not keep_fill_in:
        verbatim = next((a for a in alternatives if not has_placeholder(a)), None)
        if verbatim:
            alternatives = [next_command, *[a for a in alternatives if a != verbatim]]
            next_command = verbatim
    extra["alternatives"] = alternatives
    extra["next_command_needs_input"] = bool(next_command and has_placeholder(next_command))
    out: dict[str, Any] = {
        "bundle": str(bundle),
        "stage": stage,
        "ready_to_ship": stage == "ready_to_ship",
        "blockers": blockers,
        "next_command": next_command,
        "alternatives": [],
        "needs_user": False,
        "user_prompt": None,
        "skippable": False,
        "skip_command": None,
        "unconfirmed_facts": [],
        "summary": {},
    }
    out.update(extra)
    return out


def compute_bundle_status(bundle: Path) -> dict[str, Any]:
    """Inspect a bundle and return its stage plus a concrete, non-looping way forward."""
    bundle = bundle.resolve()
    rel = _rel(bundle)
    if not (bundle / "manifest.json").is_file():
        return _result(
            bundle, "init_needed", f"th init <media_file> --slug {bundle.name}", ["Missing manifest.json"],
            needs_user=True,
            user_prompt="Run the one-round intake (instrument, solo vs mix, meter/feel, key, notation) before `th init`; "
            "pass `unknown` for anything the user doesn't know.",
        )

    manifest = load_manifest(bundle)
    mus = manifest.get("musical", {})
    stem = bundle.name
    renders = bundle / "renders"
    audio_mono = bundle / "audio" / "full_44k_mono.wav"
    quant_path = bundle / "extracted" / "quantized_measures.json"
    xml_path = bundle / "score" / f"{stem}.musicxml"
    mscz_path = bundle / "score" / f"{stem}.mscz"
    wav_path = renders / f"{stem}_rendered.wav"
    png_pages = sorted(renders.glob(f"{stem}-*.png")) if renders.exists() else []

    ver_report = _read_json(renders / "verification_report.json")
    ver_current = bool(
        ver_report
        and verification_is_current(bundle, ver_report)
        and ver_report.get("evidence", {}).get("render_current")
        and ver_report.get("evidence", {}).get("extraction_source_current")
    )
    rev_report = _read_json(renders / "score_review.json")
    rev_current = review_is_current(bundle, rev_report)
    auditioned = audition_is_current(bundle, (manifest.get("review") or {}).get("audition"))
    preflight = _read_json(bundle / "extracted" / "preflight.json")

    layout = str(mus.get("layout") or "guitar-linked-tab")
    has_video = bool(manifest.get("media", {}).get("has_video"))
    has_pos_obs = bool((manifest.get("video_positions") or {}).get("observations"))
    skipped = manifest.get("skipped_steps") or {}
    live_mscz = (manifest.get("live_mcp") or {}).get("source_of_truth") == "mscz"

    summary = {
        "slug": stem,
        "instrument": mus.get("instrument"),
        "backend": mus.get("backend"),
        "layout": layout,
        "meter": mus.get("meter"),
        "key_written": mus.get("key_written"),
        "verification_current": ver_current,
        "review_current": rev_current,
        "review_score": rev_report.get("total_score") if rev_report else None,
        "review_verdict": (rev_report.get("stop_gate") or {}).get("verdict") if rev_report else None,
        "opening_auditioned": auditioned,
        "opening_auditioned_by": ((manifest.get("review") or {}).get("audition") or {}).get("by") if auditioned else None,
        "passes_completed": manifest.get("review", {}).get("passes_completed", 0),
        "png_count": len(png_pages),
        "live_mcp_source_of_truth": "mscz" if live_mscz else "musicxml",
    }
    common = {"summary": summary, "unconfirmed_facts": policy.unconfirmed_facts(manifest)}

    def res(stage: str, nxt: str | None, blockers: list[str], **extra: Any) -> dict[str, Any]:
        return _result(bundle, stage, nxt, blockers, **{**common, **extra})

    if not audio_mono.is_file():
        return res("audio_needed", f"th audio {rel}", ["Audio WAV not yet extracted."])
    if not quant_path.is_file():
        return res("extract_needed", f"th extract {rel}", ["Notes not yet extracted."])

    preflight_current = preflight_is_current(bundle, manifest, preflight)
    if preflight_current and preflight.get("should_block") and not live_mscz:
        # A current blocking preflight outranks any score built from this extraction.
        codes = list(preflight.get("upstream_blockers") or [])
        if preflight.get("verdict") == policy.REARRANGE:
            codes = ["strum_shatter", *codes]
        cmds = policy.remediation_for(codes, rel, preflight.get("blocker_details"))
        cmds, exhausted = _untried_remediation(cmds, manifest, rel, codes)
        return res(
            "preflight_blocked", cmds[0] if cmds else f"th review {rel} --pre-engrave --full --json",
            [f"Preflight verdict {preflight.get('verdict')}: {', '.join(codes) or 'see report'}."],
            alternatives=cmds[1:],
            user_prompt=exhausted.get("user_prompt") or _blocker_user_prompt(codes),
            needs_user=exhausted.get("needs_user", False) or bool(set(codes) & policy.USER_DECISION_CODES),
        )

    if not xml_path.is_file():
        # Stage 2.5: preflight must be current before engraving.
        if not preflight_current:
            return res(
                "preflight_needed", f"th review {rel} --pre-engrave",
                ["Extraction preflight (Stage 2.5) has not run on the current extraction."],
            )
        # Stage 2.6: optional video position check (fretted layouts with video).
        if has_video and layout in FRETTED_LAYOUTS and not has_pos_obs and "position-check" not in skipped:
            contact = bundle / "frames" / "contact_sheet.jpg"
            first = f"th frames {rel} --interval 3.0 --contact-sheet" if not contact.is_file() else f"th positions {rel} auto --write-observations"
            return res(
                "position_check_recommended", first,
                ["Video fretboard positions not recorded yet (recommended before engraving)."],
                alternatives=[
                    f"th positions {rel} auto --write-observations",
                    f"th track-video {rel} --nut-xy X,Y --anchor-xy X,Y --anchor-fret F --ref-xy X,Y --ref-fret 12",
                    f"th positions {rel} plan  # manual blind checkpoints, then `record` and `th extract {rel} --refret-only`",
                ],
                skippable=True,
                skip_command=f'th skip {rel} position-check --reason "<why: fretboard not visible / occluded / user declined>"',
            )
        return res("build_needed", f"th build {rel}", ["MusicXML score not yet built."])

    stored_build = manifest.get("build_evidence")
    stages = manifest.get("stages") or {}
    built_at = (stages.get("build_score") or {}).get("completed_at")
    extracted_at = (stages.get("extract_notes") or {}).get("completed_at")
    build_stale = (
        stored_build != build_evidence(bundle)
        if stored_build
        else bool(built_at and extracted_at and built_at < extracted_at)  # bundles from before build_evidence
    )
    if build_stale and not live_mscz:
        return res(
            "build_needed", f"th build {rel}",
            ["MusicXML is stale: extraction or patches changed since the last build."],
        )

    render_cmd = f"th render {rel} --input score/{stem}.mscz --export-xml" if live_mscz else f"th render {rel}"
    if not mscz_path.is_file() or not wav_path.is_file() or not png_pages:
        return res("render_needed", render_cmd, ["Full MuseScore render (.mscz, PNGs, WAV, opening A/B) is missing or incomplete."])
    if manifest.get("render_evidence") != render_evidence(bundle):
        return res("render_needed", render_cmd, ["Rendered audio/MIDI do not match the current score."])
    full_inputs = manifest.get("full_render_inputs")
    if full_inputs is not None and full_inputs != score_inputs(bundle):
        return res(
            "render_needed", render_cmd,
            ["PNG pages and the opening A/B are from an older score (last render was --audio-only)."],
        )
    if not ver_current:
        return res(
            "verify_needed", f"th verify {rel}",
            ["Closed-loop verification report is missing or stale for the current score/render."],
            alternatives=[render_cmd + "  # if verify reports the render is stale"],
        )
    if not rev_current:
        return res("review_needed", f"th review {rel}", ["Quality review is missing or was computed on an older score/verification."])

    sg = rev_report.get("stop_gate") or {}
    verdict = str(sg.get("verdict") or "")
    score = float(rev_report.get("total_score") or 0.0)
    if verdict not in policy.REVIEW_VERDICTS or (verdict == policy.NEEDS_AUDITION and auditioned):
        return res("review_needed", f"th review {rel}", [f"Review verdict '{verdict}' is out of date; re-run the review."])

    if verdict in policy.BLOCKING_VERDICTS:
        codes = list(rev_report.get("upstream_blockers") or [])
        if verdict == policy.REARRANGE:
            codes = ["strum_shatter", *codes]
        cmds = policy.remediation_for(codes, rel, rev_report.get("blocker_details"))
        cmds, exhausted = _untried_remediation(cmds, manifest, rel, codes)
        if not cmds:
            # No upstream blocker code: bar-level findings (shifted/empty bars, warped bars) sank the score.
            judgment = _bar_level_judgment(bundle, rel)
            return res("blocked", judgment.pop("next_command"),
                       [f"Review blocked delivery ({verdict}): {sg.get('message', '')}".strip()], **judgment)
        return res(
            "blocked", cmds[0], [f"Review blocked delivery ({verdict}): {sg.get('message', '')}".strip()],
            alternatives=cmds[1:],
            user_prompt=exhausted.get("user_prompt") or _blocker_user_prompt(codes),
            needs_user=exhausted.get("needs_user", False) or bool(set(codes) & policy.USER_DECISION_CODES),
        )
    if verdict == policy.IMPROVE:
        # Each polish step runs once per review: inspect -> auto-refine -> hand-written try-patch (agent judgment).
        steps = [
            f"th inspect {rel} --flagged",
            f"th auto-refine {rel}",
            f"th patch {rel} try-patch --per-bar --patch '<json patch ops from top_actions>'",
        ]
        done = _ran_since_last_review(bundle)
        todo = [c for c, name in zip(steps, ("inspect", "auto-refine", None)) if name is None or name not in done]
        return res(
            "refine_needed", todo[0],
            [f"Rubric {score:.1f}/100: polish pass {sg.get('passes_used', 0) + 1}/{sg.get('max_passes', policy.MAX_PASSES)} recommended."],
            alternatives=[
                *todo[1:],
                f"th review {rel}  # after patches + `th render {rel}` + `th verify {rel}`",
            ],
            # Once the automatic steps ran, the next move is a judgment call (which bars to patch): never
            # route around it to a step that already ran.
            fill_in_is_next=len(todo) == 1,
        )
    if verdict in policy.DELIVERABLE_VERDICTS | {policy.NEEDS_AUDITION} and not auditioned:
        mp3 = f"{rel}/renders/{stem}_opening_ab.mp3"
        png = f"{rel}/renders/{stem}_opening_ab.png"
        return res(
            "audition_needed",
            f'th review {rel} --auditioned-by agent --audition-notes "<meter, tempo, start offset, pitch/capo, groove: what you heard>"',
            ["Opening A/B has not been auditioned for the current render."],
            alternatives=[
                f'th review {rel} --auditioned-by human --audition-notes "<the user\'s words>"',
                f'th review {rel} --auditioned-by visual_fallback --audition-notes "<what {png} shows>"',
            ],
            user_prompt=(
                f"If you cannot listen to audio, either ask the user to play {mp3} (original first, then the "
                f"render) and confirm meter, tempo and pitch, or inspect {png} (onsets vs bar lines, chroma rows)."
            ),
        )
    if score < policy.CRITIC_MIN:
        judgment = _bar_level_judgment(bundle, rel)
        return res(
            "blocked", judgment.pop("next_command"),
            [f"Rubric score {score:.1f} is below the {policy.CRITIC_MIN:.0f}-point delivery floor."], **judgment,
        )
    return res("ready_to_ship", f"th ship {rel}", [])


def _bar_level_judgment(bundle: Path, rel: str) -> dict[str, Any]:
    """Next step when a review blocks on bar-level findings that no extraction flag addresses.

    Reading the findings is not a step (a literal driver repeats it forever): the move is a hand-written
    patch for the flagged bars, and once one has been tried since the last review, the user decides.
    """
    read = f"th review {rel} --json --full  # the high-severity findings name the bars"
    patch = f"th patch {rel} try-patch --per-bar --patch '<json patch ops for the high-severity bars>'"
    if "patch" in _ran_since_last_review(bundle):
        return {
            "next_command": f"th review {rel}  # after `th render {rel}` + `th verify {rel}`, if the patch changed the score",
            "alternatives": [read, patch],
            "needs_user": True,
            "user_prompt": (
                "Bar-level problems still block delivery after a patch attempt. Show the user the flagged bars "
                "(review findings, renders/*.png) and ask whether to keep patching, re-extract (tempo, pickup, "
                "trim), or accept the best attempt with these bars listed as caveats."
            ),
        }
    return {"next_command": patch, "alternatives": [read], "fill_in_is_next": True}


def _untried_remediation(cmds: list[str], manifest: dict[str, Any], rel: str, codes: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Drop re-extractions already in effect; when nothing new is left, hand the decision to the user."""
    params = ((manifest.get("stages") or {}).get("extract_notes") or {}).get("params") or {}
    fresh = [c for c in cmds if not policy.remediation_already_applied(c, params)]
    if fresh or not cmds:
        return fresh, {}
    tried = ", ".join(c.split(f"{rel} ", 1)[-1] for c in cmds)
    return [f"th review {rel} --json --full  # read the findings with the user"], {
        "needs_user": True,
        "user_prompt": (
            f"The automatic fixes for {', '.join(codes)} are already in effect ({tried}) and the blocker remains. "
            "Ask the user to audition the opening (or inspect the overlay) and decide: lock the tempo "
            "(`--override-eighth-sec`), give the meter/pickup, or trim the take. If none applies, report the "
            "best attempt with this blocker as a caveat; don't ship it as verified."
        ),
    }


def _ran_since_last_review(bundle: Path) -> set[str]:
    """`th` commands that succeeded after the most recent full review (from run_log.jsonl)."""
    path = bundle / "run_log.jsonl"
    if not path.is_file():
        return set()
    done: set[str] = set()
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        cmd, args = row.get("cmd"), row.get("args") or []
        if cmd == "review":
            if "--pre-engrave" not in args:
                break
            continue
        if row.get("returncode") == 0 and cmd:
            done.add(str(cmd))
    return done


def _blocker_user_prompt(codes: list[str]) -> str | None:
    """Blockers that only the user can settle."""
    asks = []
    if "partial_source_coverage" in codes:
        asks.append("whether the untranscribed part of the recording is a false start or a duplicate take")
    if "ambiguous_meter" in codes or "unconfirmed_meter_mismatch" in codes:
        asks.append("the meter or tune type (reel/hornpipe 4/4, jig 6/8, slip jig 9/8, waltz 3/4), if they know it")
    if "unconfirmed_tuning_mismatch" in codes:
        asks.append("the tuning/capo, if they know it")
    return ("Ask the user " + "; and ".join(asks) + ".") if asks else None


def evaluate_ship_gate(bundle: Path) -> dict[str, Any]:
    """Programmatic Critic/delivery gate: refuses delivery if any hard invariant is violated."""
    status = compute_bundle_status(bundle)
    bundle = bundle.resolve()
    stem = bundle.name
    blockers = list(status["blockers"])

    ver_report = _read_json(bundle / "renders" / "verification_report.json")
    rev_report = _read_json(bundle / "renders" / "score_review.json")
    blockers.extend(policy.ship_metric_blockers(ver_report))

    can_ship = status["ready_to_ship"] and not blockers
    renders_dir = bundle / "renders"
    png_pages = sorted(str(p) for p in renders_dir.glob(f"{stem}-*.png")) if renders_dir.exists() else []
    deliverables = {
        "mscz": str(bundle / "score" / f"{stem}.mscz"),
        "musicxml": str(bundle / "score" / f"{stem}.musicxml"),
        "pdf": str(renders_dir / f"{stem}.pdf"),
        "opening_ab_mp3": str(renders_dir / f"{stem}_opening_ab.mp3"),
        "opening_ab_png": str(renders_dir / f"{stem}_opening_ab.png"),
        "verification_report": str(renders_dir / "verification_report.json"),
        "score_review": str(renders_dir / "score_review.json"),
        "png_pages": png_pages,
    }
    return {
        "status": "ship" if can_ship else "block",
        "can_ship": can_ship,
        "bundle": str(bundle),
        "stage": status["stage"],
        "blockers": blockers,
        "next_command": None if can_ship else status["next_command"],
        "alternatives": [] if can_ship else status["alternatives"],
        "user_prompt": None if can_ship else status["user_prompt"],
        "unconfirmed_facts": status["unconfirmed_facts"],
        "summary": status["summary"],
        "deliverables": deliverables,
        "rubric_score": rev_report.get("total_score") if rev_report else None,
    }


def transcriptions_dir() -> Path:
    return Path(os.environ.get("TH_TRANSCRIPTIONS_DIR") or (REPO_ROOT / "transcriptions")).expanduser()


def workspace_overview(root: Path = REPO_ROOT) -> dict[str, Any]:
    """First-contact view: media waiting in ingest/ and every bundle's stage."""
    ingest = root / "ingest"
    media = (
        sorted(str(p.relative_to(root)) for p in ingest.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES)
        if ingest.is_dir()
        else []
    )
    bundles = []
    tdir = transcriptions_dir() if root == REPO_ROOT else root / "transcriptions"
    if tdir.is_dir():
        for b in sorted(p for p in tdir.iterdir() if p.is_dir() and (p / "manifest.json").is_file()):
            st = compute_bundle_status(b)
            bundles.append({"bundle": _rel(b), "stage": st["stage"], "next_command": st["next_command"]})
    nxt = f"ffprobe -hide_banner {media[0]}  # then run the intake round and `th init`" if media else None
    return {
        "ingest_media": media,
        "bundles": bundles,
        "next_command": nxt,
        "user_prompt": None if (media or bundles) else "ingest/ is empty: ask the user to drop a recording in or share a path.",
    }


def record_skip(bundle: Path, step: str, reason: str) -> dict[str, Any]:
    if step not in SKIPPABLE_STEPS:
        raise ValueError(f"'{step}' is not skippable. Skippable steps: {', '.join(sorted(SKIPPABLE_STEPS))}.")
    if len(reason.strip()) < 10:
        raise ValueError("--reason must explain the skip (>= 10 chars).")
    manifest = load_manifest(bundle)
    manifest.setdefault("skipped_steps", {})[step] = {"reason": reason.strip(), "at": utc_now_iso()}
    save_manifest(bundle, manifest)
    return {"status": "ok", "skipped": step, "reason": reason.strip()}


def _find_bundle_arg(args: list[str]) -> Path | None:
    for tok in args:
        if tok.startswith("-"):
            continue
        p = Path(tok)
        if (p / "manifest.json").is_file():
            return p.resolve()
    return None


def _init_bundle_path(args: list[str]) -> Path | None:
    """Bundle created by `th init` (slug from --slug, else the media file stem)."""
    import re

    slug = None
    if "--slug" in args and args.index("--slug") + 1 < len(args):
        slug = args[args.index("--slug") + 1]
    else:
        positional = [a for a in args if not a.startswith("-")]
        slug = Path(positional[0]).stem if positional else None
    if not slug:
        return None
    slug = re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")
    p = transcriptions_dir() / slug
    return p if (p / "manifest.json").is_file() else None


def _print_status(st: dict[str, Any]) -> None:
    print(f"Bundle: {st['bundle']}")
    print(f"Stage:  {st['stage']} | Ready to ship: {st['ready_to_ship']}")
    for b in st["blockers"]:
        print(f"  - {b}")
    if st.get("unconfirmed_facts"):
        print(f"Unconfirmed facts (evidence may override): {', '.join(st['unconfirmed_facts'])}")
    print(f"Next:   {st['next_command']}")
    for alt in st.get("alternatives") or []:
        print(f"  or:   {alt}")
    if st.get("skip_command"):
        print(f"  skip: {st['skip_command']}")
    if st.get("user_prompt"):
        print(f"User:   {st['user_prompt']}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: th <command> [args...]\n")
        print("Agent loop: `th status <bundle> --json` -> run next_command -> repeat -> `th ship <bundle>`.\n")
        print("State-machine commands:")
        print("  status [<bundle>] [--json]          Stage, blockers, next command (no bundle: ingest/ + all bundles)")
        print("  ship   <bundle> [--json]            Enforce delivery gates (tools/policy.py)")
        print("  skip   <bundle> <step> --reason R   Record a deliberate skip of an optional step")
        print("  eval   <bundle> [--json]            Grade the agent run from run_log.jsonl")
        print("  serve                               Run the harness as an MCP server over stdio")
        print("\nPipeline commands (pass --help to any subcommand):")
        for name, (_, desc) in SUBCOMMANDS.items():
            print(f"  {name:<14s} {desc}")
        return 0

    cmd = argv[0]
    rest = argv[1:]

    if cmd == "status":
        p = argparse.ArgumentParser(prog="th status", description="Inspect bundle state and next command")
        p.add_argument("bundle", nargs="?", help="Path to transcriptions/<slug> (omit for a workspace overview)")
        p.add_argument("--json", action="store_true", help="Emit structured JSON output")
        ns = p.parse_args(rest)
        if not ns.bundle:
            ov = workspace_overview()
            if ns.json:
                emit_json(ov)
            else:
                print(f"ingest/: {', '.join(ov['ingest_media']) or '(empty)'}")
                for b in ov["bundles"]:
                    print(f"  {b['stage']:<28s} {b['bundle']}")
                if ov["user_prompt"]:
                    print(f"User: {ov['user_prompt']}")
            return 0
        st = compute_bundle_status(Path(ns.bundle))
        emit_json(st) if ns.json else _print_status(st)
        return 0

    if cmd == "ship":
        p = argparse.ArgumentParser(prog="th ship", description="Enforce delivery & Critic gates")
        p.add_argument("bundle", help="Path to transcriptions/<slug>")
        p.add_argument("--json", action="store_true", help="Emit structured JSON output")
        ns = p.parse_args(rest)
        bundle = Path(ns.bundle).resolve()
        res = evaluate_ship_gate(bundle)
        if (bundle / "manifest.json").is_file():
            append_run_log(bundle, {"cmd": "ship", "can_ship": res["can_ship"], "blockers": res["blockers"]})
        if ns.json:
            emit_json(res)
        elif res["can_ship"]:
            print(f"SHIP APPROVED: {bundle.name} (rubric {res['rubric_score']}/100)")
            for k, v in res["deliverables"].items():
                print(f"  {k}: {v}")
        else:
            print(f"SHIP BLOCKED: {bundle.name}")
            for b in res["blockers"]:
                print(f"  - {b}")
            if res["next_command"]:
                print(f"Next: {res['next_command']}")
        return 0 if res["can_ship"] else 2

    if cmd == "skip":
        p = argparse.ArgumentParser(prog="th skip", description="Record a deliberate skip of an optional step")
        p.add_argument("bundle", help="Path to transcriptions/<slug>")
        p.add_argument("step", choices=sorted(SKIPPABLE_STEPS))
        p.add_argument("--reason", required=True, help="Why the step is being skipped")
        p.add_argument("--json", action="store_true")
        ns = p.parse_args(rest)
        bundle = Path(ns.bundle).resolve()
        try:
            out = record_skip(bundle, ns.step, ns.reason)
        except ValueError as exc:
            emit_error(str(exc), as_json=ns.json)
            return 2
        append_run_log(bundle, {"cmd": "skip", "step": ns.step, "reason": ns.reason})
        emit_json(out) if ns.json else print(f"Skipped {ns.step}: {ns.reason}")
        return 0

    if cmd == "eval":
        from agent_eval import main as eval_main

        return eval_main(rest)

    if cmd == "serve":
        from th_mcp import main as serve_main

        return serve_main(rest)

    if cmd not in SUBCOMMANDS:
        emit_error(f"Unknown command '{cmd}'.", hint="Run `th --help` to see available commands.")
        return 2

    script_name, _ = SUBCOMMANDS[cmd]
    script_path = TOOLS_DIR / script_name
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, str(script_path), *rest])  # noqa: PLW1510 - interactive pass-through, no timeout
    elapsed = round(time.monotonic() - t0, 2)

    bundle_path = _find_bundle_arg(rest)
    if bundle_path is None and cmd == "init" and proc.returncode == 0:
        bundle_path = _init_bundle_path(rest)
    if bundle_path is not None:
        try:
            append_run_log(
                bundle_path,
                {"cmd": cmd, "script": script_name, "args": rest, "returncode": proc.returncode, "duration_sec": elapsed},
            )
        except Exception:
            pass
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
