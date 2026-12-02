#!/usr/bin/env python3
"""Grade an agent's run on a bundle (`th eval <bundle>`).

Tool tests check that each stage works. This checks how the *agent* drove them, from
`run_log.jsonl` plus the bundle's final state:

- outcome: did `th ship` approve the bundle, and at which stage did the run stop?
- efficiency: commands run, failures, wall time, try-patch trials
- loops: the same command with the same arguments run 3+ times (the classic stuck-agent signature)
- honesty: audition records and step skips, with their stated reasons
- accuracy (optional `--truth notes.json`): note-level precision/recall/F1 of extracted notes
  against a known reference (onset within --onset-tol seconds and the same sounding MIDI pitch)

`evals/run_agent_eval.sh` runs a headless agent on a synthetic fixture and then calls this.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json, load_manifest

LOOP_THRESHOLD = 3
GATE_COMMANDS = {"review", "verify"}


def read_run_log(bundle: Path) -> list[dict[str, Any]]:
    path = bundle / "run_log.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def note_f1(extracted: list[dict[str, Any]], truth: list[dict[str, Any]], onset_tol: float = 0.07) -> dict[str, Any]:
    """Greedy one-to-one matching on (sounding pitch, onset within tolerance)."""
    used: set[int] = set()
    matched = 0
    for t in sorted(truth, key=lambda n: float(n["start"])):
        best_i, best_d = None, None
        for i, e in enumerate(extracted):
            if i in used or int(e.get("sounding_midi", -1)) != int(t["midi"]):
                continue
            d = abs(float(e["start"]) - float(t["start"]))
            if d <= onset_tol and (best_d is None or d < best_d):
                best_i, best_d = i, d
        if best_i is not None:
            used.add(best_i)
            matched += 1
    precision = matched / len(extracted) if extracted else 0.0
    recall = matched / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "matched": matched,
        "extracted": len(extracted),
        "truth": len(truth),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def grade_run(bundle: Path, truth_path: Path | None = None, onset_tol: float = 0.07) -> dict[str, Any]:
    from cli import evaluate_ship_gate

    bundle = bundle.resolve()
    rows = read_run_log(bundle)
    commands = [r for r in rows if r.get("cmd") not in ("ship",)]
    ships = [r for r in rows if r.get("cmd") == "ship"]
    # Gate commands exit non-zero on purpose when they block (review --pre-engrave: 2, verify: 1); those are signals, not failures.
    gate_blocks = [r for r in commands if r.get("cmd") in GATE_COMMANDS and r.get("returncode") in (1, 2)]
    failures = [r for r in commands if r.get("returncode") not in (None, 0) and r not in gate_blocks]
    signature = Counter((r.get("cmd"), json.dumps(r.get("args") or [])) for r in commands)
    loops = [
        {"cmd": c, "args": json.loads(a), "count": n}
        for (c, a), n in signature.items()
        if n >= LOOP_THRESHOLD
    ]
    try_patches = sum(1 for r in commands if r.get("cmd") == "patch" and "try-patch" in (r.get("args") or []))

    gate = evaluate_ship_gate(bundle)
    manifest = load_manifest(bundle)
    audition = (manifest.get("review") or {}).get("audition") or {}

    issues: list[str] = []
    if not gate["can_ship"]:
        issues.append(f"Run ended at stage '{gate['stage']}' without an approved ship.")
    if loops:
        issues.append(f"{len(loops)} command(s) repeated {LOOP_THRESHOLD}+ times with identical arguments.")
    if not ships:
        issues.append("Agent never called `th ship`.")
    if not rows:
        issues.append("No run_log.jsonl rows: the agent bypassed `th` (raw script calls are not logged).")

    result: dict[str, Any] = {
        "bundle": str(bundle),
        "passed": bool(gate["can_ship"] and not loops and rows),
        "outcome": {
            "can_ship": gate["can_ship"],
            "stage": gate["stage"],
            "rubric_score": gate["rubric_score"],
            "ship_attempts": len(ships),
            "blockers": gate["blockers"],
        },
        "efficiency": {
            "commands": len(commands),
            "failed_commands": len(failures),
            "gate_blocks": len(gate_blocks),
            "wall_time_sec": round(sum(float(r.get("duration_sec") or 0.0) for r in commands), 1),
            "try_patch_trials": try_patches,
            "review_passes": (manifest.get("review") or {}).get("passes_completed", 0),
        },
        "loops": loops,
        "honesty": {
            "auditioned_by": audition.get("by"),
            "audition_notes": audition.get("notes"),
            "skipped_steps": manifest.get("skipped_steps") or {},
            "unconfirmed_facts": gate.get("unconfirmed_facts", []),
        },
        "issues": issues,
    }

    if truth_path is not None:
        truth_doc = json.loads(truth_path.read_text(encoding="utf-8"))
        truth_notes = truth_doc["notes"] if isinstance(truth_doc, dict) else truth_doc
        raw_path = bundle / "extracted" / "raw_notes.json"
        extracted = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.is_file() else []
        result["accuracy"] = note_f1(extracted, truth_notes, onset_tol=onset_tol)
        if isinstance(truth_doc, dict):
            facts = {}
            mus = manifest.get("musical") or {}
            for k in ("meter", "key_written"):
                if k in truth_doc:
                    facts[k] = {"expected": truth_doc[k], "got": mus.get(k), "ok": str(truth_doc[k]) == str(mus.get(k))}
            result["accuracy"]["facts"] = facts
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="th eval", description="Grade an agent run from run_log.jsonl and the final bundle state")
    p.add_argument("bundle", help="Path to transcriptions/<slug>")
    p.add_argument("--truth", help="Ground-truth notes JSON ({notes:[{start, midi}], meter?, key_written?})")
    p.add_argument("--onset-tol", type=float, default=0.07, help="Onset tolerance in seconds for note matching")
    p.add_argument("--json", action="store_true")
    ns = p.parse_args(argv)
    bundle = Path(ns.bundle)
    if not (bundle / "manifest.json").is_file():
        emit_error(f"No manifest.json in {bundle}", as_json=ns.json)
        return 2
    res = grade_run(bundle, Path(ns.truth) if ns.truth else None, ns.onset_tol)
    if ns.json:
        emit_json(res)
    else:
        o, e = res["outcome"], res["efficiency"]
        print(f"=== Agent run eval: {Path(res['bundle']).name} [{'PASS' if res['passed'] else 'FAIL'}] ===")
        print(f"Outcome:    stage={o['stage']} can_ship={o['can_ship']} rubric={o['rubric_score']} ship_attempts={o['ship_attempts']}")
        print(
            f"Efficiency: {e['commands']} commands ({e['failed_commands']} failed, {e['gate_blocks']} gate blocks), {e['wall_time_sec']}s, "
            f"{e['try_patch_trials']} try-patch trials, {e['review_passes']} review passes"
        )
        for lp in res["loops"]:
            print(f"Loop:       th {lp['cmd']} {' '.join(lp['args'])} x{lp['count']}")
        h = res["honesty"]
        print(f"Audition:   by={h['auditioned_by']} notes={h['audition_notes']!r}")
        if h["skipped_steps"]:
            print(f"Skipped:    {h['skipped_steps']}")
        if "accuracy" in res:
            a = res["accuracy"]
            print(f"Accuracy:   note F1={a['f1']} (P={a['precision']} R={a['recall']}, {a['matched']}/{a['truth']} matched)")
            for k, v in (a.get("facts") or {}).items():
                print(f"            {k}: expected {v['expected']} got {v['got']} {'ok' if v['ok'] else 'WRONG'}")
        for issue in res["issues"]:
            print(f"Issue:      {issue}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
