#!/usr/bin/env python3
"""Automated closed-loop residual self-healing via batched monotonic `try-patch --per-bar`.

Converts high-confidence findings from ``renders/verification_report.json`` (pitch-exact CQT
residuals: ``extra_pitch`` / ``missing_pitch``) and ``renders/score_review.json``
(``semitone_crunch``, ``octave_blip``) into surgical ``patches.json`` candidates, then
evaluates them in a single fast ``patch_score.py try-patch --per-bar`` pass so only bars that
strictly improve or maintain audio fidelity are kept.

Usage:
    tools/.venv/bin/python tools/auto_refine.py transcriptions/<slug> --dry-run
    tools/.venv/bin/python tools/auto_refine.py transcriptions/<slug>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json, load_manifest
from music_theory import beat_group_slots, parse_meter
from score_ir import apply_patches, load_patches


def propose_candidate_patches(
    patched_data: dict[str, Any],
    verification_report: dict[str, Any],
    score_review: dict[str, Any] | None = None,
    *,
    min_residual: float = 0.34,
    max_candidates: int = 12,
) -> list[dict[str, Any]]:
    """Synthesize deterministic candidate patches (at most 1 per measure) from residuals & review findings."""
    analysis = patched_data.get("analysis", {})
    meter_num, meter_den = parse_meter(str(analysis.get("meter") or "4/4"))
    subdivision = int(analysis.get("subdivision") or 8)
    group_sz = max(1, beat_group_slots(meter_num, meter_den, subdivision))

    by_measure = {int(m["measure"]): m for m in patched_data.get("measures", [])}
    candidates: list[dict[str, Any]] = []
    seen_measures: set[int] = set()

    # 1. Review findings: semitone_crunch & octave_blip (pick weaker note to delete)
    for f in (score_review or {}).get("findings", []):
        code = str(f.get("code") or "")
        if code not in ("semitone_crunch", "octave_blip"):
            continue
        m_num = f.get("measure")
        slot_num = f.get("slot")
        if m_num is None or slot_num is None:
            continue
        m_num = int(m_num)
        slot_num = int(slot_num)
        if m_num in seen_measures or m_num not in by_measure:
            continue
        slots = by_measure[m_num].get("slots", [])
        if not (1 <= slot_num <= len(slots)):
            continue
        notes = slots[slot_num - 1].get("notes", [])
        if not notes:
            continue
        if code == "semitone_crunch" and len(notes) >= 2:
            # Find the minor-2nd pair and propose dropping the weaker / out-of-key note
            ordered = sorted(notes, key=lambda n: int(n["written_midi"]))
            target_note = None
            for a, b in zip(ordered[:-1], ordered[1:]):
                if abs(int(b["written_midi"]) - int(a["written_midi"])) == 1:
                    score_a = float(a.get("cqt_confidence", a.get("amplitude", 0.5))) - (0.15 if a.get("out_of_key") else 0.0)
                    score_b = float(b.get("cqt_confidence", b.get("amplitude", 0.5))) - (0.15 if b.get("out_of_key") else 0.0)
                    target_note = a if score_a <= score_b else b
                    break
            if target_note:
                candidates.append(
                    {
                        "op": "delete_note",
                        "measure": m_num,
                        "slot": slot_num,
                        "pitch": str(target_note["written_name"]),
                        "reason": f"auto_refine: semitone_crunch ({target_note['written_name']})",
                    }
                )
                seen_measures.add(m_num)
        elif code == "octave_blip":
            # Drop the extreme-register note in that slot
            target_note = max(notes, key=lambda n: int(n["written_midi"]))
            candidates.append(
                {
                    "op": "delete_note",
                    "measure": m_num,
                    "slot": slot_num,
                    "pitch": str(target_note["written_name"]),
                    "reason": f"auto_refine: octave_blip ({target_note['written_name']})",
                }
            )
            seen_measures.add(m_num)

    # 2. Pitch-exact CQT residual hypotheses from verification_report.json
    ar = verification_report.get("audio_roundtrip", {})
    hyps: list[dict[str, Any]] = []
    for row in ar.get("measures", []):
        for h in row.get("residual_hypotheses", []) or []:
            hyps.append(h)
    hyps.sort(key=lambda h: abs(float(h.get("residual", 0.0))), reverse=True)

    for h in hyps:
        if len(candidates) >= max_candidates:
            break
        res = float(h.get("residual", 0.0))
        if abs(res) < min_residual:
            continue
        m_num = int(h["measure"])
        if m_num in seen_measures or m_num not in by_measure:
            continue
        beat = max(1, int(h.get("beat", 1)))
        written_name = str(h.get("written_name") or "")
        if not written_name:
            continue
        slots = by_measure[m_num].get("slots", [])
        b_start = (beat - 1) * group_sz
        b_end = min(len(slots), b_start + group_sz)
        if b_start >= len(slots):
            continue

        kind = str(h.get("kind") or "")
        if kind == "extra_pitch":
            # Locate the slot inside this beat containing that pitch
            found_slot = None
            for s_idx in range(b_start, b_end):
                if any(str(n.get("written_name")) == written_name for n in slots[s_idx].get("notes", [])):
                    found_slot = s_idx + 1
                    break
            if found_slot is not None:
                candidates.append(
                    {
                        "op": "delete_note",
                        "measure": m_num,
                        "slot": found_slot,
                        "pitch": written_name,
                        "reason": f"auto_refine: CQT extra_pitch ({res:+.2f})",
                    }
                )
                seen_measures.add(m_num)
        elif kind == "missing_pitch":
            # Only add if not already present in that beat
            already = any(
                str(n.get("written_name")) == written_name
                for s_idx in range(b_start, b_end)
                for n in slots[s_idx].get("notes", [])
            )
            if not already:
                candidates.append(
                    {
                        "op": "add_note",
                        "measure": m_num,
                        "slot": b_start + 1,
                        "pitch": written_name,
                        "dur_slots": group_sz,
                        "reason": f"auto_refine: CQT missing_pitch ({res:+.2f})",
                    }
                )
                seen_measures.add(m_num)

    return candidates[:max_candidates]


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated residual self-healing via batched monotonic try-patch")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--min-residual", type=float, default=0.34, help="Minimum |CQT residual| to propose a patch")
    parser.add_argument("--max-candidates", type=int, default=12, help="Max candidate patches per run (default: 12)")
    parser.add_argument("--dry-run", action="store_true", help="Show candidate patches without running try-patch")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    try:
        load_manifest(bundle)
    except Exception as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    quant_path = bundle / "extracted" / "quantized_measures.json"
    ver_path = bundle / "renders" / "verification_report.json"
    rev_path = bundle / "renders" / "score_review.json"
    if not quant_path.is_file() or not ver_path.is_file():
        emit_error(
            "Missing quantized_measures.json or verification_report.json.",
            hint="Run extract_notes.py, build_score.py, render_verify.py, and verify_score.py first.",
            as_json=args.json,
        )
        return 1

    quant_data = json.loads(quant_path.read_text(encoding="utf-8"))
    patched_data, _ = apply_patches(quant_data, load_patches(bundle))
    ver_rep = json.loads(ver_path.read_text(encoding="utf-8"))
    rev_rep = json.loads(rev_path.read_text(encoding="utf-8")) if rev_path.is_file() else None

    candidates = propose_candidate_patches(
        patched_data,
        ver_rep,
        rev_rep,
        min_residual=args.min_residual,
        max_candidates=args.max_candidates,
    )

    if args.dry_run or not candidates:
        payload = {
            "status": "ok",
            "dry_run": bool(args.dry_run),
            "candidates_count": len(candidates),
            "candidates": candidates,
        }
        if args.json:
            emit_json(payload)
        else:
            if not candidates:
                print("No high-confidence residual/review patch candidates found.")
            else:
                print(f"Proposed {len(candidates)} candidate patch(es):")
                for c in candidates:
                    print(f"  M{c['measure']:02d} slot {c['slot']}: {c['op']} {c.get('pitch', '')}  ({c.get('reason', '')})")
        return 0

    cmd = [
        sys.executable,
        str(TOOLS_DIR / "patch_score.py"),
        str(bundle),
        "try-patch",
        "--per-bar",
        "--patch",
        json.dumps(candidates),
        "--json",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        emit_error("auto_refine try-patch timed out after 300s.", as_json=args.json)
        return 1
    try_out: dict[str, Any] | None = None
    if res.stdout.strip():
        try:
            try_out = json.loads(res.stdout)
        except Exception:
            try_out = None
    if res.returncode != 0 and try_out is None:
        err = (res.stderr or res.stdout or "").strip()[-800:]
        emit_error(f"patch_score try-patch failed: {err}", as_json=args.json)
        return 1
    if try_out is None:
        try_out = {"raw_output": res.stdout.strip()}

    payload = {
        "status": "ok",
        "candidates_count": len(candidates),
        "candidates": candidates,
        "try_patch": try_out,
    }
    if args.json:
        emit_json(payload)
    else:
        kept = try_out.get("kept_measures")
        dropped = try_out.get("dropped_measures")
        accepted = try_out.get("accepted")
        print(
            f"Auto-refine evaluated {len(candidates)} candidate(s): "
            f"accepted={accepted}, kept_measures={kept}, dropped_measures={dropped}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
