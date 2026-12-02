#!/usr/bin/env python3
"""Inspect compact Score IR, diff repeated sections, manage non-destructive score/patches.json edits,
and run monotonic hill-climbing patch trials (`try-patch`) gated by closed-loop verification."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json, load_manifest, save_manifest
from verification_evidence import verification_is_current
from score_ir import (
    apply_patches,
    default_patches_doc,
    diff_sections,
    load_patches,
    render_compact_view,
    save_patches,
)


def _parse_measure_filter(spec: str) -> set[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def _load_verification_report(bundle: Path) -> dict[str, Any]:
    rep_path = bundle / "renders" / "verification_report.json"
    if not rep_path.exists():
        return {}
    try:
        return json.loads(rep_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_verification_measure_scores(bundle: Path) -> dict[int, dict[str, Any]]:
    rep = _load_verification_report(bundle)
    rows = rep.get("audio_roundtrip", {}).get("measures", [])
    return {int(r["measure"]): r for r in rows}


def _parse_patch_arg(raw_spec: str) -> list[dict[str, Any]]:
    s = raw_spec.strip()
    parsed = json.loads(Path(s[1:]).read_text(encoding="utf-8")) if s.startswith("@") else json.loads(s)
    return parsed if isinstance(parsed, list) else [parsed]


def _run_rebuild_and_verify(bundle: Path, *, audio_only: bool = False) -> tuple[bool, dict[str, Any]]:
    """Deterministically run build_score -> render_verify -> verify_score and return report."""
    py = sys.executable
    for script in ("build_score.py", "render_verify.py", "verify_score.py"):
        cmd = [py, str(TOOLS_DIR / script), str(bundle), "--json"]
        if script == "render_verify.py" and audio_only:
            cmd.append("--audio-only")
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return False, {"error": f"{script} timed out after 180s"}
        # verify_score returns 0 for pass/warn and 1 for fail
        if res.returncode != 0 and script != "verify_score.py":
            return False, {"error": f"{script} failed: {res.stderr[-400:] or res.stdout[-400:]}"}
    # Read the saved report rather than stdout: `verify_score.py --json` prints only a compact summary.
    report_path = bundle / "renders" / "verification_report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    except json.JSONDecodeError:
        report = {}
    if not verification_is_current(bundle, report) or not report.get("evidence", {}).get("render_current"):
        return False, {"error": f"Verifier did not produce current evidence: {res.stderr[-400:]}"}
    return True, report


def _snapshot_bundle_state(bundle: Path, snap_root: Path) -> None:
    """Copy score/, renders/, and manifest.json into snap_root for instant rollback."""
    for rel in ("score", "renders"):
        src_dir = bundle / rel
        if src_dir.exists():
            shutil.copytree(src_dir, snap_root / rel, dirs_exist_ok=True)
    m_path = bundle / "manifest.json"
    if m_path.exists():
        shutil.copy2(m_path, snap_root / "manifest.json")


def _restore_bundle_state(bundle: Path, snap_root: Path) -> None:
    """Restore score/, renders/, and manifest.json from a prior snapshot."""
    for rel in ("score", "renders"):
        dst_dir = bundle / rel
        snap_dir = snap_root / rel
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        if snap_dir.exists():
            shutil.copytree(snap_dir, dst_dir)
    snap_manifest = snap_root / "manifest.json"
    if snap_manifest.exists():
        shutil.copy2(snap_manifest, bundle / "manifest.json")


def _extract_scores(report: dict[str, Any], affected_bars: set[int]) -> dict[str, float]:
    audio = report.get("audio_roundtrip", {})
    summ = audio.get("summary", {})
    rows = {int(r["measure"]): r for r in audio.get("measures", [])}
    aff_pe = [float(rows[m]["pitch_exact_similarity"]) for m in affected_bars if m in rows]
    aff_ch = [float(rows[m]["chroma_similarity"]) for m in affected_bars if m in rows]
    aff_onset = [float(rows[m]["onset_similarity"]) for m in affected_bars if m in rows]
    return {
        "global_pitch_exact": float(summ.get("mean_pitch_exact_similarity", 0.0)),
        "global_chroma": float(summ.get("mean_chroma_similarity", 0.0)),
        "global_onset": float(summ.get("mean_onset_similarity", 0.0)),
        "affected_pitch_exact": float(sum(aff_pe) / len(aff_pe)) if aff_pe else float(summ.get("mean_pitch_exact_similarity", 0.0)),
        "affected_chroma": float(sum(aff_ch) / len(aff_ch)) if aff_ch else float(summ.get("mean_chroma_similarity", 0.0)),
        "affected_onset": float(sum(aff_onset) / len(aff_onset)) if aff_onset else float(summ.get("mean_onset_similarity", 0.0)),
        "dtw_gap": float(summ.get("dtw_vs_linear_gap", 0.0)),
    }


def _has_current_audio(bundle: Path, report: dict[str, Any]) -> bool:
    return bool(
        report.get("evidence", {}).get("render_current")
        and report.get("evidence", {}).get("extraction_source_current")
        and report.get("audio_roundtrip", {}).get("measures")
        and verification_is_current(bundle, report)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect compact Score IR and apply non-destructive score patches")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_view = sub.add_parser("view", help="Print compact LLM-friendly Score View (with patches applied)")
    p_view.add_argument("--measures", default="", help="Optional filter, e.g. '1-8' or '4,12,17-20'")
    p_view.add_argument("--raw", action="store_true", help="Ignore score/patches.json and show raw extracted view")
    p_view.add_argument("--json", action="store_true", help="Emit JSON output")

    p_diff = sub.add_parser("diff-sections", help="Compare repeated sections (e.g. A vs A') to spot missed notes or slot shifts")
    p_diff.add_argument("--json", action="store_true", help="Emit JSON output")

    p_add = sub.add_parser("add", help="Append one or more patch operations to score/patches.json")
    p_add.add_argument("--patch", required=True, help="JSON object, JSON array of patches, or @path/to/patches.json")
    p_add.add_argument("--dry-run", action="store_true", help="Validate patch against quantized_measures without saving")
    p_add.add_argument("--json", action="store_true", help="Emit JSON output")

    p_try = sub.add_parser("try-patch", help="Monotonic hill-climbing trial: apply patch, re-render, re-verify, and auto-rollback if accuracy regresses")
    p_try.add_argument("--patch", required=True, help="JSON object, JSON array of patches, or @path/to/patches.json")
    p_try.add_argument("--min-gain", type=float, default=-0.002, help="Minimum affected pitch_exact delta required to accept (default: -0.002)")
    p_try.add_argument("--force-keep", action="store_true", help="Keep patch even if score regresses")
    p_try.add_argument(
        "--per-bar",
        action="store_true",
        help="Batch mode: test multi-measure patches in one render/verify pass and keep only measures that do not regress",
    )
    p_try.add_argument(
        "--full-render",
        action="store_true",
        help="Also re-render PNGs/PDF/opening_ab.mp3 during try-patch (default uses fast --audio-only)",
    )
    p_try.add_argument("--json", action="store_true", help="Emit JSON output")

    p_list = sub.add_parser("list", help="List current patches in score/patches.json")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output")

    p_undo = sub.add_parser("undo", help="Remove the last N patches from score/patches.json")
    p_undo.add_argument("--count", type=int, default=1, help="Number of trailing patches to remove (default: 1)")
    p_undo.add_argument("--json", action="store_true", help="Emit JSON output")

    p_clear = sub.add_parser("clear", help="Remove all patches from score/patches.json")
    p_clear.add_argument("--json", action="store_true", help="Emit JSON output")

    args = parser.parse_args()
    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    quant_path = bundle / "extracted" / "quantized_measures.json"

    if args.cmd == "list":
        doc = load_patches(bundle)
        if args.json:
            emit_json({"status": "ok", "count": len(doc["patches"]), "patches": doc["patches"]})
        else:
            print(json.dumps(doc, indent=2))
        return 0

    if args.cmd == "clear":
        path = save_patches(bundle, default_patches_doc())
        if args.json:
            emit_json({"status": "ok", "cleared": True, "path": str(path)})
        else:
            print(f"Cleared all patches in {path}")
        return 0

    if args.cmd == "undo":
        doc = load_patches(bundle)
        removed = doc["patches"][-args.count :] if args.count > 0 else []
        doc["patches"] = doc["patches"][: max(0, len(doc["patches"]) - args.count)]
        path = save_patches(bundle, doc)
        if args.json:
            emit_json({"status": "ok", "removed": removed, "remaining": len(doc["patches"]), "path": str(path)})
        else:
            print(f"Removed {len(removed)} patch(es); {len(doc['patches'])} remaining in {path}")
        return 0

    if not quant_path.exists():
        emit_error(f"Missing {quant_path}", hint="Run tools/extract_notes.py first.", as_json=getattr(args, "json", False))
        return 1

    quant_data = json.loads(quant_path.read_text(encoding="utf-8"))

    if args.cmd == "view":
        doc = default_patches_doc() if args.raw else load_patches(bundle)
        patched, log = apply_patches(quant_data, doc)
        m_filter = _parse_measure_filter(args.measures)
        scores = _load_verification_measure_scores(bundle)
        text = render_compact_view(
            patched,
            sections=manifest["musical"].get("sections"),
            measure_scores=scores,
            measures_filter=m_filter,
        )
        if args.json:
            emit_json({"status": "ok", "patches_applied": len(log), "patch_log": log, "view": text})
        else:
            print(text, end="")
        return 0

    if args.cmd == "diff-sections":
        patched, _ = apply_patches(quant_data, load_patches(bundle))
        diffs = diff_sections(patched, sections=manifest["musical"].get("sections"))
        if args.json:
            emit_json({"status": "ok", "section_diffs": diffs})
        else:
            if not diffs:
                print("No repeated sections detected to compare.")
            for d in diffs:
                print(f"=== Cross-Section Motif Diff: {d['section_a']} vs {d['section_b']} ({d['length']} bars) ===")
                for b in d["bar_diffs"]:
                    parts = []
                    if b["only_in_a"]:
                        parts.append(f"only in M{b['bar_a']}: {b['only_in_a']}")
                    if b["only_in_b"]:
                        parts.append(f"only in M{b['bar_b']}: {b['only_in_b']}")
                    if b["shift_hint"]:
                        parts.append(f"SHIFT: {b['shift_hint']}")
                    print(f"  M{b['bar_a']:02d} vs M{b['bar_b']:02d} -> " + " | ".join(parts))
        return 0

    if args.cmd == "add":
        try:
            new_ops = _parse_patch_arg(args.patch)
        except Exception as exc:
            emit_error(f"Invalid patch JSON: {exc}", as_json=args.json)
            return 1

        doc = load_patches(bundle)
        candidate_doc = {"version": doc.get("version", 1), "patches": [*doc["patches"], *new_ops]}
        patched, log = apply_patches(quant_data, candidate_doc)
        new_logs = log[-len(new_ops) :]
        warnings = [entry for entry in new_logs if "warning" in entry]

        if not args.dry_run:
            path = save_patches(bundle, candidate_doc)
            manifest["artifacts"]["patches"] = "score/patches.json"
            save_manifest(bundle, manifest)
        else:
            path = bundle / "score" / "patches.json"

        affected = {int(op["measure"]) for op in new_ops if "measure" in op}
        affected.update(int(op["to_measure"]) for op in new_ops if "to_measure" in op)
        preview = render_compact_view(patched, sections=manifest["musical"].get("sections"), measures_filter=affected or None)

        if args.json:
            emit_json(
                {
                    "status": "ok" if not warnings else "warning",
                    "dry_run": args.dry_run,
                    "path": str(path),
                    "total_patches": len(candidate_doc["patches"]),
                    "results": new_logs,
                    "preview": preview,
                }
            )
        else:
            print(f"{'[DRY RUN] ' if args.dry_run else ''}Applied {len(new_ops)} patch(es) (total={len(candidate_doc['patches'])})")
            for entry in new_logs:
                if "warning" in entry:
                    print(f"  WARN patch #{entry['index']} ({entry['op']}): {entry['warning']}")
            print("\nUpdated measure view:")
            print(preview, end="")
        return 0

    if args.cmd == "try-patch":
        try:
            new_ops = _parse_patch_arg(args.patch)
        except Exception as exc:
            emit_error(f"Invalid patch JSON: {exc}", as_json=args.json)
            return 1

        affected = {int(op["measure"]) for op in new_ops if "measure" in op}
        affected.update(int(op["to_measure"]) for op in new_ops if "to_measure" in op)
        audio_only = not bool(args.full_render)

        # Ensure baseline verification report exists
        base_report = _load_verification_report(bundle)
        if not _has_current_audio(bundle, base_report):
            ok, base_report = _run_rebuild_and_verify(bundle, audio_only=audio_only)
            if not ok or not _has_current_audio(bundle, base_report):
                emit_error(f"Baseline build/verify has no usable audio evidence: {base_report.get('error', '')}", as_json=args.json)
                return 1
        base_scores = _extract_scores(base_report, affected)
        base_rows = {int(r["measure"]): r for r in base_report.get("audio_roundtrip", {}).get("measures", [])}

        # Snapshot score/, renders/, and manifest.json so rollback is instant (no 2nd MuseScore render)
        orig_doc = load_patches(bundle)
        cand_doc = {"version": orig_doc.get("version", 1), "patches": [*orig_doc["patches"], *new_ops]}
        kept_measures: list[int] = []
        dropped_measures: list[int] = []
        with tempfile.TemporaryDirectory(prefix="t3_patch_snap_") as snap_tmp:
            snap_root = Path(snap_tmp)
            _snapshot_bundle_state(bundle, snap_root)
            save_patches(bundle, cand_doc)

            ok, new_report = _run_rebuild_and_verify(bundle, audio_only=audio_only)
            if not ok:
                _restore_bundle_state(bundle, snap_root)
                emit_error(f"Candidate patch broke build/render: {new_report.get('error')}", as_json=args.json)
                return 1

            def _op_measures(op: dict[str, Any]) -> set[int]:
                ms: set[int] = set()
                if "measure" in op:
                    ms.add(int(op["measure"]))
                if "to_measure" in op:
                    ms.add(int(op["to_measure"]))
                return ms

            # Optional per-bar selective batch acceptance (for independent multi-bar fixes in one pass)
            if args.per_bar and len(affected) >= 2 and not args.force_keep:
                new_rows = {int(r["measure"]): r for r in new_report.get("audio_roundtrip", {}).get("measures", [])}
                for m_num in sorted(affected):
                    br = base_rows.get(m_num)
                    nr = new_rows.get(m_num)
                    if not br or not nr:
                        kept_measures.append(m_num)
                        continue
                    m_pe_delta = float(nr["pitch_exact_similarity"]) - float(br["pitch_exact_similarity"])
                    m_onset_ok = float(nr["onset_similarity"]) >= float(br["onset_similarity"]) - 0.02
                    if m_pe_delta >= args.min_gain and m_onset_ok:
                        kept_measures.append(m_num)
                    else:
                        dropped_measures.append(m_num)

                if dropped_measures and kept_measures:
                    kept_set = set(kept_measures)
                    filtered_ops = [op for op in new_ops if _op_measures(op).issubset(kept_set)]
                    if filtered_ops:
                        cand_doc = {"version": orig_doc.get("version", 1), "patches": [*orig_doc["patches"], *filtered_ops]}
                        save_patches(bundle, cand_doc)
                        ok, new_report = _run_rebuild_and_verify(bundle, audio_only=audio_only)
                        if not ok:
                            _restore_bundle_state(bundle, snap_root)
                            emit_error(f"Filtered batch patch broke build/render: {new_report.get('error')}", as_json=args.json)
                            return 1
                        affected = kept_set
                        base_scores = _extract_scores(base_report, affected)
                elif dropped_measures and not kept_measures:
                    # Every bar regressed -> fall through to rollback below
                    pass

            new_scores = _extract_scores(new_report, affected)
            aff_delta = round(new_scores["affected_pitch_exact"] - base_scores["affected_pitch_exact"], 4)
            glob_delta = round(new_scores["global_pitch_exact"] - base_scores["global_pitch_exact"], 4)

            base_offsets = base_report.get("midi_alignment", {}).get("stats", {}).get("offset_mismatch_count", 0)
            new_offsets = new_report.get("midi_alignment", {}).get("stats", {}).get("offset_mismatch_count", 0)
            safety_checks = new_report.get("status") != "fail" and _has_current_audio(bundle, new_report)
            timing_preserved = (
                new_scores["global_onset"] >= base_scores["global_onset"] - 0.01
                and new_scores["affected_onset"] >= base_scores["affected_onset"] - 0.02
                and new_scores["dtw_gap"] <= base_scores["dtw_gap"] + 0.01
                and new_offsets <= base_offsets
            )
            accepted = safety_checks and timing_preserved and (
                args.force_keep or (aff_delta >= args.min_gain and glob_delta >= -0.003)
            )
            if args.per_bar and dropped_measures and not kept_measures:
                accepted = False
            rolled_back = False
            if not accepted:
                _restore_bundle_state(bundle, snap_root)
                rolled_back = True
            else:
                fresh_manifest = load_manifest(bundle)
                fresh_manifest["artifacts"]["patches"] = "score/patches.json"
                save_manifest(bundle, fresh_manifest)

        payload = {
            "status": "accepted" if accepted else "rolled_back",
            "accepted": accepted,
            "rolled_back": rolled_back,
            "audio_only": audio_only,
            "affected_measures": sorted(affected),
            "kept_measures": kept_measures if args.per_bar else (sorted(affected) if accepted else []),
            "dropped_measures": dropped_measures if args.per_bar else ([] if accepted else sorted(affected)),
            "baseline": base_scores,
            "candidate": new_scores,
            "delta_affected_pitch_exact": aff_delta,
            "delta_global_pitch_exact": glob_delta,
            "musicxml_status": new_report.get("musicxml", {}).get("status"),
        }
        if args.json:
            emit_json(payload)
        else:
            verdict = "ACCEPTED" if accepted else "ROLLED BACK (accuracy regressed)"
            print(f"=== Monotonic Patch Trial: {verdict} ===")
            print(f"  Affected bars:       {sorted(affected)}")
            print(
                f"  Affected pitch_exact: {base_scores['affected_pitch_exact']:.4f} -> {new_scores['affected_pitch_exact']:.4f} ({aff_delta:+.4f})"
            )
            print(
                f"  Global pitch_exact:   {base_scores['global_pitch_exact']:.4f} -> {new_scores['global_pitch_exact']:.4f} ({glob_delta:+.4f})"
            )
            print(
                f"  Global chroma:        {base_scores['global_chroma']:.4f} -> {new_scores['global_chroma']:.4f}"
            )
        return 0 if accepted else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
