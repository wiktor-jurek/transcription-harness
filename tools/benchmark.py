#!/usr/bin/env python3
"""Cross-bundle benchmark & regression tracker for the MuseScore transcription harness.

Evaluates all (or selected) bundles in ``transcriptions/`` and reports:
- Review rubric total score + per-dimension breakdown + stop-gate verdict
- Closed-loop verification metrics (pitch_exact, chroma, bass, onset_sim, DTW-vs-linear gap, flagged count)
- High-severity finding counts and top failure codes
- Optional before/after comparison against a saved baseline JSON (--save / --compare)
- Optional live re-execution (--rerun review|verify|engrave|extract)

Usage:
    tools/.venv/bin/python tools/benchmark.py
    tools/.venv/bin/python tools/benchmark.py --save transcriptions/_benchmark_baseline.json
    tools/.venv/bin/python tools/benchmark.py --rerun verify --compare transcriptions/_benchmark_baseline.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json


def discover_bundles(transcriptions_dir: Path, selected: list[str] | None = None) -> list[Path]:
    """Return sorted bundle directories containing a manifest.json."""
    if not transcriptions_dir.is_dir():
        return []
    wanted = {s.strip() for s in (selected or []) if s.strip()}
    bundles: list[Path] = []
    for child in sorted(transcriptions_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(("_", ".")):
            continue
        if not (child / "manifest.json").is_file():
            continue
        if wanted and child.name not in wanted:
            continue
        bundles.append(child)
    return bundles


def _run_tool(script_name: str, args: list[str]) -> tuple[bool, str]:
    cmd = [sys.executable, str(TOOLS_DIR / script_name), *args]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False, f"{script_name} timed out after 300s"
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or "").strip().splitlines()
        return False, msg[-1] if msg else f"exit {res.returncode}"
    return True, ""


def rerun_bundle(bundle: Path, mode: str) -> list[str]:
    """Re-run requested pipeline stages on a bundle and return any stage error messages."""
    errors: list[str] = []
    b = str(bundle)
    stages: list[tuple[str, list[str]]] = []
    if mode == "extract":
        stages = [
            ("extract_notes.py", [b]),
            ("build_score.py", [b]),
            ("render_verify.py", [b, "--audio-only"]),
            ("verify_score.py", [b]),
            ("review_score.py", [b]),
        ]
    elif mode == "engrave":
        stages = [
            ("build_score.py", [b]),
            ("render_verify.py", [b, "--audio-only"]),
            ("verify_score.py", [b]),
            ("review_score.py", [b]),
        ]
    elif mode == "verify":
        stages = [
            ("verify_score.py", [b]),
            ("review_score.py", [b]),
        ]
    elif mode == "review":
        stages = [
            ("review_score.py", [b]),
        ]
    for script, s_args in stages:
        ok, err = _run_tool(script, s_args)
        if not ok:
            # verify_score.py exits 1 on warnings even when verification_report.json was written cleanly
            if script == "verify_score.py" and (bundle / "renders" / "verification_report.json").is_file():
                continue
            # review_score.py exits 2 on a blocking verdict after saving the review: a gate result, not an error
            if script == "review_score.py" and (bundle / "renders" / "score_review.json").is_file():
                continue
            errors.append(f"{script}: {err}")
            break
    return errors


def collect_bundle_metrics(bundle: Path) -> dict[str, Any]:
    """Read manifest, verification_report.json, and score_review.json for one bundle."""
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    mus = manifest.get("musical", {})
    ver_path = bundle / "renders" / "verification_report.json"
    rev_path = bundle / "renders" / "score_review.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.is_file() else {}
    rev = json.loads(rev_path.read_text(encoding="utf-8")) if rev_path.is_file() else {}

    ar_sum = ver.get("audio_roundtrip", {}).get("summary", {})
    sg = rev.get("stop_gate", {})
    findings = rev.get("findings", [])
    high_findings = [f for f in findings if f.get("severity") == "high"]
    dims = {k: v.get("score") for k, v in rev.get("dimensions", {}).items()}
    flagged = ar_sum.get("flagged_measures") or []

    return {
        "slug": bundle.name,
        "instrument": mus.get("instrument"),
        "backend": mus.get("backend"),
        "layout": mus.get("layout"),
        "style": mus.get("style", "auto"),
        "review_score": rev.get("total_score"),
        "verdict": sg.get("verdict"),
        "dimensions": dims,
        "pitch_exact": ar_sum.get("mean_pitch_exact_similarity"),
        "chroma": ar_sum.get("mean_chroma_similarity"),
        "bass": ar_sum.get("mean_bass_similarity"),
        "onset_sim": ar_sum.get("mean_onset_similarity"),
        "dtw_gap": ar_sum.get("dtw_vs_linear_gap"),
        "flagged_count": len(flagged),
        "high_findings": len(high_findings),
        "top_codes": [f.get("code") for f in findings[:3]],
        "xml_status": ver.get("musicxml", {}).get("status"),
        "midi_status": ver.get("midi_alignment", {}).get("status"),
    }


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate benchmark KPIs across bundles."""
    def _mean(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    ship_count = sum(1 for r in rows if r.get("verdict") == "ship")
    return {
        "bundles": len(rows),
        "ship_count": ship_count,
        "ship_rate": round(ship_count / len(rows), 4) if rows else 0.0,
        "mean_review_score": _mean("review_score"),
        "mean_pitch_exact": _mean("pitch_exact"),
        "mean_onset_sim": _mean("onset_sim"),
        "mean_dtw_gap": _mean("dtw_gap"),
        "total_high_findings": sum(int(r.get("high_findings") or 0) for r in rows),
        "total_flagged_bars": sum(int(r.get("flagged_count") or 0) for r in rows),
    }


def compute_deltas(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Compute per-bundle and aggregate deltas against a saved baseline."""
    base_by_slug = {r["slug"]: r for r in baseline.get("bundles", [])}
    bundle_deltas: dict[str, dict[str, float | None]] = {}
    for r in current.get("bundles", []):
        b = base_by_slug.get(r["slug"])
        if not b:
            continue
        delta: dict[str, float | None] = {}
        for k in ("review_score", "pitch_exact", "onset_sim", "high_findings"):
            cv, bv = r.get(k), b.get(k)
            delta[k] = round(float(cv) - float(bv), 4) if isinstance(cv, (int, float)) and isinstance(bv, (int, float)) else None
        bundle_deltas[r["slug"]] = delta

    cs, bs = current.get("summary", {}), baseline.get("summary", {})
    summary_delta: dict[str, float | None] = {}
    for k in ("mean_review_score", "mean_pitch_exact", "mean_onset_sim", "ship_count", "total_high_findings"):
        cv, bv = cs.get(k), bs.get(k)
        summary_delta[k] = round(float(cv) - float(bv), 4) if isinstance(cv, (int, float)) and isinstance(bv, (int, float)) else None

    return {"summary": summary_delta, "bundles": bundle_deltas}


# A bundle regresses when a metric moves the wrong way by more than this.
REGRESSION_TOLERANCE = {"review_score": -1.0, "pitch_exact": -0.01, "onset_sim": -0.02, "high_findings": 0.0}


def find_regressions(deltas: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-bundle metric regressions beyond tolerance (high_findings regresses when it goes up)."""
    out: list[dict[str, Any]] = []
    for slug, d in (deltas.get("bundles") or {}).items():
        for metric, tol in REGRESSION_TOLERANCE.items():
            val = d.get(metric)
            if val is None:
                continue
            worse = val > tol if metric == "high_findings" else val < tol
            if worse:
                out.append({"bundle": slug, "metric": metric, "delta": val})
    return out


def _fmt_num(val: Any, width: int = 5, prec: int = 3) -> str:
    if isinstance(val, (int, float)):
        return f"{val:{width}.{prec}f}"
    return f"{'—':>{width}}"


def _fmt_delta(val: float | None, prec: int = 2) -> str:
    if val is None:
        return ""
    sign = "+" if val > 0 else ""
    return f" ({sign}{val:.{prec}f})"


def print_table(payload: dict[str, Any]) -> None:
    deltas = payload.get("deltas", {})
    b_deltas = deltas.get("bundles", {})
    print(f"{'Bundle':<34} | {'Inst':<12} | {'Score':>12} | {'Verdict':<15} | {'Pitch':>6} | {'Onset':>6} | {'High':>4} | {'Flag':>4}")
    print("-" * 112)
    for r in payload["bundles"]:
        d = b_deltas.get(r["slug"], {})
        sc = _fmt_num(r.get("review_score"), 5, 1) + _fmt_delta(d.get("review_score"), 1)
        print(
            f"{r['slug']:<34} | {str(r.get('instrument') or '—'):<12} | {sc:>12} | "
            f"{str(r.get('verdict') or '—'):<15} | {_fmt_num(r.get('pitch_exact'), 6, 3)} | "
            f"{_fmt_num(r.get('onset_sim'), 6, 3)} | {int(r.get('high_findings') or 0):>4} | "
            f"{int(r.get('flagged_count') or 0):>4}"
        )
    print("-" * 112)
    s = payload["summary"]
    sd = deltas.get("summary", {})
    print(
        f"Aggregate ({s['bundles']} bundles): "
        f"ship={s['ship_count']}/{s['bundles']} ({s['ship_rate'] * 100:.1f}%) | "
        f"mean_score={_fmt_num(s['mean_review_score'], 4, 1)}{_fmt_delta(sd.get('mean_review_score'), 1)} | "
        f"mean_pitch={_fmt_num(s['mean_pitch_exact'], 5, 3)}{_fmt_delta(sd.get('mean_pitch_exact'), 3)} | "
        f"mean_onset={_fmt_num(s['mean_onset_sim'], 5, 3)}{_fmt_delta(sd.get('mean_onset_sim'), 3)} | "
        f"high={s['total_high_findings']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark transcription quality across all bundles")
    parser.add_argument("--dir", default=str(ROOT_DIR / "transcriptions"), help="Transcriptions root directory")
    parser.add_argument("--bundles", default="", help="Comma-separated bundle slugs to include")
    parser.add_argument("--rerun", choices=["none", "review", "verify", "engrave", "extract"], default="none", help="Re-run stages before collecting metrics")
    parser.add_argument("--save", default="", help="Save JSON benchmark snapshot to this path")
    parser.add_argument("--compare", default="", help="Compare against a previously saved JSON snapshot")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="With --compare: exit 3 if any bundle regresses beyond tolerance (gate for graduating harness changes)",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()
    if args.fail_on_regression and not args.compare:
        parser.error("--fail-on-regression requires --compare <baseline.json>")

    selected = [s for s in args.bundles.split(",") if s.strip()] if args.bundles else None
    bundles = discover_bundles(Path(args.dir), selected=selected)
    t0 = time.monotonic()

    rows: list[dict[str, Any]] = []
    errors: dict[str, list[str]] = {}
    for b in bundles:
        if args.rerun != "none":
            errs = rerun_bundle(b, args.rerun)
            if errs:
                errors[b.name] = errs
        rows.append(collect_bundle_metrics(b))

    payload: dict[str, Any] = {
        "status": "ok" if not errors else "partial",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "rerun_mode": args.rerun,
        "summary": summarize_metrics(rows),
        "bundles": rows,
    }
    if errors:
        payload["errors"] = errors

    regressions: list[dict[str, Any]] = []
    if args.compare:
        comp_path = Path(args.compare)
        if not comp_path.is_file():
            emit_error(f"Baseline {comp_path} not found.", hint="Create one first with --save <path>.", as_json=args.json)
            return 2
        baseline = json.loads(comp_path.read_text(encoding="utf-8"))
        payload["deltas"] = compute_deltas(payload, baseline)
        regressions = find_regressions(payload["deltas"])
        payload["regressions"] = regressions

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        emit_json(payload)
    else:
        print_table(payload)
        if errors:
            print("\nStage errors:")
            for slug, errs in errors.items():
                print(f"  {slug}: {'; '.join(errs)}")
        for r in regressions:
            print(f"REGRESSION {r['bundle']}: {r['metric']} {r['delta']:+}")
    if args.fail_on_regression and regressions:
        return 3
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
