#!/usr/bin/env python3
"""Multimodal bar-level inspection bundler for targeted LLM/human critique.

For flagged or requested measures, extracts:
- Padded original WAV slice + rendered WAV slice + back-to-back A/B comparison WAV
- Full-resolution video frames at beats 1, 2, 3 of each measure + annotated horizontal strip
- Compact Score IR window + verification metrics for those exact bars.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from extract_frames import _annotate_and_tile, extract_single_frame, find_video
from manifest import emit_error, emit_json, load_manifest, source_time_offset
from score_ir import apply_patches, load_patches, render_compact_view


def _slice_wav(wav_path: Path, t0: float, t1: float, out_path: Path) -> tuple[np.ndarray, int] | None:
    if not wav_path.exists():
        return None
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(y), max(i0 + 1, int(round(t1 * sr))))
    seg = y[i0:i1]
    sf.write(str(out_path), seg, sr)
    return seg, sr


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract audio slices and full-res frames for specific or flagged measures")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--measures", default="", help="Comma-separated measure numbers (e.g. 4,12,19)")
    parser.add_argument("--flagged", action="store_true", help="Inspect measures flagged in renders/verification_report.json")
    parser.add_argument("--top-worst", type=int, default=3, help="When --flagged has none flagged, inspect top K lowest-scoring bars (default: 3)")
    parser.add_argument("--pad-sec", type=float, default=0.15, help="Audio padding around each bar in seconds (default: 0.15)")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON manifest")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    quant_path = bundle / "extracted" / "quantized_measures.json"
    if not quant_path.exists():
        emit_error(f"Missing {quant_path}", hint="Run tools/extract_notes.py first.", as_json=args.json)
        return 1

    quant_data = json.loads(quant_path.read_text(encoding="utf-8"))
    patched_data, _ = apply_patches(quant_data, load_patches(bundle))

    report_path = bundle / "renders" / "verification_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    audio_rep = report.get("audio_roundtrip", {})
    measure_scores = {int(r["measure"]): r for r in audio_rep.get("measures", [])}

    wanted: list[int] = []
    if args.measures:
        wanted = [int(x.strip()) for x in args.measures.split(",") if x.strip()]
    elif args.flagged:
        flagged = audio_rep.get("summary", {}).get("flagged_measures", [])
        if flagged:
            wanted = [int(m) for m in flagged]
        else:
            worst = audio_rep.get("summary", {}).get("worst_measures", [])
            wanted = [int(w["measure"]) for w in worst[: args.top_worst]]
    else:
        emit_error("Specify --measures <list> or --flagged.", as_json=args.json)
        return 1

    if not wanted:
        emit_error(
            "No measures selected (verification_report.json missing or empty).",
            hint="Run tools/verify_score.py first or pass --measures 1,4,8.",
            as_json=args.json,
        )
        return 1

    inspect_dir = bundle / "inspect"
    inspect_dir.mkdir(parents=True, exist_ok=True)

    audio_rel = quant_data.get("analysis", {}).get("audio_source", "audio/full_44k_mono.wav")
    orig_wav = (bundle / audio_rel) if not Path(audio_rel).is_absolute() else Path(audio_rel)
    if not orig_wav.exists():
        orig_wav = bundle / "audio" / "full_44k_mono.wav"
    ren_wav = bundle / "renders" / f"{bundle.name}_rendered.wav"
    try:
        video_path: Path | None = find_video(bundle, manifest)
    except FileNotFoundError:
        video_path = None

    by_num = {int(m["measure"]): m for m in patched_data["measures"]}
    grid = patched_data["analysis"]["grid"]
    slot_sec = float(grid.get("slot_sec", grid.get("eighth_sec", 0.2)))
    bar_dur = slot_sec * len(patched_data["measures"][0]["slots"])

    results: list[dict[str, Any]] = []
    for m_num in wanted:
        m = by_num.get(m_num)
        if not m:
            continue

        ms = measure_scores.get(m_num, {})
        t0_orig = float(ms.get("orig_start_sec", m["start_sec"]))
        t1_orig = float(ms.get("orig_end_sec", t0_orig + bar_dur))
        t0_ren = float(ms.get("rendered_start_sec", (m_num - 1) * bar_dur))
        t1_ren = float(ms.get("rendered_end_sec", t0_ren + bar_dur))

        orig_out = inspect_dir / f"m{m_num:02d}_original.wav"
        ren_out = inspect_dir / f"m{m_num:02d}_rendered.wav"
        ab_out = inspect_dir / f"m{m_num:02d}_ab.wav"

        orig_res = _slice_wav(orig_wav, max(0.0, t0_orig - args.pad_sec), t1_orig + args.pad_sec, orig_out)
        ren_res = _slice_wav(ren_wav, max(0.0, t0_ren - args.pad_sec), t1_ren + args.pad_sec, ren_out)

        ab_path: str | None = None
        if orig_res and ren_res and orig_res[1] == ren_res[1]:
            sr = orig_res[1]
            gap = np.zeros(int(0.35 * sr), dtype="float32")
            # Peak-normalize each half so A/B listening levels match
            s1 = orig_res[0] / (float(np.max(np.abs(orig_res[0]))) + 1e-6) * 0.85
            s2 = ren_res[0] / (float(np.max(np.abs(ren_res[0]))) + 1e-6) * 0.85
            sf.write(str(ab_out), np.concatenate([s1, gap, s2]), sr)
            ab_path = str(ab_out)

        frame_paths: list[str] = []
        strip_path: str | None = None
        if video_path:
            frame_items: list[tuple[Path, str]] = []
            for beat_i, frac in enumerate((0.05, 0.38, 0.72), start=1):
                ts = max(0.0, t0_orig + frac * (t1_orig - t0_orig)) + source_time_offset(manifest)
                fp = inspect_dir / f"m{m_num:02d}_b{beat_i}_t{ts:05.2f}s.jpg"
                extract_single_frame(video_path, ts, fp)
                frame_paths.append(str(fp))
                frame_items.append((fp, f"M{m_num:02d} Beat {beat_i} @ {ts:.2f}s"))
            strip = inspect_dir / f"m{m_num:02d}_strip.jpg"
            try:
                _annotate_and_tile(frame_items, strip, tile_width=460, cols=3)
                strip_path = str(strip)
            except Exception:
                strip_path = None

        context_bars = {b for b in (m_num - 1, m_num, m_num + 1) if b in by_num}
        ir_snippet = render_compact_view(
            patched_data,
            sections=manifest["musical"].get("sections"),
            measure_scores=measure_scores,
            measures_filter=context_bars,
        )

        results.append(
            {
                "measure": m_num,
                "orig_window_sec": [round(t0_orig, 3), round(t1_orig, 3)],
                "verification": ms or None,
                "audio_original": str(orig_out) if orig_res else None,
                "audio_rendered": str(ren_out) if ren_res else None,
                "audio_ab": ab_path,
                "video_frames": frame_paths,
                "video_strip": strip_path,
                "score_ir_context": ir_snippet,
            }
        )

    if args.json:
        emit_json({"status": "ok", "bundle": str(bundle), "inspected": results})
    else:
        for r in results:
            print(f"=== Measure {r['measure']:02d} ({r['orig_window_sec'][0]}s..{r['orig_window_sec'][1]}s) ===")
            if r["verification"]:
                v = r["verification"]
                print(
                    f"  Metrics: pitch_exact={v.get('pitch_exact_similarity')} beat_min={v.get('beat_min_similarity')} "
                    f"chroma={v.get('chroma_similarity')} bass={v.get('bass_similarity')} "
                    f"onset={v.get('onset_similarity')} reasons={v.get('reasons')}"
                )
                hyps = v.get("residual_hypotheses") or []
                if hyps:
                    h_str = ", ".join(
                        f"beat {h['beat']}: {'MISSING' if h['kind']=='missing_pitch' else 'EXTRA'} {h['written_name']} (sounding {h['sounding_name']}, {h['residual']:+.2f})"
                        for h in hyps
                    )
                    print(f"  Residuals: {h_str}")
            print(f"  Audio:   orig={r['audio_original']} | ren={r['audio_rendered']} | ab={r['audio_ab']}")
            if r["video_strip"]:
                print(f"  Frames:  {r['video_strip']}")
            print(r["score_ir_context"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
