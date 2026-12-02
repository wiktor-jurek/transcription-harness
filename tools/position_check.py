#!/usr/bin/env python3
"""Video fretboard position check: does the left hand sit where the TAB says it does?

Pitch alone cannot tell "B4 = B-string fret 12" from "high-E fret 7". When the source has video, this
step grabs a fretboard crop at each *position checkpoint* (first position, every 3+ fret shift, and every
passage that could be played in a clearly different position), lets a multimodal reviewer (the agent)
read the fretting-hand position from the image, and feeds the observations back into the Viterbi fret
optimizer as position priors. Pitches never change, so audio verification is unaffected.

Workflow:
    position_check.py <bundle> plan [--neck-bbox x0,y0,x1,y1] [--every-bar]
        -> inspect/positions/CPxx.jpg crops + contact_sheet.jpg + position_checks.json
           (crops carry only an id + timestamp, never the TAB's claim, to avoid confirmation bias)
    position_check.py <bundle> record --id CP03 --index-fret 7 --confidence high [--note "..."]
    position_check.py <bundle> record --id CP04 --unclear
    position_check.py <bundle> report
        -> compares observations with the current TAB; on mismatch re-run extract_notes.py --refret-only
           (which applies manifest["video_positions"]["observations"] as priors in <1s) + build/render/verify.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json, load_manifest, save_manifest, source_time_offset
from music_theory import resolve_tuning
from score_ir import apply_patches, load_patches

CONFIDENCE_WEIGHT = {"high": 6.0, "medium": 3.5, "low": 1.5}
FRETTED_LAYOUTS = {"guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab"}


# --------------------------------------------------------------------------------------------------
# TAB-side analysis (shared with review_score.py)
# --------------------------------------------------------------------------------------------------


def fretted_events(quant_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the score into time-ordered slot events with their fretted notes."""
    events: list[dict[str, Any]] = []
    for m in quant_data.get("measures", []):
        m_num = int(m["measure"])
        n_slots = max(1, len(m.get("slots", [])))
        for s_idx, sl in enumerate(m.get("slots", [])):
            notes = [n for n in sl.get("notes", []) if n.get("string") is not None and n.get("fret") is not None]
            if not notes:
                continue
            events.append(
                {
                    "measure": m_num,
                    "slot": s_idx + 1,
                    "slot_frac": s_idx / n_slots,
                    "time_sec": float(sl.get("time_sec", m.get("start_sec", 0.0))),
                    "notes": notes,
                    "max_dur_sec": max(float(n.get("duration", 0.0) or 0.0) for n in notes),
                }
            )
    events.sort(key=lambda e: e["time_sec"])
    return events


def tab_index_position(events: list[dict[str, Any]]) -> int | None:
    """Index-finger fret implied by the TAB for a group of events (lowest fretted fret), or None if all open."""
    frets = [int(n["fret"]) for e in events for n in e["notes"] if int(n["fret"]) > 0]
    return min(frets) if frets else None


def tab_position_in_window(quant_data: dict[str, Any], t0: float, t1: float) -> int | None:
    evs = [e for e in fretted_events(quant_data) if t0 - 1e-6 <= e["time_sec"] <= t1 + 1e-6]
    return tab_index_position(evs)


def _alternative_positions(pitches: list[int], open_strings: list[int], max_fret: int, current: int) -> list[int]:
    """Index-finger positions >= 4 frets from ``current`` where every pitch fits in a 4-fret box (or open)."""
    alts: list[int] = []
    for pos in range(1, max_fret + 1):
        if abs(pos - current) < 4:
            continue
        ok = True
        for p in set(pitches):
            fits = False
            for open_midi in open_strings:
                f = p - open_midi
                if f == 0 or pos - 1 <= f <= pos + 4:
                    fits = True
                    break
            if not fits:
                ok = False
                break
        if ok:
            alts.append(pos)
    return alts


def plan_checkpoints(
    quant_data: dict[str, Any],
    open_strings: list[int],
    max_fret: int,
    shift_threshold: int = 3,
    every_bar: bool = False,
) -> list[dict[str, Any]]:
    """Split the TAB into stable hand-position segments and pick the ones worth verifying on video."""
    events = fretted_events(quant_data)
    segments: list[list[dict[str, Any]]] = []
    for e in events:
        frets = [int(n["fret"]) for n in e["notes"] if int(n["fret"]) > 0]
        if not frets:
            if segments:
                segments[-1].append(e)
            continue
        if not segments:
            segments.append([e])
            continue
        cur = tab_index_position(segments[-1])
        gap = e["time_sec"] - segments[-1][-1]["time_sec"]
        if cur is not None and (abs(min(frets) - cur) >= shift_threshold or gap > 2.5):
            segments.append([e])
        else:
            segments[-1].append(e)

    checkpoints: list[dict[str, Any]] = []
    prev_pos: int | None = None
    for seg in segments:
        pos = tab_index_position(seg)
        if pos is None:
            continue
        pitches = [int(n["written_midi"]) for e in seg for n in e["notes"]]
        alts = _alternative_positions(pitches, open_strings, max_fret, pos)
        reasons: list[str] = []
        if prev_pos is None:
            reasons.append("first_position")
        elif abs(pos - prev_pos) >= shift_threshold:
            reasons.append(f"shift_{prev_pos}->{pos}")
        if alts and sum(1 for e in seg for n in e["notes"] if int(n["fret"]) > 0) >= 2:
            reasons.append("ambiguous_position")
        prev_pos = pos
        bars = sorted({e["measure"] for e in seg})
        if not reasons and not every_bar:
            continue
        sub_groups = [[e for e in seg if e["measure"] == b] for b in bars] if every_bar else [seg]
        for grp in sub_groups:
            fretted = [e for e in grp if any(int(n["fret"]) > 0 for n in e["notes"])]
            if not fretted:
                continue
            # Sample where the hand is most likely settled: during the longest fretted event.
            anchor = max(fretted, key=lambda e: e["max_dur_sec"])
            ts = anchor["time_sec"] + min(0.15, max(0.04, 0.4 * anchor["max_dur_sec"]))
            g_pos = tab_index_position(grp)
            strings = sorted({int(n["string"]) for e in grp for n in e["notes"] if int(n["fret"]) > 0})
            checkpoints.append(
                {
                    "measure": anchor["measure"],
                    "beat_slot": anchor["slot"],
                    "time_sec": round(ts, 3),
                    "window_sec": [round(grp[0]["time_sec"], 3), round(grp[-1]["time_sec"] + 0.05, 3)],
                    "bars": sorted({e["measure"] for e in grp}),
                    "reasons": reasons or ["every_bar"],
                    "tab_claim": {
                        "index_fret": g_pos,
                        "frets": sorted({int(n["fret"]) for e in grp for n in e["notes"]}),
                        "strings": strings,
                    },
                    "alternative_index_frets": alts[:6],
                }
            )
    for i, cp in enumerate(checkpoints, start=1):
        cp["id"] = f"CP{i:02d}"
    return checkpoints


def compare_observations(
    quant_data: dict[str, Any], observations: list[dict[str, Any]], local_sec: float = 0.4
) -> list[dict[str, Any]]:
    """Per observation: current TAB index position in its window vs. the observed one."""
    out: list[dict[str, Any]] = []
    for ob in observations:
        if ob.get("unclear") or ob.get("index_fret") is None:
            continue
        # Compare only around the frame itself: the planning window came from the (possibly wrong) TAB.
        tc = float(ob["time_sec"])
        tab_pos = tab_position_in_window(quant_data, tc - local_sec, tc + local_sec)
        if tab_pos is None:
            continue
        diff = abs(int(tab_pos) - int(ob["index_fret"]))
        tol = 1 if ob.get("confidence") == "high" else 2
        status = "match" if diff <= tol else ("major_mismatch" if diff >= 4 else "mismatch")
        out.append({**ob, "tab_index_fret": tab_pos, "fret_diff": diff, "status": status})
    return out


# --------------------------------------------------------------------------------------------------
# Video side
# --------------------------------------------------------------------------------------------------


def _parse_bbox(text: str) -> list[int]:
    vals = [int(round(float(v))) for v in text.split(",")]
    if len(vals) != 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError("--neck-bbox must be x0,y0,x1,y1 with x1>x0, y1>y0")
    return vals


def _crop_frame(frame_path: Path, bbox: list[int] | None, out_path: Path, label: str, target_w: int = 1400) -> None:
    from PIL import Image, ImageDraw

    im = Image.open(frame_path).convert("RGB")
    if bbox:
        x0, y0, x1, y1 = bbox
        im = im.crop((max(0, x0), max(0, y0), min(im.size[0], x1), min(im.size[1], y1)))
    scale = target_w / im.size[0]
    im = im.resize((target_w, max(1, int(round(im.size[1] * scale)))), Image.Resampling.LANCZOS)
    banner = 30
    canvas = Image.new("RGB", (im.size[0], im.size[1] + banner), (15, 15, 20))
    canvas.paste(im, (0, banner))
    ImageDraw.Draw(canvas).text((10, 8), label, fill=(255, 240, 120))
    canvas.save(out_path, quality=92)


def cmd_plan(bundle: Path, manifest: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from extract_frames import _annotate_and_tile, extract_single_frame, find_video

    mus = manifest.get("musical", {})
    layout = str(mus.get("layout") or "")
    if layout not in FRETTED_LAYOUTS:
        raise ValueError(f"Layout {layout!r} has no fretboard positions to check.")
    video = find_video(bundle, manifest)
    quant = json.loads((bundle / "extracted" / "quantized_measures.json").read_text(encoding="utf-8"))
    data, _ = apply_patches(quant, load_patches(bundle))
    _, _, open_strings = resolve_tuning(mus.get("tuning") or "EADGBE")
    capo = int(mus.get("capo", 0) or 0)
    open_written = list(open_strings)  # written TAB frets are relative to the capo
    max_fret = int(mus.get("max_fret", 12) or 12)

    vp = manifest.setdefault("video_positions", {})
    if args.neck_bbox:
        vp["neck_bbox"] = _parse_bbox(args.neck_bbox)
    bbox = vp.get("neck_bbox")

    checkpoints = plan_checkpoints(data, open_written, max_fret, shift_threshold=args.shift_threshold, every_bar=args.every_bar)
    for ts in args.times or []:
        evs = [e for e in fretted_events(data) if abs(e["time_sec"] - ts) <= 0.4]
        bar = min(evs, key=lambda e: abs(e["time_sec"] - ts))["measure"] if evs else None
        checkpoints.append(
            {
                "measure": bar,
                "beat_slot": None,
                "time_sec": round(float(ts), 3),
                "window_sec": [round(float(ts) - 0.3, 3), round(float(ts) + 0.3, 3)],
                "bars": [bar] if bar else [],
                "reasons": ["requested"],
                "tab_claim": {"index_fret": tab_index_position(evs)},
                "alternative_index_frets": [],
            }
        )
    checkpoints.sort(key=lambda c: float(c["time_sec"]))
    for i, cp in enumerate(checkpoints, start=1):
        cp["id"] = f"CP{i:02d}"
    # Incremental re-plans (after priors moved the TAB): skip moments already observed, keep ids unique.
    prior_obs = list(vp.get("observations", []))
    if prior_obs and not args.fresh:
        checkpoints = [
            cp for cp in checkpoints if all(abs(float(cp["time_sec"]) - float(o["time_sec"])) > 0.35 for o in prior_obs)
        ]
        next_num = 1 + max(int(str(o["id"])[2:]) for o in prior_obs if str(o.get("id", "")).startswith("CP"))
        for i, cp in enumerate(checkpoints):
            cp["id"] = f"CP{next_num + i:02d}"
    elif args.fresh:
        vp["observations"] = []
    out_dir = bundle / "inspect" / "positions"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[tuple[Path, str]] = []
    for cp in checkpoints:
        raw = out_dir / f"{cp['id']}_full.jpg"
        crop = out_dir / f"{cp['id']}.jpg"
        cp["video_time_sec"] = round(float(cp["time_sec"]) + source_time_offset(manifest), 3)
        extract_single_frame(video, cp["video_time_sec"], raw)
        label = f"{cp['id']}  M{int(cp['measure'] or 0):02d}  @ {cp['video_time_sec']:.2f}s video"
        _crop_frame(raw, bbox, crop, label)
        cp["image"] = str(crop.relative_to(bundle))
        cp["full_frame"] = str(raw.relative_to(bundle))
        tiles.append((crop, label))
    sheet = out_dir / "contact_sheet.jpg"
    if tiles:
        _annotate_and_tile(tiles, sheet, tile_width=700, cols=2)

    # Keep previously recorded observations whose window still exists.
    prev_obs = {o["id"]: o for o in vp.get("observations", [])}
    doc = {
        "video": str(video.relative_to(bundle)),
        "capo": capo,
        "neck_bbox": bbox,
        "checkpoints": checkpoints,
        "instructions": (
            "For each CPxx.jpg, read the fretting hand WITHOUT looking at tab_claim: which fret is the index finger on "
            "(count from the nut / use fret-marker dots at 3,5,7,9,12), which strings are fretted. Record with "
            "`position_check.py <bundle> record --id CPxx --index-fret N --confidence high|medium|low` "
            "or `--unclear`. Frets are counted from the capo."
        ),
    }
    cp_path = out_dir / "position_checks.json"
    if cp_path.exists() and not args.fresh:
        old_doc = json.loads(cp_path.read_text(encoding="utf-8"))
        kept = [c for c in old_doc.get("checkpoints", []) + old_doc.get("archived_checkpoints", []) if c["id"] not in {x["id"] for x in checkpoints}]
        doc["archived_checkpoints"] = kept
    cp_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    vp["checkpoints_file"] = str((out_dir / "position_checks.json").relative_to(bundle))
    vp["observations"] = [o for o in prev_obs.values()]
    save_manifest(bundle, manifest)
    return {
        "checkpoints": len(checkpoints),
        "neck_bbox": bbox,
        "contact_sheet": str(sheet.relative_to(bundle)) if tiles else None,
        "crops": [cp["image"] for cp in checkpoints],
        "warning": None if bbox else (
            "No neck bbox set: crops are full frames. Look at frames/contact_sheet.jpg and re-run with "
            "--neck-bbox x0,y0,x1,y1 (source-video pixels, include nut and ~12 frets)."
        ),
    }


def cmd_record(bundle: Path, manifest: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    vp = manifest.setdefault("video_positions", {})
    cp_file = bundle / str(vp.get("checkpoints_file") or "inspect/positions/position_checks.json")
    if not cp_file.exists():
        raise FileNotFoundError("No position_checks.json; run `position_check.py <bundle> plan` first.")
    cp_doc = json.loads(cp_file.read_text(encoding="utf-8"))
    checkpoints = {c["id"]: c for c in cp_doc.get("archived_checkpoints", []) + cp_doc["checkpoints"]}
    if args.id not in checkpoints:
        raise KeyError(f"Unknown checkpoint {args.id}; known: {sorted(checkpoints)}")
    cp = checkpoints[args.id]
    if not args.unclear and args.index_fret is None:
        raise ValueError("Pass --index-fret N (or --unclear).")
    ob = {
        "id": args.id,
        "time_sec": cp["time_sec"],
        "window_sec": cp["window_sec"],
        "index_fret": None if args.unclear else int(args.index_fret),
        "confidence": args.confidence,
        "unclear": bool(args.unclear),
        "note": args.note or "",
    }
    obs = [o for o in vp.get("observations", []) if o.get("id") != args.id]
    obs.append(ob)
    vp["observations"] = sorted(obs, key=lambda o: float(o["time_sec"]))
    save_manifest(bundle, manifest)
    return {"recorded": ob, "observations": len(vp["observations"])}


def cmd_report(bundle: Path, manifest: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    quant = json.loads((bundle / "extracted" / "quantized_measures.json").read_text(encoding="utf-8"))
    data, _ = apply_patches(quant, load_patches(bundle))
    vp = manifest.get("video_positions", {})
    cmp = compare_observations(data, vp.get("observations", []))
    cp_file = bundle / str(vp.get("checkpoints_file") or "inspect/positions/position_checks.json")
    if cp_file.exists():
        cp_doc = json.loads(cp_file.read_text(encoding="utf-8"))
        n_cp = len(cp_doc["checkpoints"]) + len(cp_doc.get("archived_checkpoints", []))
    else:
        n_cp = 0
    observed = {o["id"] for o in vp.get("observations", [])}
    mismatches = [c for c in cmp if c["status"] != "match"]
    return {
        "checkpoints": n_cp,
        "observed": len(observed),
        "pending": max(0, n_cp - len(observed)),
        "matches": sum(1 for c in cmp if c["status"] == "match"),
        "mismatches": mismatches,
        "next_step": (
            f"{max(0, n_cp - len(observed))} checkpoint(s) still need an observation (`record`)."
            if n_cp > len(observed) and not mismatches
            else "Re-run tools/extract_notes.py <bundle> --refret-only (applies observations as fret priors in <1s), then build_score.py, "
            "render_verify.py, verify_score.py, review_score.py, and `position_check.py report` again."
            if mismatches
            else "TAB positions agree with the video."
        ),
    }


def cmd_auto(bundle: Path, manifest: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Run dense MediaPipe dual-hand tracking and optionally populate manifest observations."""
    from extract_frames import find_video
    from video_tracker import track_video

    mus = manifest.get("musical", {})
    vp = manifest.setdefault("video_positions", {})
    video = find_video(bundle, manifest)
    report = track_video(
        video,
        fps=float(args.fps),
        bbox=vp.get("neck_bbox"),
        capo=int(mus.get("capo", 0) or 0),
        max_fret=int(mus.get("max_fret", 18) or 18),
        ref_fret=float(args.ref_fret),
        nut_side=str(args.nut_side),
        left_handed=bool(args.left_handed),
        time_offset_sec=source_time_offset(manifest),
    )
    out_dir = bundle / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    track_path = out_dir / "video_hand_track.json"
    track_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vp["auto_track_file"] = str(track_path.relative_to(bundle))
    vp["auto_style_suggestion"] = report["picking"]["style_suggestion"]
    vp["auto_observations_count"] = len(report["auto_observations"])
    wrote = False
    if args.write_observations and report["auto_observations"] and (args.force or not vp.get("observations")):
        vp["observations"] = report["auto_observations"]
        wrote = True
    save_manifest(bundle, manifest)
    return {
        "track_file": str(track_path.relative_to(bundle)),
        "sampled_frames": report["sampled_frames"],
        "fretting_frames_detected": report["fretting_frames_detected"],
        "picking_frames_detected": report["picking_frames_detected"],
        "style_suggestion": report["picking"]["style_suggestion"],
        "visual_strokes": len(report["picking"]["strokes"]),
        "auto_observations": len(report["auto_observations"]),
        "wrote_observations": wrote,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify TAB hand positions against the performance video")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="Pick checkpoints and export fretboard crops")
    p_plan.add_argument("--neck-bbox", help="Fretboard crop in source pixels: x0,y0,x1,y1 (persisted to manifest)")
    p_plan.add_argument("--shift-threshold", type=int, default=3, help="Fret shift that triggers a checkpoint")
    p_plan.add_argument("--times", type=float, nargs="*", help="Extra checkpoint timestamps (seconds) to verify")
    p_plan.add_argument("--fresh", action="store_true", help="Discard earlier observations and start over")
    p_plan.add_argument("--every-bar", action="store_true", help="One checkpoint per bar instead of only shifts/ambiguity")
    p_rec = sub.add_parser("record", help="Record what the video shows for one checkpoint")
    p_rec.add_argument("--id", required=True)
    p_rec.add_argument("--index-fret", type=int, help="Fret under the index finger (counted from the capo)")
    p_rec.add_argument("--confidence", choices=sorted(CONFIDENCE_WEIGHT), default="medium")
    p_rec.add_argument("--unclear", action="store_true", help="Hand not readable in this frame")
    p_rec.add_argument("--note", default="")
    sub.add_parser("report", help="Compare observations with the current TAB")
    p_auto = sub.add_parser("auto", help="Dense MediaPipe dual-hand tracking across full video")
    p_auto.add_argument("--fps", type=float, default=10.0)
    p_auto.add_argument("--ref-fret", type=float, default=12.0)
    p_auto.add_argument("--nut-side", choices=["auto", "left", "right"], default="auto")
    p_auto.add_argument("--left-handed", action="store_true")
    p_auto.add_argument("--write-observations", action="store_true")
    p_auto.add_argument("--force", action="store_true")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    try:
        manifest = load_manifest(bundle)
        handler = {"plan": cmd_plan, "record": cmd_record, "report": cmd_report, "auto": cmd_auto}[args.cmd]
        result = handler(bundle, manifest, args)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        emit_error(str(exc), as_json=args.json)
        return 1
    if args.json:
        emit_json({"status": "ok", "command": args.cmd, **result})
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
