#!/usr/bin/env python3
"""Extract timestamped reference frames and annotated contact sheets from performance videos."""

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

from manifest import emit_error, emit_json, load_manifest, save_manifest, source_time_offset

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}


def find_video(bundle: Path, manifest: dict[str, Any]) -> Path:
    rel = manifest.get("source_file")
    if rel:
        p = bundle / rel
        if p.exists() and p.suffix.lower() in VIDEO_EXTS:
            return p
    source_dir = bundle / "source"
    files = [p for p in sorted(source_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    if not files:
        raise FileNotFoundError(f"No video file found in {source_dir}")
    return files[0]


def _annotate_and_tile(frame_items: list[tuple[Path, str]], out_path: Path, tile_width: int = 420, cols: int = 4) -> None:
    """Build a crisp contact sheet with burned-in timestamp/measure banners via Pillow."""
    from PIL import Image, ImageDraw

    if not frame_items:
        return

    tiles: list[Image.Image] = []
    for path, label in frame_items:
        im = Image.open(path).convert("RGB")
        w, h = im.size
        new_h = max(1, int(round(h * (tile_width / w))))
        im = im.resize((tile_width, new_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        banner_h = 26
        draw.rectangle([(0, 0), (tile_width, banner_h)], fill=(15, 15, 20))
        draw.text((8, 6), label, fill=(255, 240, 120))
        tiles.append(im)

    tile_h = max(im.size[1] for im in tiles)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_width, rows * tile_h), color=(20, 20, 24))
    for idx, im in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet.paste(im, (c * tile_width, r * tile_h))
    sheet.save(out_path, quality=90)


def extract_single_frame(video: Path, ts: float, out_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{max(0.0, ts):.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(out_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample reference frames from source video")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--interval", type=float, default=3.0, help="Seconds between frames (default: 3.0)")
    parser.add_argument("--timestamps", nargs="*", type=float, help="Specific timestamps in seconds")
    parser.add_argument("--measures", default="", help="Comma-separated measure numbers (e.g. 4,12) using quantized_measures.json")
    parser.add_argument("--contact-sheet", action="store_true", help="Build an annotated 4xN contact sheet JPG")
    parser.add_argument("--tile-width", type=int, default=420, help="Tile width in px for contact sheet (default: 420)")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    try:
        video = find_video(bundle, manifest)
    except FileNotFoundError as exc:
        emit_error(str(exc), hint="This bundle appears to be audio-only (no video file in source/).", as_json=args.json)
        return 1

    frames_dir = bundle / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    saved_items: list[tuple[Path, str]] = []

    if args.measures:
        quant_path = bundle / "extracted" / "quantized_measures.json"
        if not quant_path.exists():
            emit_error(
                f"Missing {quant_path} needed for --measures lookup.",
                hint="Run tools/extract_notes.py first, or pass explicit --timestamps.",
                as_json=args.json,
            )
            return 1
        qdata = json.loads(quant_path.read_text(encoding="utf-8"))
        by_num = {m["measure"]: m for m in qdata.get("measures", [])}
        wanted = [int(x.strip()) for x in args.measures.split(",") if x.strip()]
        for m_num in wanted:
            m = by_num.get(m_num)
            if not m:
                continue
            ts = float(m["start_sec"]) + source_time_offset(manifest)
            out = frames_dir / f"m{m_num:02d}_t{ts:06.2f}s.jpg"
            extract_single_frame(video, ts, out)
            saved_items.append((out, f"M{m_num:02d} @ {ts:.2f}s"))
    elif args.timestamps:
        for ts in args.timestamps:
            out = frames_dir / f"t_{ts:06.2f}s.jpg"
            extract_single_frame(video, ts, out)
            saved_items.append((out, f"t = {ts:.2f}s"))
    else:
        fps = 1.0 / max(args.interval, 0.25)
        out_pat = frames_dir / "frame_%03d.jpg"
        for old in frames_dir.glob("frame_*.jpg"):
            old.unlink()
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video), "-vf", f"fps={fps:.4f}", "-q:v", "2", str(out_pat)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        frames = sorted(frames_dir.glob("frame_*.jpg"))
        for idx, fp in enumerate(frames):
            ts = idx * args.interval
            saved_items.append((fp, f"#{idx + 1:02d}  t={ts:5.1f}s"))

    sheet_path: Path | None = None
    if args.contact_sheet and saved_items:
        sheet_name = "measures_contact_sheet.jpg" if args.measures else "contact_sheet.jpg"
        sheet_path = frames_dir / sheet_name
        try:
            _annotate_and_tile(saved_items, sheet_path, tile_width=args.tile_width, cols=4)
        except Exception:
            # Fallback to ffmpeg tile if Pillow is unavailable
            cols = 4
            rows = (len(saved_items) + cols - 1) // cols
            fps = 1.0 / max(args.interval, 0.25)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video),
                    "-vf",
                    f"fps={fps:.4f},scale={args.tile_width}:-1,tile={cols}x{rows}",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(sheet_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )

        manifest["artifacts"]["frames_contact_sheet"] = str(sheet_path.relative_to(bundle))
        save_manifest(bundle, manifest)

    if args.json:
        emit_json(
            {
                "status": "ok",
                "frames_count": len(saved_items),
                "frames": [{"path": str(p), "label": lbl} for p, lbl in saved_items],
                "contact_sheet": str(sheet_path) if sheet_path else None,
            }
        )
    else:
        print(f"Saved {len(saved_items)} frame(s) in {frames_dir}")
        if sheet_path:
            print(f"Saved annotated contact sheet: {sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
