#!/usr/bin/env python3
"""Initialize a transcription bundle by moving a media file out of ingest/ and creating manifest.json + intake.md."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import (
    VALID_BACKENDS,
    VALID_FEELS,
    VALID_LAYOUTS,
    VALID_MIX_TYPES,
    VALID_STYLES,
    default_manifest,
    emit_error,
    emit_json,
    parse_sections_arg,
    render_intake_md,
    save_manifest,
    utc_now_iso,
)
from music_theory import resolve_instrument_profile
from policy import DEFAULT, FRETTED_LAYOUTS, FRETTED_ONLY_FACTS, UNKNOWN, USER_INTAKE

ROOT = TOOLS_DIR.parent
INGEST_DIR = ROOT / "ingest"
TRANSCRIPTIONS_DIR = Path(os.environ.get("TH_TRANSCRIPTIONS_DIR") or (ROOT / "transcriptions")).expanduser()


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "untitled"


DERIVED_DIRS = ("audio", "extracted", "frames", "score", "renders", "inspect")


def archive_bundle_state(bundle: Path) -> Path:
    """Move manifest, intake, run log and derived outputs to archive/<ts>/ (source media stays put)."""
    stamp = utc_now_iso().replace(":", "").replace("+0000", "Z")
    dest = bundle / "archive" / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "intake.md", "run_log.jsonl", *DERIVED_DIRS):
        p = bundle / name
        if p.exists():
            shutil.move(str(p), str(dest / name))
    return dest


def probe_media(path: Path) -> tuple[dict[str, Any], str]:
    """Run ffprobe returning structured media metadata and a human-readable summary."""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration,size,format_name:stream=codec_type,codec_name,sample_rate,channels,width,height",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        raw = json.loads(res.stdout)
        fmt = raw.get("format", {})
        streams = raw.get("streams", [])
        audio_s = next((s for s in streams if s.get("codec_type") == "audio"), None)
        video_s = next((s for s in streams if s.get("codec_type") == "video"), None)

        media: dict[str, Any] = {
            "duration_sec": round(float(fmt.get("duration", 0.0)), 3) if fmt.get("duration") else None,
            "size_bytes": int(fmt["size"]) if fmt.get("size") else None,
            "format_name": fmt.get("format_name"),
            "has_video": video_s is not None,
        }
        lines = []
        if audio_s:
            media["codec_audio"] = audio_s.get("codec_name")
            media["sample_rate"] = int(audio_s["sample_rate"]) if audio_s.get("sample_rate") else None
            media["channels"] = int(audio_s["channels"]) if audio_s.get("channels") else None
            lines.append(
                f"audio: codec={media['codec_audio']} sample_rate={media['sample_rate']} channels={media['channels']}"
            )
        if video_s:
            media["codec_video"] = video_s.get("codec_name")
            media["width"] = int(video_s["width"]) if video_s.get("width") else None
            media["height"] = int(video_s["height"]) if video_s.get("height") else None
            lines.append(f"video: codec={media['codec_video']} resolution={media['width']}x{media['height']}")
        lines.append(
            f"format={media['format_name']} duration={media['duration_sec']}s size={media['size_bytes']}B"
        )
        return media, "\n".join(lines)
    except Exception as exc:
        return {}, f"(ffprobe failed: {exc})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Move media from ingest/ into transcriptions/<slug>/source/")
    parser.add_argument("source", help="Path or filename inside ingest/")
    parser.add_argument("--slug", help="Target transcription slug (default: slugified filename)")
    parser.add_argument("--title", default="", help="Piece title")
    parser.add_argument("--composer", default="", help="Composer / artist")
    parser.add_argument("--arranger", default="", help="Arranger credit (e.g. '@handle (TikTok)')")
    parser.add_argument("--instrument", default=None, help="Primary instrument (e.g. acoustic-guitar, tin-whistle, piano, drum-kit, fiddle, voice, bass-guitar)")
    parser.add_argument("--backend", default="auto", choices=sorted(VALID_BACKENDS), help="Extraction backend (default: auto from instrument)")
    parser.add_argument("--mix-type", default=None, choices=sorted(VALID_MIX_TYPES | {UNKNOWN}), help="solo or mix (or 'unknown')")
    parser.add_argument("--meter", default=None, help="Time signature, e.g. 4/4, 6/8, 9/8, 3/4 (or 'unknown')")
    parser.add_argument("--feel", default="steady", choices=sorted(VALID_FEELS), help="steady or rubato")
    parser.add_argument("--style", default="auto", choices=sorted(VALID_STYLES), help="Guitar arrangement style: auto, fingerstyle, or strum")
    parser.add_argument("--key", default=None, help="Written key relative to capo (e.g. F#m, D, Em), or 'unknown' to estimate from audio")
    parser.add_argument("--key-sounding", default="", help="Sounding key (defaults to --key)")
    parser.add_argument("--tuning", default=None, help="String tuning name or pitches (only for plucked strings), or 'unknown'")
    parser.add_argument("--capo", default=None, help="Capo fret (or 'unknown'; default 0)")
    parser.add_argument("--max-fret", type=int, default=12, help="Highest expected fret above capo (default: 12)")
    parser.add_argument("--subdivision", type=int, default=8, choices=[8, 12, 16, 24], help="Grid subdivisions per whole note")
    parser.add_argument("--layout", default="", choices=["", *sorted(VALID_LAYOUTS)], help="Score layout (default: inferred from --instrument)")
    parser.add_argument("--sections", default="", help="Comma-separated bar:label marks, e.g. 1:A,9:B")
    parser.add_argument("--notes", default="", help="Extra musical notes")
    parser.add_argument("--copy", action="store_true", help="Copy instead of moving out of ingest/")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-initialize an existing bundle: its manifest, intake and derived outputs are moved to archive/<timestamp>/",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    src = Path(args.source)
    if not src.exists():
        candidate = INGEST_DIR / args.source
        if candidate.exists():
            src = candidate
        else:
            emit_error(
                f"Source not found: {args.source}",
                hint="Drop the file into ingest/ or pass its full absolute path.",
                as_json=args.json,
            )
            return 1

    slug = slugify(args.slug or src.stem)
    bundle = TRANSCRIPTIONS_DIR / slug
    if (bundle / "manifest.json").is_file():
        if not args.force:
            emit_error(
                f"Bundle {bundle} already exists; refusing to overwrite its manifest (review history, video positions, "
                "live-edit state).",
                hint=f"Continue it with `th status {bundle}`, choose another --slug, or pass --force to "
                "archive the old state and start over.",
                as_json=args.json,
            )
            return 2
        archived = archive_bundle_state(bundle)
    else:
        archived = None
    for sub in ("source", "audio", "extracted", "frames", "score", "renders", "inspect"):
        (bundle / sub).mkdir(parents=True, exist_ok=True)

    dst = bundle / "source" / src.name
    if dst.resolve() == src.resolve():
        action = "Kept"
    elif args.copy:
        shutil.copy2(src, dst)
        action = "Copied"
    else:
        shutil.move(str(src), str(dst))
        action = "Moved"

    media_meta, probe_text = probe_media(dst)
    manifest = default_manifest(
        slug=slug,
        title=args.title or slug.replace("-", " ").title(),
        composer=args.composer,
        arranger=args.arranger,
        source_file=f"source/{dst.name}",
    )
    manifest["media"] = media_meta
    provenance: dict[str, str] = {}

    def fact(name: str, given: Any, fallback: Any) -> Any:
        """Resolve one intake fact and record where it came from."""
        if given is None or (isinstance(given, str) and not given.strip()):
            provenance[name] = DEFAULT
            return fallback
        if isinstance(given, str) and given.strip().lower() == UNKNOWN:
            provenance[name] = UNKNOWN
            return fallback
        provenance[name] = USER_INTAKE
        return given

    instrument_in = fact("instrument", args.instrument, "acoustic-guitar")
    canon_inst, inst_profile = resolve_instrument_profile(instrument_in)
    resolved_layout = args.layout or str(inst_profile.get("default_layout", "lead-sheet"))
    resolved_backend = args.backend if args.backend != "auto" else str(inst_profile.get("default_backend", "polyphonic"))
    resolved_tuning = fact("tuning", args.tuning, str(inst_profile.get("tuning", "EADGBE")))
    meter = fact("meter", args.meter, "4/4")
    mix_type = fact("mix_type", args.mix_type, "solo")
    key_written = fact("key_written", args.key, "")  # empty -> extract_notes estimates the key from audio
    capo_raw = fact("capo", args.capo, 0)
    try:
        capo = int(capo_raw)
    except (TypeError, ValueError):
        emit_error(f"--capo must be an integer or 'unknown', got {args.capo!r}", as_json=args.json)
        return 2

    manifest["musical"].update(
        {
            "instrument": canon_inst,
            "backend": resolved_backend,
            "mix_type": mix_type,
            "meter": meter,
            "feel": args.feel,
            "style": args.style,
            "key_written": key_written,
            "key_sounding": args.key_sounding or key_written,
            "tuning": resolved_tuning,
            "capo": capo,
            "max_fret": args.max_fret,
            "subdivision": args.subdivision,
            "layout": resolved_layout,
            "sections": parse_sections_arg(args.sections),
            "notes": args.notes,
        }
    )
    manifest["provenance"] = provenance

    manifest_path = save_manifest(bundle, manifest)
    intake_path = bundle / "intake.md"
    intake_path.write_text(render_intake_md(manifest, probe_text=probe_text), encoding="utf-8")

    if args.json:
        emit_json(
            {
                "status": "ok",
                "action": action.lower(),
                "slug": slug,
                "bundle": str(bundle),
                "source": str(dst),
                "manifest": str(manifest_path),
                "intake": str(intake_path),
                "media": media_meta,
                "provenance": provenance,
                "archived_previous_state": str(archived) if archived else None,
            }
        )
    else:
        print(f"{action} -> {dst}")
        print(f"Bundle ready:   {bundle}")
        print(f"Manifest saved: {manifest_path}")
        print(f"Intake sheet:   {intake_path}")
        fretted = resolved_layout in FRETTED_LAYOUTS
        unconfirmed = [
            k for k, v in provenance.items()
            if v != USER_INTAKE and (fretted or k not in FRETTED_ONLY_FACTS)
        ]
        if unconfirmed:
            print(f"Unconfirmed (evidence may override): {', '.join(unconfirmed)}")
        if archived:
            print(f"Archived previous state: {archived}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
