#!/usr/bin/env python3
"""Extract clean WAV audio (and conditional Demucs stems) for a transcription bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import (
    compute_stage_hash,
    emit_error,
    emit_json,
    load_manifest,
    record_stage,
    save_manifest,
)

MEDIA_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg"}


def find_source(bundle: Path, manifest: dict) -> Path:
    rel = manifest.get("source_file")
    if rel:
        p = bundle / rel
        if p.exists():
            return p
    source_dir = bundle / "source"
    files = [p for p in sorted(source_dir.iterdir()) if p.is_file() and p.suffix.lower() in MEDIA_EXTS]
    if not files:
        raise FileNotFoundError(f"No media file found in {source_dir}")
    return files[0]


def discover_stems(stems_dir: Path, model: str, stem_base: str) -> dict[str, str]:
    """Find generated Demucs WAV stems and return mapping {stem_name: relative_path}."""
    cand_dir = stems_dir / model / stem_base
    if not cand_dir.exists():
        # Fallback: locate any directory containing .wav stems under stems_dir
        wavs = list(stems_dir.rglob("*.wav"))
        if not wavs:
            return {}
        cand_dir = wavs[0].parent
    found: dict[str, str] = {}
    for wav in sorted(cand_dir.glob("*.wav")):
        found[wav.stem] = str(wav)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract WAV audio (+ optional Demucs stems)")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--stems", action="store_true", help="Force Demucs stem separation")
    parser.add_argument("--no-stems", action="store_true", help="Skip Demucs even if manifest mix_type=mix")
    parser.add_argument("--model", default="htdemucs", help="Demucs model name (default: htdemucs)")
    parser.add_argument("--force", action="store_true", help="Re-run even if stage inputs are unchanged")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    try:
        src = find_source(bundle, manifest)
    except FileNotFoundError as exc:
        emit_error(str(exc), hint="Run tools/init_transcription.py first.", as_json=args.json)
        return 1

    use_stems = args.stems or (manifest["musical"].get("mix_type") == "mix" and not args.no_stems)
    audio_dir = bundle / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    stereo_wav = audio_dir / "full_44k_stereo.wav"
    mono_wav = audio_dir / "full_44k_mono.wav"
    stems_dir = audio_dir / "stems"

    stage_params = {"stems": use_stems, "model": args.model}
    stage_hash = compute_stage_hash([src], stage_params)
    prev = manifest.get("stages", {}).get("extract_audio", {})
    if (
        not args.force
        and prev.get("input_hash") == stage_hash
        and stereo_wav.exists()
        and mono_wav.exists()
        and (not use_stems or bool(manifest.get("artifacts", {}).get("stems")))
    ):
        payload = {
            "status": "ok",
            "cached": True,
            "stereo_wav": str(stereo_wav),
            "mono_wav": str(mono_wav),
            "stems": manifest.get("artifacts", {}).get("stems", {}),
        }
        if args.json:
            emit_json(payload)
        else:
            print(f"Audio extraction up-to-date (cached): {mono_wav}")
        return 0

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(stereo_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(stereo_wav),
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(mono_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        emit_error(
            f"ffmpeg audio extraction failed (rc={exc.returncode})",
            hint="Verify ffmpeg is installed and the source file contains a valid audio stream.",
            as_json=args.json,
        )
        return 1

    stems_map: dict[str, str] = {}
    if use_stems:
        stems_dir.mkdir(parents=True, exist_ok=True)
        if not args.json:
            print(f"Running Demucs ({args.model}) -> {stems_dir} ...")
        res = subprocess.run(
            [sys.executable, "-m", "demucs", "-n", args.model, "-o", str(stems_dir), str(stereo_wav)],
            check=False,
            capture_output=args.json,
            text=True,
        )
        if res.returncode != 0:
            emit_error(
                "Demucs failed or is not installed in tools/.venv.",
                hint="Install optional stems group with: cd tools && uv sync --python 3.11 --extra stems",
                as_json=args.json,
            )
            return res.returncode

        abs_stems = discover_stems(stems_dir, args.model, stereo_wav.stem)
        stems_map = {k: str(Path(v).relative_to(bundle)) for k, v in abs_stems.items()}

    manifest["artifacts"]["audio_stereo"] = str(stereo_wav.relative_to(bundle))
    manifest["artifacts"]["audio_mono"] = str(mono_wav.relative_to(bundle))
    if stems_map:
        manifest["artifacts"]["stems"] = stems_map
    record_stage(manifest, "extract_audio", stage_hash, stage_params)
    save_manifest(bundle, manifest)

    if args.json:
        emit_json(
            {
                "status": "ok",
                "cached": False,
                "stereo_wav": str(stereo_wav),
                "mono_wav": str(mono_wav),
                "stems": stems_map,
                "used_demucs": use_stems,
            }
        )
    else:
        print(f"Extracted stereo WAV: {stereo_wav}")
        print(f"Extracted mono WAV:   {mono_wav}")
        if stems_map:
            print(f"Extracted stems:      {stems_map}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
