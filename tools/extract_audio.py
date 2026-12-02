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
    found: dict[str, str] = {}
    for wav in sorted(cand_dir.glob("*.wav")):
        found[wav.stem] = str(wav)
    return found


DEFAULT_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
VOICE_INSTRUMENTS = frozenset({"voice", "vocals", "vocal", "singer"})
RHYTHM_SECTION_INSTRUMENTS = frozenset({"drum-kit", "drums", "percussion", "bass-guitar", "bass"})


def choose_separation(instrument: str, model_arg: str | None, separator_arg: str, has_roformer: bool) -> tuple[str, str]:
    """Pick (separator, model) for a mix from the target instrument.

    RoFormer's vocal/instrumental split is the best vocal isolator, but its instrumental stem still holds
    every instrument, so a melody line over an accompaniment (flute + guitar, fiddle + piano) gets tracked
    against the accompaniment. Melodic and chordal targets therefore go to the 6-stem Demucs model, whose
    guitar/piano stems and residual `other` stem (winds, strings, whistles) isolate the part. An explicit
    --model or --separator always wins.
    """
    inst = (instrument or "").lower()
    if separator_arg == "roformer" or (model_arg and (model_arg.endswith((".ckpt", ".onnx")) or "roformer" in model_arg.lower())):
        return "roformer", model_arg or DEFAULT_ROFORMER_MODEL
    if model_arg or separator_arg == "demucs":
        return "demucs", model_arg or ("htdemucs" if inst in RHYTHM_SECTION_INSTRUMENTS else "htdemucs_6s")
    if inst in VOICE_INSTRUMENTS:
        return ("roformer", DEFAULT_ROFORMER_MODEL) if has_roformer else ("demucs", "htdemucs")
    if inst in RHYTHM_SECTION_INSTRUMENTS:
        return "demucs", "htdemucs"
    return "demucs", "htdemucs_6s"


def _run_roformer_stems(
    stereo_wav: Path,
    stems_dir: Path,
    model_name: str,
    as_json: bool,
) -> dict[str, str]:
    """Separate vocals/instrumental via audio-separator (BS-RoFormer / Mel-Band-RoFormer)."""
    import shutil

    sep_bin = shutil.which("audio-separator") or str(Path(sys.executable).parent / "audio-separator")
    if not Path(sep_bin).exists() and not shutil.which("audio-separator"):
        raise RuntimeError(
            "audio-separator is not installed. Install with: cd tools && uv sync --python 3.11 --extra roformer"
        )
    out_dir = stems_dir / "roformer" / stereo_wav.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = DEFAULT_ROFORMER_MODEL if model_name in ("htdemucs", "bs-roformer", "roformer") else model_name
    if not as_json:
        print(f"Running audio-separator ({ckpt}) -> {out_dir} ...")
    try:
        res = subprocess.run(
            [sep_bin, str(stereo_wav), "--model_filename", ckpt, "--output_dir", str(out_dir), "--output_format", "WAV"],
            check=False,
            capture_output=as_json,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("audio-separator timed out after 600s.") from exc
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()[-800:]
        raise RuntimeError(f"audio-separator failed (rc={res.returncode}): {err}")

    found: dict[str, str] = {}
    for wav in sorted(out_dir.glob("*.wav")):
        low = wav.stem.lower()
        if "vocal" in low and "no_vocal" not in low and "instrumental" not in low:
            target = out_dir / "vocals.wav"
            if wav != target:
                wav.replace(target)
            found["vocals"] = str(target)
        elif "instrumental" in low or "no_vocal" in low or "other" in low:
            target = out_dir / "no_vocals.wav"
            if wav != target:
                wav.replace(target)
            found["no_vocals"] = str(target)
            found["other"] = str(target)
    if not found:
        raise RuntimeError("audio-separator completed but produced no recognized WAV stems.")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract WAV audio (+ optional BS-RoFormer or Demucs stems)")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--stems", action="store_true", help="Force stem separation")
    parser.add_argument("--no-stems", action="store_true", help="Skip stem separation even if manifest mix_type=mix")
    parser.add_argument(
        "--separator",
        choices=["auto", "roformer", "demucs"],
        default="auto",
        help="Stem separation backend: auto (BS-RoFormer if --model is a .ckpt/.onnx/bs-roformer, else Demucs), roformer, or demucs",
    )
    parser.add_argument(
        "--model", default=None,
        help="Separation model (htdemucs, htdemucs_6s, or a BS-RoFormer .ckpt). Default by instrument: voice -> "
        "BS-RoFormer, drums/bass -> htdemucs, other melodic/chordal parts -> htdemucs_6s.",
    )
    parser.add_argument("--start", type=float, default=None, help="Optional trim start time in seconds (e.g. to isolate one clean take)")
    parser.add_argument("--end", type=float, default=None, help="Optional trim end time in seconds")
    parser.add_argument("--force", action="store_true", help="Re-run even if stage inputs are unchanged")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()
    if (args.start is not None and args.start < 0) or (
        args.end is not None and args.end <= (args.start or 0.0)
    ):
        emit_error("A trim must satisfy 0 <= start < end.", as_json=args.json)
        return 1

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

    import shutil

    has_roformer = bool(
        shutil.which("audio-separator") or (Path(sys.executable).parent / "audio-separator").exists()
    )
    inst_name = str(manifest.get("musical", {}).get("instrument") or "").lower()
    separator, model = choose_separation(inst_name, args.model, args.separator, has_roformer)
    use_roformer = separator == "roformer"
    stage_params = {
        "stems": use_stems,
        "separator": separator,
        "model": model if use_stems else None,
        "start": args.start,
        "end": args.end,
    }
    stage_hash = compute_stage_hash([src], stage_params)
    prev = manifest.get("stages", {}).get("extract_audio", {})
    if (
        not args.force
        and prev.get("input_hash") == stage_hash
        and stereo_wav.exists()
        and mono_wav.exists()
        and (not use_stems or (
            bool(manifest.get("artifacts", {}).get("stems"))
            and all((bundle / path).is_file() for path in manifest["artifacts"]["stems"].values())
        ))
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
        trim_flags: list[str] = []
        if args.start is not None and args.start > 0:
            trim_flags.extend(["-ss", f"{args.start:.3f}"])
        if args.end is not None and args.end > 0:
            if args.start is not None and args.end > args.start:
                trim_flags.extend(["-t", f"{args.end - args.start:.3f}"])
            elif args.start is None:
                trim_flags.extend(["-to", f"{args.end:.3f}"])
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                *trim_flags,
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
            timeout=120,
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
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        emit_error(
            "ffmpeg audio extraction timed out after 120s.",
            hint="Check if the input file is corrupted or unusually long.",
            as_json=args.json,
        )
        return 1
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
        if use_roformer:
            try:
                abs_stems = _run_roformer_stems(stereo_wav, stems_dir, model, args.json)
            except RuntimeError as exc:
                emit_error(str(exc), as_json=args.json)
                return 1
            stems_map = {k: str(Path(v).relative_to(bundle)) for k, v in abs_stems.items()}
        else:
            if not args.json:
                print(f"Running Demucs ({model}) -> {stems_dir} ...")
            try:
                res = subprocess.run(
                    [sys.executable, "-m", "demucs", "-n", model, "-o", str(stems_dir), str(stereo_wav)],
                    check=False,
                    capture_output=args.json,
                    text=True,
                    timeout=600,
                )
            except subprocess.TimeoutExpired:
                emit_error(
                    "Demucs stem separation timed out after 600s.",
                    hint="Trim the clip with --start/--end or switch to --separator roformer.",
                    as_json=args.json,
                )
                return 1
            if res.returncode != 0:
                emit_error(
                    "Demucs failed or is not installed in tools/.venv.",
                    hint="Install optional stems group with: cd tools && uv sync --python 3.11 --extra stems",
                    as_json=args.json,
                )
                return res.returncode

            abs_stems = discover_stems(stems_dir, model, stereo_wav.stem)
            if not abs_stems:
                emit_error("Demucs did not produce any stems for this run.", as_json=args.json)
                return 1
            stems_map = {k: str(Path(v).relative_to(bundle)) for k, v in abs_stems.items()}

    manifest["artifacts"]["audio_stereo"] = str(stereo_wav.relative_to(bundle))
    manifest["artifacts"]["audio_mono"] = str(mono_wav.relative_to(bundle))
    if stems_map:
        manifest["artifacts"]["stems"] = stems_map
    else:
        manifest["artifacts"].pop("stems", None)
    if (float(prev.get("params", {}).get("start") or 0.0), prev.get("params", {}).get("end")) != (
        float(args.start or 0.0), args.end
    ):
        positions = manifest.get("video_positions") or {}
        positions.pop("observations", None)
        positions.pop("checkpoints_file", None)
        (bundle / "inspect" / "positions" / "position_checks.json").unlink(missing_ok=True)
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
