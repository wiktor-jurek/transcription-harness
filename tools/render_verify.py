#!/usr/bin/env python3
"""Render a score via MuseScore 4 CLI (-j batch job) to .mscz, PNG pages, PDF, MIDI, and WAV."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import (
    emit_error,
    emit_json,
    find_mscore_bin,
    load_manifest,
    save_manifest,
    utc_now_iso,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render MuseScore score to .mscz, PNGs, PDF, MIDI, and WAV")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--input", help="Specific score file (default: newest .musicxml/.mscx/.mscz in score/)")
    parser.add_argument("--no-wav", action="store_true", help="Skip rendering WAV audio (WAV enables audio roundtrip verification)")
    parser.add_argument("--mp3", action="store_true", help="Also render MP3 audio preview via MuseScore")
    parser.add_argument("--export-xml", action="store_true", help="When input is .mscz, also export synced .musicxml back to score/")
    parser.add_argument("--dpi", type=int, default=150, help="PNG resolution DPI (default: 150 -> ~1240x1754px)")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    mscore_bin = find_mscore_bin()
    if not mscore_bin:
        emit_error(
            "MuseScore 4 CLI not found.",
            hint="Install MuseScore Studio 4 or set MUSESCORE_BIN=/path/to/mscore.",
            as_json=args.json,
        )
        return 1

    bundle = Path(args.bundle).resolve()
    manifest = load_manifest(bundle)
    score_dir = bundle / "score"
    renders_dir = bundle / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        src = Path(args.input).resolve()
    else:
        candidates = sorted(
            [p for p in score_dir.iterdir() if p.suffix.lower() in {".musicxml", ".xml", ".mscx", ".mscz"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            emit_error(
                f"No score file found in {score_dir}",
                hint="Run tools/build_score.py first.",
                as_json=args.json,
            )
            return 1
        src = candidates[0]

    stem = bundle.name
    mscz_out = score_dir / f"{stem}.mscz"
    xml_out = score_dir / f"{stem}.musicxml"
    png_out = renders_dir / f"{stem}.png"
    midi_out = renders_dir / f"{stem}_rendered.mid"
    pdf_out = renders_dir / f"{stem}.pdf"
    wav_out = renders_dir / f"{stem}_rendered.wav"
    mp3_out = renders_dir / f"{stem}_rendered.mp3"

    # Clean old outputs
    for old in renders_dir.glob(f"{stem}*.png"):
        old.unlink()
    for p in (midi_out, pdf_out):
        if p.exists():
            p.unlink()

    outputs = [str(png_out), str(midi_out), str(pdf_out)]
    if src.resolve() != mscz_out.resolve():
        if mscz_out.exists():
            mscz_out.unlink()
        outputs.insert(0, str(mscz_out))
    elif args.export_xml:
        outputs.append(str(xml_out))

    job = [{"in": str(src), "out": outputs}]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(job, tf, indent=2)
        job_path = Path(tf.name)

    try:
        # Always pass -r <dpi> (default 150) so macOS MuseScore 4 doesn't write 9924x14028 PNGs.
        # Keep audio exports (WAV/MP3) out of the -j batch because MuseScore 4.7.x can SIGSEGV
        # when mixing graphics + audio synthesizer export in a single batch job.
        res = subprocess.run(
            [str(mscore_bin), "-r", str(args.dpi), "-j", str(job_path)],
            capture_output=True,
            text=True,
        )
    finally:
        job_path.unlink(missing_ok=True)

    # Note: MuseScore 4.7.x on macOS can exit with SIGABRT during Qt static teardown
    # *after* flushing every batch file cleanly. Always verify output artifacts directly.
    pages = sorted(renders_dir.glob(f"{stem}*.png"))
    missing = []
    if not mscz_out.exists() or mscz_out.stat().st_size == 0:
        missing.append(str(mscz_out))
    if not pages:
        missing.append(str(png_out))
    if not midi_out.exists() or midi_out.stat().st_size == 0:
        missing.append(str(midi_out))
    if not pdf_out.exists() or pdf_out.stat().st_size == 0:
        missing.append(str(pdf_out))

    if missing:
        emit_error(
            f"MuseScore CLI failed (rc={res.returncode}); missing outputs: {missing}",
            hint=(res.stderr[-800:].strip() if res.stderr else "Check MusicXML validity via tools/verify_score.py."),
            as_json=args.json,
        )
        return 1

    # Separate standalone audio renders (reliable in MuseScore 4.7.x)
    wav_source = mscz_out if mscz_out.exists() else src
    if not args.no_wav:
        if wav_out.exists():
            wav_out.unlink()
        subprocess.run([str(mscore_bin), "-o", str(wav_out), str(wav_source)], capture_output=True, text=True)
        if not wav_out.exists() or wav_out.stat().st_size == 0:
            # Graceful fallback: synthesize rendered MIDI via pretty_midi so closed-loop verification still works
            try:
                import pretty_midi
                import soundfile as sf

                pm = pretty_midi.PrettyMIDI(str(midi_out))
                audio = pm.synthesize(fs=22050)
                sf.write(str(wav_out), audio, 22050)
            except Exception:
                pass

    if args.mp3:
        if mp3_out.exists():
            mp3_out.unlink()
        subprocess.run([str(mscore_bin), "-o", str(mp3_out), str(wav_source)], capture_output=True, text=True)

    # Update manifest artifacts & live MCP handoff tracking
    manifest["artifacts"]["mscz"] = str(mscz_out.relative_to(bundle))
    manifest["artifacts"]["pdf"] = str(pdf_out.relative_to(bundle))
    manifest["artifacts"]["rendered_mid"] = str(midi_out.relative_to(bundle))
    manifest["artifacts"]["png_pages"] = [str(p.relative_to(bundle)) for p in pages]
    if not args.no_wav and wav_out.exists():
        manifest["artifacts"]["rendered_wav"] = str(wav_out.relative_to(bundle))
    if args.mp3 and mp3_out.exists():
        manifest["artifacts"]["rendered_mp3"] = str(mp3_out.relative_to(bundle))
    if src.resolve() == mscz_out.resolve() and args.export_xml and xml_out.exists():
        manifest["live_mcp"]["handoff_active"] = True
        manifest["live_mcp"]["source_of_truth"] = "mscz"
        manifest["live_mcp"]["last_exported_xml_at"] = utc_now_iso()
    save_manifest(bundle, manifest)

    payload = {
        "status": "ok",
        "mscore_bin": str(mscore_bin),
        "input": str(src),
        "mscz": str(mscz_out),
        "png_pages": [str(p) for p in pages],
        "pdf": str(pdf_out),
        "midi": str(midi_out),
        "wav": str(wav_out) if (not args.no_wav and wav_out.exists()) else None,
        "mp3": str(mp3_out) if (args.mp3 and mp3_out.exists()) else None,
        "exported_xml": str(xml_out) if (args.export_xml and xml_out.exists()) else None,
    }
    if args.json:
        emit_json(payload)
    else:
        print(f"Saved MuseScore file: {mscz_out}")
        print(f"Rendered PNGs:        {[str(p) for p in pages]}")
        print(f"Rendered PDF:         {pdf_out}")
        print(f"Rendered MIDI:        {midi_out}")
        if payload["wav"]:
            print(f"Rendered WAV:         {wav_out}")
        if payload["mp3"]:
            print(f"Rendered MP3:         {mp3_out}")
        if payload["exported_xml"]:
            print(f"Synced MusicXML:      {xml_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
