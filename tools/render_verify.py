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
    mscore_env,
    save_manifest,
    utc_now_iso,
)
from verification_evidence import render_evidence, score_inputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Render MuseScore score to .mscz, PNGs, PDF, MIDI, and WAV")
    parser.add_argument("bundle", help="Path to transcriptions/<slug>")
    parser.add_argument("--input", help="Specific score file (default: newest .musicxml/.mscx/.mscz in score/)")
    parser.add_argument("--no-wav", action="store_true", help="Skip rendering WAV audio (WAV enables audio roundtrip verification)")
    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="Fast verification render: emit .mscz, MIDI, and WAV only (skip PNG pages, PDF, and opening_ab.mp3)",
    )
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

    canonical_xml = score_dir / f"{bundle.name}.musicxml"
    canonical_mscz = score_dir / f"{bundle.name}.mscz"
    if args.input:
        src = Path(args.input).resolve()
    elif manifest.get("live_mcp", {}).get("source_of_truth") == "mscz":
        src = canonical_mscz.resolve()
    elif canonical_xml.is_file():
        src = canonical_xml.resolve()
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
    ab_mp3_out = renders_dir / f"{stem}_opening_ab.mp3"
    ab_png_out = renders_dir / f"{stem}_opening_ab.png"
    if args.audio_only:
        for p in (midi_out, wav_out):
            p.unlink(missing_ok=True)
        outputs = [str(midi_out)]
    else:
        for old in renders_dir.glob(f"{stem}-*.png"):
            old.unlink()
        for p in (midi_out, pdf_out, wav_out, ab_mp3_out, ab_png_out):
            p.unlink(missing_ok=True)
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

    ms_env = mscore_env()
    try:
        # Always pass -r <dpi> (default 150) so macOS MuseScore 4 doesn't write 9924x14028 PNGs.
        # Keep audio exports (WAV/MP3) out of the -j batch because MuseScore 4.7.x can SIGSEGV
        # when mixing graphics + audio synthesizer export in a single batch job.
        res = subprocess.run(
            [str(mscore_bin), "-r", str(args.dpi), "-j", str(job_path)],
            capture_output=True,
            text=True,
            env=ms_env,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        emit_error(
            "MuseScore CLI batch render timed out after 120s.",
            hint="Check for corrupted MusicXML or a blocked GUI dialog (on headless Linux ensure QT_QPA_PLATFORM=offscreen).",
            as_json=args.json,
        )
        return 1
    finally:
        job_path.unlink(missing_ok=True)

    # Note: MuseScore 4.7.x on macOS can exit with SIGABRT during Qt static teardown
    # *after* flushing every batch file cleanly. Always verify output artifacts directly.
    pages = sorted(renders_dir.glob(f"{stem}-*.png"))
    missing = []
    if not mscz_out.exists() or mscz_out.stat().st_size == 0:
        missing.append(str(mscz_out))
    if not args.audio_only and not pages:
        missing.append(str(png_out))
    if not midi_out.exists() or midi_out.stat().st_size == 0:
        missing.append(str(midi_out))
    if not args.audio_only and (not pdf_out.exists() or pdf_out.stat().st_size == 0):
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
        try:
            subprocess.run(
                [str(mscore_bin), "-o", str(wav_out), str(wav_source)],
                capture_output=True,
                text=True,
                env=ms_env,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            pass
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
        try:
            subprocess.run(
                [str(mscore_bin), "-o", str(mp3_out), str(wav_source)],
                capture_output=True,
                text=True,
                env=ms_env,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            pass

    # Generate compact opening A/B audition MP3 (original opening -> 0.4s pause -> rendered opening)
    # so agents & critics can audition groove, meter, capo, and playback truth directly before shipping.
    if not args.no_wav and not args.audio_only and wav_out.exists():
        orig_audio = bundle / "audio" / "full_44k_mono.wav"
        quant_path = bundle / "extracted" / "quantized_measures.json"
        if quant_path.exists():
            try:
                q_audio = json.loads(quant_path.read_text(encoding="utf-8")).get("analysis", {}).get("audio_source")
                if q_audio:
                    cand = (bundle / q_audio) if not Path(q_audio).is_absolute() else Path(q_audio)
                    if cand.exists():
                        orig_audio = cand
            except Exception:
                pass
        if orig_audio.exists():
            try:
                import numpy as np
                import soundfile as sf

                y_o, sr_o = sf.read(str(orig_audio))
                y_r, sr_r = sf.read(str(wav_out))
                if y_o.ndim > 1:
                    y_o = y_o.mean(axis=1)
                if y_r.ndim > 1:
                    y_r = y_r.mean(axis=1)
                # Trim up to 12s of each, normalize RMS so A and B audition at matched loudness
                dur_s = min(12.0, len(y_o) / max(sr_o, 1), len(y_r) / max(sr_r, 1))
                if dur_s >= 1.0:
                    import librosa

                    target_sr = 22050
                    seg_o = y_o[: int(dur_s * sr_o)]
                    seg_r = y_r[: int(dur_s * sr_r)]
                    if sr_o != target_sr:
                        seg_o = librosa.resample(seg_o.astype(np.float32), orig_sr=sr_o, target_sr=target_sr)
                    if sr_r != target_sr:
                        seg_r = librosa.resample(seg_r.astype(np.float32), orig_sr=sr_r, target_sr=target_sr)
                    for arr_name, arr in (("o", seg_o), ("r", seg_r)):
                        peak = float(np.max(np.abs(arr))) + 1e-8
                        if arr_name == "o":
                            seg_o = (arr / peak) * 0.85
                        else:
                            seg_r = (arr / peak) * 0.85
                    gap = np.zeros(int(0.4 * target_sr), dtype=np.float32)
                    ab_wave = np.concatenate([seg_o.astype(np.float32), gap, seg_r.astype(np.float32)])
                    try:
                        from opening_overlay import bar_times_from_quantized, write_opening_overlay

                        bars = (
                            bar_times_from_quantized(json.loads(quant_path.read_text(encoding="utf-8")))
                            if quant_path.exists()
                            else []
                        )
                        write_opening_overlay(
                            seg_o, seg_r, target_sr, ab_png_out, bar_times=bars,
                            title=f"{stem}: opening {dur_s:.1f}s (bar lines = transcription grid on the original)",
                        )
                    except Exception as exc:  # the overlay is an aid; never fail the render over it
                        print(f"WARN: opening overlay not written: {exc}", file=sys.stderr)
                    ab_tmp_wav = renders_dir / f".{stem}_opening_ab_tmp.wav"
                    sf.write(str(ab_tmp_wav), ab_wave, target_sr)
                    res_ab = subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-i",
                            str(ab_tmp_wav),
                            "-ac",
                            "1",
                            "-ar",
                            "22050",
                            "-b:a",
                            "64k",
                            str(ab_mp3_out),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if ab_tmp_wav.exists():
                        ab_tmp_wav.unlink()
                    if res_ab.returncode != 0 and ab_mp3_out.exists():
                        ab_mp3_out.unlink()
            except Exception:
                pass

    # Update manifest artifacts & live MCP handoff tracking
    manifest["artifacts"]["mscz"] = str(mscz_out.relative_to(bundle))
    if not args.audio_only:
        manifest["artifacts"]["pdf"] = str(pdf_out.relative_to(bundle))
        manifest["artifacts"]["png_pages"] = [str(p.relative_to(bundle)) for p in pages]
    manifest["artifacts"]["rendered_mid"] = str(midi_out.relative_to(bundle))
    if not args.no_wav and wav_out.exists():
        manifest["artifacts"]["rendered_wav"] = str(wav_out.relative_to(bundle))
    if not args.audio_only and ab_mp3_out.exists():
        manifest["artifacts"]["opening_ab_mp3"] = str(ab_mp3_out.relative_to(bundle))
    if not args.audio_only and ab_png_out.exists():
        manifest["artifacts"]["opening_ab_png"] = str(ab_png_out.relative_to(bundle))
    if args.mp3 and mp3_out.exists():
        manifest["artifacts"]["rendered_mp3"] = str(mp3_out.relative_to(bundle))
    if src == mscz_out.resolve() and args.export_xml and xml_out.exists():
        manifest["live_mcp"]["handoff_active"] = True
        manifest["live_mcp"]["source_of_truth"] = "mscz"
        manifest["live_mcp"]["last_exported_xml_at"] = utc_now_iso()
    if not args.audio_only and pages:
        # PNG pages + opening A/B now reflect this score; audio-only trial renders leave them stale.
        manifest["full_render_inputs"] = score_inputs(bundle)
    manifest.pop("render_evidence", None)
    if src == xml_out.resolve() or (src == mscz_out.resolve() and args.export_xml):
        manifest["render_evidence"] = render_evidence(bundle)
    if not wav_out.exists():
        manifest["artifacts"].pop("rendered_wav", None)
    if not args.audio_only and not ab_mp3_out.exists():
        manifest["artifacts"].pop("opening_ab_mp3", None)
    save_manifest(bundle, manifest)

    payload = {
        "status": "ok",
        "audio_only": args.audio_only,
        "mscore_bin": str(mscore_bin),
        "input": str(src),
        "mscz": str(mscz_out),
        "png_pages": [] if args.audio_only else [str(p) for p in pages],
        "pdf": None if args.audio_only else str(pdf_out),
        "midi": str(midi_out),
        "wav": str(wav_out) if (not args.no_wav and wav_out.exists()) else None,
        "opening_ab_mp3": None if args.audio_only else (str(ab_mp3_out) if ab_mp3_out.exists() else None),
        "opening_ab_png": None if args.audio_only else (str(ab_png_out) if ab_png_out.exists() else None),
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
        if payload["opening_ab_mp3"]:
            print(f"Opening A/B Audition: {ab_mp3_out}")
        if payload["opening_ab_png"]:
            print(f"Opening A/B Overlay:  {ab_png_out}")
        if payload["mp3"]:
            print(f"Rendered MP3:         {mp3_out}")
        if payload["exported_xml"]:
            print(f"Synced MusicXML:      {xml_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
