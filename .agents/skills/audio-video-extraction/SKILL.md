---
name: audio-video-extraction
description: Extract clean audio, optional Demucs stems, annotated video contact sheets, and instrument-appropriate notes/hits via pluggable backends (polyphonic Basic Pitch, monophonic pYIN, percussion drum classifier) with auto tuning calibration and phrase-local beat tracking.
---

# Audio & Video Extraction Skill

Use this skill after `transcriptions/<slug>/manifest.json` is initialized to turn raw media into verified musical data and a compact Score IR.

## 1. Audio Extraction & Conditional Stems

```bash
# Reads mix_type from manifest.json (skips Demucs for solo, runs Demucs for mix)
tools/.venv/bin/python tools/extract_audio.py transcriptions/<slug>

# Explicitly override if needed:
tools/.venv/bin/python tools/extract_audio.py transcriptions/<slug> --stems
tools/.venv/bin/python tools/extract_audio.py transcriptions/<slug> --no-stems
```

Generated stem paths (`audio/stems/...`) are saved automatically into `manifest.json`. Skip Demucs on solo recordings to preserve transients, breath/bow detail, and harmonics.

## 2. Annotated Video Contact Sheet (When Video Is Present)

```bash
tools/.venv/bin/python tools/extract_frames.py transcriptions/<slug> --interval 3.0 --contact-sheet
```

Inspect `transcriptions/<slug>/frames/contact_sheet.jpg` (420px tiles with burned-in timestamps) to confirm physical context (instrument type, capo fret, hand/sticking technique, register/neck zone).

## 3. Pluggable Extraction (`extract_notes.py` + `tools/backends.py`)

```bash
# Automatically picks backend, MIDI range, and layout from manifest.json!
tools/.venv/bin/python tools/extract_notes.py transcriptions/<slug>
```

Built-in `--backend` options (default: `auto` from `INSTRUMENT_PROFILES`):
- **`polyphonic`** (Basic Pitch ONNX + overtone suppression + zero-phase dual-band bass recovery): guitar, piano, harp, polyphonic chords/stems.
- **`monophonic`** (`librosa.pyin` continuous F0 contour + onset re-articulation splitting): tin whistle, flute, fiddle, violin, voice, sax, trumpet, solo bass. Handles high registers (up to `E7`) cleanly without polyphonic ghost chords.
- **`percussion`** (multi-band zero-phase Butterworth onset & hit classifier): drum kit (`kick`, `snare`, `hihat_closed`, `hihat_open`, `crash`, `tom_high/mid/floor`) preserving simultaneous hits on the same beat.

Key universal features & flags:
- **Auto A4=440Hz tuning calibration:** detects sharp capos or detuned recordings (`|offset| >= 15c`) and pitch-calibrates a temporary analysis WAV (`--no-tune-cal` to disable).
- **Phrase-local DP elastic grid:** tracks gentle human tempo drift (`--feel rubato` for strong rubato, `--no-local-grid` to force linear, `--subdivision 16` for 16th-note grooves/ornaments, `--pickup-slots N` for anacrusis, `--override-eighth-sec X` for manual tempo lock).
- **`--stem <name>`:** target a specific Demucs stem (`drums`, `bass`, `vocals`, `other`).
- **Need a stronger model for this instrument?** See [`.agents/skills/extend-harness/SKILL.md`](../extend-harness/SKILL.md) to research and register a specialized backend (e.g., `Transkun` for piano, `RMVPE` for whistle/vocals, `ADTOF` for drums) in `tools/backends.py`.

## 4. Compact Audit Before Engraving

Read `extracted/score_view.txt` (or `tools/.venv/bin/python tools/patch_score.py transcriptions/<slug> view`) and `extracted/analysis.json`:
- **Key & register check** (pitched instruments): verify `key_candidates_written`, `tuning_offset_cents`, and `?k` out-of-key flags.
- **Timing & pickup warnings:** inspect `analysis.json -> diagnostics`. Re-run with `--subdivision 16`, `--feel rubato`, or `--pickup-slots N` if flagged.
- **Sections:** confirm `section_suggestions` before running `build_score.py`.
