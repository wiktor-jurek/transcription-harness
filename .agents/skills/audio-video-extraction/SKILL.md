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

# Explicitly override separator / model for tough mixes:
tools/.venv/bin/python tools/extract_audio.py transcriptions/<slug> --stems --separator roformer
tools/.venv/bin/python tools/extract_audio.py transcriptions/<slug> --stems --model htdemucs_6s
tools/.venv/bin/python tools/extract_audio.py transcriptions/<slug> --no-stems
```

Generated stem paths (`audio/stems/...`, including `no_vocals.wav` for both Demucs and BS-RoFormer) are saved automatically into `manifest.json`. Prefer `--separator roformer` (BS-RoFormer, `--extra roformer`) for vocal+guitar mixes and `--model htdemucs_6s` for full-band mixes with dedicated guitar/piano stems. Skip separation on solo recordings to preserve transients, breath/bow detail, and harmonics.

## 2. Annotated Video Contact Sheet & Dense Hand Tracking (When Video Is Present)

```bash
tools/.venv/bin/python tools/extract_frames.py transcriptions/<slug> --interval 3.0 --contact-sheet
```

Inspect `transcriptions/<slug>/frames/contact_sheet.jpg` (420px tiles with burned-in timestamps) to confirm physical context (instrument type, capo fret, hand/sticking technique, register/neck zone).

For fretted instruments with video, run `tools/video_tracker.py` with **3-point projective calibration** (`--nut-xy`, `--anchor-xy`/`--anchor-fret` at the capo or 5th/7th dot, and `--ref-xy`/`--ref-fret 12`), **inspect `frames/neck_calibration.jpg`** to confirm the drawn fret ticks align with the real fret wires, and only then pass `--write-observations` so uncalibrated wide-angle perspective bias never shifts TAB positions high.

## 3. Pluggable Extraction (`extract_notes.py` + `tools/backends.py`)

```bash
# Automatically picks backend, MIDI range, and layout from manifest.json!
tools/.venv/bin/python tools/extract_notes.py transcriptions/<slug>
```

Built-in `--backend` options (default: `auto` from `INSTRUMENT_PROFILES`):
- **`polyphonic`** (Basic Pitch ONNX + overtone suppression + zero-phase dual-band bass recovery): guitar, piano, harp, polyphonic chords/stems.
- **`monophonic`** (**SwiftF0** neural ONNX tracker by default within 47–2094 Hz, with automatic `librosa.pyin` fallback + onset re-articulation splitting + single-note-per-slot dominance): tin whistle, flute, fiddle, violin, voice, sax, trumpet, solo bass. Also selectable explicitly via `--backend swiftf0` or `--backend pyin`.
- **`percussion`** (multi-band zero-phase Butterworth onset & hit classifier): drum kit (`kick`, `snare`, `hihat_closed`, `hihat_open`, `crash`, `tom_high/mid/floor`) preserving simultaneous hits on the same beat.
- **External specialist backends** (wired in `tools/backends.py`; check `tools/doctor.py --json` for installed capabilities): `transkun` (solo piano, `--extra piano`), `adtof` (drum kit), `rmvpe` (vocals/winds), `muscriptor`, and `midi` (ingest any timestamped MIDI candidate via `--notes-midi`).

Key universal features & flags:
- **Auto A4=440Hz tuning calibration:** detects sharp capos or detuned recordings (`|offset| >= 15c`) and pitch-calibrates a temporary analysis WAV (`--no-tune-cal` to disable).
- **Phrase-local DP elastic grid:** tracks gentle human tempo drift (`--feel rubato` for strong rubato, `--no-local-grid` to force linear, `--subdivision 16` for 16th-note grooves/ornaments, `--pickup-slots N` for anacrusis, `--override-eighth-sec X` for manual tempo lock).
- **Neural beat + downbeat grid (preferred when `beat-this` is installed):** follows rubato and tempo changes between sections or restarts. It puts bar lines on bass-register chord roots and absorbs a performed extra beat into rubato, so the score stays in the written meter. Check `analysis.json → grid.neural_beats.irregular_bars` for the bars it stretched. `--no-neural-beats` disables it. A strong harmonic cycle also corrects swing/triplet tempo artifacts (`grid.cycle_tempo_correction`).
- **Never trim a "take" on a quiet gap alone:** only trim when the pulse actually breaks (a gap the beat tracker plays straight through is a rest). `review_score.py` blocks with `partial_source_coverage` when less than half the source is transcribed.
- **Neural fingering prior (fretted layouts, needs `transformers`):** a small T5 fingering model (`mylonasc/open-fret-tab`) proposes idiomatic string/fret choices. The Viterbi optimizer keeps the final say on playability, and recorded video position observations outweigh it. `--fingering-model auto` uses it only for standard, half/whole-step-down and drop-D tunings. Use `on` to force it and `off` to disable it; `--fingering-weight` sets its strength (default 0.6). `analysis.json → fingering_model` records whether it ran.
- **16th readability prior:** on 1/16 grids an onset keeps an off-8th slot only when it sits within `--sixteenth-snap-tol` (default 0.30 of a slot) of it.
- **`--stem <name>`:** target a specific stem (`no_vocals`, `vocals`, `drums`, `bass`, `guitar`, `piano`, `other`). Mixes auto-route guitar/piano to `no_vocals`, voice to `vocals`, kit to `drums`, bass to `bass`.
- **`--refret-only`:** re-run only Viterbi fretting + neural fingering prior + video position priors on existing `quantized_measures.json` in `<1s` (no audio re-extraction). Used by `position_check.py` rounds.
- **Need a stronger model for this instrument?** See [`.agents/skills/extend-harness/SKILL.md`](../extend-harness/SKILL.md) to research and register a specialized backend (e.g., `Transkun` for piano, `RMVPE` for whistle/vocals, `ADTOF` for drums) in `tools/backends.py`.

## 4. Extraction Preflight Gate (`review_score.py --pre-engrave`)

Before launching MuseScore, run the fast Stage 2.5 preflight gate and inspect `extracted/score_view.txt` + `extracted/analysis.json`:

```bash
tools/.venv/bin/python tools/review_score.py transcriptions/<slug> --pre-engrave
```

- **Fix upstream blockers now** (does not burn polish passes): if preflight returns `REARRANGE` (`strum_shatter`), plan to build with `build_score.py --style strum` or re-extract with `--subdivision 8`. If it returns `BLOCK_REEXTRACT` (`partial_source_coverage`, `section_collapse`) or flags meter/tuning/key/take/pickup warnings, fix extraction flags and re-run `extract_notes.py` before engraving.
- **Sections:** confirm `section_suggestions` before running `build_score.py`.
