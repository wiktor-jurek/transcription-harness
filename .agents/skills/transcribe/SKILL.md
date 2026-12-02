---
name: transcribe
description: Master end-to-end music transcription workflow for any instrument from raw video/audio in ingest/ to a verified MuseScore 4 score, orchestrating setup-harness, musical-intake, audio-video-extraction, musescore-engraving, and extend-harness.
---

# Transcribe Skill (End-to-End Orchestrator)

Use this skill whenever a user drops a media file into `ingest/` or asks to transcribe **any instrument or ensemble** into MuseScore Studio 4.

This workflow composes five specialized skills under `.agents/skills/`:
1. [`setup-harness`](../setup-harness/SKILL.md) - First-run environment & MuseScore MCP check
2. [`musical-intake`](../musical-intake/SKILL.md) - Interactive musical Q&A + `manifest.json` / `intake.md`
3. [`audio-video-extraction`](../audio-video-extraction/SKILL.md) - Conditional stems, annotated frames, pluggable extraction backends (`polyphonic`, `monophonic`, `percussion`) + compact Score IR
4. [`musescore-engraving`](../musescore-engraving/SKILL.md) - Multi-layout MusicXML, non-destructive patches + monotonic `try-patch`, closed-loop audio/MIDI/XML verification, and live MCP refinement
5. [`extend-harness`](../extend-harness/SKILL.md) - Research specialized SOTA tooling and expand the harness cleanly whenever the piece calls for it

## Stage 0 - Preflight Check

Check if `tools/.venv/bin/python` exists:
- If missing, follow `.agents/skills/setup-harness/SKILL.md` (`./tools/setup.sh` + `tools/.venv/bin/python tools/doctor.py`).
- Check `ingest/` for incoming media. If empty, use the first-contact prompt from `AGENTS.md`.

## Stage 1 - Musical Intake Q&A (`musical-intake`)

1. Probe the media in `ingest/` with `ffprobe` (and if video is present, grab 4–6 quick preview frames so you already see the instrument, capo fret, and playing style before asking).
2. Run 1 short intake round with the user (title, composer, instrument(s) & solo vs. mix, meter/feel, key if pitched, layout, tuning/capo if plucked strings).
3. Run `tools/init_transcription.py` with the confirmed flags to move media into `transcriptions/<slug>/source/` and generate `manifest.json` + `intake.md` (automatically selecting instrument profile, backend, and layout).
4. Check `tools/doctor.py --json` capabilities so if an installed specialist fits the piece (e.g. `roformer` for vocal+guitar mixes, `transkun` for solo piano, `adtof` for drums), you pick it up front; otherwise run the fast built-in baseline first and invoke [`extend-harness`](../extend-harness/SKILL.md) if preflight or verification fidelity is weak.

## Stage 2 - Audio, Video & Note Extraction (`audio-video-extraction`)

1. Run `tools/extract_audio.py transcriptions/<slug>` (reads `mix_type` from `manifest.json`; skips separation for `solo`; use `--separator roformer` for vocal+guitar mixes or `--model htdemucs_6s` for full-band mixes with guitar/piano).
2. If video is present, run `tools/extract_frames.py transcriptions/<slug> --interval 3.0 --contact-sheet` and visually verify technique, hand position, capo fret, and neck bounding box.
3. Run `tools/extract_notes.py transcriptions/<slug>` (auto-selects backend, pitch range, tuning calibration, neural/DP grid, and Viterbi fretting when applicable).
4. **Stage 2.5 - Extraction Preflight Gate (before MuseScore):** Run:
   ```bash
   tools/.venv/bin/python tools/review_score.py transcriptions/<slug> --pre-engrave
   ```
   Inspect `extracted/score_view.txt` and `extracted/analysis.json`. Fix upstream blockers *now* (does not consume polish passes): meter/tuning/key mismatches, multi-take pause gaps, pickup offset, `partial_source_coverage`, `section_collapse`, or `strum_shatter` (plan `--style strum` or `--subdivision 8`). Update `manifest.json` + `intake.md` with verified truth.
5. **Stage 2.6 - Video Fretboard Position Check (fretted layouts with video; before engraving & patching):** pitch alone can't tell which string a note is on, so lock hand positions *before* building or patching:
   - **Preferred (Dense MediaPipe 3-point projective tracking):** From `frames/contact_sheet.jpg` (or a single preview frame), read **3 collinear pixel points** along the neck centerline: `nut`, a mid-neck anchor (`capo` or `5th`/`7th` fret dot), and `12th fret`:
     ```bash
     tools/.venv/bin/python tools/video_tracker.py transcriptions/<slug> \
       --nut-xy x0,y0 --anchor-xy x1,y1 --anchor-fret F --ref-xy x2,y2 --ref-fret 12
     ```
     **Always inspect `frames/neck_calibration.jpg` first** to verify that the drawn fret ticks sit directly on the real fret wires (cancelling neck tilt and wide-angle lens foreshortening). Once aligned, re-run with `--write-observations --force` (persists 3-point calibration to `manifest.json`) and run `tools/extract_notes.py transcriptions/<slug> --refret-only` (`<1s`).
   - **Manual checkpoint fallback / spot-check:** When hand occlusion or camera motion prevents clean tracking, run `tools/position_check.py transcriptions/<slug> plan`, read `inspect/positions/contact_sheet.jpg` blind without looking at `tab_claim`, record via `record --id CPxx --index-fret N --confidence high|medium|low`, check `report`, and re-run `extract_notes.py --refret-only`.

## Stage 3 - Build, Verify & Closed-Loop Refine (`musescore-engraving`)

1. Build MusicXML via `tools/build_score.py transcriptions/<slug>` (pass `--style strum` for strummy rhythm-guitar songs).
2. Render `.mscz`, 150-DPI PNGs, PDF, MIDI, WAV, and `renders/<slug>_opening_ab.mp3` via `tools/render_verify.py transcriptions/<slug>`.
3. **Early Opening A/B Audition + Closed-Loop Verification:**
   - Audition `renders/<slug>_opening_ab.mp3` right away to catch meter, tempo, capo, or start-offset issues before spending time patching.
   - Run the deterministic closed-loop verifier (caches source WAV CQT automatically):
     ```bash
     tools/.venv/bin/python tools/verify_score.py transcriptions/<slug>
     ```
4. If bars are flagged (or `diff-sections` / residuals highlight missing/extra notes):
   - Run `tools/inspect_measures.py transcriptions/<slug> --flagged` for A/B audio slices, beat frames, and pitch-exact residual proposals.
   - Apply surgical edits via `tools/patch_score.py transcriptions/<slug> try-patch --patch '...'` (uses fast `--audio-only` rendering by default; pass `--per-bar` for multi-bar batches to keep passing bars and drop only regressing ones in one pass).
   - After an accepted batch of `try-patch` edits, run a full `tools/render_verify.py transcriptions/<slug>` to refresh PNGs, PDF, and `opening_ab.mp3`.
   - If built-in extraction fundamentally struggles with the instrument, pivot to [`extend-harness`](../extend-harness/SKILL.md) to research and add a stronger backend.
5. **Bounded Weirdness & Quality Rubric Pass:** Run:
   ```bash
   tools/.venv/bin/python tools/review_score.py transcriptions/<slug>
   ```
   - Inspect `renders/score_review.json` (5 dimensions × 20 pts = 100 pts) and its `top_actions` (max 5 anomalies).
   - **Follow `stop_gate.should_stop` strictly to prevent recursive spirals:**
     - If `verdict` is `rearrange` or `block_reextract`, **do NOT ship** — fix upstream extraction or rebuild with `--style strum`.
     - Stop immediately if score `>= 85` with `0 high` findings, or `2/2` polish passes are used, or the last pass gained `< +3.0` pts.
     - Otherwise fix up to 3–5 top `high`/`medium` items via `patch_score.py try-patch --per-bar` (skipping any edit rolled back for hurting audio fidelity), refresh full render, and re-run `review_score.py`.
6. **Fresh-context Critic Review:** Run an independent verification pass inspecting `manifest.json`, `renders/verification_report.json`, `renders/score_review.json`, `renders/<slug>_opening_ab.mp3` (record with `review_score.py <bundle> --auditioned`), every `renders/<slug>-*.png` page, and any `inspect/` frames before delivering.

## Stage 4 - Present & Refine Live via MuseScore MCP

1. Embed rendered PNG pages directly and link `.mscz`, `.pdf`, `verification_report.json`, `score_review.json`, and the bundle folder.
2. Summarize verified musical facts (instrument/backend used, key, tempo, structure, verification metrics, rubric score, patches applied, and any harness extensions added).
3. Offer live bar-by-bar refinement via `lenborje/musescore-mcp`. Once live GUI edits begin, treat `.mscz` as source of truth and use `render_verify.py --input score/<slug>.mscz --export-xml` to verify and sync XML.
