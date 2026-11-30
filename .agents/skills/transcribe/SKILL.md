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

---

## Stage 0 - Preflight Check

Check if `tools/.venv/bin/python` exists:
- If missing, follow `.agents/skills/setup-harness/SKILL.md` (`./tools/setup.sh` + `tools/.venv/bin/python tools/doctor.py`).
- Check `ingest/` for incoming media. If empty, use the first-contact prompt from `AGENTS.md`.

## Stage 1 - Musical Intake Q&A (`musical-intake`)

1. Probe the media in `ingest/` with `ffprobe`.
2. Run 1 short intake round with the user (title, composer, instrument(s) & solo vs. mix, meter/feel, key if pitched, layout, tuning/capo if plucked strings).
3. Run `tools/init_transcription.py` with the confirmed flags to move media into `transcriptions/<slug>/source/` and generate `manifest.json` + `intake.md` (automatically selecting instrument profile, backend, and layout).

## Stage 1.5 - Tooling & Research Check (`extend-harness`)

Before blindly running defaults on an unfamiliar instrument or demanding recording (e.g., heavily ornamented Irish tin whistle, jazz drum kit, classical piano, dense multi-instrument mix):
- Decide whether the built-in backends (`polyphonic`, `monophonic`, `percussion`) are the right fit OR whether researching and integrating a specialized open-source model/DSP tool will materially raise accuracy.
- If you add a new backend, profile, or engraving capability, wire it cleanly into `tools/` + `tests/` per [`extend-harness`](../extend-harness/SKILL.md).

## Stage 2 - Audio, Video & Note Extraction (`audio-video-extraction`)

1. Run `tools/extract_audio.py transcriptions/<slug>` (reads `mix_type` from `manifest.json`; runs Demucs automatically only for `mix`).
2. If video is present, run `tools/extract_frames.py transcriptions/<slug> --interval 3.0 --contact-sheet` and visually verify technique, hand position, or capo fret.
3. Run `tools/extract_notes.py transcriptions/<slug>` (auto-selects backend, pitch range, tuning calibration, phrase-local DP grid, and Viterbi fretting when applicable).
4. Inspect `extracted/score_view.txt` and `analysis.json` (key candidates, section suggestions, pickup/drift diagnostics). Update `manifest.json` + `intake.md` if verified truth differs from intake guesses.

## Stage 3 - Build, Verify & Closed-Loop Refine (`musescore-engraving`)

1. Build MusicXML via `tools/build_score.py transcriptions/<slug>`.
2. Render `.mscz`, 150-DPI PNGs, PDF, MIDI, and WAV via `tools/render_verify.py transcriptions/<slug>`.
3. Run the deterministic closed-loop verifier:
   ```bash
   tools/.venv/bin/python tools/verify_score.py transcriptions/<slug>
   ```
4. If bars are flagged (or `diff-sections` / residuals highlight missing/extra notes):
   - Run `tools/inspect_measures.py transcriptions/<slug> --flagged` for A/B audio slices, beat frames, and pitch-exact residual proposals.
   - Apply surgical edits via `tools/patch_score.py transcriptions/<slug> try-patch --patch '...'` so every patch is verified monotonically against the source audio.
   - If built-in extraction fundamentally struggles with the instrument, pivot to [`extend-harness`](../extend-harness/SKILL.md) to research and add a stronger backend.
5. **Bounded Weirdness & Quality Rubric Pass:** Run:
   ```bash
   tools/.venv/bin/python tools/review_score.py transcriptions/<slug>
   ```
   - Inspect `renders/score_review.json` (5 dimensions × 20 pts = 100 pts) and its `top_actions` (max 5 anomalies such as re-trigger stutters, string hops, fret whiplash, semitone crunches, octave blips, crowded chords, or section shifts).
   - **Follow `stop_gate.should_stop` strictly to prevent recursive spirals:**
     - Stop immediately if score `>= 85` with `0 high` findings, or `2/2` polish passes are used, or the last pass gained `< +3.0` pts.
     - Otherwise fix up to 3–5 top `high`/`medium` items via `patch_score.py try-patch` (skipping any edit rolled back for hurting audio fidelity) and re-run `review_score.py`.
6. **Fresh-context Critic Review:** Run an independent verification pass inspecting `renders/verification_report.json`, `renders/score_review.json`, every `renders/<slug>-*.png` page, and any `inspect/` frames before delivering.

## Stage 4 - Present & Refine Live via MuseScore MCP

1. Embed rendered PNG pages directly and link `.mscz`, `.pdf`, `verification_report.json`, `score_review.json`, and the bundle folder.
2. Summarize verified musical facts (instrument/backend used, key, tempo, structure, verification metrics, rubric score, patches applied, and any harness extensions added).
3. Offer live bar-by-bar refinement via `lenborje/musescore-mcp`. Once live GUI edits begin, treat `.mscz` as source of truth and use `render_verify.py --input score/<slug>.mscz --export-xml` to verify and sync XML.
