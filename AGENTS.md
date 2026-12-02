# MuseScore transcription harness - agent guide

This repo is a **general-purpose, extensible music transcription harness** that turns recordings of **any instrument** (guitar, tin whistle, flute, fiddle, piano, voice, bass, drum kit, brass/winds, or full band mixes) dropped into `ingest/` into verified MuseScore Studio 4 scores (`.mscz`, `.musicxml`, `.pdf`, PNG renders, MIDI/WAV), with optional live editing via `lenborje/musescore-mcp`.

## Core Philosophy: Toolkit, Not a Cage

You have a full suite of built-in deterministic tools (`polyphonic` Basic Pitch + dual-band bass, `monophonic` pYIN F0 tracking, `percussion` multi-band drum-kit classifier, 8 MusicXML layouts, closed-loop DTW CQT verification, and monotonic `try-patch` refinement). **Treat these as your starting toolkit — not a hard limit.**

- **Pick the right tool for the instrument:** Never force guitar TAB or polyphonic Basic Pitch onto a tin whistle, drum kit, or solo vocal when a monophonic or percussion backend fits better.
- **Research & ideate proactively:** If a recording's instrument, ornaments, polyrhythms, or mix pushes past what the built-in tools handle cleanly (e.g., dense classical piano -> `Transkun`/Kong; ultra-fast whistle ornaments or vocals -> `RMVPE`/`CREPE`; jazz drums -> `ADTOF`/`madmom`; tough mixes -> `BS-RoFormer`/`htdemucs_6s`), **go research better open-source tooling, benchmark it against `verify_score.py`, and expand the harness cleanly** (see [`.agents/skills/extend-harness/SKILL.md`](.agents/skills/extend-harness/SKILL.md)).
- **Graduate improvements:** Put reusable backends, instrument profiles, layouts, or verifier metrics into `tools/` + `tests/` + `docs/DECISIONS.md` rather than one-off throwaway scripts.

## First-contact entrypoint

When a user opens this repo and asks to set up or transcribe a piece, run these three checks before heavy work:

1. **Environment readiness:** Verify `tools/.venv/bin/python` and `~/Documents/MuseScore4/Plugins/musescore-mcp-plugin.qml` exist. If either is missing, follow [`.agents/skills/setup-harness/SKILL.md`](.agents/skills/setup-harness/SKILL.md) (`./tools/setup.sh` and `tools/.venv/bin/python tools/doctor.py`).
2. **Probe `ingest/`:** Check `ingest/` for media files (ignoring `README.md` and dotfiles). If a file is present, run `ffprobe` immediately so you know duration, audio streams, and video resolution. If empty, ask the user to drop a file in or provide a path.
3. **One short intake round:** Share what you saw from the environment and file probe, then ask for whatever the user already knows (rough guesses are fine):

```text
Tell me whatever you already know about the track:
- Media file: (confirm file in ingest/, or share a path)
- Song and composer/artist: (if known)
- Instrument(s) and mix: e.g. solo guitar, tin whistle, piano, drum kit, vocals, fiddle, or a full band mix? (decides stem separation, backend, and staff layout)
- Meter and feel: e.g. 4/4, 3/4, 6/8, 9/8, steady groove vs. rubato, swing/straight
- Key (if known; N/A for percussion): we will cross-check written vs. sounding pitch from the audio
- Notation preferences: e.g. standard lead sheet, piano grand staff, drum-kit staff, bass/guitar linked TAB (plus tuning & capo if plucked strings)
```

## Skills in `.agents/skills/`

Read the matching `SKILL.md` before running a stage (progressive disclosure: only load what the current stage needs).

| Skill | Path | Purpose |
| --- | --- | --- |
| `transcribe` | [`.agents/skills/transcribe/SKILL.md`](.agents/skills/transcribe/SKILL.md) | End-to-end orchestrator from `ingest/` to verified MuseScore 4 score. Start here. |
| `setup-harness` | [`.agents/skills/setup-harness/SKILL.md`](.agents/skills/setup-harness/SKILL.md) | Fresh-clone bootstrap, `lenborje/musescore-mcp` + QML plugin install, and `tools/doctor.py`. |
| `musical-intake` | [`.agents/skills/musical-intake/SKILL.md`](.agents/skills/musical-intake/SKILL.md) | Short intake Q&A; moves media out of `ingest/` and persists `manifest.json` + `intake.md`. |
| `audio-video-extraction` | [`.agents/skills/audio-video-extraction/SKILL.md`](.agents/skills/audio-video-extraction/SKILL.md) | WAV + conditional stems, annotated video frames, pluggable backends (`polyphonic`/`monophonic`/`percussion`), calibration, local DP grid. |
| `musescore-engraving` | [`.agents/skills/musescore-engraving/SKILL.md`](.agents/skills/musescore-engraving/SKILL.md) | Multi-layout MusicXML builder, non-destructive `patches.json` + monotonic `try-patch`, closed-loop verifier, measure inspector, live MCP. |
| `extend-harness` | [`.agents/skills/extend-harness/SKILL.md`](.agents/skills/extend-harness/SKILL.md) | Research specialized SOTA audio/MIR/engraving tools and graduate reusable extensions into `tools/` + `tests/`. |

## Core harness invariants

1. **`manifest.json` is the source of truth:** All tools read/write `transcriptions/<slug>/manifest.json` (and support `--json` structured output). Cross-check human assumptions against audio/video evidence and update `manifest.json` + `intake.md`.
2. **Skip Demucs on solo recordings:** Pass `--stems` only for multi-instrument mixes (or set `mix_type=mix`). `htdemucs` smears solo acoustic transients, breathy winds, and overtones.
3. **Edit via compact Score IR + `patches.json`, never raw 4,000-line JSON:** Inspect `extracted/score_view.txt` (`patch_score.py view` / `diff-sections`) and apply surgical overrides via `patch_score.py try-patch` (which auto-rolls back any edit that degrades verification accuracy).
4. **Closed-loop verification before handback:** Always run `tools/render_verify.py` (`.mscz`, 150-DPI PNGs, PDF, MIDI, WAV) followed by `tools/verify_score.py` (MusicXML invariants, MIDI alignment, and DTW 60-bin pitch-exact CQT residual or 3-band percussion roundtrip against original WAV). Use `tools/inspect_measures.py <bundle> --flagged` to pull A/B audio slices + beat frames + pitch residuals for flagged bars.
5. **Bounded Weirdness & Quality Rubric Pass (`review_score.py`):** After `verify_score.py`, run `tools/review_score.py <bundle>` to score the produced score on the 5-dimension rubric (Pitch Sanity, Rhythm Cleanliness, Playability & Idiom, Structural Consistency, Audio Fidelity — 20 pts each = 100 pts) and surface up to 5 concrete anomalies (re-trigger stutters, string hops, fret whiplash, semitone crunches, octave blips, crowded chords, section shifts, low onset alignment, DTW warp distortion). **Respect the anti-spiral stop gate:** stop patching when `stop_gate.should_stop == true` (`total_score >= 85` with `0 high` findings, `max_passes` of 2 polish passes reached, or `< +3.0` point gain on the last pass). If the verdict is `block_reextract` (`total_score < 72` or `>= 2 high` after polishing) or `rearrange`, **do NOT ship** — fix upstream extraction (take trimming, tempo/grid, key signature, or backend) instead of applying more band-aid patches. If `patch_score.py try-patch` rolls back a cleanup because it hurts audio fidelity, leave the note alone — audio truth wins over cosmetic neatness.
6. **Fresh-context Critic verification (Generator vs. Critic):** Before delivering a finished score, run a clean-context verification pass (subagent or fresh review) given only `manifest.json`, `renders/verification_report.json`, `renders/score_review.json`, rendered PNG pages, **`renders/<slug>_opening_ab.mp3`** (audition original vs. rendered opening directly to catch meter/tempo/capo/playback errors that numeric CQT can miss!), and any `inspect/` frames to catch visual/musical defects without confirmation bias. **Hard Critic BLOCK conditions:** `review_score < 75`, `stop_gate.verdict in ("rearrange", "block_reextract")`, `mean_onset_similarity < 0.50`, `dtw_vs_linear_gap > 0.14`, un-trimmed multi-take pause gaps, or un-auditioned audio.
7. **Video fretboard positions are evidence (fretted instruments with video):** run `tools/position_check.py` (plan → read the crops blind → record → report → `extract_notes.py --refret-only`) **before engraving and patching** (Stage 2.6, right after `review_score.py --pre-engrave`), so TAB strings and frets match where the player's hand actually is without wasting full renders or clobbering patches. `review_score.py` reports `position_check_pending` until this is done and `video_position_mismatch` for disagreements.
8. **Live MCP `.mscz` handoff boundary:** Seed MusicXML first (`build_score.py`), then refine interactively in MuseScore Studio 4 via `lenborje/musescore-mcp`. Once live GUI edits begin, `.mscz` becomes source of truth — run `render_verify.py --input score/<slug>.mscz --export-xml` to verify and sync XML back without overwriting GUI edits.

## Key paths

| Path | Purpose |
| --- | --- |
| `ingest/` | Inbox for incoming video/audio files |
| `transcriptions/<slug>/` | Per-piece bundle (`manifest.json`, `intake.md`, `source/`, `audio/`, `extracted/`, `frames/`, `score/`, `renders/`, `inspect/`) |
| `tools/music_theory.py` | Instrument profiles (`INSTRUMENT_PROFILES`), drum kit map (`DRUM_KIT_MAP`), tunings (named + custom), keys, KS estimator, exact duration splitting |
| `tools/backends.py` | Pluggable extraction backends (`polyphonic`, `monophonic`, `percussion`) — primary extension seam for new SOTA models |
| `tools/manifest.py` | Canonical `manifest.json` schema, stage hashing, cross-platform MuseScore discovery |
| `tools/score_ir.py` | Compact LLM-readable Score View, `diff_sections()`, and non-destructive `patches.json` engine |
| `tools/init_transcription.py` | Moves media from `ingest/` into `transcriptions/<slug>/source/` and writes `manifest.json` + `intake.md` |
| `tools/extract_audio.py` | `ffmpeg` WAV extraction (+ conditional Demucs `--stems` wired into `manifest.json`) |
| `tools/extract_frames.py` | Video frame sampler + Pillow-annotated contact sheets (`--measures` or `--interval`) |
| `tools/extract_notes.py` | Auto tuning calibration, backend router, dual-band bass, phrase-local DP grid, CQT confidence, Viterbi frets, key/section proposals |
| `tools/patch_score.py` | CLI to view Score IR, `diff-sections`, add/undo patches, and run monotonic `try-patch` trials |
| `tools/build_score.py` | Multi-layout MusicXML builder (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`) |
| `tools/build_ensemble.py` | Multi-part band conductor score assembler: merges multiple parts/bundles (shared master grid via `extract_notes.py --grid-from`) into one synchronized MusicXML + `.mscz` |
| `tools/render_verify.py` | Cross-platform MuseScore 4 CLI renderer (`.mscz`, PNGs, PDF, MIDI, WAV, `--export-xml`) |
| `tools/verify_score.py` | Instrument-aware closed-loop verifier (MusicXML + MIDI + DTW 60-bin pitch-exact CQT residuals / 3-band drum verification) |
| `tools/review_score.py` | Post-verification weirdness detector, 5-dimension quality rubric (0–100), and bounded anti-spiral stop gate |
| `tools/fingering_model.py` | Optional neural fingering prior (open-fret-tab T5, Fretting-Transformer style): anchored decoding gives per-note string/fret log-probs that the Viterbi fret optimizer uses as a soft cost |
| `tools/position_check.py` | Video fretboard position check: checkpoints (`plan`/`record`/`report`) or dense MediaPipe `auto` tracking feeding fret priors into Viterbi |
| `tools/video_tracker.py` | Dense MediaPipe dual-hand video tracker: auto 12-TET fretboard calibration, continuous fret trajectory, and picking-hand strum/fingerstyle detection |
| `tools/rhythm_grammar.py` | Beat-level rhythm grammar classifier (`straight_8`, `straight_16`, `triplet_8`, `swing_8`) and swing-ratio estimator |
| `tools/piano_hands.py` | Viterbi DP left-hand / right-hand piano grand-staff splitter optimizing hand span, register comfort, and smooth centroid continuity |
| `tools/auto_refine.py` | Automated residual self-healing: converts CQT pitch residuals & review findings into batched monotonic `try-patch --per-bar` trials |
| `tools/benchmark.py` | Cross-bundle quality & regression benchmark (`--save` / `--compare` / `--rerun`) across `transcriptions/` |
| `tools/inspect_measures.py` | Multimodal bar-level bundler (original/rendered/A-B WAV slices + beat frames + pitch residuals for flagged bars) |
| `tools/mscore_mcp_bridge.py` | Direct WebSocket client for MuseScore 4's API Server (`ws://localhost:8765`) |
| `tools/doctor.py` | Environment, plugin, and live WebSocket health check |
| `tests/` | `pytest` unit tests and golden regression eval suite (`tools/.venv/bin/pytest`) |
| `docs/` | `CONTEXT.md`, `DECISIONS.md` (ADRs), `ARCHITECTURE.md` |
