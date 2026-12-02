---
name: extend-harness
description: Use when the built-in tools are fundamentally not good enough for an instrument, genre or notation idiom (weak verification on clean audio, a specialist model exists, missing MusicXML features) and the harness itself should gain a backend, profile, layout or verifier - on a branch, gated by tests and a no-regression benchmark.
---

# Extend the Harness

The built-in backends (Basic Pitch, SwiftF0/pYIN, the percussion classifier) and 8 layouts are a starting toolkit. When a recording needs more, improve the harness permanently, but never mid-transcription just to make the current piece pass. A change tuned to one recording that quietly regresses the others is worse than no change.

## When it is worth it

- Verification stays weak on a clean recording after upstream fixes (`./th verify` pitch-exact or onset metrics low; A/B clips clearly wrong).
- A specialist clearly beats the generalist:
  - solo piano: `transkun`, ByteDance piano transcription
  - monophonic winds/strings/voice: `RMVPE`, `torchcrepe`
  - drums: `ADTOF`, madmom/Omnizart drum models, `htdemucs_ft` drum stem + clustering
  - mixes: `audio-separator` (BS-RoFormer, Mel-Band RoFormer), `htdemucs_6s`
  - multi-instrument: `MT3` / `YourMT3+`
- The notation needs MusicXML idioms `build_score.py` doesn't emit yet: grace notes, ornaments, slides/hammer-ons, lyrics, transposing parts, tuplets.

## Process

1. **Ask the user first** (it changes their toolchain), then **work on a branch or worktree**, never on top of an in-progress transcription.
2. **Baseline:** `./th benchmark --save transcriptions/_benchmark_baseline.json` (or reuse a recent one).
3. **Search before writing heuristics:** look for maintained open-source Python/ONNX/PyTorch tools that run on CPU / Apple Silicon.
4. **Prototype against metrics,** not impressions: `./th verify`, A/B clips from `./th inspect`, and the synthetic known-answer fixtures (`tools/synth_fixture.py` plus `./th eval --truth`).
5. **Graduate cleanly** (table below), with at least one deterministic test.
6. **Gate:** `tools/.venv/bin/pytest` passes, and `./th benchmark --rerun verify --compare transcriptions/_benchmark_baseline.json --fail-on-regression` exits 0. Record a short ADR in `docs/DECISIONS.md` with the measured before/after.

Heavy models go in **optional extras** in `tools/pyproject.toml` so the core install stays small. Pin model revisions (see `fingering_model.MODEL_REVISION`).

## Extension seams

| Extension | Where | Contract |
| --- | --- | --- |
| Instrument profile | `INSTRUMENT_PROFILES` in `tools/music_theory.py` | `display_name`, `abbr`, `sound`, `midi_program`, `default_backend`, `default_layout`, `midi_range`, `clef` |
| Extraction backend | `BACKENDS` in `tools/backends.py` + `VALID_BACKENDS` in `tools/manifest.py` | Return `(raw_notes, pretty_midi_obj, backend_stats)` in the canonical note schema |
| Layout / idiom | `tools/build_score.py` + `VALID_LAYOUTS` | Valid MusicXML 4.0 that passes `audit_musicxml` and `music21` parsing |
| Verifier metric | `tools/verify_score.py` | Structured JSON + per-measure scores (so `inspect` and `try-patch` work) |
| Delivery policy | `tools/policy.py` only | Thresholds, verdicts, remediation commands; never duplicated in docs |
| Known-answer fixture | `FIXTURES` in `tools/synth_fixture.py` | Melody + meter + key; used by the e2e test and `evals/` |
