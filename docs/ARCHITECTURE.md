# Architecture

## Directory layout

```text
transcription-harness/
|-- th                              # Repo-root launcher: ./th <cmd> runs tools/cli.py in tools/.venv
|-- AGENTS.md                       # Lean universal agent router: the ./th loop and invariants
|-- CLAUDE.md                       # Native @AGENTS.md import for Claude Code
|-- .claude/skills -> ../.agents/skills  # Claude Code skill discovery symlink
|-- LICENSE                         # MIT license
|-- .agents/skills/
|   |-- transcribe/SKILL.md         # Master end-to-end orchestrator
|   |-- setup-harness/SKILL.md      # Fresh-clone bootstrap and doctor
|   |-- musical-intake/SKILL.md     # 1-round musical interview -> manifest.json + intake.md
|   |-- audio-video-extraction/SKILL.md
|   |-- musescore-engraving/SKILL.md
|   +-- extend-harness/SKILL.md     # Research and graduate specialized SOTA models
|-- .agents/workflows/transcribe.md # Antigravity /transcribe workflow
|-- evals/                          # Headless agent eval runner (run_agent_eval.sh) on synthetic fixtures
|-- docs/
|   |-- CONTEXT.md                  # Domain glossary and target environment
|   |-- DECISIONS.md                # Architecture Decision Records (ADRs 001-020)
|   +-- ARCHITECTURE.md             # This file
|-- ingest/                         # Drop raw video/audio files here
|-- mcp/
|   |-- mcp-config.example.json     # MCP client template (transcription-harness + musescore servers)
|   |-- mcp-config.json             # Local generated config (gitignored; written by setup.sh)
|   +-- musescore-mcp/              # Cloned lenborje/musescore-mcp repo (gitignored; cloned by setup.sh)
|-- tools/
|   |-- pyproject.toml              # uv-managed Python 3.11 env, optional SOTA extras, `th` script
|   |-- cli.py                      # Unified `th` CLI: status state machine, ship gate, skip, dispatch, run_log
|   |-- policy.py                   # Single source of thresholds, verdicts, stop gate, provenance, remediation
|   |-- th_mcp.py                   # `th serve`: FastMCP stdio server exposing the loop as typed tools
|   |-- agent_eval.py               # `th eval`: grade an agent's run (loops, honesty, note F1 vs. truth)
|   |-- synth_fixture.py            # Synthetic known-answer recordings + truth.json for e2e and evals
|   |-- manifest.py                 # Canonical manifest.json, atomic saves, SHA-256 stage hash, headless env
|   |-- verification_evidence.py    # SHA-256 evidence: build, render, preflight, review and audition freshness
|   |-- music_theory.py             # Instrument profiles, drum kit map, tunings, keys, chord/XML helpers
|   |-- backends.py                 # Pluggable extraction backends & specialist/ensemble routers
|   |-- score_ir.py                 # Compact Score View, diff_sections(), strum simplifier, patches engine
|   |-- rhythm_grammar.py           # Beat-level rhythm grammar classifier (straight/triplet/swing)
|   |-- piano_hands.py              # Viterbi DP piano left/right-hand grand-staff splitter
|   |-- fingering_model.py          # Optional open-fret-tab T5 neural fingering prior
|   |-- playback_events.py          # Exported MusicXML/MIDI playback event extractor
|   |-- init_transcription.py       # Moves/copies ingest/ media -> transcriptions/<slug>/ + manifest.json
|   |-- extract_audio.py            # ffmpeg WAV + instrument-routed stems (voice: BS-RoFormer; melody/chords: htdemucs_6s)
|   |-- extract_frames.py           # Video frame sampler + Pillow-annotated contact sheets
|   |-- extract_notes.py            # Auto tuning cal, backend router, neural/DP grid, Viterbi frets
|   |-- video_tracker.py            # Dense MediaPipe 3-point projective neck calibration & hand tracking
|   |-- position_check.py           # Blind video fretboard checkpoint plan/record/report
|   |-- patch_score.py              # CLI to view Score IR, diff sections, patch bars, monotonic try-patch
|   |-- auto_refine.py              # Automated batched residual self-healing via try-patch --per-bar
|   |-- build_score.py              # Multi-layout MusicXML builder (8 layouts, strum mode, harmonies)
|   |-- build_ensemble.py           # Multi-part conductor score merger (shared master grid)
|   |-- render_verify.py            # Cross-platform/headless MuseScore 4 CLI renderer + opening A/B
|   |-- opening_overlay.py          # Opening A/B PNG (onset envelopes + chroma vs. bar lines) for visual audition
|   |-- verify_score.py             # Closed-loop MusicXML + MIDI + DTW CQT / 3-band drum verifier
|   |-- review_score.py             # Pre-engrave gate, weirdness detector, 5-dim rubric, stop gate
|   |-- inspect_measures.py         # Multimodal bundler (original/rendered/A-B WAV + beat frames)
|   |-- benchmark.py                # Cross-bundle quality & regression benchmark (--save/--compare)
|   |-- mscore_mcp_bridge.py        # Direct WebSocket/MCP client bridge to MuseScore 4
|   +-- doctor.py                   # Environment, capability, and live WebSocket health check
|-- tests/                          # pytest unit, contract, and optional golden regression tests
+-- transcriptions/                 # Local per-piece bundles (gitignored)
    +-- <song-slug>/
        |-- manifest.json           # Canonical state: facts + provenance, evidence hashes, skipped_steps
        |-- intake.md               # Human-readable musical brief (with fact provenance)
        |-- run_log.jsonl           # Per-command timing and exit telemetry
        |-- source/                 # Source media file
        |-- audio/                  # Extracted 44.1kHz WAV (+ optional stems/)
        |-- extracted/              # Raw notes, MIDI, quantized_measures.json, score_view.txt, preflight.json
        |-- frames/                 # Sampled video frames, contact_sheet.jpg, neck_calibration.jpg
        |-- score/                  # patches.json, score_view.txt, .musicxml, .mscz
        |-- renders/                # 150-DPI PNGs, PDF, rendered MIDI/WAV, opening_ab.mp3/.png, reports
        |-- inspect/                # Targeted A/B WAV slices, beat strips, and blind position crops
        +-- archive/<timestamp>/    # Previous state when `th init --force` restarts a bundle
```

## Closed-loop pipeline

```mermaid
flowchart LR
    A["ingest/<media>"] --> B["1. th init -> manifest.json"]
    B --> C["2. th audio (WAV + conditional stems)"]
    B -. "If video" .-> G["th frames + th track-video / th positions"]
    C --> D["3. th extract -> score_view.txt"]
    D --> P["3.5 th review --pre-engrave"]
    G -. "--refret-only" .-> P
    P --> F["4. th build -> th render (.mscz/PNG/MIDI/WAV/AB)"]
    F --> H["5. th verify (DTW CQT / 3-band drum)"]
    H -- "Flagged bars" --> I["th inspect + th patch try-patch / th auto-refine"]
    I --> F
    H --> R["6. th review (rubric + stop gate + audition)"]
    R -- "Top fixes" --> I
    R --> S["7. th ship (programmatic delivery gate) / Live MCP"]
```

## Agent contract

`./th status <bundle> --json` is the only thing an agent needs to follow. It derives the stage from evidence on disk, not from what the agent says it did:

| Evidence | Written by | Makes stale |
| --- | --- | --- |
| `extracted/preflight.json` (`inputs` hash) | `th review --pre-engrave` | build, until preflight is re-run on the current extraction/facts |
| `manifest.build_evidence` | `th build` | render (a re-extract after the build forces a rebuild) |
| `manifest.render_evidence`, `full_render_inputs` | `th render` | verify; audio-only try-patch renders force a full render |
| `renders/verification_report.json` (`evidence`) | `th verify` | review |
| `renders/review_report.json` (`evidence`, `audition`) | `th review` | ship; an audition is bound to the current A/B and verification hashes |

Each status result carries `next_command` (runnable from the repo root), `next_command_needs_input`, `alternatives`, `needs_user` + `user_prompt`, `skippable` + `skip_command`, and `unconfirmed_facts`. Blocking verdicts map to concrete commands through `policy.REMEDIATION`, root cause first.

Intake facts carry provenance (`user_intake`, `default`, `unknown`, `audio_estimated`, `agent_override`). The preflight compares unconfirmed meter/tuning against audio evidence and blocks on a disagreement (`unconfirmed_meter_mismatch`, `ambiguous_meter`, `unconfirmed_tuning_mismatch`) instead of silently engraving a default.

`th serve` exposes the same contract over MCP. `th eval` grades a finished run from `run_log.jsonl`, the manifest and the reports.
