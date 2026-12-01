# Architecture

## Directory layout

```text
transcription-harness/
|-- AGENTS.md                       # Universal agent entrypoint and invariants
|-- CLAUDE.md                       # Claude Code pointer to AGENTS.md and skills
|-- LICENSE                         # MIT license
|-- .agents/skills/
|   |-- transcribe/SKILL.md         # Master end-to-end orchestrator
|   |-- setup-harness/SKILL.md      # Fresh-clone bootstrap and doctor
|   |-- musical-intake/SKILL.md     # 1-round musical interview -> manifest.json + intake.md
|   |-- audio-video-extraction/SKILL.md
|   |-- musescore-engraving/SKILL.md
|   +-- extend-harness/SKILL.md     # Research and graduate specialized SOTA models
|-- docs/
|   |-- CONTEXT.md                  # Domain glossary and target environment
|   |-- DECISIONS.md                # Architecture Decision Records (ADRs 001-010)
|   +-- ARCHITECTURE.md             # This file
|-- ingest/                         # Drop raw video/audio files here
|-- mcp/
|   |-- mcp-config.example.json     # Portable MCP client configuration template
|   |-- mcp-config.json             # Local generated config (gitignored; written by setup.sh)
|   +-- musescore-mcp/              # Cloned lenborje/musescore-mcp repo (gitignored; cloned by setup.sh)
|-- tools/
|   |-- pyproject.toml              # uv-managed Python 3.11 environment (+ dev/stems extras)
|   |-- music_theory.py             # Instrument profiles, drum kit map, tunings, keys, KS estimator, exact XML durations
|   |-- backends.py                 # Pluggable extraction backends (polyphonic, monophonic, percussion)
|   |-- manifest.py                 # Canonical manifest.json schema, stage hashing, MuseScore path discovery
|   |-- score_ir.py                 # Compact Score View, diff_sections(), and non-destructive patches.json engine
|   |-- init_transcription.py       # Moves ingest/ media -> transcriptions/<slug>/ + manifest.json
|   |-- extract_audio.py            # ffmpeg WAV + conditional Demucs stems wired into manifest.json
|   |-- extract_frames.py           # Video frame sampler + Pillow-annotated contact sheets
|   |-- extract_notes.py            # Auto tuning calibration, backend router, local DP grid, Viterbi frets
|   |-- patch_score.py              # CLI to view Score IR, diff sections, patch bars, and run monotonic try-patch
|   |-- build_score.py              # Multi-layout MusicXML builder (8 layouts, 8th/16th, cross-beat ties, patches)
|   |-- render_verify.py            # Cross-platform MuseScore 4 CLI renderer (.mscz, PNGs, PDF, MIDI, WAV, --export-xml)
|   |-- verify_score.py             # Closed-loop MusicXML + MIDI + DTW CQT / 3-band drum verifier
|   |-- review_score.py             # Weirdness detector, 5-dimension quality rubric (0-100), and anti-spiral stop gate
|   |-- inspect_measures.py         # Multimodal bundler (original/rendered/A-B WAV + beat frames for flagged bars)
|   |-- mscore_mcp_bridge.py        # Direct WebSocket/MCP client bridge to MuseScore 4
|   +-- doctor.py                   # Environment and live WebSocket health check
|-- tests/                          # pytest unit tests and optional golden regression check
+-- transcriptions/                 # Local per-piece bundles (gitignored)
    +-- <song-slug>/
        |-- manifest.json           # Canonical machine-readable state, provenance, and stage hashes
        |-- intake.md               # Human-readable musical brief
        |-- source/                 # Moved original media file
        |-- audio/                  # Extracted 44.1kHz WAV (+ optional stems/)
        |-- extracted/              # Raw notes, MIDI, quantized_measures.json, score_view.txt
        |-- frames/                 # Sampled video frames + annotated contact_sheet.jpg
        |-- score/                  # patches.json, score_view.txt, .musicxml, .mscz
        |-- renders/                # 150-DPI PNG pages, PDF, rendered MIDI/WAV, verification_report.json
        +-- inspect/                # Targeted A/B WAV slices and full-res beat strips for flagged measures
```

## Closed-loop pipeline

```mermaid
flowchart LR
    A["ingest/<media>"] --> B["1. Intake -> manifest.json"]
    B --> C["2. WAV + Conditional Demucs"]
    B -. "If video" .-> G["Annotated Video Contact Sheet"]
    C --> D["3. Backend (polyphonic / monophonic / percussion)"]
    G -.-> D
    D --> E["Compact Score View + patches.json"]
    E --> F["4. Multi-Layout MusicXML -> .mscz/PNG/MIDI/WAV"]
    F --> H["5. Closed-Loop verify_score.py"]
    H -- "Flagged bars" --> I["inspect_measures.py (A/B WAV + Beat Frames)"]
    I --> E
    H --> R["6. Bounded Rubric review_score.py (max 2 passes, stop >= 85 or < +3 pts)"]
    R -- "Top 3-5 fixes (try-patch)" --> E
    R -- "stop_gate = true + Critic Review" --> J["7. Optional Live MuseScore MCP (.mscz)"]
```
