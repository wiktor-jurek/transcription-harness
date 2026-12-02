# Context and glossary

## Goal

Provide an agent-driven local music transcription workflow:

1. Drop a media file (video or audio) into `ingest/`.
2. Point an agent at `ingest/`.
3. The agent interviews the user to capture known musical context (title, instrumentation, key, meter, tuning/capo, arrangement style).
4. The agent runs local audio/video analysis tools (conditional stem separation, note/onset/tempo extraction, instrument-constrained voicing).
5. The agent builds and refines a MuseScore 4 score, verifies it against the original audio, and optionally edits it live via MuseScore MCP.

## Tested environment

- OS: macOS (Apple Silicon `arm64`) and Linux
- MuseScore: MuseScore Studio `4.7.5` (4.4.2+ supported; override binary path with `MUSESCORE_BIN`)
- CLI tools: `ffmpeg`, `ffprobe`, `uv`, `git` (Python 3.11 for `tools/.venv`, Python 3.12 for `musescore-mcp`)

## Glossary

| Term | Meaning |
| --- | --- |
| Ingest (`ingest/`) | Drop-box folder for raw user media (`.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, `.flac`) awaiting transcription. |
| Transcription bundle (`transcriptions/<slug>/`) | Local workspace for a single piece: source media, `manifest.json`, `intake.md`, extracted audio/MIDI/analysis data, generated MuseScore score(s), and verification renders. |
| Intake sheet (`intake.md`) | Human-readable musical brief paired with canonical `manifest.json` (title, composer, instrumentation, solo vs. mix, key, time signature, tuning/capo, desired notation layout, arrangement notes). |
| Extraction pipeline | Local deterministic/ML analysis scripts that turn raw media into 44.1 kHz WAV, optional separated stems, note or hit events, tempo/beat grid, and optional video reference frames. |
| MuseScore MCP | Local MCP server (`lenborje/musescore-mcp`) bridging AI agents to MuseScore Studio 4 via a QML WebSocket plugin. |
| `./th` | Repo-root launcher for the `th` CLI. `./th status` is the state machine agents follow; `./th ship` is the delivery gate. |
| Fact provenance | Where each intake fact came from: `user_intake` (confirmed), `default`, `unknown`, `audio_estimated` (unconfirmed), `agent_override` (explicit flag). Unconfirmed facts that contradict the audio block the preflight. |
| Preflight (`extracted/preflight.json`) | Pre-engrave review of the extraction. Its verdict and inputs hash gate the build. |
| Policy (`tools/policy.py`) | The only place thresholds, verdict sets, the stop gate and remediation commands are defined. |
| Opening A/B (`renders/<slug>_opening_ab.mp3` / `.png`) | First ~12 s of the original then the render (audio), and an onset/chroma overlay (image), used for the required audition. |
| Score IR (`score_view.txt` + `patches.json`) | Compact bar-by-bar text view of the transcription paired with declarative patch operations merged during MusicXML generation. |
