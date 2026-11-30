# transcription-harness

A local audio/video transcription setup for coding agents and [MuseScore Studio 4](https://musescore.org). Drop a recording into `ingest/`, answer a few questions about the piece, and let your agent extract notes, build a MusicXML score, render it through MuseScore, compare the rendered audio back against the original recording, and patch bad bars until they match.

The project started after watching Google Cloud Tech's [Can Gemini transcribe a song?](https://www.youtube.com/watch?v=UnkUpqNv-10). Handing raw audio to an LLM usually produces plausible-looking wrong notes, so this repo puts deterministic signal-processing tools, a compact text representation of the score, and a closed-loop audio verifier in front of the agent. If a recording needs something outside the built-in extractors (dense classical piano, fast tin-whistle ornaments, jazz drums, or a busy band mix), `.agents/skills/extend-harness/SKILL.md` tells the agent how to pull in specialized open-source models and benchmark them against the verifier.

## Pipeline

```mermaid
flowchart LR
    A[ingest/ media] --> B[Intake -> manifest.json]
    B --> C[WAV, optional stems, video frames]
    C --> D[Backend: polyphonic / monophonic / percussion]
    D --> E[Score IR + patches.json]
    E --> F[MusicXML -> .mscz, PNG, PDF, MIDI, WAV]
    F --> G[verify_score.py]
    G -- flagged bars --> H[inspect_measures.py]
    H --> E
    G -. optional .-> I[Live MuseScore MCP]
```

1. Intake (`tools/init_transcription.py`). The agent probes the file in `ingest/` with `ffprobe`, asks for basic context (instrument, meter, key, tuning/capo, desired staff layout), moves the recording into `transcriptions/<slug>/source/`, and writes `manifest.json` and `intake.md`.
2. Audio and video extraction (`tools/extract_audio.py`, `tools/extract_frames.py`). Pulls 44.1 kHz WAV with `ffmpeg`. Demucs (`--stems`) runs only on multi-instrument mixes because stem separation smears solo acoustic transients. For video files, `extract_frames.py` generates timestamped contact sheets so the agent can check capo placement, hand position, or technique.
3. Note and hit extraction (`tools/extract_notes.py`, `tools/backends.py`). Calibrates tuning automatically, routes by instrument profile to `polyphonic` (Basic Pitch ONNX plus dual-band bass), `monophonic` (pYIN F0 tracking), or `percussion` (3-band drum-kit classifier), quantizes onto a steady or rubato `1/8` or `1/16` grid, scores note confidence with CQT onset energy, and solves guitar/bass fingerings with a global Viterbi pass.
4. Score IR and engraving (`tools/patch_score.py`, `tools/build_score.py`). Rather than making the agent read thousands of lines of raw JSON, `score_view.txt` summarizes the piece in a few dozen lines with low-confidence markers. Edits go into `score/patches.json` via `patch_score.py try-patch`, which automatically reverts any change that hurts verification scores. `build_score.py` emits MusicXML across 8 layouts (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`) with custom tunings and capo transposition.
5. Closed-loop verification (`tools/render_verify.py`, `tools/verify_score.py`, `tools/inspect_measures.py`). Renders `.mscz`, `.pdf`, 150-DPI PNG pages, `_rendered.mid`, and `_rendered.wav` via the MuseScore 4 CLI. `verify_score.py` checks MusicXML invariants (beat sums, clef/TAB octave rules, fret spans), MIDI alignment, and DTW CQT audio similarity (or 3-band drum roundtrip) against the original WAV. Flagged bars can be sliced into per-bar A/B WAV clips and beat-aligned video strips with `inspect_measures.py --flagged`, patched, and re-checked.
6. Live GUI refinement (`lenborje/musescore-mcp`). Once you open the `.mscz` file in MuseScore 4 with the API Server plugin running, the agent can edit the score live over WebSocket. Running `render_verify.py --input score/<slug>.mscz --export-xml` verifies GUI edits and syncs MusicXML back.

## Requirements

macOS or Linux with:

- MuseScore Studio 4 (tested on 4.7.5; set `MUSESCORE_BIN` if it is not on the default path)
- `ffmpeg` and `ffprobe` (`brew install ffmpeg` on macOS)
- `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- `git`

## Setup

Clone the repository and run the setup script, health check, and test suite:

```bash
git clone https://github.com/wiktor-jurek/transcription-harness.git
cd transcription-harness
./tools/setup.sh
tools/.venv/bin/python tools/doctor.py
tools/.venv/bin/pytest -v tests/
```

`./tools/setup.sh` clones `lenborje/musescore-mcp` into `mcp/musescore-mcp/`, installs the `musescore-mcp` CLI and MuseScore 4 QML plugin, writes a local `mcp/mcp-config.json`, and creates `tools/.venv` on Python 3.11.

For multi-instrument mixes that need Demucs stem separation, install the optional `stems` extra:

```bash
cd tools && uv sync --python 3.11 --extra stems
```

## Usage

Drop a `.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, or `.flac` file into `ingest/`, open this repository in your coding agent (Claude Code, T3 Code, Codex, Cursor), and prompt:

```text
I dropped a recording into ingest/. Walk me through the intake questions from AGENTS.md, then extract, transcribe, verify, and refine a MuseScore 4 score with me.
```

Generated bundles live under `transcriptions/<slug>/` and are gitignored by default so recordings and renders stay local.

## Live editing in MuseScore

Headless CLI rendering and verification work without opening MuseScore. To edit a score interactively over WebSocket (`ws://localhost:8765`):

1. Quit and reopen MuseScore Studio 4 after running `./tools/setup.sh` so it loads the QML plugin.
2. Open `Plugins > Manage plugins` and enable `MuseScore API Server`.
3. Open a score, then click `Plugins > MuseScore API Server`.
4. Confirm the connection with `tools/.venv/bin/python tools/doctor.py` and register the generated `mcp/mcp-config.json` (see `mcp/mcp-config.example.json`, or run `claude mcp add musescore -- musescore-mcp`).

## Repo layout

| Path | Contents |
| --- | --- |
| `AGENTS.md` | Agent entrypoint, intake prompt, and pipeline invariants |
| `CLAUDE.md` | Pointer to `AGENTS.md` for Claude Code |
| `.agents/skills/` | Stage skills (`transcribe`, `setup-harness`, `musical-intake`, `audio-video-extraction`, `musescore-engraving`, `extend-harness`) |
| `ingest/` | Drop-box folder for incoming audio or video files |
| `tools/` | Theory/manifest/IR modules, extraction backends, patch CLI, MusicXML builder, MuseScore CLI renderer, verifier, measure inspector, and MCP bridge |
| `tests/` | `pytest` unit tests and optional golden-bundle regression check |
| `mcp/` | Example MCP client config; `./tools/setup.sh` clones `lenborje/musescore-mcp` here |
| `transcriptions/` | Local per-piece bundles (gitignored) |
| `docs/` | Glossary (`CONTEXT.md`), architecture notes (`ARCHITECTURE.md`), and ADRs (`DECISIONS.md`) |

## License

MIT. See [LICENSE](./LICENSE).
