# transcription-harness

A local audio/video transcription setup for coding agents and [MuseScore Studio 4](https://musescore.org). Drop a recording into `ingest/`, answer a short intake prompt about the piece, and let your agent extract notes, build a MusicXML score, render it through MuseScore, compare the rendered audio back against the original recording, and patch bad bars until they match.

The project started after watching Google Cloud Tech's [Can Gemini transcribe a song?](https://www.youtube.com/watch?v=UnkUpqNv-10). Handing raw audio to an LLM usually produces plausible-looking wrong notes, so this repo puts deterministic signal-processing tools, a compact text score format, and a closed-loop audio verifier in front of the agent. When a recording needs something outside the built-in extractors, `.agents/skills/extend-harness/SKILL.md` tells the agent how to benchmark and wire in specialized open-source MIR models.

## Example

The clip below shows a closed-loop run on a public-domain DADGAD arrangement of Scarborough Fair (3/4). `verify_score.py` catches a wrong note on beat 2 of bar 3, `try-patch` rolls back a guess that lowers audio similarity, accepts the fix with hammer-on and pull-off markings, and renders Standard + TAB output through MuseScore 4.

<p align="center">
  <img src="docs/assets/closed-loop-demo.gif" alt="Closed-loop verification catching a flagged bar, rolling back a bad guess, and accepting the verified patch" width="760" />
</p>

<details>
<summary>Full rendered MuseScore 4 page (Standard + DADGAD TAB, 3/4)</summary>

<p align="center">
  <img src="docs/assets/sample-score-page1.png" alt="MuseScore 4 rendered output of Scarborough Fair in DADGAD tuning" width="760" />
</p>

</details>

Rather than reading thousands of lines of raw JSON, the agent works from a one-line-per-bar text view (`score_view.txt`) and tests bar edits with `patch_score.py try-patch`:

```text
# Score View | 3/4 | DADGAD | q=120.0 BPM | 1/8 grid | 16 bars
M01 @ 0.00s [A] | D2(6:0)/6+D3(4:0)/4+D4(1:0)/4 . | . . | D4(1:0)/2 .
M02 @ 1.50s     | A2(5:0)/6+A4(1:7)/2 . | A4(1:7)/2 . | A4(1:7)/2 .
M03 @ 3.00s     | C3(5:3)/6+E4(1:2)/2 . | F4(1:3)h* E4(1:2)p* | D4(1:0)/2 .
...
M16 @22.50s     | D2(6:0)/6+A2(5:0)/6+D3(4:0)/6+A3(2:0)/6+D4(1:0)/6 . | . . | . .
```

On every build, `verify_score.py` checks MusicXML legality (measure beat sums, duration types, treble-8vb/TAB octave rules, fret bounds, chord spans), rendered vs. extracted MIDI alignment, and DTW-aligned audio similarity (chroma, bass register, onsets, and 60-bin pitch-exact CQT residuals) against the original WAV.

## Setup and usage

Requires macOS or Linux with:

- MuseScore Studio 4 (tested on 4.7.5; set `MUSESCORE_BIN` if it is not on the default path)
- `ffmpeg` and `ffprobe` (`brew install ffmpeg` on macOS)
- `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- `git`

Clone the repo and run the setup script, health check, and test suite:

```bash
git clone https://github.com/wiktor-jurek/transcription-harness.git
cd transcription-harness
./tools/setup.sh
tools/.venv/bin/python tools/doctor.py
tools/.venv/bin/pytest
```

`./tools/setup.sh` clones [`lenborje/musescore-mcp`](https://github.com/lenborje/musescore-mcp) into `mcp/musescore-mcp/`, installs the `musescore-mcp` CLI and MuseScore 4 QML plugin, writes a local `mcp/mcp-config.json`, and creates `tools/.venv` on Python 3.11.

For multi-instrument mixes that need Demucs stem separation, install the optional `stems` extra:

```bash
cd tools && uv sync --python 3.11 --extra stems
```

Drop a `.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, or `.flac` file into `ingest/`, open this repository in your coding agent (Claude Code, T3 Code, Codex, Cursor), and prompt:

```text
I dropped a recording into ingest/. Walk me through the intake questions from AGENTS.md, then extract, transcribe, verify, and refine a MuseScore 4 score with me.
```

Each piece goes into a gitignored folder under `transcriptions/<slug>/` with the source media, WAV, extracted notes, `.musicxml`, `.mscz`, `.pdf`, PNG renders, and verification reports.

## Performance and limits

Solo acoustic or electric guitar, bass, ukulele, and monophonic instruments (tin whistle, flute, fiddle, voice) work well directly. Solo piano, steady drum grooves, and clean 2-4 piece band mixes (with `--stems`) usually need a round or two of patching. Dense classical piano, jazz drums with brushes or ghost notes, heavily ornamented winds, full orchestral mixes, triplets, and mid-song meter changes push past the built-in 1/8 and 1/16 single-part extractors; for those, `.agents/skills/extend-harness/SKILL.md` points the agent toward specialized models like `Transkun`, `RMVPE`, `ADTOF`, or `BS-RoFormer`.

On Apple Silicon, a one-minute clip takes roughly 20-45 seconds of local compute for WAV extraction, note extraction, MuseScore CLI rendering, and DTW verification (plus 30-60 seconds if Demucs runs). Because `score_view.txt` fits a 25-bar tune into ~800 tokens instead of ~25k for raw JSON, agent context stays light. `review_score.py` stops the polish loop once a score reaches 85/100 with no high-severity issues, after two polish passes, or if a pass gains fewer than 3 points, so runs normally finish in 1-3 patch rounds.

## Pipeline

```mermaid
flowchart TD
    A["1. Intake and media<br/>ingest/ -> manifest.json, WAV, optional stems and video frames"] --> B["2. Extract and quantize<br/>polyphonic / monophonic / percussion -> score_view.txt"]
    B --> C["3. Engrave and render<br/>MusicXML layouts -> MuseScore 4 (.mscz, PNG, PDF, MIDI, WAV)"]
    C --> D["4. Verify and review<br/>DTW CQT roundtrip and rubric stop gate"]
    D -- "Flagged bars<br/>(inspect A/B WAV + try-patch)" --> B
    D -- "Pass or stop gate reached" --> E["5. Output or live MCP edit<br/>Final score or interactive edit in MuseScore 4"]
```

1. Intake (`init_transcription.py`) probes the file with `ffprobe`, captures basic musical context, moves the recording into `transcriptions/<slug>/source/`, and writes `manifest.json` and `intake.md`.
2. Extraction (`extract_audio.py`, `extract_frames.py`, `extract_notes.py`, `backends.py`) pulls 44.1 kHz WAV (skipping Demucs on solo takes), generates timestamped video contact sheets, calibrates tuning, runs the matching extraction backend, and assigns guitar or bass frets with a Viterbi solver.
3. Engraving and rendering (`build_score.py`, `render_verify.py`) writes MusicXML across `guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, and `drum-kit` layouts, merges `patches.json`, and renders `.mscz`, 150-DPI PNGs, PDF, MIDI, and WAV via MuseScore 4 CLI.
4. Verification and review (`verify_score.py`, `inspect_measures.py`, `patch_score.py`, `review_score.py`) scores rendered audio against the source, slices A/B WAVs and beat frames for flagged bars, reverts any `try-patch` edit that hurts audio accuracy, and runs a bounded quality pass.
5. Live editing (`lenborje/musescore-mcp`) lets the agent edit the open `.mscz` score over WebSocket (`ws://localhost:8765`) and sync MusicXML back with `render_verify.py --input score/<slug>.mscz --export-xml`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DECISIONS.md](docs/DECISIONS.md) for the full layout and architecture notes.

## Live editing in MuseScore

Headless CLI rendering and verification work without opening MuseScore. To edit a score interactively over WebSocket (`ws://localhost:8765`):

1. Quit and reopen MuseScore Studio 4 after running `./tools/setup.sh` so it loads the QML plugin.
2. Open `Plugins > Manage plugins` and enable `MuseScore API Server`.
3. Open a score, then click `Plugins > MuseScore API Server`.
4. Confirm the connection with `tools/.venv/bin/python tools/doctor.py` and register `mcp/mcp-config.json` (see `mcp/mcp-config.example.json`, or run `claude mcp add musescore -- musescore-mcp`).

## Repo layout

| Path | Contents |
| --- | --- |
| `AGENTS.md` | Agent entrypoint, intake prompt, and pipeline invariants |
| `CLAUDE.md` | Pointer to `AGENTS.md` for Claude Code |
| `.agents/skills/` | Stage skills (`transcribe`, `setup-harness`, `musical-intake`, `audio-video-extraction`, `musescore-engraving`, `extend-harness`) |
| `ingest/` | Drop-box folder for incoming audio or video files |
| `tools/` | Theory, manifest, Score IR, pluggable backends, patch CLI, MusicXML builder, MuseScore CLI renderer, verifier, rubric reviewer, measure inspector, and MCP bridge |
| `tests/` | `pytest` unit suite and optional golden-bundle regression check (configured via `pytest.ini`) |
| `mcp/` | Example MCP client config; `./tools/setup.sh` clones `lenborje/musescore-mcp` here |
| `transcriptions/` | Local per-piece bundles (gitignored) |
| `docs/` | Architecture (`ARCHITECTURE.md`), ADRs (`DECISIONS.md`), glossary (`CONTEXT.md`), and demo assets (`assets/`) |

## License

MIT. See [LICENSE](./LICENSE).
