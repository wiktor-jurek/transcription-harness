# transcription-harness

A local audio/video transcription harness for coding agents and [MuseScore Studio 4](https://musescore.org). Drop a recording into `ingest/`, answer a short intake prompt about the piece, and let your agent extract notes, build a MusicXML score, render it through MuseScore, compare the rendered audio back against the original recording, and patch bad bars until they match.

The project started after watching Google Cloud Tech's [Can Gemini transcribe a song?](https://www.youtube.com/watch?v=UnkUpqNv-10). Handing raw audio to an LLM usually produces plausible-looking wrong notes, so this repo puts deterministic signal-processing tools, a compact text Score IR, and a closed-loop audio verifier in front of the agent. When a recording pushes past the built-in extractors, `.agents/skills/extend-harness/SKILL.md` guides the agent to benchmark and integrate specialized open-source MIR models.

---

## Example Output

Here is the closed-loop workflow in action on a public-domain fingerstyle guitar arrangement (**Scarborough Fair**, Traditional — 3/4 in DADGAD): `verify_score.py` flags a misdetected note on beat 2 of Bar 3, `try-patch` automatically rolls back a wrong guess that hurts audio similarity, accepts the verified fix with hammer-on/pull-off articulations, and renders a MuseScore 4 Standard + TAB score:

<p align="center">
  <img src="docs/assets/closed-loop-demo.gif" alt="Closed-loop verification catching a flagged bar, auto-rolling back a bad guess, and accepting the verified patch" width="760" />
</p>

<details>
<summary><strong>View full rendered MuseScore 4 output (Standard + DADGAD TAB, 3/4)</strong></summary>

<p align="center">
  <img src="docs/assets/sample-score-page1.png" alt="MuseScore 4 rendered output of Scarborough Fair (Traditional, Standard + DADGAD TAB, 3/4)" width="760" />
</p>

</details>

Instead of reading thousands of lines of raw JSON, the agent inspects a compact ~1-line-per-bar Score View (`score_view.txt`) and applies surgical edits via `patch_score.py try-patch`:

```text
# Score View | 3/4 | DADGAD | q=120.0 BPM | 1/8 grid | 16 bars
M01 @ 0.00s [A] | D2(6:0)/6+D3(4:0)/4+D4(1:0)/4 . | . . | D4(1:0)/2 .
M02 @ 1.50s     | A2(5:0)/6+A4(1:7)/2 . | A4(1:7)/2 . | A4(1:7)/2 .
M03 @ 3.00s     | C3(5:3)/6+E4(1:2)/2 . | F4(1:3)h* E4(1:2)p* | D4(1:0)/2 .
...
M16 @22.50s     | D2(6:0)/6+A2(5:0)/6+D3(4:0)/6+A3(2:0)/6+D4(1:0)/6 . | . . | . .
```

**What `verify_score.py` checks on every build:**

| Check | What it enforces |
| --- | --- |
| **MusicXML structural & TAB invariants** | Exact measure beat sums, valid note durations, treble-8vb/TAB octave rules, fret bounds, and chord span limits |
| **MIDI alignment** | Sounding pitch bounds, total duration ratio, and pitch-class cosine similarity vs. extracted MIDI |
| **DTW audio roundtrip vs. original WAV** | Per-bar chroma, bass-register, onset, and 60-bin pitch-exact CQT similarity with missing/extra pitch hypotheses |

---

## Quick Start

### Requirements

macOS or Linux with:

- **MuseScore Studio 4** (tested on 4.7.5; set `MUSESCORE_BIN` if not on the default path)
- **`ffmpeg` and `ffprobe`** (`brew install ffmpeg` on macOS)
- **`uv`** (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **`git`**

### Setup

```bash
git clone https://github.com/wiktor-jurek/transcription-harness.git
cd transcription-harness
./tools/setup.sh
tools/.venv/bin/python tools/doctor.py
tools/.venv/bin/pytest
```

`./tools/setup.sh` clones [`lenborje/musescore-mcp`](https://github.com/lenborje/musescore-mcp) into `mcp/musescore-mcp/`, installs the `musescore-mcp` CLI and MuseScore 4 QML plugin, writes a local `mcp/mcp-config.json`, and creates `tools/.venv` on Python 3.11.

For multi-instrument mixes that need Demucs stem separation, also install the optional `stems` extra:

```bash
cd tools && uv sync --python 3.11 --extra stems
```

### Usage

Drop a `.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, or `.flac` file into `ingest/`, open this repo in your coding agent (Claude Code, T3 Code, Codex, Cursor), and prompt:

```text
I dropped a recording into ingest/. Walk me through the intake questions from AGENTS.md, then extract, transcribe, verify, and refine a MuseScore 4 score with me.
```

Each piece is written to its own gitignored bundle under `transcriptions/<slug>/` (source media, WAV, extracted notes, `.musicxml`, `.mscz`, `.pdf`, PNG pages, and verification reports).

---

## What to Expect

### Sweet spots vs. hard cases

| Strength | Recording type | Notes |
| --- | --- | --- |
| **Strong out of the box** | Solo acoustic/electric guitar, bass, ukulele, monophonic winds/strings/vocals (whistle, flute, fiddle, voice) | Custom tunings, capo transposition, Viterbi fretting, automatic A4=440Hz calibration, and phrase-local tempo drift tracking. |
| **Good with minor patching** | Solo piano, steady rock/pop drum grooves, clean 2–4 piece band mixes (with `--stems`) | `review_score.py` catches re-trigger stutters, octave blips, and hand-span issues; Demucs isolates stems cleanly on well-separated mixes. |
| **Needs extension or manual MCP polish** | Dense classical piano, jazz drums with ghost notes/brushes, fast ornamented traditional winds, heavy orchestral mixes, triplets/rubato meter changes | Built-in quantization currently targets `1/8` and `1/16` grids and single-part scores. For demanding instruments, `.agents/skills/extend-harness/SKILL.md` guides the agent to plug in specialized models (e.g., `Transkun`, `RMVPE`, `ADTOF`, `BS-RoFormer`). |

### Runtime & token budget

- **Local compute (Apple Silicon, ~1-minute clip):** ~20–45 seconds for audio extraction, Basic Pitch/pYIN note extraction, MuseScore 4 CLI rendering (`.mscz` + PNG + PDF + MIDI + WAV), and DTW CQT verification. Add ~30–60 seconds if Demucs `--stems` runs on a multi-instrument mix.
- **Agent turns & anti-spiral guardrail:** `score_view.txt` compresses a 25-bar tune to ~800 tokens (vs. ~25k for raw JSON), keeping context small. `review_score.py` enforces a hard stop gate — shipping once the 5-dimension rubric hits **≥ 85/100** with zero high-severity issues, capping polish at **2 refinement passes** (max 5 actions per pass), and halting if a pass gains **< +3 points**. Expect ~1–3 verification/patch rounds end-to-end.

---

## How It Works

```mermaid
flowchart TD
    A["1. Intake & Media<br/>ingest/ -> manifest.json, WAV, optional stems & video frames"] --> B["2. Extract & Quantize<br/>polyphonic / monophonic / percussion -> compact Score IR"]
    B --> C["3. Engrave & Render<br/>8 MusicXML layouts -> MuseScore 4 (.mscz, PNG, PDF, MIDI, WAV)"]
    C --> D["4. Verify & Review<br/>DTW CQT roundtrip + 100-pt rubric (anti-spiral stop gate)"]
    D -- "Flagged bars / top fixes<br/>(inspect A/B WAV + try-patch)" --> B
    D -- "Pass / Stop gate reached" --> E["5. Done (or Optional Live Edit)<br/>Deliver score or refine live via MuseScore MCP"]
```

1. **Intake (`init_transcription.py`):** Probes media with `ffprobe`, runs one short musical Q&A, moves the file into `transcriptions/<slug>/source/`, and persists `manifest.json` + `intake.md`.
2. **Extract (`extract_audio.py`, `extract_frames.py`, `extract_notes.py`, `backends.py`):** Extracts 44.1 kHz WAV (skipping Demucs on solo takes), samples annotated video contact sheets, calibrates tuning, runs a pluggable extraction backend, and solves guitar/bass fingerings via Viterbi DP.
3. **Engrave & Render (`build_score.py`, `render_verify.py`):** Emits MusicXML 4.0 across 8 layouts (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`) with articulations and non-destructive `patches.json`, then batch-renders `.mscz`, 150-DPI PNGs, PDF, MIDI, and WAV via MuseScore 4 CLI.
4. **Verify & Polish (`verify_score.py`, `inspect_measures.py`, `patch_score.py`, `review_score.py`):** Compares rendered audio against the source via DTW CQT (or 3-band percussion), slices A/B WAVs and beat frames for flagged bars, applies monotonic `try-patch` edits (auto-reverted on regression), and runs a bounded 5-dimension weirdness rubric.
5. **Optional Live GUI Editing (`lenborje/musescore-mcp`):** Refines `.mscz` directly inside MuseScore Studio 4 over WebSocket (`ws://localhost:8765`) and syncs MusicXML back with `render_verify.py --input score/<slug>.mscz --export-xml`.

For the complete file-by-file breakdown and Architecture Decision Records, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

---

## Live Editing in MuseScore

Headless CLI rendering and verification work without opening MuseScore. To edit a score interactively over WebSocket (`ws://localhost:8765`):

1. Quit and reopen MuseScore Studio 4 after running `./tools/setup.sh` so it loads the QML plugin.
2. Open `Plugins > Manage plugins` and enable `MuseScore API Server`.
3. Open a score, then click `Plugins > MuseScore API Server`.
4. Confirm the connection with `tools/.venv/bin/python tools/doctor.py` and register `mcp/mcp-config.json` (see `mcp/mcp-config.example.json`, or run `claude mcp add musescore -- musescore-mcp`).

---

## Repo Layout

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
| `docs/` | Architecture (`ARCHITECTURE.md`), ADRs (`DECISIONS.md`), glossary (`CONTEXT.md`), and README assets (`assets/`) |

## License

MIT. See [LICENSE](./LICENSE).
