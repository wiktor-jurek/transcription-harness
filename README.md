# transcription-harness

A local audio/video transcription setup for coding agents and [MuseScore Studio 4](https://musescore.org). Drop a recording into `ingest/`, answer a short intake prompt about the piece, and let your agent extract notes, build a MusicXML score, render it through MuseScore, compare the rendered audio back against the original recording, and patch bad bars until they match.

The project started after watching Google Cloud Tech's [Can Gemini transcribe a song?](https://www.youtube.com/watch?v=UnkUpqNv-10). Handing raw audio to an LLM usually produces plausible-looking wrong notes, so this repo puts deterministic signal-processing tools, a compact text score format, and a closed-loop audio verifier in front of the agent. When a recording needs something outside the built-in extractors, `.agents/skills/extend-harness/SKILL.md` tells the agent how to benchmark and wire in specialized open-source MIR models.

## Example

The example below comes straight from [the 4:26 mark](https://www.youtube.com/watch?v=UnkUpqNv-10&t=266s) of the Google Cloud Tech video that kicked off this project, where Gabe Weiss plays the traditional Galician waltz *La Basura* (3/4, G major) on mandolin. `review_score.py` spots a 1-slot beat shift between the `B` and `B'` sections, `try-patch` rolls back a wrong-note trial that hurts audio similarity (`0.849 -> 0.693`), accepts the verified alignment fix (`0.898 -> 0.913` pitch-exact CQT, `0.966` chroma, `98.5/100` rubric), and renders Standard + GDAE mandolin TAB through MuseScore 4.

<p align="center">
  <img src="docs/assets/closed-loop-demo.gif" alt="Closed-loop verification on La Basura catching a section shift, rolling back a bad trial, and accepting the verified patch" width="760" />
</p>

<details>
<summary>Full rendered MuseScore 4 page (La Basura, Mandolin Standard + GDAE TAB, 3/4)</summary>

<p align="center">
  <img src="docs/assets/sample-score-page1.png" alt="MuseScore 4 rendered output of La Basura for mandolin in GDAE tuning" width="760" />
</p>

</details>

Rather than reading thousands of lines of raw JSON, the agent works from a one-line-per-bar text view (`score_view.txt`) and tests bar edits with `patch_score.py try-patch`:

```text
# Score View | 3/4 | GDAE | q=242.91 BPM | 1/8 grid | 24 bars
M01 @ 0.03s [A]  | D5(2:5)/2* . | C5(2:3)/2* . | B4(2:2)/2* .
M02 @ 0.81s      | A4(2:0)/4* . | . . | A4(2:0)* B4(2:2)*
M03 @ 1.56s      | C5(2:3)/2* . | B4(2:2)/2* . | A4(2:0)/2* .
...
M09 @ 5.94s [B]  | D5(2:5)/2* . | B4(2:2)/2* . | C5(2:3)/2* .
M10 @ 6.68s      | D5(2:5)/4* . | . . | D5(2:5)/2* .
M11 @ 7.42s      | E5(1:0)/2* . | C5(2:3)/2* . | E5(1:0)/2* .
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
./tools/setup.sh          # add --full for beat-this, fingering model, RoFormer, transkun, MediaPipe
./th doctor
tools/.venv/bin/pytest
```

`./tools/setup.sh` checks out [`lenborje/musescore-mcp`](https://github.com/lenborje/musescore-mcp) at a pinned commit into `mcp/musescore-mcp/`, installs the `musescore-mcp` CLI and MuseScore 4 QML plugin, writes a local `mcp/mcp-config.json`, and creates `tools/.venv` on Python 3.11. To add a single extra later (for example Demucs stems), run `cd tools && uv sync --inexact --extra stems`.

Every step runs through the `./th` launcher at the repo root. You don't need to activate the venv, and each command is logged to the bundle's `run_log.jsonl`:

```bash
./th status                          # media waiting in ingest/ and every bundle's stage
./th status transcriptions/<slug>    # stage, blockers, and the exact next command
./th ship transcriptions/<slug>      # delivery gate
```

`./th status --json` is the state machine an agent follows. It returns a runnable `next_command`, `alternatives`, a `user_prompt` when only the user can decide (an ambiguous meter, a dropped take), a `skip_command` for optional steps, and the intake facts that are still unconfirmed. Thresholds and verdicts are defined once, in `tools/policy.py`.

Drop a `.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, or `.flac` file into `ingest/`, open this repository in your coding agent (Claude Code, T3 Code, Codex, Cursor), and prompt:

```text
I dropped a recording into ingest/. Walk me through the intake questions from AGENTS.md, then extract, transcribe, verify, and refine a MuseScore 4 score with me.
```

Each piece goes into a gitignored folder under `transcriptions/<slug>/` with the source media, WAV, extracted notes, `.musicxml`, `.mscz`, `.pdf`, PNG renders, and verification reports.

### MCP server

MCP clients can drive the same loop as typed tools (`workspace_status`, `bundle_status`, `init_bundle`, `run_stage`, `score_view`, `try_patch`, `view_image`, `record_audition`, `skip_step`, `ship`, `eval_run`):

```bash
claude mcp add transcription-harness -- "$PWD/th" serve
codex mcp add transcription-harness -- "$PWD/th" serve
```

Other clients can use the JSON in [`mcp/mcp-config.example.json`](mcp/mcp-config.example.json). Antigravity picks up `AGENTS.md`, `.agents/skills/` and the `/transcribe` workflow in `.agents/workflows/`.

### Evaluating agents

`tools/synth_fixture.py` renders known-answer recordings (a 3/4 waltz in G, a 4/4 march in D) with ground-truth notes. `./th eval transcriptions/<slug> --truth <truth.json>` grades a finished run on outcome, wasted loops, audition honesty, meter/key recovery and note F1. [`evals/run_agent_eval.sh`](evals/README.md) runs a headless agent (Claude Code, Codex, or a custom command) end to end on a fixture and grades it. `pytest -m e2e` runs the same fixture through `./th status` alone, with no agent.

## Performance and limits

Solo acoustic or electric guitar, bass, ukulele, and monophonic instruments (tin whistle, flute, fiddle, voice) work well directly. Solo piano, steady drum grooves, and clean 2-4 piece band mixes (with `--stems`) usually need a round or two of patching. Dense classical piano, jazz drums with brushes or ghost notes, heavily ornamented winds, full orchestral mixes, triplets, and mid-song meter changes push past the built-in 1/8 and 1/16 single-part extractors; for those, `.agents/skills/extend-harness/SKILL.md` points the agent toward specialized models like `Transkun`, `RMVPE`, `ADTOF`, or `BS-RoFormer`.

On Apple Silicon, a one-minute clip takes roughly 20-45 seconds of local compute for WAV extraction, note extraction, MuseScore CLI rendering, and DTW verification (plus 30-60 seconds if Demucs runs). Because `score_view.txt` fits a 25-bar tune into ~800 tokens instead of ~25k for raw JSON, agent context stays light. The stop gate in `tools/policy.py` ends polishing once a score is good enough, after a small pass budget, or when a pass stops gaining, so runs normally finish in 1-3 patch rounds.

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
4. Confirm the connection with `./th mcp ping` and register `mcp/mcp-config.json` (see `mcp/mcp-config.example.json`, or run `claude mcp add musescore -- musescore-mcp`).

## Repo layout

| Path | Contents |
| --- | --- |
| `th` | Launcher for the `th` CLI (state machine, stage dispatch, MCP server, evals) |
| `AGENTS.md` | Agent entrypoint: the `./th` loop and invariants |
| `CLAUDE.md` | Pointer to `AGENTS.md` for Claude Code |
| `.agents/skills/` | Stage skills (`transcribe`, `setup-harness`, `musical-intake`, `audio-video-extraction`, `musescore-engraving`, `extend-harness`) |
| `.agents/workflows/` | Antigravity `/transcribe` workflow |
| `evals/` | Headless agent eval runner on synthetic known-answer fixtures |
| `ingest/` | Drop-box folder for incoming audio or video files |
| `tools/` | Theory, manifest, Score IR, pluggable backends, patch CLI, MusicXML builder, MuseScore CLI renderer, verifier, rubric reviewer, measure inspector, and MCP bridge |
| `tests/` | `pytest` unit and contract suite, `-m e2e` synthetic end-to-end run, and optional golden-bundle regression check |
| `mcp/` | Example MCP client config; `./tools/setup.sh` checks out `lenborje/musescore-mcp` here |
| `transcriptions/` | Local per-piece bundles (gitignored) |
| `docs/` | Architecture (`ARCHITECTURE.md`), ADRs (`DECISIONS.md`), glossary (`CONTEXT.md`), and demo assets (`assets/`) |

## License

MIT. See [LICENSE](./LICENSE).
