# Architecture Decision Records (ADRs)

---

## ADR-001: Reusable Ingest-Driven Harness Architecture

- **Status:** Accepted
- **Decision:** Structure the repo as a reusable transcription harness:
  - `ingest/` acts as an inbox for raw media files (`.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`).
  - `transcriptions/<slug>/` holds a self-contained bundle per piece (`manifest.json`, `intake.md`, `source/`, `audio/`, `extracted/`, `frames/`, `score/`, `renders/`, `inspect/`).
  - `tools/` holds reusable extraction, quantization, voicing, engraving, verification, and MCP-bridge scripts.
  - `mcp/` holds the cloned MuseScore MCP server.
- **Consequences:** Every future song dropped into `ingest/` follows the same repeatable, idempotent workflow.

---

## ADR-002: Live MuseScore 4 QML WebSocket MCP + Hybrid Template Seeding

- **Status:** Accepted
- **Decision:**
  - Clone **`lenborje/musescore-mcp`** into `mcp/musescore-mcp` and install its QML WebSocket plugin into MuseScore Studio 4's Plugins directory.
  - Use a **hybrid score workflow**:
    1. Seed structurally valid MusicXML via `tools/build_score.py` (custom string tuning, linked Standard + TAB staves, Capo playback transposition, time/key signatures, compound beaming, ties).
    2. Convert and verify via MuseScore CLI (`tools/render_verify.py`, always passing `-r 150` DPI so macOS doesn't emit `9924x14028` PNGs and checking output files directly because MuseScore 4.7.x on macOS can abort with Qt teardown `SIGABRT` after flushing outputs).
    3. Optionally open `.mscz` and refine live via **MuseScore MCP** (`ws://localhost:8765`). Once live GUI edits begin, `.mscz` becomes source of truth (`render_verify.py --input score/<slug>.mscz --export-xml` keeps `.musicxml` synced and prevents accidental overwrites by `build_score.py`).

---

## ADR-003: Guitar Notation & Capo Convention (and Treble-8vb Invariant)

- **Status:** Accepted
- **Decision:**
  - Default guitar output uses **Linked Standard Notation + TAB** (`guitar-linked-tab`).
  - For capoed pieces, notate **relative to the capo** (`fret 0` = open string at the capo) with `<transpose><diatonic>0</diatonic><chromatic>CAPO</chromatic></transpose>`.
  - **Treble-8vb + TAB Octave Invariant:** With `<clef-octave-change>-1</clef-octave-change>` on Staff 1 and un-capoed `<staff-tuning>` on Staff 2 (`D2 A2 D3 G3 A3 D4`), `<pitch>` MUST hold true un-capoed octaves (`octave`, not `octave + 1`) and `<transpose>` MUST NOT include `<octave-change>-1</octave-change>`. Violating this leaves MIDI sounding right while pushing TAB +12 frets too high. Enforced programmatically by `tools/verify_score.py`.

---

## ADR-004: Conditional Stem Separation, Polyphonic Extraction & Annotated Video Frames

- **Status:** Accepted
- **Decision:**
  - **Conditional Stems:** Skip Demucs on solo acoustic instruments (preserves plucks, harmonics, and resonance); run Demucs (`htdemucs`) only for multi-instrument mixes and wire generated stem paths directly into `manifest.json` for `extract_notes.py --stem <name>`.
  - **Note Extraction:** Basic Pitch (ONNX) clamped to instrument range + harmonic overtone suppression + CQT onset-energy confidence scoring + steady/rubato rhythm grid (1/8 or 1/16) + pickup/key/section estimation + **global Viterbi DP guitar fret solver**.
  - **Video Inspection:** `tools/extract_frames.py` produces 420px Pillow-annotated contact sheets with burned-in timestamps and supports `--measures` lookup.

---

## ADR-005: Ingest Inbox Lifecycle & Agent Packaging

- **Status:** Accepted
- **Decision:**
  - Move raw media out of `ingest/` into `transcriptions/<slug>/source/` via `tools/init_transcription.py`.
  - Keep `AGENTS.md` lean via progressive disclosure, delegating stage procedures to modular `.agents/skills/*/SKILL.md` files and encoding engraving/CLI invariants directly in code and tests.

---

## ADR-006: Canonical Typed `manifest.json` & Shared `music_theory.py`

- **Status:** Accepted
- **Decision:**
  - Persist bundle state, provenance (`user_intake` vs `audio_verified`/`video_verified`), artifact paths, and stage input hashes in `transcriptions/<slug>/manifest.json` (`tools/manifest.py`) alongside human-readable `intake.md`.
  - Centralize all tunings (named + arbitrary custom pitch specs), key signatures, Krumhansl-Schmuckler key estimation, and exact MusicXML duration decomposition (`split_duration_to_xml`) in `tools/music_theory.py`.
- **Consequences:** Eliminates manual CLI flag re-entry drift, prevents tuning table desync (e.g., `CGDGAD`), and eliminates corrupt MusicXML durations (`d=5`).

---

## ADR-007: Compact LLM-Ergonomic Score IR & Non-Destructive `patches.json`

- **Status:** Accepted
- **Decision:**
  - Generate a compact ~40-line `score_view.txt` (~800 tokens for 25 bars vs ~25,000 for raw `quantized_measures.json`) with low-confidence (`?`) and chroma-score annotations.
  - Store all surgical musical edits as declarative operations in `score/patches.json` via `tools/patch_score.py`, merged deterministically by `tools/build_score.py`.
- **Consequences:** Agents inspect the whole tune in one glance and make Git-diffable, repeatable bar edits that survive re-extraction.

---

## ADR-008: Closed-Loop Audio Roundtrip Verification & Multimodal Measure Inspector

- **Status:** Accepted
- **Decision:**
  - Render `_rendered.wav` alongside `.mscz`, PNGs, PDF, and MIDI in `tools/render_verify.py`.
  - Run `tools/verify_score.py` to validate MusicXML invariants, MIDI alignment, and **measure-by-measure CQT chroma/bass/onset similarity** between original audio and MuseScore-synthesized WAV.
  - Provide `tools/inspect_measures.py --flagged` to slice per-bar original/rendered/A-B WAV clips and 3-beat full-res video strips for targeted multimodal critique (ideally in a fresh-context Critic pass).
- **Consequences:** Breaks circular MIDI-to-MIDI verification by grounding refinement directly against the source recording.

---

## ADR-009: Multi-Layout Engraving & Golden Regression Eval Suite

- **Status:** Accepted
- **Decision:**
  - Support 5 MusicXML layouts (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `piano-grand-staff`, `lead-sheet`), 1/8 and 1/16 subdivisions, and cross-beat-group `<tie>` emission in `tools/build_score.py`.
  - Maintain a `pytest` unit + golden regression suite in `tests/` (anchored by `transcriptions/farewell-to-whalley-range/`) so heuristic changes never silently regress prior tunes.

---

## ADR-010: General-Purpose Multi-Instrument Architecture & Agent Extensibility

- **Status:** Accepted
- **Decision:**
  - Generalize the harness beyond guitar by introducing an `INSTRUMENT_PROFILES` registry and `DRUM_KIT_MAP` (`tools/music_theory.py`), pluggable extraction backends in `tools/backends.py` (`polyphonic` Basic Pitch + dual-band bass, `monophonic` pYIN F0 contour, `percussion` 3-band drum-kit classifier), 8 MusicXML layouts (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`), and instrument-aware verification (`verify_score.py` handles 3-band percussion and high-register wind CQT windows).
  - Add `.agents/skills/extend-harness/SKILL.md` and explicit guidance in `AGENTS.md` encouraging agents to research SOTA open-source tooling (e.g., Transkun, RMVPE, ADTOF, BS-RoFormer), benchmark objectively against `verify_score.py`, and graduate reusable capabilities into `tools/` + `tests/`.
- **Consequences:** Any instrument dropped into `ingest/` works cleanly out of the box, and every unfamiliar recording becomes an opportunity for the agent to expand the harness permanently.

---

## ADR-011: Bounded Score Weirdness Review Pass & Anti-Spiral Scoring Rubric

- **Status:** Accepted
- **Decision:**
  - Add `tools/review_score.py` as a post-verification audit pass that inspects the produced score (patched `quantized_measures.json`, MusicXML, `verification_report.json`, and `manifest.json`) for musical, rhythmic, playability, and structural anomalies ("weird things") that pass hard MusicXML legality checks yet degrade sheet-music quality (e.g., same-pitch re-trigger stutters, unforced string hops, fret position whiplash, semitone crunches, isolated octave blips, crowded chords, empty interior bars, ending stubs, and repeated-section beat shifts).
  - Score every review on a small, interpretable **5-dimension rubric (20 pts each = 100 pts total)**: Pitch & Tonal Sanity, Rhythmic & Duration Cleanliness, Playability & Instrument Idiom, Structural & Motif Consistency, and Audio-Score Fidelity.
  - Enforce **anti-spiral stop guardrails** in code and `manifest.json["review"]` (keyed idempotently by `score_hash`):
    1. Ship immediately once `total_score >= 85` with `0 high`-severity issues (or only `low` notes remain).
    2. Cap polish iterations at `max_passes = 2` refinement rounds after baseline review.
    3. Halt on diminishing returns whenever a polish pass gains `< +3.0` rubric points.
    4. Surface at most `top_k = 5` prioritized actions per pass, and always apply fixes via `patch_score.py try-patch` so audio fidelity remains monotonic.
- **Consequences:** Catches subtle transcription artifacts across all 8 layouts while making unbounded perfectionist polish loops structurally impossible.
