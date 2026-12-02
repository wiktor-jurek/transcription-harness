# Architecture Decision Records (ADRs)

## ADR-001: Reusable Ingest-Driven Harness Architecture

- **Status:** Accepted
- **Decision:** Structure the repo as a reusable transcription harness:
  - `ingest/` acts as an inbox for raw media files (`.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`).
  - `transcriptions/<slug>/` holds a self-contained bundle per piece (`manifest.json`, `intake.md`, `source/`, `audio/`, `extracted/`, `frames/`, `score/`, `renders/`, `inspect/`).
  - `tools/` holds reusable extraction, quantization, voicing, engraving, verification, and MCP-bridge scripts.
  - `mcp/` holds the cloned MuseScore MCP server.
- **Consequences:** Every future song dropped into `ingest/` follows the same repeatable, idempotent workflow.

## ADR-002: Live MuseScore 4 QML WebSocket MCP + Hybrid Template Seeding

- **Status:** Accepted
- **Decision:**
  - Clone **`lenborje/musescore-mcp`** into `mcp/musescore-mcp` and install its QML WebSocket plugin into MuseScore Studio 4's Plugins directory.
  - Use a **hybrid score workflow**:
    1. Seed structurally valid MusicXML via `tools/build_score.py` (custom string tuning, linked Standard + TAB staves, Capo playback transposition, time/key signatures, compound beaming, ties).
    2. Convert and verify via MuseScore CLI (`tools/render_verify.py`, always passing `-r 150` DPI so macOS doesn't emit `9924x14028` PNGs and checking output files directly because MuseScore 4.7.x on macOS can abort with Qt teardown `SIGABRT` after flushing outputs).
    3. Optionally open `.mscz` and refine live via **MuseScore MCP** (`ws://localhost:8765`). Once live GUI edits begin, `.mscz` becomes source of truth (`render_verify.py --input score/<slug>.mscz --export-xml` keeps `.musicxml` synced and prevents accidental overwrites by `build_score.py`).

## ADR-003: Guitar Notation & Capo Convention (and Treble-8vb Invariant)

- **Status:** Accepted
- **Decision:**
  - Default guitar output uses **Linked Standard Notation + TAB** (`guitar-linked-tab`).
  - For capoed pieces, notate **relative to the capo** (`fret 0` = open string at the capo) with `<transpose><diatonic>0</diatonic><chromatic>CAPO</chromatic></transpose>`.
  - **Treble-8vb + TAB Octave Invariant:** With `<clef-octave-change>-1</clef-octave-change>` on Staff 1 and un-capoed `<staff-tuning>` on Staff 2 (`D2 A2 D3 G3 A3 D4`), `<pitch>` MUST hold true un-capoed octaves (`octave`, not `octave + 1`) and `<transpose>` MUST NOT include `<octave-change>-1</octave-change>`. Violating this leaves MIDI sounding right while pushing TAB +12 frets too high. Enforced programmatically by `tools/verify_score.py`.

## ADR-004: Conditional Stem Separation, Polyphonic Extraction & Annotated Video Frames

- **Status:** Accepted
- **Decision:**
  - **Conditional Stems:** Skip Demucs on solo acoustic instruments (preserves plucks, harmonics, and resonance); run Demucs (`htdemucs`) only for multi-instrument mixes and wire generated stem paths directly into `manifest.json` for `extract_notes.py --stem <name>`.
  - **Note Extraction:** Basic Pitch (ONNX) clamped to instrument range + harmonic overtone suppression + CQT onset-energy confidence scoring + steady/rubato rhythm grid (1/8 or 1/16) + pickup/key/section estimation + **global Viterbi DP guitar fret solver**.
  - **Video Inspection:** `tools/extract_frames.py` produces 420px Pillow-annotated contact sheets with burned-in timestamps and supports `--measures` lookup.

## ADR-005: Ingest Inbox Lifecycle & Agent Packaging

- **Status:** Accepted
- **Decision:**
  - Move raw media out of `ingest/` into `transcriptions/<slug>/source/` via `tools/init_transcription.py`.
  - Keep `AGENTS.md` lean via progressive disclosure, delegating stage procedures to modular `.agents/skills/*/SKILL.md` files and encoding engraving/CLI invariants directly in code and tests.

## ADR-006: Canonical Typed `manifest.json` & Shared `music_theory.py`

- **Status:** Accepted
- **Decision:**
  - Persist bundle state, provenance (`user_intake` vs `audio_verified`/`video_verified`), artifact paths, and stage input hashes in `transcriptions/<slug>/manifest.json` (`tools/manifest.py`) alongside human-readable `intake.md`.
  - Centralize all tunings (named + arbitrary custom pitch specs), key signatures, Krumhansl-Schmuckler key estimation, and exact MusicXML duration decomposition (`split_duration_to_xml`) in `tools/music_theory.py`.
- **Consequences:** Eliminates manual CLI flag re-entry drift, prevents tuning table desync (e.g., `CGDGAD`), and eliminates corrupt MusicXML durations (`d=5`).

## ADR-007: Compact LLM-Ergonomic Score IR & Non-Destructive `patches.json`

- **Status:** Accepted
- **Decision:**
  - Generate a compact ~40-line `score_view.txt` (~800 tokens for 25 bars vs ~25,000 for raw `quantized_measures.json`) with low-confidence (`?`) and chroma-score annotations.
  - Store all surgical musical edits as declarative operations in `score/patches.json` via `tools/patch_score.py`, merged deterministically by `tools/build_score.py`.
- **Consequences:** Agents inspect the whole tune in one glance and make Git-diffable, repeatable bar edits that survive re-extraction.

## ADR-008: Closed-Loop Audio Roundtrip Verification & Multimodal Measure Inspector

- **Status:** Accepted
- **Decision:**
  - Render `_rendered.wav` alongside `.mscz`, PNGs, PDF, and MIDI in `tools/render_verify.py`.
  - Run `tools/verify_score.py` to validate MusicXML invariants, MIDI alignment, and **measure-by-measure CQT chroma/bass/onset similarity** between original audio and MuseScore-synthesized WAV.
  - Provide `tools/inspect_measures.py --flagged` to slice per-bar original/rendered/A-B WAV clips and 3-beat full-res video strips for targeted multimodal critique (ideally in a fresh-context Critic pass).
- **Consequences:** Breaks circular MIDI-to-MIDI verification by grounding refinement directly against the source recording.

## ADR-009: Multi-Layout Engraving & Golden Regression Eval Suite

- **Status:** Accepted
- **Decision:**
  - Support 5 MusicXML layouts (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `piano-grand-staff`, `lead-sheet`), 1/8 and 1/16 subdivisions, and cross-beat-group `<tie>` emission in `tools/build_score.py`.
  - Maintain a `pytest` unit + golden regression suite in `tests/` (anchored by `transcriptions/farewell-to-whalley-range/`) so heuristic changes never silently regress prior tunes.

## ADR-010: General-Purpose Multi-Instrument Architecture & Agent Extensibility

- **Status:** Accepted
- **Decision:**
  - Generalize the harness beyond guitar by introducing an `INSTRUMENT_PROFILES` registry and `DRUM_KIT_MAP` (`tools/music_theory.py`), pluggable extraction backends in `tools/backends.py` (`polyphonic` Basic Pitch + dual-band bass, `monophonic` pYIN F0 contour, `percussion` 3-band drum-kit classifier), 8 MusicXML layouts (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`), and instrument-aware verification (`verify_score.py` handles 3-band percussion and high-register wind CQT windows).
  - Add `.agents/skills/extend-harness/SKILL.md` and explicit guidance in `AGENTS.md` encouraging agents to research SOTA open-source tooling (e.g., Transkun, RMVPE, ADTOF, BS-RoFormer), benchmark objectively against `verify_score.py`, and graduate reusable capabilities into `tools/` + `tests/`.
- **Consequences:** Any instrument dropped into `ingest/` works cleanly out of the box, and every unfamiliar recording becomes an opportunity for the agent to expand the harness permanently.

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

## ADR-012: Playable Rhythm-Guitar Strum Mode (`--style strum`), Chord Symbols & Sight-Reading Unplayability Gate

- **Status:** Accepted
- **Context:** On strummed acoustic singer-songwriter songs (e.g., *In My Arms Instead*), a 16th-note fingerstyle extraction splits single pick-sweeps across 2–3 adjacent 16th slots ("strum-shatter"), separates bass from upper chord tones into two competing voices (causing dual-voice 16th-rest soup on both standard and TAB staves), and omits chord symbols — producing scores that pass audio similarity yet are practically unplayable to sight-read.
- **Decision:**
  - Add a first-class guitar arrangement `style` (`auto` | `fingerstyle` | `strum`) in `manifest.json`, `init_transcription.py`, and `build_score.py`.
  - Add deterministic chord-symbol detection (`detect_chord_symbol`, `infer_measure_chords`) and idiomatic open-guitar voicings (`OPEN_GUITAR_SHAPES`) in `tools/music_theory.py`.
  - Add `simplify_strum_measures()` in `tools/score_ir.py` to coalesce 16th-note pick-sweep shatter onto a clean 1/8 strum grid (preserving 8th-note walking basslines), resolve micro-coalesced same-string hammer-on clashes without pushing notes to fret 7–9, suppress phantom single-note sustain re-triggers, and re-fret chords into open/low-position voicings (`frets 0..5`).
  - Update `tools/build_score.py` to engrave `--style strum` in a clean single voice with MusicXML 4.0 `<harmony>` chord symbols above the staff and beamed `<beam>` stems on TAB staves (eliminating floating TAB flags and Voice 2 rest collisions).
  - Upgrade `tools/review_score.py` with MusicXML sight-reading inspection (`_inspect_xml_readability`), high-severity `strum_shatter`, `unreadable_rhythm_clutter`, `missing_tab_fret`, and `sight_reading_unplayable` detectors, plus a `verdict: "rearrange"` (`BLOCK (UNPLAYABLE)`) stop gate so the critique loop refuses to ship an unplayable 16th-note mess and directs the agent to `--style strum`.
- **Consequences:** Strummy songs render cleanly on half as many pages with readable chord symbols, open-position TAB (`frets 0..5`), and intact walking basslines while preserving closed-loop audio fidelity; future messy extractions are automatically blocked by `review_score.py`.

## ADR-013: Meter/Tempo Guards, Auto `no_vocals` Stem, Mandatory Opening A/B Audition, Tenor Vocal Clef & Guitar Idioms

- **Status:** Accepted
- **Context:** Real-world multi-song validation (`C2621.MP4`) surfaced five systemic gaps: (1) forcing `4/4` onto a `3/4` waltz and picking double-time BPMs (`250 BPM` / `183 BPM`); (2) Demucs 4-stem splitting acoustic guitar basslines across `other.wav` + `bass.wav`; (3) numeric CQT passing even when slice start, meter, or chord-symbol playback sounded wrong to human ears; (4) male vocal transcriptions sitting 5 ledger lines below standard treble clef with pYIN scoop crunches; and (5) `diff_sections` false-positively comparing 4-bar halves on 8-bar forms when explicit `Intro`/`Verse`/`Chorus` labels had no repeated letters, plus missing harmonic/dead-note heads for modern acoustic guitar.
- **Decision:**
  - **Meter & tempo guards (`tools/extract_notes.py`):** Fold double-time simple-meter BPM picks (`> 168 BPM`) back to librosa's natural quarter pulse (`70..155 BPM`), and compute `estimate_meter_candidates()` (`3/4` vs `4/4` harmonic-change + bass-accent periodicity) with explicit diagnostic warnings when an alternate meter fits decisively better.
  - **First-class `no_vocals` stem (`tools/extract_audio.py`, `tools/extract_notes.py`):** Automatically synthesize and register `no_vocals.wav` (`other + bass + drums`) whenever Demucs runs, and auto-route `mix_type=mix` instruments to their matching stem (`no_vocals` for guitar/piano, `vocals` for voice, `drums` for kit, `bass` for bass).
  - **Automatic opening A/B audition (`tools/render_verify.py`, `AGENTS.md`, `musescore-engraving/SKILL.md`):** Auto-export `renders/<slug>_opening_ab.mp3` (first 12s original vs. rendered) on every render and require auditioning it during the Fresh-Context Critic gate.
  - **Vocal clef & scoop cleanup (`tools/build_score.py`, `tools/backends.py`):** Auto-emit tenor `treble-8vb` (`<clef-octave-change>-1</clef-octave-change>`) when a `voice` part's median pitch is `< C4`; trim edge glide frames and merge brief `<= 120ms` 1-semitone vocal pre-scoops into their target note.
  - **Smarter `diff_sections` & guitar idioms (`tools/score_ir.py`, `tools/build_score.py`):** Fall back from non-repeating user section labels (`Intro`/`Verse`/`Chorus`) to repeated `section_suggestions` (`A / A'`) before trying 4-bar halves; support `articulation="harmonic"` (diamond notehead + `<harmonic><natural/></harmonic>`) and `articulation="dead"|"ghost"` (`x` notehead).
- **Consequences:** Eliminates the main failure modes observed across solo, vocal+guitar mix, math-rock, and waltz acoustic recordings, while keeping the entire core toolchain lightweight and covered by deterministic unit tests (`tests/test_harness_upgrades.py`).

## ADR-014: Rubato-Aware Bar Grid (Harmonic Cycle + Neural Downbeats), Readability-First 16th Snapping & Critic Blind Spots

- **Status:** Accepted
- **Context:** A 34s solo fingerstyle recording (an 8-bar intro + chorus with a stumble/restart at ~20s) came out as 7 messy bars yet scored 95.5/SHIP. Root causes: (1) `recommend_best_take` treated a 1.5s quiet stretch as a take break and the run trimmed away 62% of the performance; (2) onset-IOI tempo fitting locked onto 123 BPM while the 4-bar chord cycle implied ~111 BPM; (3) the performance drifts (≈112 → 121 BPM after the restart) and the player stretches one bar per 4-bar cycle by a beat, so any fixed-phase grid put chord changes mid-bar; (4) nearest-slot 1/16 snapping turned slightly early/late 8ths and strum spread into dotted-8th/16th clutter; (5) the critic had no notion of source coverage or graded rhythm readability, and its "linear" DTW cross-check assumed constant tempo.
- **Decision:**
  - **Harmonic-cycle tempo guard:** `estimate_harmonic_cycle()` (chroma autocorrelation) + `reconcile_step_with_cycle()` snap the pulse so a strong chord cycle spans a power-of-two bar count.
  - **Neural beat + downbeat grid (optional `beat-this`, `uv pip install beat-this` / extra `beats`):** `track_beats_neural()` → `clean_beat_sequence()` → `downbeat_evidence()` (bass-register chord roots + neural downbeat votes) → `align_downbeats_dp()` (prefers regular bars, allows ±1-beat bars) → `regularize_bar_beats()` (absorbs performed extra beats as rubato so notation stays in the written meter). Used as `grid_mode="neural_beat_downbeat"` when its onset residual is not clearly worse; `--no-neural-beats` disables it.
  - **Take detection needs a pulse break:** a quiet gap the beat tracker plays straight through is a rest, not a take boundary.
  - **Readability-first snapping:** `snap_prefer_eighth()` keeps an off-8th 16th slot only when the onset is within `--sixteenth-snap-tol` (default 0.30) of it, and never merges two distinct attacks a melodic step apart.
  - **Chord-shape slides:** `detect_parallel_slides()` tags a chord re-appearing 1–2 frets away on the same strings as a slide (drawn in TAB) and marks the approach tones so the critic doesn't treat them as wrong notes.
  - **Critic:** `partial_source_coverage` (high when < 50% of the source is transcribed) is an upstream blocker that forces `block_reextract`; `fussy_rhythm_notation` grades awkward rhythm tokens per bar; `diff_sections` skips a rest-padded pickup bar; the verifier's linear cross-check uses the transcription's own elastic slot times (best of grid-mapped vs. linear per beat).
- **Consequences:** That recording now transcribes all 17 bars with bar lines on the harmonic roots in both halves despite rubato and a restart. The old truncated output is now blocked by the critic. All golden bundles keep `awkward_rhythms_per_bar = 0`. `beat-this` adds a ~77 MB checkpoint download on first use; without it the harness falls back to the previous grids.

## ADR-015: Video Fretboard Position Check as Fingering Evidence

- **Status:** Accepted
- **Context:** Audio fixes pitch but not string or fret. On a solo fingerstyle test recording the Viterbi optimizer defaulted to open position, while the video (and the player's own reference tab) showed the Em7 and Bm7 bars played in 7th position.
- **Decision:** Add `tools/position_check.py`.
  - `plan` segments the TAB into hand-position segments and picks checkpoints: first position, every ≥3-fret shift, and passages that fit in a clearly different position. `--times` adds specific moments and `--every-bar` checks every bar.
  - It exports fretboard crops (`manifest.video_positions.neck_bbox`) labelled only with id and time, so the reviewer isn't anchored by the TAB's claim.
  - The agent (a multimodal reviewer) reads the index-finger fret and stores it with `record`. Observations live in `manifest.json → video_positions.observations`.
  - `extract_notes.py` turns them into per-slot fret priors (`video_position_priors`, within ±0.6s of each frame, weighted by confidence) inside `assign_guitar_frets_viterbi`. Pitches never change, so audio verification is unaffected.
  - Re-planning is incremental (new IDs, skips observed moments) because the TAB's segments move once priors apply.
  - `review_score.py` adds `position_check_pending` (low) and `video_position_mismatch` (medium).
- **Consequences:**
  - On that recording, TAB/video agreement went from 6/15 to 33/33 readable checkpoints over four plan/record rounds, and the Em7 bars now use the reference's 7-9-7-8 voicing.
  - Readings at 720p are reliable to about ±1 fret. Fast passages blur (record `--unclear`).
  - Rounds aren't automatic: the agent does the reading, so no API key is needed. Swapping in an API vision call later only needs a `record` producer.

## ADR-016: Neural Fingering Prior (Fretting-Transformer Style) Inside the Constrained Fret Optimizer

- **Status:** Accepted
- **Context:** Hand-tuned Viterbi costs give minimal-movement fingerings that guitarists find unidiomatic. Fretting-Transformer (Hamberger et al. 2025, arXiv:2506.14223) reframes MIDI→tab as seq2seq and reports beating A* and Guitar Pro. The authors released no official weights. `mylonasc/open-fret-tab` is a small (3.6M-parameter) T5 inspired by it: the code is MIT, but the training-data rights are unestablished.
- **Decision:** Hybrid "neural proposal + constrained solver" (`tools/fingering_model.py`).
  - Encode slots as `CAPO_c TUNING_… NO_p … TS_t … NF_p` at 480 ticks per beat.
  - Run MIDI-anchored greedy decoding: one `TAB_s_f` per note-on, only pitch-correct fingerings, distinct strings with chord feasibility lookahead.
  - Record each note's log-probabilities over its legal fingerings. Add `fingering_weight × regret` (default 0.6) to the voicing costs in `assign_guitar_frets_viterbi`, which still enforces span, sustain and hop rules.
  - Video position priors (ADR-015) outweigh the model.
  - `auto` applies only to the tunings it is trustworthy on (standard, half/whole step down, drop D). In DADGAD it pushed standard-tuning habits such as C#4 on the G string at fret 6.
  - The model is optional: weights download from Hugging Face at runtime and are never vendored (extra `fingering`).
- **Consequences:** On a standard-tuned neo-soul test recording, playability rose 10.9 → 12.2 and the shapes became 7th-position voicings with open strings. Pitches never change. The prior is chunked at 40 onsets per pass, so it has no context across chunk boundaries. Swapping in a stronger checkpoint later only needs the same token interface.


## ADR-016 addendum: Phrase Fingering and Player-Confirmed TAB

The phrase solver charges for moving the hand between attacks. Charging separately for the absolute fret at every attack made a run of repeated notes progressively cheaper near the nut. The solver now considers playable shapes before scoring the transition, video evidence and fingering model. A subsequent majority vote used to overwrite individual decisions within a fixed 16-slot window. The optimized path now supplies the final assignments.

For exact reference fingerings, a `replace_slot` patch can carry `"confirmed_tab": true`. Verification compares the exported TAB attacks with the latest confirmed shape at that measure and slot, across voices, by written pitch, string and fret. A mismatch fails the engraving check. This also covers a pitch-detection error that changing hand position alone cannot resolve.

## ADR-017: Reordered Preflight Pipeline, Fast Closed-Loop Trials, Monophonic Slot Dominance & RoFormer Routing

- **Status:** Accepted
- **Context:** End-to-end runs across 8 test bundles exposed four workflow & accuracy bottlenecks: (1) upstream blockers (`strum_shatter`, `section_collapse`, `partial_source_coverage`, meter/key/tuning warnings) were only gated at Stage 3.6 after full MuseScore renders and patching; (2) `position_check.py` sat at Stage 3.5 after `try-patch` and required a full `extract_notes.py` audio re-run on every round; (3) every `try-patch` trial triggered full PNG/PDF/`opening_ab.mp3` renders and recomputed source WAV CQT from scratch; (4) monophonic backends could stack brief pitch scoops into the same slot (creating simultaneous `semitone_crunch` chords on vocals), and BS-RoFormer registered its instrumental stem only as `other` rather than `no_vocals`.
- **Decision:**
  - **Stage 2.5 Extraction Preflight Gate (`review_score.py --pre-engrave`):** Run pitch/rhythm/playability/structure audits + `analysis.json` diagnostics directly on `extracted/quantized_measures.json` before MuseScore launches, without consuming polish passes.
  - **Stage 2.6 Video Position Check + `extract_notes.py --refret-only`:** Move `position_check.py` before `build_score.py` and `try-patch`; `--refret-only` re-runs only Viterbi fretting + neural fingering prior + video position priors + legato/slide detection in `<1s`.
  - **Fast closed-loop trials:** Add `render_verify.py --audio-only` (emits `.mscz` + MIDI + WAV, skipping PNG/PDF/`opening_ab.mp3`), cache source WAV CQT + onset strength in `extracted/source_cqt_cache.npz` inside `verify_score.py`, and use `--audio-only` + optional `--per-bar` selective batch rollback in `patch_score.py try-patch`.
  - **Accuracy & packaging fixes:** Enforce single-note-per-slot dominance for monophonic backends (`deduplicate_slot_notes` in `extract_notes.py`), register both `no_vocals` and `other` for BS-RoFormer instrumental stems (`extract_audio.py`), add `piano` (`transkun`) extra to `tools/pyproject.toml`, and sync `tools/setup.sh` with `--extra dev --extra beats --extra fingering`.
- **Consequences:** Upstream mistakes and fretboard positions are resolved before engraving, `try-patch` iterations run several times faster with selective per-bar batching, and monophonic/RoFormer edge cases are closed cleanly.

## ADR-018: SOTA Audio Ensembles, Dense MediaPipe Video Fusion, Beat-Level Rhythm Grammar, Piano Viterbi Hand-Split & Automated Self-Healing

- **Status:** Accepted
- **Context:** Benchmarking all 8 local transcription bundles (`tools/benchmark.py`) exposed five systemic accuracy & workflow ceilings: (1) `mean_onset_similarity` hovered at `0.480` because strict 1-frame (23ms) onset dot-products penalized minor SoundFont attack jitter; (2) specialist models (`audio-separator`/BS-RoFormer, `transkun`) were uninstalled and not auto-routed; (3) single-model extraction produced avoidable octave blips and weak false positives; (4) piano grand-staff engraving split LH/RH at a hardcoded Middle-C (`MIDI 60`); and (5) video fretboard verification relied solely on sparse manual checkpoint rounds without tracking the picking/strumming hand.
- **Decision:**
  - **Cross-bundle benchmark (`tools/benchmark.py`):** Track `review_score`, `verdict`, `pitch_exact`, `onset_sim`, `high_findings`, and `flagged_count` across all bundles with `--save` / `--compare` and `--rerun`.
  - **Specialist auto-routing & ensemble fusion (`tools/backends.py`, `tools/extract_audio.py`, `tools/extract_notes.py`):** Install `audio-separator` (BS-RoFormer), `transkun`, and `video` (`mediapipe` + `opencv-python-headless`); auto-prefer BS-RoFormer for 2-stem vocal/instrumental mixes and `transkun` / `adtof` for piano / drums when installed; add `fuse_note_ensembles()` (`monophonic_ensemble`, `polyphonic_ensemble`) with onset/pitch consensus, solo confidence gating, and `+12/+24 st` octave-blip suppression.
  - **Dense dual-hand video tracker (`tools/video_tracker.py`, `position_check.py auto`):** Auto-calibrate neck axis and 12-TET fret scale ($1 - 2^{-n/12}$) from MediaPipe fretting-hand PCA (or `neck_bbox`), emit continuous smoothed `window_sec` fret priors for Viterbi (weighted below manual checkpoints), and track picking-hand perpendicular motion to detect visual strokes and classify `strum` vs. `fingerstyle`.
  - **Beat-level rhythm grammar & onset verification (`tools/rhythm_grammar.py`, `tools/verify_score.py`):** Classify each beat across `straight_8` / `straight_16` / `triplet_8` / `swing_8` with a parsimony prior (`analysis.json["rhythm_grammar"]`), and apply a `±23ms` (`size=3`) tolerance kernel on DTW-aligned onset envelopes in `verify_score.py`.
  - **Playable piano hand-split & automated self-healing (`tools/piano_hands.py`, `tools/auto_refine.py`):** Replace fixed Middle-C splitting in `build_score.py` with Viterbi DP hand-assignment optimizing span, register comfort, and centroid continuity; add `auto_refine.py` to convert CQT pitch residuals and `semitone_crunch`/`octave_blip` findings into batched monotonic `try-patch --per-bar` trials.
- **Consequences:** All 94 tests pass (`tests/test_sota_upgrades.py`), `mean_onset_sim` across the 8 bundles rises from `0.480` to `0.616` (`+0.136`), `video_tracker.py` runs zero-touch on real performance videos, and `doctor.py` verifies the full installed audio/video stack.

## ADR-019: Cross-Harness Portability, Unified `th` State-Machine CLI & Autonomous Loop Hardening

- **Status:** Accepted
- **Context:** Auditing the harness against popular coding agent harnesses (Claude Code, Codex CLI, Cursor, SWE-agent, OpenHands) surfaced five operational gaps: (1) 17 standalone Python scripts required agents to memorize pipeline choreography from ~6,000 words of duplicated markdown; (2) hard-blocking on native audio audition stalled text-only harnesses that cannot ingest `.mp3` files; (3) `subprocess.run` calls lacked timeouts, `save_manifest` wrote non-atomically, `compute_stage_hash` relied on integer `st_mtime`, and Linux headless MuseScore CLI lacked `QT_QPA_PLATFORM=offscreen`; (4) `.claude/skills` and `@AGENTS.md` were missing for Claude Code auto-discovery, while `setup.sh` unconditionally synced all heavy optional extras; and (5) no programmatic delivery gate or per-run telemetry log existed.
- **Decision:**
  - **Unified `th` CLI (`tools/cli.py`, `[project.scripts]`):** Single entrypoint exposing `th status <bundle> --json` (deterministic pipeline state machine recommending the exact next command), `th ship <bundle> --json` (programmatic Critic/delivery gate), pass-through dispatch to all 17 tools, and automatic `run_log.jsonl` telemetry.
  - **Reliability hardening (`tools/manifest.py`, all CLI tools):** Atomic temp-file + `os.replace()` manifest saves, content-based SHA-256 `compute_stage_hash`, automatic `QT_QPA_PLATFORM=offscreen` on headless Linux (`mscore_env()`), and explicit `timeout=` bounds on every `subprocess.run`.
  - **Cross-harness portability:** Symlink `.claude/skills -> ../.agents/skills`, update `CLAUDE.md` to `@AGENTS.md`, add `--auditioned-by {agent,human,visual_fallback}` in `review_score.py`, split `setup.sh` into lightweight core vs. `--full`, trim `AGENTS.md`, and add `ruff` + contract tests to CI.
- **Consequences:** Any coding harness (multimodal or text-only, macOS or headless Linux) can drive the pipeline reliably via `th status` -> stage commands -> `th ship` with bounded subprocess execution and minimal prompt overhead.

## ADR-020: Evidence-Driven Agent Contract, Fact Provenance, Single Policy Module, MCP Server & Agent Evals

- **Status:** Accepted
- **Context:** An audit of ADR-019 against Claude Code, Codex, Antigravity, SWE-agent and OpenHands practice found that the loop still depended on agents following prose:
  - `th status` printed `th ...` commands that were not on `PATH`, and could print commands containing `<placeholders>` as the next step, so a literal driver looped or hit shell redirects.
  - Status trusted stage timestamps, so it rendered a stale MusicXML after a re-extract, re-verified a stale render, and accepted reviews and auditions that no longer matched the score.
  - `init` recorded defaults (4/4, C, standard tuning) as if the user had said them, and a "not sure" meter silently became 4/4 when the meter evidence margin was small.
  - Thresholds (85/72/2/3) were restated in five docs and two modules and had drifted. The audition could be recorded with no notes and no current A/B. `init` overwrote existing bundles. `musescore-mcp` and the fingering model were unpinned. There was no MCP server, no way to measure an agent's run, and no end-to-end test.
- **Decision:**
  - **`tools/policy.py`** holds every threshold, verdict set, the stop gate, delivery requirements, provenance categories and remediation templates. Docs point to it instead of restating numbers. The low-quality floor is the critic minimum (75).
  - **Evidence-bound stages:** build, render, preflight, review and audition each record content hashes of their inputs (`verification_evidence.py`). `th status` recomputes them and routes to the stage whose evidence is stale. Blocking preflights outrank an existing score (except a live `.mscz`).
  - **Runnable contract:** a repo-root `./th` launcher; `next_command` is always runnable, with placeholder commands moved to `alternatives` and flagged `next_command_needs_input`. Status adds `needs_user`/`user_prompt`, `skippable`/`skip_command` (`th skip` records a reason in the manifest), `unconfirmed_facts`, and a workspace overview with no bundle argument.
  - **Fact provenance:** `init` records `user_intake`, `default` or `unknown` per fact, refuses to overwrite without `--force` (which archives the old state), and accepts `unknown`. Extraction records `audio_estimated` keys and `agent_override` flags. The preflight blocks on `unconfirmed_meter_mismatch`, `ambiguous_meter` and `unconfirmed_tuning_mismatch`, with the suggested value in the remediation.
  - **Honest audition:** notes of at least the policy minimum, bound to the current A/B and verification hashes; `visual_fallback` requires the new onset/chroma overlay PNG (`opening_overlay.py`).
  - **Compact JSON:** `verify --json` and `review --json` print summaries; `--full` returns the complete reports.
  - **MCP server (`th serve`, extra `serve`)** exposing status, stages, patching, audition, skip, image viewing (sandboxed to the repo and transcriptions) and ship as typed tools.
  - **Evals:** `synth_fixture.py` known-answer recordings, `th eval` (outcome, loops, gate blocks vs. failures, audition honesty, note F1, meter/key recovery), `evals/run_agent_eval.sh` for headless agents, and a `pytest -m e2e` test that drives a fixture through `./th status` alone.
  - **Guardrails:** `benchmark --compare --fail-on-regression`; extend-harness work happens on a branch with user approval. `musescore-mcp` and the fingering model revision are pinned. CI lints with ruff and runs an experimental MuseScore AppImage e2e job.
  - **Skills** use "Use when…" descriptions and `./th` commands only. An Antigravity `/transcribe` workflow sits in `.agents/workflows/`.
- **Consequences:**
  - The synthetic piano waltz (meter and key passed as `unknown`) runs to a reviewed score by following `./th status` alone. Status recovers 3/4 and G via the preflight block, and the run reaches note F1 1.0.
  - Legacy bundles without evidence hashes show as `render_needed` or `review_needed` until re-run.
  - The new benchmark gate flagged review-score regressions against the saved baseline that predate this change. Those bundles were re-reviewed after the baseline was saved.
  - `extract_notes.py` and `review_score.py` are still large; only the stop gate moved out.
- **Field trial (synthetic 4/4 march, meter and key `unknown`):**
  - The first version counted only evidence that disagreed with the configured meter. A half-time beat pulse ("2/4") therefore outvoted agreeing bar-level 4/4 evidence, and the run was re-extracted in 2/4.
  - Fix: every source is counted. A pulse in the same family as the bar candidate (2/4~4/4~2/2, 6/8~12/8) defers to it. A real conflict raises `ambiguous_meter`, which sets `needs_user`, and status no longer routes around it to a runnable grid fix.
  - The full review now exits 2 on a blocking verdict, the same as `--pre-engrave`, so `th eval` counts it as a gate block.
  - Open: `low_onset_alignment` fired at 0.49 against 0.50 on a note-perfect transcription (soft synthetic attack against MuseScore's flute). Its `--feel rubato` remediation then printed fractional per-bar tempo marks. A heuristic fix needs the cross-bundle benchmark first. The march e2e test xfails on it.

## ADR-021: Timbre-Aware Onset Gate, Single-Glyph Note Values, Non-Repeating Remediation

- **Status:** Accepted
- **Context:** The ADR-020 field trial and a run against five Tune Companion play-alongs (AI-generated flute and guitar with known melodies, all started with meter and key passed as `unknown`) exposed three problems:
  - `low_onset_alignment` blocked note-perfect scores, because a soft-attack source differs from MuseScore's SoundFont attack even when every note is on time. Its `--feel rubato` fix made things worse.
  - Sustained notes were engraved as tied quarters (`A q~q` on beat 3) where convention writes one half note.
  - All five tunes looped: status re-suggested `extract --feel rubato` after it was already in effect, and the refine stage re-suggested `inspect` after it had run.
- **Decision:**
  - **Grid fit** (`verify_score.grid_onset_fit`): the fraction of detected onsets within a quarter-slot of their quantized slot. It doesn't depend on the renderer. `policy.onset_gap_is_timbre` treats a low onset similarity as timbre when the onsets are on grid, pitch-exact is high and DTW hides no drift. That case becomes `onset_timbre_mismatch`: low severity, it doesn't block shipping. Real grid problems still raise `low_onset_alignment`.
  - **Single-glyph spelling** (`music_theory.single_glyph_span`): half, dotted-half and whole notes on the beat, dotted halves in compound meters. In 4/4 and 12/8 a note doesn't hide the middle of the bar unless it starts the bar. Both the sustained packer and the guitar tie packer use it. The review flags remaining tied spellings as `split_note_value` (0.75 per chain, capped).
  - **Non-repeating remediation:** status drops any extraction fix whose flags are already in `extract_notes.params`. When none are left, it sets `needs_user` with a prompt (audition, lock tempo, meter/pickup, trim, or report the best attempt as caveated). The refine stage steps through inspect → auto-refine → the hand-written `try-patch` fill-in, using `run_log.jsonl` since the last full review, and doesn't route around that fill-in.
- **Consequences:**
  - The synthetic march ships (F1 1.0). Its onset of 0.49 is now an informational finding. The e2e xfail guard was removed.
  - Benchmark (11 bundles, old vs new code): no regressions. Both Farewell 9/8 guitar bundles gain +1.5 from cleaner note values. `in-my-arms-instead-vocals` stays blocked (on-grid 0.69, DTW gap 0.16), which is correct.
  - Tune Companion, before → after:
    - No tune loops any more. Each one ends at a decision point: audition, the pickup fill-in, or the patch fill-in.
    - Drowsy Maggie score F1 0.56 → 0.84 (sequence recall 0.67 → 0.95). Calliope House 0.36 → 0.44. Harvest Home 0.22 → 0.35.
  - Open, and these limit accuracy more than anything above (each needs its own extend-harness change):
    1. Mixes route to RoFormer vocal/instrumental separation, whose `no_vocals` stem is flute plus guitar, so the melody tracker drops most notes. With `htdemucs_6s` (`other` stem) on The Kesh, raw F1 went from 0.32 to 0.68 and the note count from 40 to 110.
    2. Meter candidates are only 4/4 and 3/4, so jigs and slip jigs (6/8, 9/8) are never detected.
    3. Modal keys are estimated as their relative major or minor (E dorian came out as A).
    4. Rubato mode prints fractional per-bar tempo marks.

## ADR-022: Instrument-Routed Stems, Beat-Division Meter Evidence, Signature-First Keys, Readable Rubato Tempo

- **Status:** Accepted
- **Context:** In the ADR-021 Tune Companion trial (five flute and guitar play-alongs, meter and key passed as `unknown`), four upstream problems capped accuracy well below what the notes allowed:
  1. Every mix was split by BS-RoFormer into vocals and instrumental, and the flute was tracked against the guitar inside `no_vocals`.
  2. Meter evidence only modelled 3/4 and 4/4, and the beat tracker locks onto one beat per bar in fast jigs, so 6/8 and 9/8 always came out as 4/4.
  3. Krumhansl key profiles put E dorian on A major (3 sharps instead of 2).
  4. Rubato extraction printed a fractional tempo mark on every bar.
  The trial also exposed a fifth problem: a grid one metrical level too slow (88 BPM eighths for a 174 BPM hornpipe) silently halved the melody through slot dominance.
- **Decision:**
  - **Stem routing (`extract_audio.choose_separation`):** voice goes to BS-RoFormer, drums and bass to 4-stem `htdemucs`, and every other melodic or chordal target to `htdemucs_6s` (guitar, piano, or the residual `other` stem for winds and strings). An explicit `--model` or `--separator` always wins.
  - **Beat division (`extract_notes.estimate_beat_division`):**
    - The running-note tatum is the log-density mode of the melody's inter-onset intervals.
    - On the full mix's onset envelope, compare the autocorrelation at 3 and 6 tatums against 2 and 4. A difference of +0.15 or more means groups of three; -0.15 or less means groups of two.
    - Bar length (6/8, 9/8, 12/8) comes from the same autocorrelation at 6, 9 and 12 tatums.
    - In the preflight, a confident groups-of-three result supersedes the simple-meter harmonic candidates and a binary pulse. A compound pulse in the same family agrees with it.
  - **Weak meter evidence goes to the user:** an unconfirmed meter that is supported only by a near-tie bar periodicity (margin < 0.08) and no beat division raises `ambiguous_meter` (`needs_user`). The prompt asks for the meter or the tune type. Bundles with no meter evidence at all keep their previous behaviour.
  - **Keys (`music_theory.estimate_key_candidates`):**
    - The signature comes first: the 7-pitch-class set covering the most notes. Signatures within max(3 notes, 2%) of the best stay contenders.
    - Krumhansl-Schmuckler major/minor correlation then picks among the contenders.
    - A dorian or mixolydian name is used only when it out-correlates the major/minor reading by 0.25. Pitch counts alone often favour the fifth, and a wrong mode label misleads more than a plain name on the right signature.
    - Keys such as `E dorian` and `Amix` are accepted everywhere and written with MusicXML `<mode>`.
  - **`grid_too_coarse` preflight blocker:** raised for monophonic melodies when 25% or more of distinct onsets share a grid slot. The fix is `--subdivision 16`.
  - **Tempo marks (`build_score.visible_tempo_marks`):** every bar keeps its measured `<sound tempo>` for playback. The printed metronome shows the opening tempo, then only changes of at least 12% that hold into the next bar, as whole numbers. The others are `print-object="no"`, which MuseScore imports as invisible tempo text.
  - **Blocked on bar-level findings only:** status offers the hand-written `try-patch` fill-in instead of a read-only "read the findings" step that a literal driver repeated. After a patch attempt, it hands over with `needs_user`.
- **Consequences:**
  - Tune Companion, ADR-021 code → this change:

    | Tune | Score F1 | Meter | Key |
    | --- | --- | --- | --- |
    | Drowsy Maggie | 0.84 → 0.92 | | 2 sharps ✓ |
    | Harvest Home | 0.35 → 0.81 | | |
    | The Kesh | 0.32 → 0.70 | 6/8 ✓ | |
    | Calliope House | 0.44 → 0.67 | 6/8 ✓ | D ✓ |

    For Kid on the Mountain (sequence recall 0.27 → 0.66), the preflight asked for the meter. Its tempo-drifting audio gives no periodicity, and the run was answered as a slip jig (9/8).
  - Key estimate on 21 labelled extractions: 12 → 18 correct signatures, no regressions.
  - Benchmark (11 local bundles, `--rerun extract`, old vs new): every review score unchanged. The only stage error is the existing farewell-revised live-edit refusal, as before. Beat division reads "ambiguous" on all of them, so there are no false compound calls.
  - Open:
    - 9/8 from audio alone: the slip jig needed the user.
    - Modal tonic names: only the signature is reliable.
    - Harvest Home is notated as 16ths at ♩ = 88 rather than 8ths at ♩ = 174. Both are legible, but a tempo-octave prior for dance tunes would match the session convention.
