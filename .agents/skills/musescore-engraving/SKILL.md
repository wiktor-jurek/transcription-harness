---
name: musescore-engraving
description: Build multi-layout MusicXML scores, apply non-destructive patches, render via MuseScore 4 CLI, run closed-loop audio/MIDI/XML verification, inspect flagged bars multimodally, and refine live via MuseScore MCP.
---

# MuseScore Engraving, Verification & Live MCP Skill

Use this skill to turn extracted measures into a verified MuseScore Studio 4 score (`.mscz`, `.musicxml`, `.pdf`, PNG renders, MIDI, WAV), apply surgical musical fixes, and optionally refine live via MuseScore MCP.

## 1. Seed MusicXML (Hybrid Workflow)

Always seed structurally valid MusicXML first (`build_score.py` handles custom tunings, treble-8vb + TAB octave alignment, Capo playback transposition, 8th/16th subdivisions, compound beaming, cross-beat ties, and `score/patches.json` merging):

```bash
# Reads title, composer, key, layout, and sections from manifest.json (flags override)
tools/.venv/bin/python tools/build_score.py transcriptions/<slug> \
  --sections "1:A,9:B,17:A'"
```

Supported `--layout` values: `guitar-linked-tab` (default), `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`.

For **strummy rhythm-guitar songs** (chord strumming + walking basslines, singer-songwriter acoustic accompaniment), pass `--style strum`:

```bash
tools/.venv/bin/python tools/build_score.py transcriptions/<slug> --style strum
```

`--style strum` coalesces 16th-note pick-sweep shatter onto a clean 1/8 rhythmic grid (preserving 8th-note bass walks), emits MusicXML `<harmony>` chord symbols above the staff, re-frets into open/low-position guitar shapes (`frets 0..5`), and engraves in a single clean voice with beamed TAB stems (eliminating dual-voice 16th-rest clutter).

## 2. Render & Run Closed-Loop Verification

```bash
# Produces .mscz, 150-DPI PNG pages, .pdf, _rendered.mid, and _rendered.wav
tools/.venv/bin/python tools/render_verify.py transcriptions/<slug>

# Deterministic closed-loop verification gate (MusicXML + MIDI + per-bar audio chroma roundtrip)
tools/.venv/bin/python tools/verify_score.py transcriptions/<slug>
```

`verify_score.py` writes `renders/verification_report.json` and checks:
1. **MusicXML structural invariants:** exact measure beat sums, valid note types, guitar treble-8vb/TAB/capo invariants, fret bounds, chord spans `<= 5`, no duplicate strings.
2. **MIDI alignment:** sounding pitch range, duration ratio, pitch-class cosine similarity vs `basic_pitch.mid`.
3. **Audio roundtrip (per measure):** aligns `renders/<slug>_rendered.wav` to `audio/full_44k_mono.wav` and computes measure-by-measure CQT chroma, bass-register, and onset similarity, flagging the exact lowest-scoring bars.

## 3. Targeted Multimodal Inspection & Non-Destructive Patching

When `verify_score.py` flags weak bars (or visual inspection spots a wrong note/fingering):

1. **Bundle audio slices + full-res frames for flagged bars:**
   ```bash
   tools/.venv/bin/python tools/inspect_measures.py transcriptions/<slug> --flagged
   ```
   This outputs per-measure original/rendered/A-B WAV clips (`inspect/mXX_ab.wav`), 3-beat full-res video strips (`inspect/mXX_strip.jpg`), and local Score IR context.
2. **Apply surgical non-destructive patches & verify monotonically** (stored in `score/patches.json`, preserved across re-builds):
   ```bash
   tools/.venv/bin/python tools/patch_score.py transcriptions/<slug> view --measures 1-8
   tools/.venv/bin/python tools/patch_score.py transcriptions/<slug> diff-sections
   # Monotonic hill-climbing trial (uses fast --audio-only render + source CQT cache; pass --per-bar for multi-bar batches):
   tools/.venv/bin/python tools/patch_score.py transcriptions/<slug> try-patch --patch \
     '{"op":"add_note","measure":1,"slot":1,"pitch":"F#2","dur_slots":3}'
   # Batch multiple independent bar fixes in one render/verify pass (keeps improving bars, drops only regressing ones):
   tools/.venv/bin/python tools/patch_score.py transcriptions/<slug> try-patch --per-bar --patch '[...]'
   ```
   Supported ops: `delete_note`, `add_note`, `replace_slot`, `set_fret`, `set_duration`, `set_articulation`, `shift_measure`, `copy_measure`, `transpose_measure`, `clear_measure`, `insert_measure`, `delete_measure`.
3. After accepting patches, run a full `tools/render_verify.py transcriptions/<slug>` to refresh PNGs, PDF, and `opening_ab.mp3`, and confirm the pitch-exact CQT residual hypotheses (`missing_pitch` / `extra_pitch`) drop and `verify_score.py` stays clean.

When a player confirms a complete TAB grip, record the attacks in a `replace_slot` patch with `"confirmed_tab": true`. Supply the written pitch, string, fret and duration for each attack. The verifier checks the final exported TAB across voices at that measure and slot, including an independently voiced bass. Use this flag only for an exact reference. A camera estimate of the index-finger position belongs in the video position observations. If the bar numbering or subdivision changes, update the reference location.

## 4. Bounded Weirdness & Quality Rubric Pass (`review_score.py`)

Even when `verify_score.py` passes structural legality and audio similarity, extracted scores can still contain musical or engraving weirdness (e.g., sustained-note re-trigger stutters, unforced string hops, fret position whiplash, semitone crunches, isolated octave blips, crowded >4-note guitar chords, or ending stub bars). Run the deterministic rubric pass:

```bash
tools/.venv/bin/python tools/review_score.py transcriptions/<slug>
```

### 5-Dimension Scoring Rubric (0–100 pts, 20 pts each)

| Dimension | Max | What it catches |
| --- | --- | --- |
| **Pitch & Tonal Sanity** | 20 | Semitone crunches, audio-backed out-of-key spikes, isolated octave blips, out-of-range notes, unresolved low-confidence `?` notes |
| **Rhythmic & Duration Cleanliness** | 20 | Same-pitch re-trigger stutters, empty interior bars, abrupt density cliffs, chopped ending stubs, excessive MusicXML tie clutter |
| **Playability & Instrument Idiom** | 20 | Unforced string hops, fret whiplash, crowded chords, wide fret/piano hand spans, accidental monophonic polyphony, >4-limb drum hits |
| **Structural & Motif Consistency** | 20 | Repeated-section 1-slot beat shifts, high-divergence parallel bars, missing rehearsal section marks on long pieces |
| **Audio-Score Fidelity** | 20 | Anchored directly to `verification_report.json` (MusicXML/MIDI failures, global `pitch_exact`, flagged bars, top CQT residuals) |

### Anti-Spiral Stop Rules (Do Not Chase 100/100)

`review_score.py` persists pass history by `score_hash` in `manifest.json["review"]` (re-running on an unchanged score does not burn passes) and outputs `stop_gate.should_stop`. **Always obey it:**
- **Ship threshold:** Stop when `total_score >= 85` with `0 high`-severity findings (or when only `low`-severity notes remain).
- **Hard pass cap:** At most **2 polish passes** after the baseline review (`--max-passes 2`).
- **Diminishing-returns cutoff:** Stop immediately if the previous pass gained `< +3.0` rubric points (`--min-gain 3.0`).
- **Unplayable sight-reading block (`verdict: "rearrange"`):** If `review_score.py` detects systemic 16th-note `strum_shatter` or `unreadable_rhythm_clutter` (dense 16th rests, ties, dual-voice rest collisions), it outputs `BLOCK (UNPLAYABLE)` instead of shipping. Do **not** waste `try-patch` edits — rebuild with `build_score.py --style strum` or re-extract on a `1/8` grid first.
- **Top-K focus:** Fix at most the top 3–5 `high`/`medium` items from `top_actions` per pass via `patch_score.py try-patch`.
- **Audio truth wins:** If `try-patch` rolls back a weirdness cleanup because it hurts audio `pitch_exact`, keep the original note — it is real music (e.g. an intentional passing tone or voicing), not an artifact.

## 5. Mandatory Fresh-Context Critic Check

Before delivering to the user, perform an independent visual, audio, and metric critique (ideally via a fresh-context Verifier subagent given only `manifest.json`, `renders/verification_report.json`, `renders/score_review.json`, every `renders/<slug>-*.png` page, `renders/<slug>_opening_ab.mp3`, and any `inspect/` strips):
- Confirm `verify_score.py` reports `musicxml.status == "pass"`, no major MIDI pitch shift, `mean_onset_similarity >= 0.50`, and `dtw_vs_linear_gap <= 0.14` (DTW must not be hiding tempo drift or an interior pause/restart).
- Confirm `review_score.py` has reached `stop_gate.should_stop == true` AND **BLOCK** any score with `total_score < 75` or `verdict in ("rearrange", "block_reextract")`.
- **Audition `renders/<slug>_opening_ab.mp3`** (original opening vs. rendered opening) to confirm groove, meter (`3/4` vs `4/4`), capo pitch, and clean playback before shipping. Never return `SHIP` without listening.
- Visually inspect every PNG page for clef readability, realistic TAB frets, beaming (`3+3+3` in `9/8`, clean beamed TAB), tempo, capo header, and rehearsal marks.

## 6. Live Editing via MuseScore MCP (`lenborje/musescore-mcp`)

Once the user opens `score/<slug>.mscz` in MuseScore Studio 4 and starts **Plugins -> MuseScore API Server** (`ws://localhost:8765`):
- Call connected `musescore` MCP tools or `tools/mscore_mcp_bridge.py` (`ping`, `getScoreMetadata`, `getScoreRange`, `processSequence`, etc.).
- **Source-of-truth handoff boundary:** Once live GUI edits begin, `.mscz` is the source of truth. Run:
  ```bash
  tools/.venv/bin/python tools/render_verify.py transcriptions/<slug> \
    --input transcriptions/<slug>/score/<slug>.mscz \
    --export-xml
  ```
  This re-renders PNG/MIDI/WAV, exports synced `.musicxml`, and marks `live_mcp.source_of_truth = "mscz"` in `manifest.json` so `build_score.py` won't accidentally overwrite live GUI edits without `--force`.
