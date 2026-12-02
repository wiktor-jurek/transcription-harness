---
name: musescore-engraving
description: Use when a bundle is at build, render, verify, review, refine or audition - choosing layouts/styles, reading verification and rubric output, fixing bars with try-patch, recording the opening A/B audition, or editing the score live in MuseScore via musescore-mcp.
---

# Engraving, Verification, Polishing & Live Editing

`./th status` sequences these steps and `./th ship` decides when to stop. Thresholds and stop rules live in `tools/policy.py`. This skill covers judgment calls inside each step.

## Build

```bash
./th build transcriptions/<slug> [--sections "1:A,9:B,17:A'"] [--layout ...] [--style strum]
```

- Layouts: `guitar-linked-tab` (default for guitar), `guitar-standard`, `guitar-tab`, `bass-tab`, `bass-staff`, `piano-grand-staff`, `lead-sheet`, `drum-kit`.
- `--style strum` is for strummed rhythm guitar. It moves 16th pick-sweep shatter onto an 1/8 grid (keeping 8th bass walks), adds chord symbols, uses open-position shapes, and engraves one clean voice. Use it when review or preflight says `rearrange`.
- Patches in `score/patches.json` are re-applied on every build.
- Sustained notes are written as one value where convention allows (half / dotted-half / whole on the beat; 4/4 keeps the tie across the middle of the bar). The review flags `split_note_value` when the XML still writes tied beats instead.

## Render and verify

`./th render <bundle>` writes `.mscz`, PNG pages, PDF, rendered MIDI/WAV, and the opening A/B pair: `renders/<slug>_opening_ab.mp3` (first ~12 s of the original, a pause, then the render) and `renders/<slug>_opening_ab.png` (onset envelopes against the transcription's bar lines, plus original vs. rendered chroma).

`./th verify <bundle> --json` prints a compact summary (statuses, headline metrics, worst bars). The full per-bar report is at `renders/verification_report.json`, or use `--json --full`. It checks:
1. MusicXML legality: beat sums, note types, treble-8vb/TAB/capo octave invariants, fret bounds, chord spans, confirmed-TAB matches.
2. MIDI alignment against the extraction.
3. Audio roundtrip against the source recording: DTW-aligned chroma, bass, onsets, 60-bin pitch-exact CQT with `missing_pitch`/`extra_pitch` residuals per beat.

## Review and polish

`./th review <bundle> --json` gives the 5-dimension rubric (pitch, rhythm, playability, structure, audio fidelity; 20 points each), the stop gate, and up to 5 `top_actions`. Pass history is keyed by score hash, so re-running on an unchanged score doesn't use a pass.

When `./th status` says `refine_needed`:
1. `./th inspect <bundle> --flagged`: per-bar original/rendered/A-B clips, beat-frame strips, residual-based proposals.
2. `./th patch <bundle> view --measures 1-8` and `diff-sections` to see the Score IR.
3. Fix the top items:
   ```bash
   ./th patch <bundle> try-patch --per-bar --patch '[{"op":"add_note","measure":1,"slot":1,"pitch":"F#2","dur_slots":3}]'
   ```
   Ops: `delete_note`, `add_note`, `replace_slot`, `set_fret`, `set_duration`, `set_articulation`, `shift_measure`, `copy_measure`, `transpose_measure`, `clear_measure`, `insert_measure`, `delete_measure`. Each trial renders audio only and keeps a change only if audio fidelity does not drop. `--per-bar` keeps the improving bars of a batch.
   `./th auto-refine <bundle>` turns CQT residuals and crunch/octave-blip findings into batched trials automatically.
4. `./th status` then asks for a full render (PNG pages and the A/B are stale after audio-only trials), verify, and review.

Judgment rules:
- **Audio wins.** If try-patch rolls back a "weirdness" cleanup, the note is probably real music (a passing tone, a voicing). Leave it.
- **Don't chase 100.** The stop gate ends polishing (threshold met, pass budget used, or diminishing returns). A `rearrange` or `block_reextract` verdict means patching can't fix it; go back upstream.
- **Player-confirmed TAB:** record a complete grip as a `replace_slot` patch with `"confirmed_tab": true` (written pitch, string, fret and duration per attack). Verify then fails the build if exported TAB disagrees. Use it only for exact references, not camera estimates.

## Audition (required before shipping)

Use whichever applies, and write down what you checked: meter, tempo, start offset, pitch/capo, groove.

```bash
./th review <bundle> --auditioned-by agent --audition-notes "3/4, ~96 bpm, starts on beat 1, same key, render slightly early in bar 4"
./th review <bundle> --auditioned-by human --audition-notes "User: 'sounds right, maybe a touch fast'"
./th review <bundle> --auditioned-by visual_fallback --audition-notes "onsets sit on bar lines through bar 6; chroma rows match (G, D, B dominant)"
```

`agent` means you actually listened to the mp3. If you can't take audio, ask the user to play it (`human`), or inspect the PNG overlay (`visual_fallback`). The record is bound to the current render and verification, so any change requires a fresh audition.

## Critic pass before delivery

`./th ship <bundle>` enforces the hard gates. Before presenting, look at every `renders/<slug>-*.png` page yourself (a fresh-context subagent is ideal if your harness has one). Check clef readability, realistic TAB frets, beaming (e.g. `3+3+3` in 9/8), the tempo marking, the capo header, and rehearsal marks.

## Live editing in MuseScore (`lenborje/musescore-mcp`)

Once the user opens `score/<slug>.mscz` and starts **Plugins → MuseScore API Server**, use the `musescore` MCP tools or `./th mcp <action>` (`ping`, `getScoreMetadata`, `getScoreRange`, `processSequence`, ...).

From the first live edit on, the `.mscz` is the source of truth:

```bash
./th render <bundle> --input score/<slug>.mscz --export-xml
```

This re-renders, exports synced MusicXML, and marks `live_mcp.source_of_truth = "mscz"`. After that, `./th status` uses this render command and stops proposing rebuilds that would overwrite GUI edits (`build --force` to override deliberately).
