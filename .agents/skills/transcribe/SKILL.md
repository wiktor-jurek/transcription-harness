---
name: transcribe
description: Use when the user wants a recording (audio or video in ingest/ or a path they give) turned into sheet music, TAB, or a MuseScore score, for any instrument or ensemble. Drives the end-to-end loop with ./th status -> next_command -> ./th ship.
---

# Transcribe (end-to-end loop)

The harness is a state machine. You don't need to remember the pipeline order: `./th status` tells you the stage and the exact next command, and `./th ship` decides when the score is done.

## Start

1. `./th status`: lists media in `ingest/` and existing bundles. If the venv is missing, load [`setup-harness`](../setup-harness/SKILL.md).
2. Probe the media (`ffprobe`, plus 4–6 frames if it is a video) and run the one-round interview from [`musical-intake`](../musical-intake/SKILL.md).
3. `./th init <media> --instrument ... --mix-type ... --meter <m|unknown> --key <k|unknown> [...]`
4. `./th doctor --json`: note installed specialists (BS-RoFormer, transkun, ADTOF, beat-this). Extraction picks them automatically when they fit.

## Loop

```bash
./th status transcriptions/<slug> --json
```

Do what it returns, then ask again:

| Field | What to do |
| --- | --- |
| `next_command` | Run it as printed from the repo root. |
| `next_command_needs_input` | The command has a `<fill-in>`: decide it from evidence (score view, overlay, inspect clips) or ask the user. |
| `alternatives` | Better-suited options; read them before running `next_command` blindly. |
| `user_prompt` | Something only the user can answer (e.g. "is the untranscribed part a false start?"). Ask; don't guess. |
| `skippable` / `skip_command` | Optional step (video position check). Skip only for a stated reason. |
| `unconfirmed_facts` | Intake facts nobody confirmed. Evidence may override them; the preflight blocks on decisive conflicts. |

Typical path: `audio` → `extract` → `review --pre-engrave` (preflight) → [position check] → `build` → `render` → `verify` → `review` → [polish passes: `inspect` + `patch try-patch`] → audition → `ship`.

Stage details live in the stage skills. Load them only when you're in that stage:
- Extraction flags, stems, preflight blockers, video fretboard positions: [`audio-video-extraction`](../audio-video-extraction/SKILL.md)
- Patching bars, the rubric, audition, live MuseScore editing: [`musescore-engraving`](../musescore-engraving/SKILL.md)
- Built-in extraction is fundamentally weak for this instrument: [`extend-harness`](../extend-harness/SKILL.md)

## Finish

`./th ship transcriptions/<slug> --json` exits 0 with the deliverable paths only when every gate passes. Then:

1. Show the PNG pages (`deliverables.png_pages`) and link the `.mscz`, `.pdf` and bundle folder.
2. Summarize: backend, key, meter, tempo, structure, verification metrics, rubric score, patches applied, who auditioned and what they noted, any skipped steps or still-unconfirmed facts.
3. Offer live bar-by-bar refinement in MuseScore (see `musescore-engraving`).

If `./th ship` is blocked on something only the user can resolve, stop and say so plainly. Don't loop.
