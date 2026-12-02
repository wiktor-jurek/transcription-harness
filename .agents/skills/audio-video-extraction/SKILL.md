---
name: audio-video-extraction
description: Use when a bundle is at the audio, extract, preflight or position-check stage - choosing stems/separators and extraction flags, resolving preflight blockers (meter, tuning, take coverage, strum shatter), or reading fretboard positions from video.
---

# Audio & Video Extraction

`./th status` tells you which of these steps is next. This skill covers the choices inside each one.

## Audio and stems

```bash
./th audio transcriptions/<slug>                          # mix_type decides: solo -> no separation
./th audio transcriptions/<slug> --stems --separator roformer   # force BS-RoFormer vocal/instrumental
./th audio transcriptions/<slug> --stems --model htdemucs       # force 4-stem Demucs
```

For a mix, the separator follows the instrument. Voice goes to BS-RoFormer (`vocals`), drums and bass go to 4-stem Demucs, and every other melodic or chordal part goes to `htdemucs_6s`. That model's `guitar`/`piano` stems and its residual `other` stem (flute, whistle, fiddle, sax) isolate a melody from its accompaniment, whereas RoFormer's instrumental stem keeps the whole band. Stem paths are registered in `manifest.json`. Never separate a solo recording: separation smears transients, breath, bow noise and harmonics.

## Note extraction

```bash
./th extract transcriptions/<slug>    # backend, range, layout from the manifest
```

Backends (`--backend`, default from the instrument profile):
- `polyphonic`: Basic Pitch + overtone suppression + dual-band bass recovery (guitar, piano, harp, chordal stems)
- `monophonic`: SwiftF0 with pYIN fallback and slot dominance (whistle, flute, fiddle, voice, sax, trumpet, bass)
- `percussion`: multi-band onset/hit classifier (drum kit)
- specialists when installed (`./th doctor --json`): `transkun` (piano), `adtof` (drums), `rmvpe` (voice/winds), `muscriptor`, `midi` (`--notes-midi` any timestamped MIDI)

Flags worth knowing:
- `--meter`, `--tuning`: an explicit value is recorded as an `agent_override`. Use it to settle a preflight conflict, after checking the evidence or asking.
- `--feel rubato`, `--no-local-grid`, `--override-eighth-sec X` (lock tempo), `--pickup-slots N` (anacrusis), `--subdivision 16` (16th grooves/ornaments)
- `--no-neural-beats`: disable the beat-this beat/downbeat grid. Check `analysis.json → grid.neural_beats.irregular_bars` for bars it stretched.
- `--sixteenth-snap-tol`: how far an onset may sit from an off-8th slot before it is kept as a 16th (readability prior).
- `--stem <name>`: target a stem. Mixes auto-route guitar → `guitar`, piano → `piano`, voice → `vocals`, kit → `drums`, bass → `bass`, other melody instruments → `other`. When a stem is missing, the route falls back to `other`/`no_vocals`.
- `--fingering-model auto|on|off`, `--fingering-weight`: neural TAB fingering prior (trusted tunings only under `auto`).
- `--refret-only`: re-run fretting with video/fingering priors on the existing extraction (< 1 s).
- Tuning drift is auto-calibrated (`--no-tune-cal` to disable).

Never trim a "take" on a quiet gap alone. Trim only where the pulse actually breaks; a gap the beat tracker plays through is a rest.

## Preflight (`./th review <bundle> --pre-engrave`)

Runs on the extraction before MuseScore and doesn't use polish passes. The result is saved to `extracted/preflight.json`, and `./th status` will not build until it is current. When it blocks, `./th status` lists concrete fixes, root cause first:

| Blocker | Usual fix |
| --- | --- |
| `unconfirmed_meter_mismatch` | Re-extract with the suggested `--meter`; if you're sure the configured one is right (audition, user), pass it explicitly. |
| `unconfirmed_meter_mismatch` from groups-of-three running notes | A jig/slip jig was read as 4/4: re-extract with the suggested `--meter 6/8` (or `9/8`). This evidence (onset autocorrelation at 3 and 6 running notes against 2 and 4) outranks the beat pulse, which often locks onto one beat per bar in fast compound tunes. |
| `ambiguous_meter` | The evidence disagrees, or is too weak to settle an unconfirmed meter. Ask the user (a tune type is enough), or audition, then pass `--meter`. |
| `grid_too_coarse` | A quarter or more of the melody onsets share a slot: the grid is a metrical level too slow (88 BPM eighths for a 174 BPM hornpipe). Re-extract with `--subdivision 16`. |
| `unconfirmed_tuning_mismatch` | Check the video or ask, then `--tuning`. |
| `partial_source_coverage` | Ask whether the dropped audio is a false start or duplicate take before re-extracting. |
| `strum_shatter` / `rearrange` | `./th build <bundle> --style strum`, or re-extract with `--subdivision 8`. |
| `low_onset_alignment`, `tempo_drift_masked_by_dtw` | Grid problems: `--feel rubato`, `--pickup-slots`, `--subdivision`, `--no-local-grid`. Raised only when the detected onsets are off their grid slots, the notes are wrong, or DTW hides drift; a soft-attack source that is on time gets `onset_timbre_mismatch` (low, informational) instead. |

Confirm `section_suggestions` in `extracted/analysis.json` before building.

`./th status` never re-suggests a re-extraction whose flags are already in effect. When every automatic fix has been tried and the blocker remains, it sets `needs_user`: audition with the user and decide (lock the tempo, give the meter or pickup, trim the take), or report the best attempt with the blocker as a caveat.

## Video: contact sheet and fretboard positions

```bash
./th frames transcriptions/<slug> --interval 3.0 --contact-sheet   # frames/contact_sheet.jpg
```

Check the instrument, capo fret, technique and neck zone in the contact sheet.

Fretted layouts with video stop at `position_check_recommended`, because pitch alone can't tell which string a note is on:
- **Automatic:** `./th positions <bundle> auto --write-observations`.
- **Angled or wide-angle neck:** read three collinear pixel points (nut, a mid-neck anchor such as the capo or 5th/7th dot, and the 12th fret), then run `./th track-video <bundle> --nut-xy x,y --anchor-xy x,y --anchor-fret F --ref-xy x,y --ref-fret 12`. **Inspect `frames/neck_calibration.jpg`** before re-running with `--write-observations --force`.
- **Manual blind checkpoints:** `./th positions <bundle> plan`, read `inspect/positions/contact_sheet.jpg` without looking at the TAB's claim, then `record --id CPxx --index-fret N --confidence high|medium|low` and `report`.
- Then run `./th extract <bundle> --refret-only`.
- If the fretboard isn't visible or the user declines, run `./th skip <bundle> position-check --reason "..."`.
