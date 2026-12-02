---
name: musical-intake
description: Use when starting a new recording, before ./th init - runs the single short musical interview (instrument, solo vs mix, meter, key, notation) and records each answer with honest provenance in manifest.json and intake.md.
---

# Musical Intake

Thirty seconds of the user's knowledge prevents most transcription errors: wrong backend, Demucs artifacts on a solo take, wrong meter, wrong key spelling. Guessing is worse than asking. Worse still is recording a guess as if the user had said it.

## Before asking anything

1. `./th status` shows the media in `ingest/`. Run `ffprobe` on the candidate file.
2. If it has video, grab 4–6 frames (`ffmpeg -ss <t> -i <file> -frames:v 1 <out>.jpg` at roughly 10/30/50/70% of the duration) to see the instrument, capo, playing style, and whether the fretboard is visible.
3. Never ask what the file already answers. State what you found in 2–3 bullets.

## One round of questions

Tell the user that rough answers and "not sure" are fine:

1. Which file (if several), title/artist if known.
2. Instrument(s), and **solo recording or a mix** (this decides whether stems are separated).
3. Meter and feel (`4/4`, `3/4`, `6/8`, ...; steady or rubato), and key if pitched. A tune type answers the meter: reel/hornpipe/polka `4/4` or `2/4`, jig `6/8`, slip jig `9/8`, slide `12/8`, waltz `3/4`. Modal keys are fine (`--key "E dorian"`, `Amix`); they get the parent signature (E dorian = 2 sharps).
4. Notation:
   - plucked strings: tuning, capo, `guitar-linked-tab` / `guitar-standard` / `guitar-tab` / `bass-tab`
   - winds, bowed strings, voice, brass: `lead-sheet` or `bass-staff`; transposing instrument?
   - keys: `piano-grand-staff` or `lead-sheet`
   - drums: `drum-kit` (which pieces are present)
   - known sections, e.g. `1:A,9:B,17:A'`

## Record the answers

```bash
./th init <file> --slug kesh-jig --title "The Kesh Jig" \
  --instrument tin-whistle --mix-type solo --meter 6/8 --key unknown
```

- Pass `unknown` for every fact the user doesn't know (`--meter`, `--key`, `--mix-type`, `--tuning`, `--capo`). Omitted flags are recorded as `default`. Only what the user actually said becomes `user_intake`.
- `unknown` keys are estimated from the audio during extraction (`audio_estimated`): the signature comes from scale coverage, so a modal tune gets the right accidentals even when the tonic name is only major/minor. An unknown meter is checked against audio evidence by the preflight, which blocks and suggests a value when they disagree, and asks the user (`ambiguous_meter`) when the evidence is too weak to decide.
- `init` refuses to overwrite an existing bundle. Continue it with `./th status`, or start over with `--force`, which archives the old state under `archive/<timestamp>/`.
- `--backend` and `--layout` default from the instrument profile.
