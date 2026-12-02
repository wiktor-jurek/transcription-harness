---
name: musical-intake
description: Run a focused, instrument-agnostic musical interview before extracting audio or building a score, then persist the confirmed facts into transcriptions/<slug>/manifest.json and intake.md.
---

# Musical Intake Skill

Never jump straight into audio extraction or guess musical constraints blindly. 30 seconds of human musical context eliminates most transcription errors (wrong backend, Demucs artifacts on solo recordings, wrong clef/key spelling, wrong meter beaming).

## Before Asking the User Anything

1. Inspect `ingest/` to see what media file(s) exist.
2. Run `ffprobe` on the candidate file(s) so you already know duration, sample rate, channels, and video resolution.
3. **If the file has a video stream**, grab 4–6 quick preview frames with `ffmpeg` (e.g., at 10%, 30%, 50%, 70% of duration) so you can already see the instrument, capo fret, playing style (fingerstyle vs. pick/strum), and whether the fretboard is visible before asking.
4. **Never ask questions you can answer by inspecting the file.** State what you found in 2–3 bullets, then ask only for the musical facts that matter.

## Questions to Ask (1 Short Round)

Reassure the user that rough guesses or "not sure" are fine:
1. **Confirm target file** (if multiple files exist in `ingest/`).
2. **Song & instrumentation:** Title/composer (if known), instrument(s) playing (e.g., guitar, tin whistle, flute, fiddle, piano, voice, bass, drum kit, brass), and **solo recording vs. multi-instrument mix** *(decides whether Demucs runs and which stem to isolate)*.
3. **Meter, feel & key:** Meter (`4/4`, `3/4`, `6/8`, `9/8`, etc.), feel (`steady` vs. `rubato`), and key if pitched *(we cross-check written vs. sounding pitch from the audio)*.
4. **Instrument & layout specifics:**
   - **Plucked strings (guitar, bass, ukulele):** tuning (`EADGBE`, `DADGAD`, `BASS_4`, or custom pitches like `D2,A2,D3,G3,A3,D4`), capo fret, and layout (`guitar-linked-tab`, `guitar-standard`, `guitar-tab`, `bass-tab`).
   - **Monophonic winds, strings, voice & brass (tin whistle, flute, fiddle, cello, sax, trumpet):** `lead-sheet` or `bass-staff` (plus whether it's a transposing instrument).
   - **Keys / piano:** `piano-grand-staff` or `lead-sheet`.
   - **Drums / percussion:** `drum-kit` (and whether kick/snare/hi-hat/cymbals/toms are all present).
   - Any known sections (e.g., `1:A,9:B,17:A'`).

## After the User Replies

Initialize the bundle — `init_transcription.py` resolves the instrument profile automatically (`--backend` and `--layout` are inferred from `--instrument` unless overridden):

```bash
# Example 1: Tin whistle jig
tools/.venv/bin/python tools/init_transcription.py "whistle.mp4" \
  --slug "kesh-jig" --title "The Kesh Jig" \
  --instrument "tin-whistle" --mix-type solo --meter "6/8" --key "G"

# Example 2: Drum kit groove
tools/.venv/bin/python tools/init_transcription.py "groove.wav" \
  --slug "funk-groove" --title "Funk Groove" \
  --instrument "drum-kit" --mix-type solo --meter "4/4" --subdivision 16

# Example 3: Fingerstyle guitar
tools/.venv/bin/python tools/init_transcription.py "clip.mp4" \
  --slug "slip-jig" --title "Some Slip Jig" \
  --instrument "acoustic-guitar" --mix-type solo --meter "9/8" \
  --key "Em" --tuning "DADGAD" --capo 0 --layout "guitar-linked-tab"
```

Always cross-check user assumptions against audio & video evidence in Stage 2, and update `manifest.json` + `intake.md` with verified truth.
