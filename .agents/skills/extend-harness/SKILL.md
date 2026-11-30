---
name: extend-harness
description: Research specialized SOTA audio/MIDI/engraving tools, ideate better algorithms for unfamiliar instruments or genres, and graduate reusable backends, instrument profiles, layouts, or verifiers permanently into tools/ and tests/.
---

# Extend Harness Skill (Research, Ideate & Grow the Toolkit)

The built-in tools in `tools/` (`polyphonic` Basic Pitch, `monophonic` pYIN, `percussion` 3-band onset classifier, and 8 MusicXML layouts) are a **starting toolkit, not a ceiling**.

Whenever a user drops in a challenging or unfamiliar recording — e.g., an Irish tin whistle with rapid cuts/rolls, a jazz drum kit with ghost notes and brushes, virtuosic classical piano, a vocal harmony arrangement, transposing brass, microtonal music, or a dense band mix — **you are explicitly encouraged to research, ideate, and expand the harness** so it does the job properly and becomes permanently better for future pieces.

---

## 1. When to Pause and Research Better Tooling

Stop and evaluate external or custom tooling BEFORE forcing a suboptimal built-in tool when:
- **Built-in verification scores are weak** (e.g., `pitch_exact_similarity < 0.72`, `onset_similarity < 0.45`, or obvious musical artifacts in `inspect/` A/B WAV slices).
- **The instrument has specialized SOTA models** that materially outperform generalists:
  - **Solo piano:** `transkun`, ByteDance `piano_transcription_inference` (Kong et al.) — much higher fidelity on sustain pedal, soft inner voices, and dense chords than Basic Pitch.
  - **Monophonic winds, strings & vocals (tin whistle, flute, fiddle, sax, voice):** `RMVPE`, `torchcrepe` / `crepe`, `swift-f0`, or `essentia` — cleaner F0 tracking on breathy/ornamented or ultra-high registers than `librosa.pyin`.
  - **Drum kits & complex percussion:** `ADTOF`, `madmom` RNN drum transcription, `Omnizart` drum module, or Demucs `htdemucs_ft` drum stem + custom onset/timbre clustering (for ghost notes, rimshots, rides, multi-tom fills).
  - **Tough multi-instrument mixes:** `audio-separator` (`BS-RoFormer`, `Mel-Band RoFormer`), `htdemucs_6s` (dedicated 6-stem guitar/piano separation!).
  - **Complex polyphonic/multi-instrument transcription:** Google Magenta `MT3` / `YourMT3+`.
  - **Video fretboard / hand tracking:** `mediapipe` Hands + neck-line homography as a position prior for `assign_guitar_frets_viterbi`.
- **The notation requires richer MusicXML idioms** not yet emitted by `build_score.py`:
  - Ornaments (`<grace/>`, `<ornaments><mordent/>`, `<trill-mark/>`), guitar techniques (`<hammer-on>`, `<pull-off>`, `<slide>`), chord symbols (`<harmony>`), lyrics (`<lyric>`), transposing parts (Bb trumpet, Eb alto sax), tuplets (triplets/quintuplets), or multi-part ensemble scores.

## 2. How to Ideate & Evaluate Cleanly

1. **Search first:** Check current open-source Python/ONNX/PyTorch audio MIR tools (and Apple Silicon / CPU compatibility) before writing brittle heuristics from scratch.
2. **Prototype against a real metric:** Never adopt a new tool on vibes alone — benchmark it against the current baseline using `tools/verify_score.py` (`pitch_exact_similarity`, `onset_similarity`, `bass_similarity`) and A/B audio inspection (`tools/inspect_measures.py`).
3. **Keep `tools/.venv` healthy:** Add heavy/specialized models as **optional extras** in `tools/pyproject.toml` (like `stems`, `piano`, `drums`, `pitch`) so the core lightweight install stays fast and reliable while specialized tools are one `uv sync --extra <group>` away.

## 3. Clean Extension Seams in This Repo

When an experiment pays off, **graduate it cleanly into the harness** instead of leaving one-off scripts inside a transcription folder:

| Extension Type | Where to Add It | Contract |
| --- | --- | --- |
| **New instrument profile** | `INSTRUMENT_PROFILES` in `tools/music_theory.py` | Define `display_name`, `abbr`, `sound`, `midi_program`, `default_backend`, `default_layout`, `midi_range`, `clef`. |
| **New extraction backend** | `tools/backends.py` (`BACKENDS` dict) + `VALID_BACKENDS` in `tools/manifest.py` | Return `(raw_notes, pretty_midi_obj, backend_stats)` using the canonical note dict schema. |
| **New notation layout / idiom** | `tools/build_score.py` + `VALID_LAYOUTS` in `tools/manifest.py` | Emit valid MusicXML 4.0 passing `audit_musicxml` + `music21.converter.parse`. |
| **New verifier metric** | `tools/verify_score.py` | Return structured JSON + per-measure scores so `inspect_measures.py` and `patch_score.py try-patch` work automatically. |
| **Tests & documentation** | `tests/` + `docs/DECISIONS.md` (short ADR) | Add at least one deterministic `pytest` test and run `tools/.venv/bin/pytest -v tests/`. |
