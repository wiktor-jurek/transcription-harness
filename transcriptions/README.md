# Transcriptions

Each piece gets its own folder at `transcriptions/<slug>/`, created by `tools/init_transcription.py`:

```text
transcriptions/<slug>/
|-- manifest.json    # Piece metadata, provenance, and stage hashes
|-- intake.md        # Human-readable brief from intake
|-- source/          # Original media moved from ingest/
|-- audio/           # 44.1 kHz WAV and optional Demucs stems
|-- extracted/       # Raw notes, MIDI, quantized bars, and score_view.txt
|-- frames/          # Sampled video frames and contact sheet
|-- score/           # patches.json, MusicXML, and .mscz score
|-- renders/         # PDF, 150-DPI PNG pages, rendered MIDI/WAV, verification report
+-- inspect/         # Per-bar A/B WAV slices and beat frames for flagged bars
```

Bundle folders under `transcriptions/` are ignored in `.gitignore` so recordings, stems, and generated media stay local.
