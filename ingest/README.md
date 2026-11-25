# Ingest inbox

Drop any video or audio file you want transcribed into this folder (`.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, `.flac`), then ask your agent:

```text
Transcribe the file in ingest/ using AGENTS.md.
```

When a transcription starts, `tools/init_transcription.py` moves the file into `transcriptions/<song-slug>/source/` so `ingest/` stays empty between runs.
