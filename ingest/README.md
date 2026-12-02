# Ingest inbox

Drop any video or audio file you want transcribed into this folder (`.mp4`, `.mov`, `.mp3`, `.wav`, `.m4a`, `.flac`), then ask your agent:

```text
Transcribe the file in ingest/ using AGENTS.md.
```

`./th status` lists the files waiting here. When a transcription starts, `./th init` moves the file into `transcriptions/<song-slug>/source/`, so `ingest/` stays empty between runs.
