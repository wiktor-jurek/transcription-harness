# MuseScore Transcription Harness — Agent Guide

Turns any audio/video dropped into `ingest/` into a verified MuseScore Studio 4 score (`.mscz`, `.musicxml`, `.pdf`, PNGs, MIDI/WAV). You drive it; deterministic tools do the listening, engraving and checking.

## The loop

Run everything through `./th` from the repo root. It works without activating the venv, and it logs every command to `<bundle>/run_log.jsonl`.

```bash
./th status                         # what's in ingest/ and every bundle's stage
./th status transcriptions/<slug>   # stage, blockers, and the exact next command for one bundle
./th ship transcriptions/<slug>     # delivery gate: approved deliverables, or what still blocks
```

`./th status <bundle> --json` returns `next_command` (runs verbatim), `alternatives`, `skip_command` (optional steps only), `user_prompt` (ask the user; don't guess), and `unconfirmed_facts`. Repeat status -> command until `./th ship` approves. When the command has a `<fill-in>` slot (`next_command_needs_input: true`), fill it from evidence or from the user.

Using an MCP client? `./th serve` exposes the same loop as typed tools (`bundle_status`, `run_stage`, `try_patch`, `view_image`, `record_audition`, `ship`, ...). See [`mcp/mcp-config.example.json`](mcp/mcp-config.example.json).

## First contact

1. **Ready?** If `tools/.venv/bin/python` is missing, follow [`setup-harness`](.agents/skills/setup-harness/SKILL.md) (`./tools/setup.sh`, then `./th doctor`).
2. **Probe** what `./th status` lists in `ingest/` with `ffprobe` (and a few frames if it's a video). If it's empty, ask the user for a file.
3. **One short intake round** ([`musical-intake`](.agents/skills/musical-intake/SKILL.md)): instrument(s) and solo vs. mix, meter/feel, key, notation. Pass `unknown` for anything the user doesn't know. Never fill a gap with a guess, because `th init` records where every fact came from.

## Skills (load only the one for your stage)

| Skill | When to read |
| --- | --- |
| [`transcribe`](.agents/skills/transcribe/SKILL.md) | Any transcription request; the end-to-end loop |
| [`setup-harness`](.agents/skills/setup-harness/SKILL.md) | Fresh clone, missing venv/MuseScore/plugin, `./th doctor` failures |
| [`musical-intake`](.agents/skills/musical-intake/SKILL.md) | Before `./th init`: the one-round interview |
| [`audio-video-extraction`](.agents/skills/audio-video-extraction/SKILL.md) | Stems, extraction flags, preflight blockers, video fretboard positions |
| [`musescore-engraving`](.agents/skills/musescore-engraving/SKILL.md) | Build/render/verify/review, patching bars, audition, live MuseScore editing |
| [`extend-harness`](.agents/skills/extend-harness/SKILL.md) | Built-in tools are not good enough for this instrument or genre |

## Invariants

1. **`./th status` and `./th ship` are the authority.** Thresholds, stop rules and verdicts live in [`tools/policy.py`](tools/policy.py). Docs don't restate them; follow what the tools return.
2. **Facts have provenance.** `user_intake` facts are confirmed. `default`, `unknown` and `audio_estimated` facts are not, and the preflight blocks when audio evidence contradicts them. Settle a conflict by re-extracting with the suggested value or by asking the user. Passing a value explicitly (`--meter 3/4`) records an `agent_override`.
3. **Stem separation only for mixes** (`mix_type=mix`); solo recordings keep their transients.
4. **Edit scores only through patches:** `./th patch <bundle> try-patch` rolls back edits that hurt audio fidelity. Never hand-edit JSON or MusicXML.
5. **Never fabricate an audition.** Listen to `renders/<slug>_opening_ab.mp3` (`--auditioned-by agent`), ask the user to (`human`, quote them), or inspect `renders/<slug>_opening_ab.png` (`visual_fallback`). `--audition-notes` must say what was checked.
6. **Skip optional steps on the record.** Use `./th skip <bundle> <step> --reason "..."`, never by silently moving on.
7. **Live MuseScore edits:** once the user edits the `.mscz` through `musescore-mcp`, the `.mscz` is the source of truth (`./th status` switches render commands to `--input score/<slug>.mscz --export-xml`).
8. **Extending the harness** (new backends, heuristics) happens on a branch, with `./th benchmark --compare` showing no regressions across bundles and the user's approval. Never change it mid-transcription just to make the current piece pass.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/DECISIONS.md`](docs/DECISIONS.md) for the tool map and ADRs.
