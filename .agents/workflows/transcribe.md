---
description: Transcribe a recording from ingest/ into a verified MuseScore score, driven by ./th status until ./th ship approves.
---

# /transcribe

1. If `tools/.venv/bin/python` is missing, follow `.agents/skills/setup-harness/SKILL.md`, then run `./th doctor`.
2. Run `./th status` to list media waiting in `ingest/` and existing bundles. If a bundle for this recording already exists, continue it; never re-init over it.
3. For a new recording: probe it with `ffprobe` (and a few frames if it has video), then ask the one intake round from `.agents/skills/musical-intake/SKILL.md`. Record it with `./th init <file> --slug <slug> ...`, passing `unknown` for anything the user doesn't know.
4. Loop:
   - Run `./th status transcriptions/<slug> --json`.
   - If `needs_user` is true, ask the user `user_prompt` and wait for the answer.
   - If `next_command_needs_input` is true, fill the `<...>` slot from evidence or the user's answer.
   - Otherwise run `next_command` verbatim. Optional steps are skipped only with `skip_command` and a real reason.
   - Load the stage skill named in the `transcribe` skill when you need judgment inside a step.
5. At `audition_needed`, listen to `renders/<slug>_opening_ab.mp3`, have the user listen, or inspect `renders/<slug>_opening_ab.png`. Record what you actually checked. Never invent an audition.
6. Stop when `./th ship transcriptions/<slug>` approves. Look at every rendered page PNG, then present the deliverables it lists and any remaining caveats.
