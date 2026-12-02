---
name: setup-harness
description: Use when the repo is freshly cloned, tools/.venv or ./th is missing, ./th doctor reports problems, or the user wants live MuseScore editing set up (QML plugin, musescore-mcp, MCP client registration).
---

# Setup Harness

## Prerequisites

`./th doctor` (or `python3 tools/doctor.py` before the venv exists) checks everything:
- **MuseScore Studio 4** (4.4.2+, tested on 4.7.5). macOS default: `/Applications/MuseScore 4.app/Contents/MacOS/mscore`; otherwise set `MUSESCORE_BIN`.
- **`ffmpeg` / `ffprobe`**, **`uv`**, **`git`**.

## Install

```bash
./tools/setup.sh          # core env (+ dev tools, MCP server SDK), pinned musescore-mcp, QML plugin
./tools/setup.sh --full   # also beat-this, fingering model, BS-RoFormer, transkun, MediaPipe video
./th doctor
```

`setup.sh` is idempotent. It checks out `lenborje/musescore-mcp` at a **pinned commit** (override with `MUSESCORE_MCP_REF` only after reviewing the upstream diff), installs its CLI and QML plugin, writes `mcp/mcp-config.json`, and syncs `tools/.venv` (Python 3.11). A core re-run keeps previously installed extras (`uv sync --inexact`).

Need just one extra? Run `cd tools && uv sync --inexact --extra <stems|roformer|beats|fingering|piano|video|serve>`.

## Register MCP servers in the user's agent

There are two separate servers:

| Server | What it does | Register |
| --- | --- | --- |
| `transcription-harness` (`./th serve`) | The whole pipeline as typed tools | `claude mcp add transcription-harness -- /abs/repo/th serve` |
| `musescore` (`musescore-mcp`) | Edits the score open in the MuseScore GUI | `claude mcp add musescore -- musescore-mcp` |

For Codex use `codex mcp add ...` with the same arguments. Other clients take the JSON in `mcp/mcp-config.example.json`.

## One-time GUI step for live editing (tell the user)

1. If MuseScore was open during plugin install, quit and reopen it (QML plugins are cached per process).
2. **Plugins → Manage plugins** → enable **MuseScore API Server**.
3. Open a score, click **Plugins → MuseScore API Server** (listens on `ws://localhost:8765`).
4. Check: `./th mcp ping` → `{"status": "success", "result": "pong"}`.
