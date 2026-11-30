---
name: setup-harness
description: Bootstrap a fresh clone of the MuseScore transcription harness - verify prerequisites, create tools/.venv, clone/install lenborje/musescore-mcp and its MuseScore 4 QML plugin, and run tools/doctor.py.
---

# Setup Harness Skill

Use this skill whenever a user has just cloned the repository, reports missing tools, or asks to set up the MuseScore MCP and transcription environment.

## Prerequisites to Check First

Run `python3 tools/doctor.py` (or `./tools/setup.sh`) to inspect the local machine before installing anything:
- **MuseScore Studio 4** (4.4.2+, tested on 4.7.5) - macOS default: `/Applications/MuseScore 4.app/Contents/MacOS/mscore`
- **`ffmpeg` & `ffprobe`** - audio extraction and video frame sampling
- **`uv`** - manages isolated Python 3.11 (`tools/.venv`) and Python 3.12 (`musescore-mcp`) environments without polluting system Python
- **`git`** - for cloning `lenborje/musescore-mcp`

## Step-by-Step Setup

1. **Run the bootstrap script** (safe & idempotent):
   ```bash
   ./tools/setup.sh
   ```
   This script automatically:
   - Clones `https://github.com/lenborje/musescore-mcp.git` into `mcp/musescore-mcp/` if absent.
   - Installs the `musescore-mcp` CLI via `uv tool install --python 3.12`.
   - Copies `musescore-mcp-plugin.qml` into MuseScore 4's Plugins folder (`~/Documents/MuseScore4/Plugins` on macOS).
   - Creates `tools/.venv` via `cd tools && uv sync --python 3.11` (includes `basic-pitch[onnx]`, `librosa`, `pretty-midi`, `music21`, `websockets`, and `setuptools<81` required by `resampy`).
   - Generates/verifies `mcp/mcp-config.json` with the local path to `musescore-mcp`.

2. **Optional Demucs stems (only needed for multi-instrument mixes):**
   ```bash
   cd tools && uv sync --python 3.11 --extra stems
   ```

3. **Run health check:**
   ```bash
   tools/.venv/bin/python tools/doctor.py
   ```

4. **One-time human GUI step in MuseScore Studio 4** (always tell the user clearly):
   - If MuseScore 4 was already open during plugin installation, **fully quit and reopen MuseScore 4** (QML plugins are cached per process).
   - Open **Plugins -> Manage plugins** and enable **MuseScore API Server**.
   - Open any score, then click **Plugins -> MuseScore API Server** to start the local WebSocket listener on `ws://localhost:8765`.

5. **Verify live MCP WebSocket connection (optional until ready to live-edit):**
   ```bash
   tools/.venv/bin/python tools/mscore_mcp_bridge.py ping
   ```
   A successful response returns `{"status": "success", "result": "pong", ...}`.

6. **Registering the MCP server in the user's AI client:**
   Point the user to `mcp/mcp-config.json` or the one-liner for their client:
   - Claude Code: `claude mcp add musescore -- musescore-mcp`
   - Codex CLI: `codex mcp add musescore -- musescore-mcp`
   - Even before restarting the AI client, agents can drive MuseScore live immediately via `tools/mscore_mcp_bridge.py`.
