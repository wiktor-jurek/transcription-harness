#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MCP_DIR="$ROOT/mcp/musescore-mcp"
PLUGIN_DIR="${MUSESCORE_PLUGIN_DIR:-$HOME/Documents/MuseScore4/Plugins}"
FULL_INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --full) FULL_INSTALL=1 ;;
    -h|--help)
      echo "Usage: ./tools/setup.sh [--full]"
      echo "  (default) Lightweight core environment + dev tools + MuseScore MCP"
      echo "  --full    Also install optional SOTA extras (beats, fingering, roformer, piano, video)"
      exit 0
      ;;
  esac
done

echo "==> MuseScore Transcription Harness Setup"
echo "    Repo root: $ROOT"

for cmd in git uv ffmpeg ffprobe; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool '$cmd'. Install it first and re-run ./tools/setup.sh" >&2
    exit 1
  fi
done

mkdir -p "$ROOT/ingest" "$ROOT/transcriptions" "$ROOT/mcp"

# Pinned upstream commit. Bump deliberately after reviewing the upstream diff, never by tracking HEAD:
# this code is installed as a CLI and loaded into MuseScore as a plugin.
MCP_REPO="https://github.com/lenborje/musescore-mcp.git"
MCP_REF="${MUSESCORE_MCP_REF:-06e4fb2595dc432fe4c369ac64d39115233c7360}"

echo "==> 1. Fetching lenborje/musescore-mcp @ ${MCP_REF:0:12}..."
if [ ! -d "$MCP_DIR/.git" ]; then
  git clone "$MCP_REPO" "$MCP_DIR"
fi
if [ "$(git -C "$MCP_DIR" rev-parse HEAD)" != "$MCP_REF" ]; then
  if [ -n "$(git -C "$MCP_DIR" status --porcelain)" ]; then
    echo "ERROR: $MCP_DIR has local changes; refusing to switch it to $MCP_REF." >&2
    exit 1
  fi
  git -C "$MCP_DIR" fetch --quiet origin
  git -C "$MCP_DIR" -c advice.detachedHead=false checkout --quiet "$MCP_REF"
fi
echo "    $(git -C "$MCP_DIR" log -1 --format='%h %s')"

echo "==> 2. Installing musescore-mcp CLI (Python 3.12 via uv)..."
uv tool install --force --python 3.12 "$MCP_DIR"

MSCORE_MCP_BIN="$(command -v musescore-mcp || echo "$HOME/.local/bin/musescore-mcp")"
echo "    Installed: $("$MSCORE_MCP_BIN" --version)"

echo "==> 3. Installing MuseScore 4 QML plugin -> $PLUGIN_DIR..."
mkdir -p "$PLUGIN_DIR"
"$MSCORE_MCP_BIN" install-plugin --plugin-dir "$PLUGIN_DIR"

echo "==> 4. Writing mcp/mcp-config.json..."
cat > "$ROOT/mcp/mcp-config.json" <<EOF
{
  "mcpServers": {
    "transcription-harness": {
      "command": "$ROOT/th",
      "args": ["serve"]
    },
    "musescore": {
      "command": "$MSCORE_MCP_BIN",
      "args": [],
      "env": {
        "MUSESCORE_MCP_HOST": "localhost",
        "MUSESCORE_MCP_PORT": "8765"
      }
    }
  }
}
EOF

if [ "$FULL_INSTALL" -eq 1 ]; then
  echo "==> 5. Syncing full audio/transcription Python environment (tools/.venv, Python 3.11 + all SOTA extras)..."
  (cd "$ROOT/tools" && uv sync --python 3.11 --extra dev --extra serve --extra beats --extra fingering --extra roformer --extra piano --extra video)
else
  echo "==> 5. Syncing core audio/transcription Python environment (tools/.venv, Python 3.11; pass --full for SOTA extras)..."
  # --inexact keeps extras installed earlier (e.g. by --full) instead of uninstalling them.
  (cd "$ROOT/tools" && uv sync --inexact --python 3.11 --extra dev --extra serve)
fi
chmod +x "$ROOT/th"

echo "==> 6. Running doctor health check..."
"$ROOT/tools/.venv/bin/python" "$ROOT/tools/doctor.py" || true

echo ""
echo "Setup complete! Drop a video/audio file into ingest/, then run ./th status (or point your agent at AGENTS.md)."
echo "Optional: register the harness MCP server: claude mcp add transcription-harness -- \"$ROOT/th\" serve"
