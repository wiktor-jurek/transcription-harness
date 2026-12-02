#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MCP_DIR="$ROOT/mcp/musescore-mcp"
PLUGIN_DIR="${MUSESCORE_PLUGIN_DIR:-$HOME/Documents/MuseScore4/Plugins}"

echo "==> MuseScore Transcription Harness Setup"
echo "    Repo root: $ROOT"

for cmd in git uv ffmpeg ffprobe; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool '$cmd'. Install it first and re-run ./tools/setup.sh" >&2
    exit 1
  fi
done

mkdir -p "$ROOT/ingest" "$ROOT/transcriptions" "$ROOT/mcp"

echo "==> 1. Cloning / updating lenborje/musescore-mcp..."
if [ ! -d "$MCP_DIR/.git" ]; then
  git clone https://github.com/lenborje/musescore-mcp.git "$MCP_DIR"
else
  echo "    Already present at $MCP_DIR"
fi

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

echo "==> 5. Syncing audio/transcription Python environment (tools/.venv, Python 3.11)..."
(cd "$ROOT/tools" && uv sync --python 3.11 --extra dev --extra beats --extra fingering --extra roformer --extra piano --extra video)

echo "==> 6. Running doctor health check..."
"$ROOT/tools/.venv/bin/python" "$ROOT/tools/doctor.py" || true

echo ""
echo "Setup complete! Drop a video/audio file into ingest/ and point your agent at AGENTS.md."
