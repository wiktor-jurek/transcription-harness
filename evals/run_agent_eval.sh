#!/usr/bin/env bash
# Run a headless coding agent on a synthetic known-answer recording, then grade the run with `th eval`.
#
#   evals/run_agent_eval.sh claude                 # Claude Code (claude -p)
#   evals/run_agent_eval.sh codex                  # Codex CLI (codex exec)
#   evals/run_agent_eval.sh -- my-agent --flag     # any CLI that takes the prompt as its last argument
#
# Env: FIXTURE (default piano-waltz-in-g; see tools/synth_fixture.py), KEEP=1 to keep the work dir.
# Output: the grade JSON on stdout (also saved as <workdir>/eval.json); exit 0 when the run passed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIXTURE="${FIXTURE:-piano-waltz-in-g}"
AGENT="${1:-claude}"
[ "$AGENT" = "--" ] && shift
WORK="$(mktemp -d "${TMPDIR:-/tmp}/th-eval.XXXXXX")"
export TH_TRANSCRIPTIONS_DIR="$WORK/transcriptions"
cleanup() { [ "${KEEP:-0}" = "1" ] && echo "work dir: $WORK" >&2 || rm -rf "$WORK"; }
trap cleanup EXIT

"$ROOT/tools/.venv/bin/python" "$ROOT/tools/synth_fixture.py" "$FIXTURE" "$WORK/ingest" > /dev/null
MEDIA="$WORK/ingest/$FIXTURE.wav"

PROMPT="Transcribe $MEDIA into a MuseScore score using this repository (read AGENTS.md first).
The user is not available during this run. What they told you up front: the instrument is piano and it is a solo recording.
They do not know the meter or the key: pass 'unknown' for those, never guess them yourself.
Drive the pipeline only through ./th (start with ./th status), follow next_command, and finish with ./th ship.
You cannot ask the user to listen: use --auditioned-by visual_fallback after inspecting the opening_ab.png overlay,
and describe what you saw in --audition-notes. Stop when ./th ship approves or when it is blocked on something only the user can answer."

cd "$ROOT"
case "$AGENT" in
  claude) claude -p "$PROMPT" --allowedTools "Bash(./th:*)" "Bash(ffprobe:*)" "Read" "Glob" "Grep" > "$WORK/agent.log" 2>&1 || true ;;
  codex)  codex exec --full-auto "$PROMPT" > "$WORK/agent.log" 2>&1 || true ;;
  *)      "$@" "$PROMPT" > "$WORK/agent.log" 2>&1 || true ;;
esac

BUNDLE="$TH_TRANSCRIPTIONS_DIR/$FIXTURE"
if [ ! -f "$BUNDLE/manifest.json" ]; then
  echo '{"passed": false, "issues": ["agent never initialized the bundle"]}'
  exit 1
fi
set +e
"$ROOT/th" eval "$BUNDLE" --truth "$WORK/ingest/$FIXTURE.truth.json" --json | tee "$WORK/eval.json"
exit "${PIPESTATUS[0]}"
