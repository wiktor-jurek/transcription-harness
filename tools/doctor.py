#!/usr/bin/env python3
"""Health check for the MuseScore Transcription Harness."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_json, find_mscore_bin, mscore_env

ROOT = TOOLS_DIR.parent
PLUGIN_PATH = (
    Path(os.environ.get("MUSESCORE_PLUGIN_DIR", str(Path.home() / "Documents/MuseScore4/Plugins")))
    / "musescore-mcp-plugin.qml"
)
MEDIA_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4a", ".mp3", ".wav", ".flac", ".aac", ".ogg"}


def check_cmd(name: str) -> str | None:
    return shutil.which(name)


def check_ws_port(host: str = "127.0.0.1", port: int = 8765) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Health check for the MuseScore Transcription Harness")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []
    failures = 0

    def record(level: str, label: str, detail: str) -> None:
        nonlocal failures
        checks.append({"level": level, "label": label, "detail": detail})
        if level == "FAIL":
            failures += 1

    for tool in ("git", "uv", "ffmpeg", "ffprobe"):
        path = check_cmd(tool)
        if path:
            record("OK", tool, path)
        else:
            record("FAIL", tool, "Not found in PATH")

    mscore_bin = find_mscore_bin()
    if mscore_bin:
        try:
            res = subprocess.run([str(mscore_bin), "--version"], capture_output=True, text=True, env=mscore_env(), timeout=15)
            ver = (res.stdout or res.stderr).strip().splitlines()[0] if (res.stdout or res.stderr) else "installed"
            record("OK", "MuseScore 4 CLI", f"{ver} ({mscore_bin})")
        except subprocess.TimeoutExpired:
            record("FAIL", "MuseScore 4 CLI", f"Timed out running --version ({mscore_bin})")
    else:
        record("FAIL", "MuseScore 4 CLI", "Not found (install MuseScore 4 or set MUSESCORE_BIN)")

    venv_py = ROOT / "tools" / ".venv" / "bin" / "python"
    capabilities: dict[str, bool] = {}
    if venv_py.exists():
        check = subprocess.run(
            [str(venv_py), "-c", "import basic_pitch, librosa, pretty_midi, websockets, PIL; print('ok')"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if check.returncode == 0:
            record("OK", "tools/.venv", f"Ready ({venv_py})")
        else:
            last_err = check.stderr.strip().splitlines()[-1] if check.stderr.strip() else "unknown error"
            record("FAIL", "tools/.venv", f"Import error: {last_err}")

        probe_code = (
            "import importlib.util, json; "
            "mods = {'swift_f0': 'swift_f0', 'beat_this': 'beat_this', 'transformers': 'transformers', "
            "'demucs': 'demucs', 'audio_separator': 'audio_separator', 'mediapipe': 'mediapipe', 'opencv': 'cv2'}; "
            "print(json.dumps({k: importlib.util.find_spec(v) is not None for k, v in mods.items()}))"
        )
        probe = subprocess.run([str(venv_py), "-c", probe_code], capture_output=True, text=True, timeout=15)
        if probe.returncode == 0 and probe.stdout.strip():
            import json as _json

            capabilities.update(_json.loads(probe.stdout.strip()))
        for cli_name, bin_name in (
            ("transkun", "transkun"),
            ("adtof", "adtof-transcribe"),
            ("muscriptor", "muscriptor"),
            ("rmvpe", "rmvpe-infer"),
        ):
            capabilities[cli_name] = bool(check_cmd(bin_name) or (venv_py.parent / bin_name).exists())
        installed_caps = [k for k, v in capabilities.items() if v]
        missing_caps = [k for k, v in capabilities.items() if not v]
        record(
            "OK",
            "Optional backends",
            f"installed=[{', '.join(installed_caps) or 'none'}]; optional=[{', '.join(missing_caps) or 'none'}]",
        )
    else:
        record("FAIL", "tools/.venv", "Missing — run ./tools/setup.sh")

    mcp_bin = check_cmd("musescore-mcp") or (
        str(Path.home() / ".local/bin/musescore-mcp") if (Path.home() / ".local/bin/musescore-mcp").exists() else None
    )
    if mcp_bin:
        ver = subprocess.run([mcp_bin, "--version"], capture_output=True, text=True, timeout=15).stdout.strip()
        record("OK", "musescore-mcp CLI", f"{ver} ({mcp_bin})")
    else:
        record("FAIL", "musescore-mcp CLI", "Not installed — run ./tools/setup.sh")

    if PLUGIN_PATH.exists():
        record("OK", "MuseScore QML plugin", str(PLUGIN_PATH))
    else:
        record("FAIL", "MuseScore QML plugin", f"Missing at {PLUGIN_PATH} — run ./tools/setup.sh")

    port = int(os.environ.get("MUSESCORE_MCP_PORT", "8765"))
    if check_ws_port(port=port):
        record("OK", f"Live MCP bridge (:{port})", "MuseScore API Server is listening!")
    else:
        record("WARN", f"Live MCP bridge (:{port})", "Not listening (start Plugins > MuseScore API Server in MuseScore 4 when ready)")

    ingest_dir = ROOT / "ingest"
    pending = (
        [p.name for p in sorted(ingest_dir.iterdir()) if p.is_file() and p.suffix.lower() in MEDIA_EXTS]
        if ingest_dir.exists()
        else []
    )
    if pending:
        record("OK", "ingest/ inbox", f"{len(pending)} file(s) ready: {', '.join(pending)}")
    else:
        record("OK", "ingest/ inbox", "Clean (drop video/audio files here to start a new transcription)")

    if args.json:
        emit_json(
            {
                "status": "fail" if failures else "ok",
                "failures": failures,
                "root": str(ROOT),
                "capabilities": capabilities,
                "checks": checks,
            }
        )
    else:
        print(f"MuseScore Transcription Harness Doctor ({ROOT})\n")
        icons = {"OK": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]"}
        for c in checks:
            print(f"{icons[c['level']]} {c['label']:<26} {c['detail']}")
        print()
        if failures:
            print(f"Doctor finished with {failures} failure(s). Run ./tools/setup.sh to fix.")
        else:
            print("All required components are healthy!")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
