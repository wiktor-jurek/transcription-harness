#!/usr/bin/env python3
"""MCP server exposing the transcription harness as typed tools (`th serve`, stdio transport).

Any MCP-capable agent (Claude Code, Codex, Cursor, Antigravity, Gemini CLI, ChatGPT developer mode, ...)
can drive the pipeline without knowing the command lines: call `bundle_status`, run what it says
with `run_stage`, view renders with `view_image`, and finish with `ship`.

This server is about *this harness*. It is unrelated to `lenborje/musescore-mcp`, which edits an
open score in the MuseScore GUI (`th mcp` talks to that one).

Register it (stdio):
    claude mcp add transcription-harness -- /abs/path/to/repo/th serve
    codex mcp add transcription-harness -- /abs/path/to/repo/th serve
or see mcp/mcp-config.example.json.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cli
from manifest import append_run_log

try:  # optional extra: `uv sync --inexact --extra serve`
    from mcp.server.fastmcp import FastMCP, Image
except ImportError:  # pragma: no cover - reported by main()
    FastMCP = Image = None  # type: ignore[assignment,misc]

STAGE_TIMEOUT_SEC = int(os.environ.get("TH_STAGE_TIMEOUT_SEC", "1800"))
OUTPUT_TAIL_CHARS = 6000
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

INSTRUCTIONS = """\
Music transcription harness: turns a recording into a verified MuseScore score.
Loop: bundle_status(bundle) -> do what next_command says (run_stage for `./th <command> ...`) -> repeat,
until ship(bundle) approves. Start with workspace_status() to find media in ingest/ and existing bundles.
- Before init_bundle, ask the user one short round: instrument(s), solo vs mix, meter/feel, key, notation.
  Pass "unknown" for anything they don't know; never invent facts.
- When needs_user is true or user_prompt is set, ask the user; don't guess.
- Audition: listen to renders/<slug>_opening_ab.mp3, or ask the user to, or inspect
  renders/<slug>_opening_ab.png with view_image (visual_fallback). Record honestly with record_audition.
- Edit scores only with try_patch (it rolls back edits that hurt audio fidelity).
"""


def _allowed_roots() -> list[Path]:
    return [REPO_ROOT.resolve(), cli.transcriptions_dir().resolve()]


def _resolve_inside(path: str) -> Path:
    """Resolve a user/agent-supplied path and refuse anything outside the workspace."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    p = p.resolve()
    if not any(p == root or root in p.parents for root in _allowed_roots()):
        raise ValueError(f"{path} is outside the harness workspace")
    return p


def _bundle(bundle: str) -> Path:
    """Accept a bundle path (absolute or repo-relative) or a bare slug."""
    if "/" not in bundle:
        candidate = cli.transcriptions_dir() / bundle
        if (candidate / "manifest.json").is_file():
            return candidate.resolve()
    return _resolve_inside(bundle)


def _tail(text: str) -> str:
    return text if len(text) <= OUTPUT_TAIL_CHARS else "...(truncated)...\n" + text[-OUTPUT_TAIL_CHARS:]


def run_stage_impl(command: str, args: list[str]) -> dict[str, Any]:
    if command not in cli.SUBCOMMANDS:
        return {"status": "error", "message": f"Unknown command '{command}'. Valid: {', '.join(sorted(cli.SUBCOMMANDS))}"}
    if command == "mcp":
        return {"status": "error", "message": "Use the musescore MCP server or `./th mcp` from a shell for live GUI editing."}
    script = TOOLS_DIR / cli.SUBCOMMANDS[command][0]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True,
            text=True,
            timeout=STAGE_TIMEOUT_SEC,
            cwd=str(REPO_ROOT),
        )
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"`th {command}` timed out after {STAGE_TIMEOUT_SEC}s"}
    elapsed = round(time.monotonic() - t0, 2)
    bundle_path = cli._find_bundle_arg(args)
    if bundle_path is None and command == "init" and proc.returncode == 0:
        bundle_path = cli._init_bundle_path(args)
    if bundle_path is not None:
        try:
            append_run_log(
                bundle_path,
                {"cmd": command, "script": script.name, "args": args, "returncode": proc.returncode,
                 "duration_sec": elapsed, "via": "mcp"},
            )
        except Exception:
            pass
    out: dict[str, Any] = {"returncode": proc.returncode, "duration_sec": elapsed}
    stdout = proc.stdout.strip()
    try:
        out["result"] = json.loads(stdout) if stdout.startswith("{") else None
    except json.JSONDecodeError:
        out["result"] = None
    if out["result"] is None:
        out["stdout"] = _tail(stdout)
    if proc.returncode != 0:
        out["stderr"] = _tail(proc.stderr.strip())
    return out


def _with_json(args: list[str]) -> list[str]:
    return args if "--json" in args else [*args, "--json"]


def build_server():
    if FastMCP is None:
        raise ImportError("mcp SDK not installed")
    server = FastMCP("transcription-harness", instructions=INSTRUCTIONS, log_level="WARNING")

    @server.tool()
    def workspace_status() -> dict[str, Any]:
        """Media waiting in ingest/ and every transcription bundle's current stage."""
        return cli.workspace_overview()

    @server.tool()
    def bundle_status(bundle: str) -> dict[str, Any]:
        """Stage, blockers, and the exact next command for a bundle (path or slug)."""
        return cli.compute_bundle_status(_bundle(bundle))

    @server.tool()
    def init_bundle(
        media: str,
        instrument: str,
        mix_type: str = "unknown",
        meter: str = "unknown",
        key: str = "unknown",
        slug: str = "",
        title: str = "",
        tuning: str = "",
        capo: str = "",
        layout: str = "",
        feel: str = "steady",
    ) -> dict[str, Any]:
        """Create a bundle from a media file in ingest/. Use "unknown" for any fact the user did not state."""
        args = [str(_resolve_inside(media)), "--instrument", instrument, "--mix-type", mix_type, "--meter", meter,
                "--key", key, "--feel", feel]
        for flag, val in (("--slug", slug), ("--title", title), ("--tuning", tuning), ("--capo", capo), ("--layout", layout)):
            if val:
                args += [flag, val]
        return run_stage_impl("init", _with_json(args))

    @server.tool()
    def run_stage(command: str, args: list[str] | str = "") -> dict[str, Any]:
        """Run one pipeline command, exactly as `./th <command> <args...>` (e.g. command="extract",
        args=["transcriptions/my-tune", "--meter", "3/4"]). A next_command string from bundle_status
        can be passed as args after dropping the leading `./th <command>`."""
        arg_list = shlex.split(args) if isinstance(args, str) else list(args)
        if "#" in arg_list:
            arg_list = arg_list[: arg_list.index("#")]
        return run_stage_impl(command, arg_list)

    @server.tool()
    def score_view(bundle: str, measures: str = "") -> str:
        """Compact one-line-per-bar Score IR (with patches applied). measures: e.g. "1-8"."""
        args = [str(_bundle(bundle)), "view"] + (["--measures", measures] if measures else [])
        res = run_stage_impl("patch", args)
        return res.get("stdout") or json.dumps(res.get("result") or res)

    @server.tool()
    def try_patch(bundle: str, patch: list[dict[str, Any]] | dict[str, Any], per_bar: bool = True) -> dict[str, Any]:
        """Apply Score IR patch op(s) with automatic rollback if audio fidelity drops."""
        args = [str(_bundle(bundle)), "try-patch", "--patch", json.dumps(patch)] + (["--per-bar"] if per_bar else [])
        return run_stage_impl("patch", _with_json(args))

    @server.tool()
    def record_audition(bundle: str, by: str, notes: str) -> dict[str, Any]:
        """Record the opening A/B audition. by: agent (you listened), human (quote the user in notes),
        or visual_fallback (you inspected the opening_ab.png overlay). Notes must say what was checked."""
        return run_stage_impl("review", _with_json([str(_bundle(bundle)), "--auditioned-by", by, "--audition-notes", notes]))

    @server.tool()
    def skip_step(bundle: str, step: str, reason: str) -> dict[str, Any]:
        """Deliberately skip an optional step (currently: position-check) with a stated reason."""
        try:
            return cli.record_skip(_bundle(bundle), step, reason)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}

    @server.tool()
    def view_image(path: str) -> Image:
        """View a score page PNG, the opening A/B overlay, a contact sheet, or an inspect/ strip."""
        p = _resolve_inside(path)
        if p.suffix.lower() not in IMAGE_SUFFIXES or not p.is_file():
            raise ValueError(f"{path} is not an image in the workspace")
        return Image(path=p)

    @server.tool()
    def ship(bundle: str) -> dict[str, Any]:
        """Delivery gate. Returns can_ship plus deliverable paths, or the blockers and next command."""
        b = _bundle(bundle)
        res = cli.evaluate_ship_gate(b)
        if (b / "manifest.json").is_file():
            append_run_log(b, {"cmd": "ship", "can_ship": res["can_ship"], "blockers": res["blockers"], "via": "mcp"})
        return res

    @server.tool()
    def eval_run(bundle: str, truth: str = "") -> dict[str, Any]:
        """Grade the agent run on a bundle (outcome, loops, efficiency; note F1 if a truth file is given)."""
        from agent_eval import grade_run

        return grade_run(_bundle(bundle), _resolve_inside(truth) if truth else None)

    return server


def main(argv: list[str] | None = None) -> int:
    try:
        server = build_server()
    except ImportError:
        print("th serve needs the MCP SDK: cd tools && uv sync --inexact --extra serve", file=sys.stderr)
        return 1
    server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
