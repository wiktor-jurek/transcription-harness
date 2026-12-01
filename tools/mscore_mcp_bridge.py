#!/usr/bin/env python3
"""Direct WebSocket CLI bridge to MuseScore Studio 4 via the musescore-mcp QML plugin."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any

import websockets


async def send_action(action: str, params: dict[str, Any], host: str, port: int, timeout: float) -> dict[str, Any]:
    uri = f"ws://{host}:{port}"
    payload = json.dumps({"action": action, "params": params})
    async with websockets.connect(uri, max_size=16 * 1024 * 1024, open_timeout=5.0) as ws:
        await ws.send(payload)
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Call an action on the running MuseScore 4 API Server plugin")
    parser.add_argument("action", help="Action name (e.g. ping, getScoreMetadata, getScoreRange, processSequence)")
    parser.add_argument("--params", default="{}", help="JSON object of params (or @path/to/file.json)")
    parser.add_argument("--host", default=os.environ.get("MUSESCORE_MCP_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MUSESCORE_MCP_PORT", "8765")))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("MUSESCORE_MCP_TIMEOUT", "30")))
    args = parser.parse_args()

    if args.params.startswith("@"):
        params = json.loads(open(args.params[1:], encoding="utf-8").read())
    else:
        params = json.loads(args.params)

    try:
        res = asyncio.run(send_action(args.action, params, args.host, args.port, args.timeout))
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "message": f"Could not reach MuseScore API Server at ws://{args.host}:{args.port}: {exc}",
                    "hint": "In MuseScore 4: Plugins > Manage plugins > enable 'MuseScore API Server', open a score, then click Plugins > MuseScore API Server.",
                },
                indent=2,
            )
        )
        return 1

    print(json.dumps(res, indent=2))
    return 0 if res.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
