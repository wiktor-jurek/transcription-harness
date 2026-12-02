#!/usr/bin/env python3
"""Canonical bundle manifest (`manifest.json`), cross-platform MuseScore discovery,
and structured JSON CLI output helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import policy

SCHEMA_VERSION = 1

VALID_LAYOUTS = {
    "guitar-linked-tab",
    "guitar-standard",
    "guitar-tab",
    "bass-tab",
    "bass-staff",
    "piano-grand-staff",
    "lead-sheet",
    "drum-kit",
}

VALID_BACKENDS = {
    "auto",
    "polyphonic",
    "polyphonic_ensemble",
    "monophonic",
    "monophonic_ensemble",
    "swiftf0",
    "pyin",
    "percussion",
    "midi",
    "transkun",
    "adtof",
    "muscriptor",
    "rmvpe",
}
VALID_MIX_TYPES = {"solo", "mix"}
VALID_FEELS = {"steady", "rubato"}
VALID_STYLES = {"auto", "fingerstyle", "strum"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def find_mscore_bin() -> Path | None:
    """Locate MuseScore Studio 4 CLI across macOS, Linux, and Windows."""
    env_bin = os.environ.get("MUSESCORE_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.exists():
            return p

    mac_candidates = [
        Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore"),
        Path.home() / "Applications/MuseScore 4.app/Contents/MacOS/mscore",
    ]
    for p in mac_candidates:
        if p.exists():
            return p

    for name in ("mscore", "mscore4", "musescore", "musescore4", "MuseScore4"):
        found = shutil.which(name)
        if found:
            return Path(found)

    return None


def mscore_env() -> dict[str, str]:
    """Environment for headless MuseScore CLI execution (auto-sets QT_QPA_PLATFORM=offscreen on headless Linux)."""
    env = os.environ.copy()
    if (
        sys.platform.startswith("linux")
        and not env.get("DISPLAY")
        and not env.get("WAYLAND_DISPLAY")
        and not env.get("QT_QPA_PLATFORM")
    ):
        env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def _hash_file_content(path: Path, max_full_bytes: int = 50 * 1024 * 1024) -> str:
    """Fast content fingerprint: full SHA-256 up to 50 MiB, or size + head/tail 256 KiB for large media."""
    st = path.stat()
    size = st.st_size
    h = hashlib.sha256()
    h.update(f"{size}:".encode("utf-8"))
    with path.open("rb") as fh:
        if size <= max_full_bytes:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        else:
            chunk_sz = 256 * 1024
            h.update(fh.read(chunk_sz))
            fh.seek(max(0, size - chunk_sz))
            h.update(fh.read(chunk_sz))
    return h.hexdigest()[:16]


def compute_stage_hash(paths: list[Path], params: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint over input file contents and stage parameters."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: str(x)):
        if p.exists() and p.is_file():
            h.update(f"{p.name}:{_hash_file_content(p)}".encode("utf-8"))
        else:
            h.update(f"{p.name}:missing".encode("utf-8"))
    h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:16]


def default_manifest(
    slug: str,
    title: str = "",
    composer: str = "",
    source_file: str = "",
    arranger: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "slug": slug,
        "title": title or slug.replace("-", " ").title(),
        "composer": composer,
        "arranger": arranger,
        "source_file": source_file,
        "media": {},
        "musical": {
            "instrument": "acoustic-guitar",
            "backend": "auto",
            "mix_type": "solo",
            "stem": None,
            "meter": "4/4",
            "feel": "steady",
            "style": "auto",
            "key_written": "C",
            "key_sounding": "C",
            "tuning": "EADGBE",
            "capo": 0,
            "max_fret": 12,
            "subdivision": 8,
            "layout": "guitar-linked-tab",
            "sections": {},
            "pickup_slots": 0,
            "override_eighth_sec": 0.0,
            "notes": "",
        },
        "provenance": {},
        "artifacts": {},
        "stages": {},
        "live_mcp": {
            "handoff_active": False,
            "source_of_truth": "musicxml",
            "last_exported_xml_at": None,
        },
        "review": {
            "max_passes": policy.MAX_PASSES,
            "ship_threshold": policy.SHIP_THRESHOLD,
            "min_gain": policy.MIN_GAIN,
            "passes_completed": 0,
            "history": [],
        },
    }


def _infer_layout(text: str) -> str:
    low = text.lower()
    if "grand staff" in low or "piano" in low:
        return "piano-grand-staff"
    if "lead sheet" in low or "melody" in low:
        return "lead-sheet"
    if "tab only" in low:
        return "guitar-tab"
    if "standard only" in low:
        return "guitar-standard"
    return "guitar-linked-tab"


def _bootstrap_manifest_from_existing(bundle: Path) -> dict[str, Any]:
    """Backfill a manifest from existing intake.md and extracted/analysis.json for backward compatibility."""
    slug = bundle.name
    m = default_manifest(slug)

    # Check source file
    source_dir = bundle / "source"
    if source_dir.exists():
        files = [p for p in sorted(source_dir.iterdir()) if p.is_file() and not p.name.startswith(".")]
        if files:
            m["source_file"] = f"source/{files[0].name}"

    # Parse intake.md if present
    intake_path = bundle / "intake.md"
    if intake_path.exists():
        text = intake_path.read_text(encoding="utf-8")

        def grab(label: str) -> str:
            pat = re.compile(rf"^\s*-\s*\*\*{re.escape(label)}:\*\*\s*(.+)$", re.MULTILINE | re.IGNORECASE)
            hit = pat.search(text)
            return hit.group(1).strip() if hit else ""

        title = grab("Title")
        if title and not title.startswith("("):
            m["title"] = title
        composer = grab("Composer / Artist")
        if composer and not composer.startswith("("):
            m["composer"] = composer
        inst = grab("Instrumentation")
        if inst and not inst.startswith("("):
            m["musical"]["instrument"] = inst
        mix = grab("Mix Type")
        if "`mix`" in mix.lower() and "`solo`" not in mix.lower():
            m["musical"]["mix_type"] = "mix"
        elif "solo" in mix.lower():
            m["musical"]["mix_type"] = "solo"

        meter_raw = grab("Meter")
        meter_hit = re.search(r"(\d+/\d+)", meter_raw)
        if meter_hit:
            m["musical"]["meter"] = meter_hit.group(1)

        key_w = grab("Key (Written / Relative to Capo)") or grab("Key (Written)")
        kw_hit = re.search(r"`?([A-Ga-g][#b♯♭]?\s*(?:minor|major|min|maj|m)?)`?", key_w)
        if kw_hit and kw_hit.group(1).strip():
            m["musical"]["key_written"] = kw_hit.group(1).strip()

        key_s = grab("Key (Sounding with Capo 2)") or grab("Key (Sounding)")
        if not key_s:
            ks_match = re.search(r"^\s*-\s*\*\*Key\s*\(Sounding[^)]*\):\*\*\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
            key_s = ks_match.group(1).strip() if ks_match else ""
        ks_hit = re.search(r"`?([A-Ga-g][#b♯♭]?\s*(?:minor|major|min|maj|m)?)`?", key_s)
        if ks_hit and ks_hit.group(1).strip():
            m["musical"]["key_sounding"] = ks_hit.group(1).strip()

        tuning_raw = grab("Tuning")
        t_hit = re.search(r"`([A-Za-z0-9_,\s#b]+)`", tuning_raw)
        if t_hit:
            m["musical"]["tuning"] = t_hit.group(1).strip()

        capo_raw = grab("Capo")
        c_hit = re.search(r"`?(\d+)`?", capo_raw)
        if c_hit:
            m["musical"]["capo"] = int(c_hit.group(1))

        layout_raw = grab("Notation Layout")
        if layout_raw and not layout_raw.startswith("("):
            m["musical"]["layout"] = _infer_layout(layout_raw)

        tempo_raw = grab("Tempo / Feel")
        if "rubato" in tempo_raw.lower():
            m["musical"]["feel"] = "rubato"

        notes_raw = grab("Notes")
        if notes_raw:
            m["musical"]["notes"] = notes_raw

    # Cross-fill verified values from extracted/analysis.json if present
    analysis_path = bundle / "extracted" / "analysis.json"
    if analysis_path.exists():
        try:
            a = json.loads(analysis_path.read_text(encoding="utf-8"))
            if a.get("meter"):
                m["musical"]["meter"] = a["meter"]
                m["provenance"]["meter"] = "audio_verified"
            if a.get("tuning"):
                m["musical"]["tuning"] = a["tuning"]
            if a.get("capo") is not None:
                m["musical"]["capo"] = int(a["capo"])
            if a.get("audio_duration_sec"):
                m["media"]["duration_sec"] = a["audio_duration_sec"]
        except Exception:
            pass

    return m


def load_manifest(bundle: Path) -> dict[str, Any]:
    """Load transcriptions/<slug>/manifest.json, or bootstrap it cleanly if absent."""
    manifest_path = bundle / "manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Fill any missing top-level / musical keys from defaults for forward compatibility
        base = default_manifest(bundle.name)
        for k, v in base.items():
            if k not in data:
                data[k] = v
            elif isinstance(v, dict) and isinstance(data[k], dict):
                for sk, sv in v.items():
                    data[k].setdefault(sk, sv)
        return data
    return _bootstrap_manifest_from_existing(bundle)


def save_manifest(bundle: Path, manifest: dict[str, Any]) -> Path:
    """Atomically write transcriptions/<slug>/manifest.json via sibling temp file + os.replace."""
    manifest["schema_version"] = SCHEMA_VERSION
    bundle.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle / "manifest.json"
    payload = json.dumps(manifest, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=str(bundle))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, manifest_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return manifest_path


def append_run_log(bundle: Path, event: dict[str, Any]) -> Path:
    """Append a single JSONL telemetry record to transcriptions/<slug>/run_log.jsonl."""
    bundle.mkdir(parents=True, exist_ok=True)
    log_path = bundle / "run_log.jsonl"
    record = {"ts": utc_now_iso(), **event}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
    return log_path


def parse_sections_arg(sections_str: str) -> dict[str, str]:
    """Parse '1:A,9:B,17:A\\'' into {'1': 'A', '9': 'B', '17': \"A'\"}."""
    result: dict[str, str] = {}
    if not sections_str:
        return result
    for item in sections_str.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            result[str(int(k.strip()))] = v.strip()
    return result


def record_stage(
    manifest: dict[str, Any],
    stage_name: str,
    stage_hash: str,
    params: dict[str, Any],
    status: str = "ok",
) -> None:
    manifest.setdefault("stages", {})[stage_name] = {
        "completed_at": utc_now_iso(),
        "input_hash": stage_hash,
        "params": params,
        "status": status,
    }


def source_time_offset(manifest: dict[str, Any]) -> float:
    """Seconds to add to extracted-audio times when accessing the source media."""
    params = manifest.get("stages", {}).get("extract_audio", {}).get("params", {})
    return float(params.get("start") or 0.0)


def render_intake_md(manifest: dict[str, Any], probe_text: str = "") -> str:
    mus = manifest["musical"]
    secs = mus.get("sections") or {}
    sec_str = ", ".join(f"{k}:{v}" for k, v in sorted(secs.items(), key=lambda kv: int(kv[0]))) if secs else "(fill in)"
    lines = [
        f"# Intake — {manifest.get('title') or manifest['slug']}",
        "",
        f"- **Slug:** `{manifest['slug']}`",
        f"- **Source File:** `{manifest.get('source_file', '')}`",
        f"- **Title:** {manifest.get('title') or '(fill in)'}",
        f"- **Composer / Artist:** {manifest.get('composer') or '(fill in)'}",
        *([f"- **Arranger:** {manifest['arranger']}"] if manifest.get("arranger") else []),
        f"- **Instrumentation:** {mus.get('instrument', 'acoustic-guitar')}",
        f"- **Mix Type:** `{mus.get('mix_type', 'solo')}` *(use `solo` to skip Demucs)*",
        f"- **Meter:** `{mus.get('meter', '4/4')}`",
        f"- **Key (Written / Relative to Capo):** `{mus.get('key_written') or 'unknown'}`",
        f"- **Key (Sounding):** `{mus.get('key_sounding') or mus.get('key_written') or 'unknown'}`",
        f"- **Tuning:** `{mus.get('tuning', 'EADGBE')}`",
        f"- **Capo:** `{mus.get('capo', 0)}`",
        f"- **Notation Layout:** `{mus.get('layout', 'guitar-linked-tab')}`",
        f"- **Tempo / Feel:** `{mus.get('feel', 'steady')}` (subdivision: `1/{mus.get('subdivision', 8)}`)",
        f"- **Sections in Clip:** {sec_str}",
        f"- **Notes:** {mus.get('notes', '')}",
        "",
    ]
    prov = manifest.get("provenance") or {}
    if prov:
        lines.extend(["## Fact Provenance", ""])
        lines.extend(f"- `{k}`: {v}" for k, v in sorted(prov.items()))
        lines.extend([
            "",
            "_`user_intake` facts are confirmed by the user. `default`/`unknown`/`audio_estimated` facts are not: "
            "audio/video evidence may override them (`th review --pre-engrave` blocks on a decisive mismatch)._",
            "",
        ])
    if probe_text:
        lines.extend(["## Media Probe", "", "```text", probe_text.strip(), "```", ""])
    return "\n".join(lines)


def emit_json(payload: dict[str, Any], stream: Any = None) -> None:
    out = stream or sys.stdout
    print(json.dumps(payload, indent=2), file=out)


def emit_error(message: str, hint: str | None = None, as_json: bool = False) -> None:
    if as_json:
        payload: dict[str, Any] = {"status": "error", "message": message}
        if hint:
            payload["hint"] = hint
        emit_json(payload, stream=sys.stdout)
    else:
        print(f"Error: {message}", file=sys.stderr)
        if hint:
            print(f"Hint:  {hint}", file=sys.stderr)
