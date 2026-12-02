#!/usr/bin/env python3
"""Assemble multiple single-part MusicXML scores (or bundles) into one synchronized
multi-part MusicXML 4.0 conductor score (e.g., Vocals + Acoustic Guitar + Bass + Drums).

Features:
- Rewrites part IDs (`P1`, `P2`, ...) and all nested instrument IDs (`P1-I1` -> `P{k}-I...`)
  so there are zero XML ID collisions across parts.
- Assigns distinct MIDI channels (`1..9, 11..16`), always preserving channel 10 for drum-kit parts.
- Synchronizes measure counts by padding shorter parts with valid full-measure rests.
- Deduplicates top-level tempo `<metronome>` / `<sound tempo>` markings on non-lead parts so
  MuseScore 4 renders a clean conductor score.
- Optional `--render` invokes MuseScore 4 CLI to export `.mscz`, 150-DPI PNGs, `.pdf`, `.mid`, `.wav`.

Usage:
    tools/.venv/bin/python tools/build_ensemble.py \
      --parts transcriptions/in-my-arms-instead-vocals transcriptions/in-my-arms-instead \
      --out transcriptions/in-my-arms-instead/score/in-my-arms-instead-full.musicxml \
      --title "In My Arms Instead (Full Score)" --render
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest import emit_error, emit_json, find_mscore_bin, load_manifest, mscore_env


def _resolve_musicxml_path(item: str) -> Path:
    p = Path(item).resolve()
    if p.is_file() and p.suffix.lower() in (".musicxml", ".xml"):
        return p
    if p.is_dir():
        try:
            m = load_manifest(p)
            rel = (m.get("artifacts") or {}).get("musicxml")
            if rel and (p / rel).is_file():
                return p / rel
        except Exception:
            pass
        cands = sorted((p / "score").glob("*.musicxml"))
        if cands:
            return cands[0]
    raise FileNotFoundError(f"No MusicXML score found for {item!r}")


def _rewrite_part_ids(score_part: ET.Element, part_el: ET.Element, new_pid: str, midi_channel: int) -> None:
    """Rewrite part IDs, instrument IDs, and MIDI channel cleanly for part index ``new_pid``."""
    old_pid = score_part.get("id", "P1")
    score_part.set("id", new_pid)
    part_el.set("id", new_pid)

    id_map: dict[str, str] = {}
    for idx, si in enumerate(score_part.findall("score-instrument"), start=1):
        old_id = si.get("id")
        if old_id:
            suffix = old_id[len(old_pid) :] if old_id.startswith(old_pid) else f"-I{idx}"
            new_id = f"{new_pid}{suffix}"
            id_map[old_id] = new_id
            si.set("id", new_id)

    for mi in score_part.findall("midi-instrument"):
        old_id = mi.get("id")
        if old_id and old_id in id_map:
            mi.set("id", id_map[old_id])
        ch_el = mi.find("midi-channel")
        if ch_el is not None:
            # Preserve GM percussion channel 10
            if (ch_el.text or "").strip() != "10":
                ch_el.text = str(midi_channel)

    for inst_ref in part_el.iter("instrument"):
        old_id = inst_ref.get("id")
        if old_id and old_id in id_map:
            inst_ref.set("id", id_map[old_id])


def _strip_duplicate_tempo_directions(part_el: ET.Element) -> None:
    """Remove redundant tempo/metronome directions from secondary parts (P2..Pn)."""
    for m in part_el.findall("measure"):
        for d in list(m.findall("direction")):
            has_metronome = d.find(".//metronome") is not None
            has_rehearsal = d.find(".//rehearsal") is not None
            if has_metronome or has_rehearsal:
                m.remove(d)


def _pad_part_measures(part_el: ET.Element, target_count: int) -> int:
    """Pad a shorter part with valid full-measure rests up to ``target_count`` measures."""
    measures = part_el.findall("measure")
    if not measures or len(measures) >= target_count:
        return 0
    # Infer bar duration in divisions from measure 1 attributes
    m1 = measures[0]
    div_el = m1.find("attributes/divisions")
    beats_el = m1.find("attributes/time/beats")
    bt_el = m1.find("attributes/time/beat-type")
    staves_el = m1.find("attributes/staves")
    divisions = int(div_el.text) if div_el is not None and div_el.text else 2
    beats = int(beats_el.text) if beats_el is not None and beats_el.text else 4
    beat_type = int(bt_el.text) if bt_el is not None and bt_el.text else 4
    n_staves = int(staves_el.text) if staves_el is not None and staves_el.text else 1
    bar_dur = max(1, int(round(divisions * beats * (4.0 / beat_type))))

    added = 0
    start_num = len(measures) + 1
    for m_num in range(start_num, target_count + 1):
        m_el = ET.SubElement(part_el, "measure", number=str(m_num))
        for staff_i in range(1, n_staves + 1):
            note = ET.SubElement(m_el, "note")
            ET.SubElement(note, "rest", measure="yes")
            ET.SubElement(note, "duration").text = str(bar_dur)
            ET.SubElement(note, "voice").text = "1" if staff_i == 1 else str(staff_i + 1)
            if n_staves > 1:
                ET.SubElement(note, "staff").text = str(staff_i)
            if staff_i < n_staves:
                bkp = ET.SubElement(m_el, "backup")
                ET.SubElement(bkp, "duration").text = str(bar_dur)
        added += 1
    return added


def merge_musicxml_parts(
    xml_paths: list[Path],
    *,
    title: str | None = None,
    composer: str | None = None,
) -> tuple[ET.ElementTree, dict[str, Any]]:
    """Merge 1+ MusicXML scores into a unified multi-part ``score-partwise`` ElementTree."""
    if not xml_paths:
        raise ValueError("Provide at least one MusicXML score to merge.")

    trees = [ET.parse(str(p)) for p in xml_paths]
    base_root = copy.deepcopy(trees[0].getroot())
    if title:
        wt = base_root.find("work/work-title")
        if wt is None:
            work = base_root.find("work")
            if work is None:
                work = ET.Element("work")
                base_root.insert(0, work)
            wt = ET.SubElement(work, "work-title")
        wt.text = title
    if composer:
        ident = base_root.find("identification")
        if ident is None:
            ident = ET.SubElement(base_root, "identification")
        cr = next((c for c in ident.findall("creator") if c.get("type") == "composer"), None)
        if cr is None:
            cr = ET.SubElement(ident, "creator", type="composer")
        cr.text = composer

    part_list = base_root.find("part-list")
    if part_list is None:
        raise ValueError(f"Missing <part-list> in {xml_paths[0]}")
    # Clear existing parts from base_root and re-append cleanly in order
    for sp in list(part_list.findall("score-part")):
        part_list.remove(sp)
    for pt in list(base_root.findall("part")):
        base_root.remove(pt)

    part_entries: list[tuple[ET.Element, ET.Element, str]] = []
    next_ch = 1
    for t_idx, tree in enumerate(trees):
        root = tree.getroot()
        pl = root.find("part-list")
        sps = pl.findall("score-part") if pl is not None else []
        pts = root.findall("part")
        for sp, pt in zip(sps, pts):
            sp_c = copy.deepcopy(sp)
            pt_c = copy.deepcopy(pt)
            p_num = len(part_entries) + 1
            new_pid = f"P{p_num}"
            if next_ch == 10:
                next_ch = 11  # Reserve channel 10 for percussion
            _rewrite_part_ids(sp_c, pt_c, new_pid, midi_channel=next_ch)
            next_ch += 1
            if p_num > 1:
                _strip_duplicate_tempo_directions(pt_c)
            pname = (sp_c.findtext("part-name") or new_pid).strip()
            part_entries.append((sp_c, pt_c, pname))

    max_measures = max((len(pt.findall("measure")) for _, pt, _ in part_entries), default=0)
    parts_meta: list[dict[str, Any]] = []
    for sp_c, pt_c, pname in part_entries:
        orig_m = len(pt_c.findall("measure"))
        padded = _pad_part_measures(pt_c, max_measures)
        part_list.append(sp_c)
        base_root.append(pt_c)
        parts_meta.append(
            {
                "id": sp_c.get("id"),
                "name": pname,
                "original_measures": orig_m,
                "padded_measures": padded,
            }
        )

    ET.indent(base_root, space="  ")
    return ET.ElementTree(base_root), {
        "parts_count": len(parts_meta),
        "measures": max_measures,
        "parts": parts_meta,
    }


def _render_ensemble_mscore(xml_path: Path, out_dir: Path, slug: str) -> dict[str, Any]:
    mscore = find_mscore_bin()
    if not mscore:
        raise RuntimeError("MuseScore 4 CLI not found.")
    out_dir.mkdir(parents=True, exist_ok=True)
    mscz = out_dir / f"{slug}.mscz"
    pdf = out_dir / f"{slug}.pdf"
    png = out_dir / f"{slug}.png"
    mid = out_dir / f"{slug}_rendered.mid"
    wav = out_dir / f"{slug}_rendered.wav"

    ms_env = mscore_env()

    def _run(target: Path, extra: list[str] | None = None) -> None:
        cmd = [str(mscore), *(extra or []), "-o", str(target), str(xml_path)]
        try:
            subprocess.run(cmd, check=False, capture_output=True, text=True, env=ms_env, timeout=120)
        except subprocess.TimeoutExpired:
            pass

    _run(mscz)
    _run(pdf)
    _run(png, ["-r", "150"])
    _run(mid)
    _run(wav)
    pngs = sorted(str(p) for p in out_dir.glob(f"{slug}-*.png"))
    return {
        "mscz": str(mscz) if mscz.is_file() else None,
        "pdf": str(pdf) if pdf.is_file() else None,
        "pngs": pngs,
        "midi": str(mid) if mid.is_file() else None,
        "wav": str(wav) if wav.is_file() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge multiple MusicXML scores/bundles into a unified multi-part conductor score")
    parser.add_argument("--parts", nargs="+", required=True, help="List of bundle directories or .musicxml paths (in score order, top to bottom)")
    parser.add_argument("--out", required=True, help="Output .musicxml path")
    parser.add_argument("--title", default=None, help="Score title override")
    parser.add_argument("--composer", default=None, help="Composer override")
    parser.add_argument("--render", action="store_true", help="Also render .mscz, 150-DPI PNGs, PDF, MIDI, and WAV via MuseScore 4 CLI")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args()

    try:
        xml_paths = [_resolve_musicxml_path(p) for p in args.parts]
        tree, stats = merge_musicxml_parts(xml_paths, title=args.title, composer=args.composer)
    except Exception as exc:
        emit_error(str(exc), as_json=args.json)
        return 1

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    out_path.write_bytes(xml_bytes + b"\n")

    renders: dict[str, Any] | None = None
    if args.render:
        try:
            renders = _render_ensemble_mscore(out_path, out_path.parent / "ensemble_renders", out_path.stem)
        except Exception as exc:
            emit_error(str(exc), as_json=args.json)
            return 1

    payload = {
        "status": "ok",
        "musicxml": str(out_path),
        **stats,
        "renders": renders,
    }
    if args.json:
        emit_json(payload)
    else:
        names = ", ".join(f"{p['id']}:{p['name']}" for p in stats["parts"])
        print(f"Merged {stats['parts_count']} part(s) ({names}, {stats['measures']} bars) -> {out_path}")
        if renders:
            print(f"Rendered: mscz={renders['mscz']} | pngs={len(renders['pngs'])} | wav={renders['wav']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
